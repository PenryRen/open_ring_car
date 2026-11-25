"""三个检测模块的包装器：输入统一、输出统一。

三个模块的来源与差异
--------------------
=============  ==========================================  ===================================
模块           实现                                        输出
=============  ==========================================  ===================================
``person``     ultralytics YOLO（ai_car/person 训练）       ``person`` / ``person_suspicious``
``traffic``    ultralytics YOLO（ai_car/complex 训练）      ``traffic_red/yellow/green``
``vehicle``    PaddleDetection PP-Vehicle + PP-OCRv3       车框 + 车牌文本（含汉字）
=============  ==========================================  ===================================

统一约定
--------
* **输入**一律是 BGR uint8 ``(H, W, 3)`` ndarray（``cv2.imread`` / ``VideoCapture.read`` 的结果）；
* **输出**一律是 :class:`ModuleOutput`，含结构化 ``dets`` 与**本模块自己画好的整帧图层** ``layer``；
* 这里不做任何 resize —— 要改推理分辨率请调 ``Config.imgsz``（只影响 YOLO 内部缩放），
  返回的坐标始终是原图坐标系。
"""

from __future__ import annotations

import contextlib
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import (
    LABEL_CN,
    PERSON_CLASSES,
    TRAFFIC_CLASSES,
    VENDOR_DIR,
    Config,
)
from .plate import (
    PlateRead,
    VehicleTracker,
    normalize_plate,
    plate_format_ok,
    plate_kind,
    read_weight,
    refine_special_tail,
    whole_consensus,
)

__all__ = [
    'Det',
    'Vehicle',
    'ModuleOutput',
    'iou',
    'PersonDetector',
    'TrafficLightDetector',
    'VehiclePlateDetector',
]


# ---------------------------------------------------------------------------
# 结果数据结构
# ---------------------------------------------------------------------------
@dataclass
class Det:
    """一个通用检测结果。``bbox`` 为 ``[x1, y1, x2, y2]``（原图像素，左闭右开无所谓）。"""

    label: str
    score: float
    bbox: List[float]
    module: str = ''

    @property
    def label_cn(self) -> str:
        """中文名（用于展示/JSON），没有映射时回退成英文名。"""
        return LABEL_CN.get(self.label, self.label)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'label': self.label,
            'label_cn': self.label_cn,
            'score': round(float(self.score), 4),
            'bbox': [round(float(v), 2) for v in self.bbox],
        }


@dataclass
class Vehicle(Det):
    """车辆检测结果，额外带车牌信息。

    ``plate`` 不是"本帧的原始 OCR 输出"，而是这条**车辆轨迹**上多次 OCR 的
    加权投票结果（见 :mod:`aicar.plate`）。单帧读数可能在两三个候选之间跳，
    投票后才能收敛到唯一答案。

    * ``plate_cached=True`` 表示这一帧没有产生新的有效读数，文本是从轨迹里
      历史读数的投票结论拿过来的；
    * ``plate_votes`` / ``plate_share`` 是投票的支持度，用来判断这辆车牌到底
      靠不靠得住（票数少或共识低于阈值时按约定不显示，见 ``plate_show_weak``）。
    """

    plate: str = ''
    plate_score: float = 0.0
    plate_bbox: Optional[List[float]] = None
    plate_cached: bool = False
    #: 车辆轨迹 ID（同一辆车跨帧保持同一个 id）
    track_id: int = -1
    #: 支持当前 plate 的有效读数次数
    plate_votes: int = 0
    #: 该读数在全部候选里占的加权比例（1.0 = 从未出现分歧）
    plate_share: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            'plate': self.plate,
            'plate_score': round(float(self.plate_score), 4),
            'plate_bbox': ([round(float(v), 2) for v in self.plate_bbox]
                           if self.plate_bbox else None),
            'plate_cached': bool(self.plate_cached),
            'track_id': int(self.track_id),
            'plate_votes': int(self.plate_votes),
            'plate_share': round(float(self.plate_share), 4),
        })
        return d


@dataclass
class ModuleOutput:
    """一个模块在一帧上的完整产出。"""

    module: str
    dets: List[Det] = field(default_factory=list)
    #: 本模块用自己框架的原生画法画好的整帧标注图（BGR uint8）；``draw=False`` 时为 None
    layer: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.dets)

    def to_dict(self) -> Dict[str, Any]:
        return {'module': self.module, 'detections': [d.to_dict() for d in self.dets]}


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """两个 ``[x1, y1, x2, y2]`` 框的交并比。"""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _to_numpy(t: Any) -> np.ndarray:
    """torch tensor / list / ndarray 统一转成 ndarray。"""
    if hasattr(t, 'detach'):
        t = t.detach()
    if hasattr(t, 'cpu'):
        t = t.cpu()
    return np.asarray(t)


# ---------------------------------------------------------------------------
# ultralytics YOLO 模块
# ---------------------------------------------------------------------------
class _YoloDetector:
    """ultralytics YOLO 的薄包装。

    关键点：把**允许的类别 id** 通过 ``classes=`` 传给 ``model.predict()``。
    这样检测结果和 ``res.plot()`` 出来的图**同时**只包含我们关心的类别 ——
    否则 complex 权重画出来会多出 community_person / license_plate 的框，
    而 JSON 里又没有它们，前后不一致。
    """

    module: str = 'yolo'

    def __init__(self,
                 weights,                       # type: os.PathLike | str
                 class_names: Sequence[str],
                 cfg: Config,
                 conf: float,
                 iou_thres: float) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise ImportError('需要 ultralytics：pip install ultralytics') from exc

        self.weights = str(weights)
        self.model = YOLO(self.weights)

        names: Dict[int, str] = dict(self.model.names or {})
        wanted = tuple(class_names)
        self.class_ids: List[int] = [i for i, n in sorted(names.items()) if n in wanted]
        if not self.class_ids:
            raise ValueError(
                '{}：权重 {} 里找不到类别 {}（该权重实际类别：{}）'.format(
                    type(self).__name__, self.weights, wanted, names))
        self.class_names: Tuple[str, ...] = wanted

        self.conf = float(conf)
        self.iou = float(iou_thres)
        self.imgsz = int(cfg.imgsz)
        self.device = cfg.yolo_device
        self.verbose = bool(cfg.verbose)

    # -- 生命周期 ---------------------------------------------------------
    def warmup(self) -> '_YoloDetector':
        """用一张空白图跑一遍，把 cuDNN/CUDA 初始化开销挪到启动阶段。"""
        blank = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.predict(blank)
        return self

    def reset(self) -> None:
        """YOLO 是无状态检测器，这里只为和其他模块接口一致。"""

    # -- 推理 -------------------------------------------------------------
    def predict(self, bgr: np.ndarray):
        """返回 ultralytics ``Results``（已按允许类别过滤）。"""
        return self.model.predict(
            bgr,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            classes=self.class_ids,
            verbose=False,
        )[0]

    def _dets(self, res) -> List[Det]:
        boxes = getattr(res, 'boxes', None)
        if boxes is None or len(boxes) == 0:
            return []
        names: Dict[int, str] = dict(res.names or {})
        cls = _to_numpy(boxes.cls).astype(int).reshape(-1)
        scores = _to_numpy(boxes.conf).astype(float).reshape(-1)
        xyxy = _to_numpy(boxes.xyxy).astype(float).reshape(-1, 4)
        out: List[Det] = []
        for c, s, b in zip(cls, scores, xyxy):
            out.append(Det(label=names.get(int(c), str(int(c))),
                           score=float(s),
                           bbox=[float(v) for v in b],
                           module=self.module))
        return out

    def _draw_layer(self, res) -> np.ndarray:
        """ultralytics 原生画法（同一套颜色/线宽/标签底衬）。"""
        return np.ascontiguousarray(np.asarray(res.plot()))

    # -- 主入口 -----------------------------------------------------------
    def __call__(self, bgr: np.ndarray, frame_idx: int = 0, draw: bool = True) -> ModuleOutput:
        res = self.predict(bgr)
        return ModuleOutput(
            module=self.module,
            dets=self._dets(res),
            layer=self._draw_layer(res) if draw else None,
        )


class PersonDetector(_YoloDetector):
    """人员检测（person / person_suspicious）。"""

    module = 'person'

    def __init__(self, cfg: Config, weights=None,
                 class_names: Sequence[str] = PERSON_CLASSES) -> None:
        super().__init__(weights or cfg.person_weights, class_names, cfg,
                         conf=cfg.person_conf, iou_thres=cfg.person_iou)


class TrafficLightDetector(_YoloDetector):
    """红绿灯检测（traffic_red / traffic_yellow / traffic_green）。

    可选**双模型安全网**（``Config.traffic_ensemble``）：
    额外加载 ``Config.traffic_legacy_weights``（旧 complex 6 类权重），每次推理
    同时跑两个模型。融合规则不在这里做，而是把旧模型的检测结果放进
    ``legacy_dets``，由算法层 ``_merge_traffic`` 结合框内颜色裁断 —— 这样
    "怎么判"和"模型跑几次"解耦，画图层仍然只画主模型（避免重复框）。
    """

    module = 'traffic'

    def __init__(self, cfg: Config, weights=None,
                 class_names: Sequence[str] = TRAFFIC_CLASSES) -> None:
        super().__init__(weights or cfg.traffic_weights, class_names, cfg,
                         conf=cfg.traffic_conf, iou_thres=cfg.traffic_iou)
        #: 旧模型（``None`` 表示未启用安全网）
        self.legacy: Optional['_YoloDetector'] = None
        #: 最近一帧旧模型的检测结果（只有旧权重也认识的类别才会出现在这里）
        self.legacy_dets: List[Det] = []
        if getattr(cfg, 'traffic_ensemble', False):
            from pathlib import Path as _Path
            legacy_path = _Path(getattr(cfg, 'traffic_legacy_weights',
                                        ''))
            if not legacy_path.is_file():
                raise FileNotFoundError(
                    'traffic_ensemble=True 但旧权重不存在：{}'.format(legacy_path))
            # 旧权重是 6 类，只用它认识的红/黄/绿三类
            self.legacy = _YoloDetector(legacy_path, class_names, cfg,
                                        conf=cfg.traffic_conf,
                                        iou_thres=cfg.traffic_iou)

    def warmup(self) -> 'TrafficLightDetector':
        super().warmup()
        if self.legacy is not None:
            self.legacy.warmup()
        return self

    def __call__(self, bgr: np.ndarray, frame_idx: int = 0,
                 draw: bool = True) -> ModuleOutput:
        out = super().__call__(bgr, frame_idx=frame_idx, draw=draw)
        if self.legacy is not None:
            try:
                self.legacy_dets = self.legacy._dets(self.legacy.predict(bgr))
            except Exception:      # 旧模型异常不能拖垮主链路
                self.legacy_dets = []
        return out


# ---------------------------------------------------------------------------
# PaddleDetection 车辆 + 车牌模块
# ---------------------------------------------------------------------------
class VehiclePlateDetector:
    """车辆检测 + 车牌识别，底层是 PaddleDetection 的 PP-Vehicle / PP-OCRv3。

    为什么不再用"抽帧 + IoU 缓存"
    -----------------------------
    旧实现是：每 ``ocr_interval`` 帧做一次 OCR，把结果按车框 IoU 缓存起来，
    中间帧直接复用缓存文本。在 ``front_camera.mp4`` 上实测的结果很差 ——
    1931 帧里输出了 **40 个互不相同**的车牌，而画面里只有 3 辆车。原因是：

    * 小车牌（实测宽度中位 **35 px**、高度 15 px）OCR 本身就会读错，
      而**一次**读错会被缓存复制到后面 ``ocr_interval`` 帧，错误被放大；
    * 上游 :meth:`PlateRecognizer.check_plate` 只校验 ``2 < len(text) < 10``，
      ``'皖616'``、``'FG01'`` 这类 3~4 字符的碎片也会被当车牌。

    现在的做法：**跟踪 + 多帧投票**
    ---------------------------
    1. **每帧**都跑一次车辆检测（最便宜的一步），喂给 :class:`~aicar.plate.VehicleTracker`
       把逐帧车框串成轨迹 —— 轨迹就是"同一辆车"的代理；
    2. **按轨迹调度 OCR**，而不是按固定的帧号取模：

       - 轨迹新出现 → 立刻做一次；
       - 有效读数不够 ``plate_min_votes`` 次 → 把间隔压到 ``ocr_interval // 2``，加密采样；
       - 读数够多且共识稳定（``plate_steady_factor``）→ 把间隔放大，省算力；
    3. 每次读数先过**质量门控**（车牌框宽度 / OCR 置信度 / 中国车牌格式），
       不合格的丢掉并记原因；
    4. 合格的读数按 ``置信度 x 车牌框宽度`` 加权计入该轨迹的投票池；
    5. **每帧显示的是轨迹的加权众数**，不是本帧的原始输出 —— 所以同一辆车在
       整个视频里始终显示同一个车牌，偶发误读会被多数正确读法压过。

    :meth:`reset` 切换视频源时必须调用；:meth:`plate_summary` 给出整段视频的
    最终车牌列表。
    """

    module = 'vehicle'

    def __init__(self, cfg: Config) -> None:
        # plate_api / python.visualize 都假设 vendor 根与 vendor/pipeline 在 sys.path 上
        for p in (str(VENDOR_DIR), str(VENDOR_DIR / 'pipeline')):
            if p not in sys.path:
                sys.path.insert(0, p)

        from plate_api import VehiclePlateRecognizer          # noqa: E402
        from python.visualize import (                        # noqa: E402
            visualize_box_mask,
            visualize_vehicleplate,
        )

        self._visualize_box_mask = visualize_box_mask
        self._visualize_plate = visualize_vehicleplate

        self._rec = VehiclePlateRecognizer(
            config=str(cfg.plate_config),
            device=cfg.paddle_device,
            keep_chinese=cfg.keep_chinese,
            threshold=cfg.vehicle_conf,
            quiet=True,
        )

        self.ocr_interval = max(1, int(cfg.ocr_interval))
        self.ocr_iou = float(cfg.ocr_iou)          # 保留字段：兼容老调用方
        self.ocr_ttl = int(cfg.ocr_ttl)
        self.label = str(cfg.vehicle_label)
        self.color_index = max(0, int(cfg.vehicle_color_index))
        self.verbose = bool(cfg.verbose)

        # 车牌质量门控 + 投票
        self.plate_min_width = float(cfg.plate_min_width)
        self.plate_crop_pad = float(cfg.plate_crop_pad)
        self.plate_min_score = float(cfg.plate_min_score)
        self.plate_strict = bool(cfg.plate_strict)
        self.plate_min_votes = int(cfg.plate_min_votes)
        self.plate_consensus = float(cfg.plate_consensus)
        self.plate_steady_factor = max(1, int(cfg.plate_steady_factor))
        self.plate_retry_interval = max(1, int(cfg.plate_retry_interval))
        self.plate_max_attempts = max(1, int(cfg.plate_max_attempts))
        self.plate_show_weak = bool(cfg.plate_show_weak)
        #: 尾位特殊汉字（挂/学/警…）用通用 OCR 兜底校正
        self.plate_special_tail = bool(getattr(cfg, 'plate_special_tail', True))
        self._general_ocr = None
        self._ocr_device = 'gpu' if str(cfg.paddle_device).lower() == 'gpu' else 'cpu'

        # 逐帧检测结果喂给跟踪器，OCR 读数按轨迹投票
        self._tracker = VehicleTracker(
            iou_thr=float(cfg.track_iou),
            max_age=int(cfg.track_max_age),
            # 分段阈值 = 一条**活跃**轨迹两次 OCR 之间最多可能隔多少帧
            read_gap=max(self.plate_retry_interval,
                         self.ocr_interval * self.plate_steady_factor),
        )

        # draw_box() 每画一个框就 print 一行坐标，用 redirect_stdout 吞掉
        self._devnull = open(os.devnull, 'w')

        # 两遍渲染：第一遍攒证据，prepare_replay() 后第二遍按冻结结论画图
        self._final: Dict[int, List[Dict[str, Any]]] = {}
        self._replay = False
        #: 回放模式下固定的最终车牌汇总（第二遍现场算不出来，只能冻结）
        self._summary: List[Dict[str, Any]] = []
        #: 单张图片模式：只有一帧，没有"多帧投票"可言，一次无争议读数就该显示
        self._single = False

    # -- 生命周期 ---------------------------------------------------------
    @property
    def recognizer(self):
        """底层 ``plate_api.VehiclePlateRecognizer``，需要更细控制时直接用。"""
        return self._rec

    def warmup(self) -> 'VehiclePlateDetector':
        self._rec.detect_vehicles(np.zeros((720, 1280, 3), dtype=np.uint8))
        return self

    def begin_pass(self, replaying: bool = False) -> None:
        """开始视频的"一遍"处理。

        ``replaying=False``（第一遍）→ 彻底清空，包括冻结表；
        ``replaying=True``（第二遍）→ **保留**冻结表，只重置几何跟踪状态。

        ⚠️ 第二遍必须重置跟踪器，否则 pass 1 遗留的轨迹会让新检测匹配到旧轨迹、
        `_next_id` 也不会从头开始，导致第二遍的 ``track_id`` 与冻结表的 key 对不上
        （第一次实现就踩了这个坑，结果两遍模式下**一个车牌都画不出来**）。
        跟踪器是确定性的（相同帧序列 → 相同检测 → 相同 track_id），
        重置后第二遍能精确复现第一遍的编号。
        """
        self._tracker.reset()
        if not replaying:
            self._final.clear()
            self._summary = []
        self._replay = bool(replaying)
        self._single = False

    def reset(self) -> None:
        """清空轨迹、投票池与冻结表。**切换视频源时必须调用**，否则会把上一段视频的车牌串过来。"""
        self.begin_pass(replaying=False)

    @property
    def tracker(self) -> VehicleTracker:
        """底层轨迹跟踪器（需要投票明细时直接用）。"""
        return self._tracker

    def plate_summary(self) -> List[Dict[str, Any]]:
        """整段视频的**最终车牌列表**：一段轨迹一个结论，按票数/共识排序。

        只保留满足 ``plate_min_votes`` 且共识 >= ``plate_consensus`` 的轨迹/时段，
        所以"只被看到一两帧、票数不够"的车会被滤掉 —— 这正是本部署想要的
        输出（例如 ``front_camera.mp4`` 只有 3 辆车，就只要 3 个车牌）。

        ⚠️ 处于回放模式（第二遍）时返回 :meth:`prepare_replay` 当时冻结的那份：
        第二遍不做 OCR、跟踪器也被重置了，现场算的话会是空的。

        单张图片模式（:meth:`set_single_shot`）下门槛降到 1 票，与图上显示保持一致
        —— 否则会出现"图上画了车牌、汇总里却没有"的怪异情况。
        """
        if self._replay:
            return [dict(x) for x in self._summary]
        return self._tracker.summary(
            min_votes=1 if self._single else self.plate_min_votes,
            min_share=self.plate_consensus,
            require_plate=True)

    # -- 两遍渲染所需的"回放"支持 -----------------------------------------
    def prepare_replay(self) -> List[Dict[str, Any]]:
        """切到**回放模式**：把各轨迹/时段的最终结论冻结下来，后续只按它画图。

        为什么需要
        ----------
        在线投票有个绕不过去的问题：**轨迹早期证据不足**。
        实测 ``front_camera.mp4`` 轨迹 #14 第 1301~1309 帧只有一次读数
        ``沪AD6057``，它当时占总权重 **100%**；第 1310 帧又多一次
        ``沪ADB057``，仍占 100%；直到第 1355 帧 ``苏AB8Q62`` 才成为多数。
        也就是说早期闪现的错误文本支持度是 53%~100%，与正确答案
        （``苏AB8Q62`` 当时 53%）**根本无法用阈值区分** ——
        任何"票数/支持度门槛"都枚不住它们，只能换成两遍渲染：

        1. 第一遍只推理（``draw=False``）把证据攒足；
        2. 本方法把每一段车轨迹的最终车牌冻下来；
        3. 第二遍重新跑一遍（**不再做 OCR**），按冻结结果画图。

        这样每辆车从它**第一次出现**就带着最终正确的车牌，
        代价是推理要跑两遍（第一遍不做 OCR，所以约 1.8x 而不是 2x）。
        不想付这个代价就把 ``Config.finalize_plates`` 关掉（单遍、但会看到早期闪现）。
        """
        self._final.clear()
        for t in self._tracker.all_tracks():
            for c in t.conclusions(gap=self._tracker.read_gap,
                                   min_votes=self.plate_min_votes,
                                   min_share=self.plate_consensus):
                self._final.setdefault(int(c['track_id']), []).append({
                    'first': int(c['first_frame']),
                    'last': int(c['last_frame']),
                    'plate': c['plate'],
                    'score': float(c['best_score']),
                    'votes': int(c['votes']),
                    'share': float(c['share']),
                })
        self._replay = True
        # 冻结汇总：第二遍不做 OCR、跟踪器也重置了，现场算不出这份列表
        self._summary = self._tracker.summary(min_votes=self.plate_min_votes,
                                              min_share=self.plate_consensus,
                                              require_plate=True)
        return [dict(x) for x in self._summary]
    def set_single_shot(self, flag: bool = True) -> None:
        """标记"单张图片"场景：把显示门槛降到 1 次读数。

        图片只有一帧，压根没有"多帧投票"这回事。若仍要求 ``plate_min_votes``（2）
        次读数，图片上的车牌会**一个都不显示**。
        """
        self._single = bool(flag)

    @property
    def replaying(self) -> bool:
        """是否处于回放模式（第二遍绘制）。"""
        return self._replay

    def _frozen(self, track, frame_idx: int):
        """回放模式下取这条轨迹在 ``frame_idx`` 应该显示的车牌。

        优先取帧区间包含当前帧的时段；都不包含就取**区间离当前帧最近**的时段
        （车刚进/刚出画面时检测框会落到读数区间之外），这样车牌不会突然消失。
        """
        segs = self._final.get(int(track.track_id))
        if not segs:
            return None
        inside = [s for s in segs if s['first'] <= frame_idx <= s['last']]
        if not inside:
            inside = [min(segs, key=lambda s: min(abs(frame_idx - s['first']),
                                                  abs(frame_idx - s['last'])))]
        s = max(inside, key=lambda x: x['votes'])
        cached = not (s['first'] <= frame_idx <= s['last'])
        return (s['plate'], float(s['score']), s['votes'], float(s['share']), cached)

    # -- OCR 调度与门控 ----------------------------------------------------
    def _settled(self, track) -> bool:
        """这条轨迹的车牌是不是已经读稳了（可以降频 OCR）。

        刻意用**整体字符串**共识（:func:`whole_consensus`）而不是逐位共识：
        逐位共识很容易"看起来"很稳（比如 5 次读数只有省份字在飘，逐位也能量到 0.76），
        那时降频会停掉采样，反而阻止了它收敛。整体共识要到 0.6 才降频。
        """
        c = whole_consensus(track.reads, min_votes=1)
        need = max(3, self.plate_min_votes)
        return bool(c) and len(track.reads) >= need and c['share'] >= 0.60

    def _ocr_due(self, track, frame_idx: int) -> bool:
        """这一帧要不要给这条轨迹做 OCR。

        投票的前提是**有足够多的样本**：实测单次 OCR 在小车牌上错误率不低，
        只有反复采样再逐位投票才能收敛。所以策略是：

        * 还没读出稳固共识 → 死磕，每 ``plate_retry_interval``（默认 3）帧一次；
        * 已有稳固共识 → 降到 ``ocr_interval * plate_steady_factor`` 复查；
        * 但总尝试次数封顶 ``plate_max_attempts``，保证长视频不会失控。
        """
        if track.attempts == 0:            # 这条轨迹还从没试过
            return True
        if track.attempts >= self.plate_max_attempts:
            return False
        gap = frame_idx - track.last_ocr_frame
        if self._settled(track):           # 已经读稳了 → 降频省算力
            return gap >= self.ocr_interval * self.plate_steady_factor
        return gap >= self.plate_retry_interval

    def _gate(self, plate, score, plate_bbox):
        """车牌质量门控。

        Returns:
            ``(归一化文本, 车牌框宽度, 拒绝原因)``；通过时原因为 ``None``。
            拒绝原因取值：``'empty'`` / ``'small'`` / ``'low_score'`` / ``'bad_format'``。
        """
        text = normalize_plate(plate)
        if not text:
            return '', 0.0, 'empty'
        width = 0.0
        if plate_bbox:
            width = float(plate_bbox[2]) - float(plate_bbox[0])
        if width < self.plate_min_width:
            return text, width, 'small'
        if float(score) < self.plate_min_score:
            return text, width, 'low_score'
        if self.plate_strict and not plate_format_ok(text, allow_loose=True):
            return text, width, 'bad_format'
        return text, width, None

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._devnull.close()

    def __enter__(self) -> 'VehiclePlateDetector':
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- 推理 -------------------------------------------------------------
    def _deep_predict(self, bgr: np.ndarray, bbox: Sequence[float]):
        """把车框裁出来（向外扩 ``plate_crop_pad``）**重跑一遍检测+识别**。

        为什么要重跑检测而不是直接拿整帧的车框去裁车牌：
        PP-Vehicle 在 640x480 整帧上给的车框比较粗，裁出来的车图里车牌本身
        也就 25~35 px 宽，PP-OCRv3 基本在读噪声。把车框裁出、补上边距再送进
        同一条 ``detect -> 车牌检测 -> 识别`` 流水线，等于**把车放大后重新定位** ——
        实测车牌框宽度能从 ~26 px 涨到 ~43 px，同一辆车连续 8 帧读出同一个
        正确车牌。而且在小图上跑检测比整帧便宜，所以这不是"用算力换精度"。

        Returns:
            单个记录 dict，或 ``None``（裁剪太小 / 没检到车）。
        """
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox[:4]]
        x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
        x2, y2 = max(x1 + 1, min(x2, w)), max(y1 + 1, min(y2, h))
        if (x2 - x1) < 12 or (y2 - y1) < 12:
            return None
        pad_x = int(round((x2 - x1) * self.plate_crop_pad))
        pad_y = int(round((y2 - y1) * self.plate_crop_pad))
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None
        raw = self._rec.predict(crop, want_crop=True)
        if not raw:
            # 边角上的车裁出来可能被切得只剩一点，这时退回整帧（用已知车框）
            raw = self._rec.predict(bgr, want_crop=True,
                                    boxes=[bbox])
            return raw[0] if raw else None
        # 裁剪图里万一有多辆车，选**离裁剪中心最近**的那辆 —— 裁剪是以目标车
        # 为中心做的，所以几何中心最接近的就是它。
        ccx, ccy = (cx2 - cx1) / 2.0, (cy2 - cy1) / 2.0

        def _center_dist(r):
            b = r['bbox']
            return ((b[0] + b[2]) / 2.0 - ccx) ** 2 + ((b[1] + b[3]) / 2.0 - ccy) ** 2

        record = dict(min(raw, key=_center_dist))
        # The recognizer reports coordinates relative to its input crop. Both
        # display and world-plane projection require source-image coordinates.
        for name in ('bbox', 'plate_bbox'):
            box = record.get(name)
            if box is not None:
                record[name] = [float(box[0])+cx1, float(box[1])+cy1,
                                float(box[2])+cx1, float(box[3])+cy1]
        return record

    def _read(self, bgr: np.ndarray, frame_idx: int, dets, tracks,
              want: List[int]) -> None:
        """给 ``want`` 里的那几辆车做车牌识别，读数计入各自轨迹。

        每辆车都走 :meth:`_deep_predict`（裁剪重定位），而不是在整帧上识别。
        """
        for i in want:
            track = tracks[i]
            track.attempts += 1
            track.last_ocr_frame = int(frame_idx)
            r = self._deep_predict(bgr, dets[i]['bbox'])
            if r is None:
                track.reject('empty')
                continue
            # [ai_car 本地改动] OCR 偶尔会在首字符前吐一个空格（如 ' 鄂D7B5Q2'），
            # 上游没清理，同一块车牌会被当成两个不同值，这里在 normalize_plate 里统一处理。
            text, width, reason = self._gate(r.get('plate'),
                                             float(r.get('plate_score') or 0.0),
                                             r.get('plate_bbox'))
            if reason is not None:
                track.reject(reason)
                continue
            # 尾位特殊汉字（挂/学/警…）校正：车牌专用模型几乎不认识这几字，
            # 通用 OCR 能读对。每条轨迹只判定一次，后续读数沿用它。
            text = self._tail_consistency(track, text, r.get('crop'))
            score = float(r['plate_score'])
            track.add_read(PlateRead(
                text=text,
                score=score,
                width=width,
                frame=int(frame_idx),
                kind=plate_kind(text),
                weight=read_weight(score, width),
                plate_bbox=([float(v) for v in r['plate_bbox']]
                            if r.get('plate_bbox') else None),
            ))

    def _tail_consistency(self, track, text: str, crop) -> str:
        """让同一条轨迹的尾位特殊汉字（挂/学/警…）保持一致。

        背景：车牌专用识别模型几乎没有这几字的训练样本（实测 ``学`` 输出概率
        1e-4，``苏A1234学`` 被读成 ``苏A12849``）；通用 PP-OCRv3 能读对。

        做法：

        1. 轨迹的**首次**通过门控的读数旁路跑一次通用 OCR；命中
           :func:`aicar.plate.refine_special_tail` 的条件就记下 ``(主体, 尾字)``；
        2. 之后同一主体的读数直接沿用它 —— 既保证多帧投票一致，也只花一次 OCR。
        """
        if not self.plate_special_tail or not text:
            return text
        fix = track.tail_fix
        if fix is not None:
            base, tail = fix
            if (text[:2] == base[:2] and len(text) == len(base)
                    and sum(1 for a, b in zip(text[2:-1], base[2:-1]) if a != b) <= 1):
                return text[:-1] + tail
            return text
        if track.tail_checked >= 2 or not text[-1].isalnum():
            return text
        if crop is None or getattr(crop, 'size', 0) == 0:
            return text
        track.tail_checked += 1
        try:
            if self._general_ocr is None:
                from .ocr import get_ocr
                self._general_ocr = get_ocr(self._ocr_device)
            # 车牌小图通常只有 ~86x26，放大 4 倍通用 OCR 更稳（实测 38 ms）
            plate = cv2.resize(crop, (crop.shape[1] * 4, crop.shape[0] * 4),
                               interpolation=cv2.INTER_CUBIC)
            alt = ''.join(line['text'] for line in self._general_ocr.read(plate))
        except Exception:      # 通用 OCR 不可用时静默退回专用模型结果
            return text
        fixed = refine_special_tail(text, alt)
        if fixed != text:
            track.tail_fix = (text, fixed[-1])
        return fixed

    def _plates_for(self, track, frame_idx: int):
        """这条轨迹当前应该显示的 ``(车牌, 置信度, 车牌框, 票数, 共识比, 是否用旧读数)``。

        **回放模式**（:meth:`prepare_replay` 之后）直接查冻结结论，每辆车从它第一次
        出现就带着最终车牌。

        在线模式（单遍）的显示规则（宁缺勿滥，避免画面上"车牌一帧一变"）：

        1. 投票达标（**同一文本**出现次数 >= ``plate_min_votes`` 且支持度 >=
           ``plate_consensus``）→ 用投票结论；
        2. ``plate_show_weak=True`` → 退回单次最佳读数；
        3. 其余情况不显示车牌。

        ⚠️ 这里**不再**用"候选只有一个就直接显示"的捷路（早期版本有，会导致第一帧
        的错误读数闪出来），也**不用**"任意候选占比超阈值" —— 实测闪现文本的
        支持度是 53%~100%，与正确答案（53%）无法区分，阈值救不了。
        想画面干净就用两遍渲染（``Config.finalize_plates``）。
        """
        if self._replay:
            frozen = self._frozen(track, frame_idx)
            if frozen is None:
                return '', 0.0, None, 0, 0.0, True
            plate, score, votes, share, cached = frozen
            lead = track.latest() or track.best
            return (plate, score,
                    list(lead.plate_bbox) if lead and lead.plate_bbox else None,
                    votes, share, cached)

        need = 1 if self._single else self.plate_min_votes
        c = track.consensus(min_votes=need, min_share=self.plate_consensus)
        if c is not None:
            lead = track.latest() or track.best
            fresh = track.last_read_frame == frame_idx
            return (c['plate'], float(lead.score) if lead else 0.0,
                    list(lead.plate_bbox) if lead and lead.plate_bbox else None,
                    c['votes'], c['share'], not fresh)
        if self.plate_show_weak and track.best is not None:
            b = track.best
            return (b.text, float(b.score),
                    list(b.plate_bbox) if b.plate_bbox else None,
                    len(track.reads), 0.0, b.frame != frame_idx)
        return '', 0.0, None, 0, 0.0, True

    # -- 绘制 -------------------------------------------------------------
    def _draw(self, bgr: np.ndarray, records: List[Dict[str, Any]]) -> np.ndarray:
        if not records:
            return bgr.copy()

        # 借上游 draw_box() 的观感（同样的线宽、同样的 "类名 置信度" 白字底衬），
        # 只是把 clsid 挪到 vehicle_color_index，避免上游 cls0 的纯黑框。
        clsid = self.color_index
        labels = [''] * clsid + [self.label]
        boxes = np.asarray(
            [[clsid, r['score'], r['bbox'][0], r['bbox'][1], r['bbox'][2], r['bbox'][3]]
             for r in records],
            dtype=np.float32)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with contextlib.redirect_stdout(self._devnull):
            pil = self._visualize_box_mask(rgb, {'boxes': boxes},
                                           labels=labels, threshold=0.0)
            vis = cv2.cvtColor(np.ascontiguousarray(np.asarray(pil)), cv2.COLOR_RGB2BGR)

            draw_boxes = boxes.copy()
            # visualize_vehicleplate() 期望 [cls, score, x_min, y_min, w, h]
            draw_boxes[:, 4:6] -= draw_boxes[:, 2:4]
            return self._visualize_plate(vis, [r['plate'] or '' for r in records],
                                         draw_boxes)

    # -- 主入口 -----------------------------------------------------------
    def __call__(self, bgr: np.ndarray, frame_idx: int = 0, draw: bool = True) -> ModuleOutput:
        # 1) 每帧都做一次车辆检测。这是整条链路里最便宜的一步（实测约 28 ms，
        #    而一次车牌 OCR 约 92 ms），却是跟踪器的输入 —— 有它才知道
        #    "这一帧的车还是不是上一帧那辆车"，从而把同一辆车的多次读数攒到一起投票。
        dets = self._rec.detect_vehicles(bgr)
        tracks = self._tracker.update([d['bbox'] for d in dets], frame_idx)

        # 回放（第二遍绘制）不再 OCR：车牌已经冻结，再采样也没有意义。
        if self._replay:
            want: List[int] = []
        else:
            # 2) 按**轨迹**（而不是帧号取模）决定这一帧给哪几辆车做 OCR：
            #    新车立刻做、没读稳的加密做、已经稳了的降频做。
            want = [i for i, t in enumerate(tracks) if self._ocr_due(t, frame_idx)]
            if want:
                self._read(bgr, frame_idx, dets, tracks, want)

        # 3) 每帧显示的是所在轨迹的加权众数，所以同一辆车在整个视频里只有一个车牌。
        records: List[Dict[str, Any]] = []
        vehicles: List[Vehicle] = []
        for i, d in enumerate(dets):
            bbox = [float(v) for v in d['bbox']]
            track = tracks[i]
            plate, pscore, pbbox, votes, share, cached = self._plates_for(track, frame_idx)
            records.append({'bbox': bbox, 'score': float(d['score']),
                            'plate': plate, 'plate_score': pscore,
                            'plate_bbox': pbbox})
            vehicles.append(Vehicle(
                label=self.label, score=float(d['score']), bbox=bbox,
                module=self.module, plate=plate, plate_score=pscore,
                plate_bbox=pbbox, plate_cached=cached, track_id=track.track_id,
                plate_votes=votes, plate_share=share))

        return ModuleOutput(
            module=self.module,
            dets=vehicles,
            layer=self._draw(bgr, records) if draw else None,
        )
