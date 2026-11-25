"""端到端流水线：一帧图 → 三个模块 → 一张合成标注图 + 结构化结果。

单进程同时跑 torch（ultralytics）和 paddle（PaddleDetection）是刻意为之：
实测两者在同一个进程里按任意顺序 import、各自在 P40 上做矩阵乘都正常，
省掉了双进程 + IPC 的复杂度和显存重复占用。

同进程的代价与规避
------------------
* **必须**在 ``import paddle`` 之前设 ``FLAGS_enable_pir_api=0``（否则旧 IR 模型报
  ``Cannot open file .../model.json``）。:mod:`aicar` 在 ``__init__.py`` 第一行兜底设置。
* Paddle 侧推理期间会往 stdout 打日志，:class:`~aicar.models.VehiclePlateDetector`
  用 ``redirect_stdout`` 吞掉了逐框坐标打印。
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from .config import (
    IMAGE_EXTS,
    LABEL_CN,
    LAYER_ORDER,
    VIDEO_EXTS,
    Config,
)
from .models import (
    Det,
    ModuleOutput,
    PersonDetector,
    TrafficLightDetector,
    Vehicle,
    VehiclePlateDetector,
)
from .visualize import overlay_layers

__all__ = [
    'FrameResult',
    'AICarPipeline',
    'read_image',
    'write_image',
    'summarize',
    'is_video',
    'is_image',
]


# ---------------------------------------------------------------------------
# 输入输出（都走 imdecode/imencode，路径含中文也不会挂）
# ---------------------------------------------------------------------------
def read_image(src: Union[str, os.PathLike, np.ndarray]) -> np.ndarray:
    """读图。已是 ndarray 则原样返回（约定为 BGR）。"""
    if isinstance(src, np.ndarray):
        return src
    data = np.fromfile(str(src), dtype=np.uint8)
    if data.size == 0:
        raise IOError('图片不存在或为空：{}'.format(src))
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError('无法解码图片：{}'.format(src))
    return img


def write_image(path: Union[str, os.PathLike], img: np.ndarray) -> Path:
    """写图，自动建父目录。扩展名决定编码格式。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or '.jpg'
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError('无法编码为 {}：{}'.format(ext, path))
    buf.tofile(str(path))
    return path


def is_image(path: Union[str, os.PathLike]) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTS


def is_video(path: Union[str, os.PathLike]) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def summarize(results: Sequence['FrameResult']) -> Dict[str, Any]:
    """统计一批帧里各类目标出现的框数（不是去重后的目标数，仅用于快速核对）。

    ``plates`` 列的是去重后的车牌文本；由于每帧显示的已经是**轨迹投票结论**，
    这里的集合通常就等于"画面里到底有几块车牌"。
    """
    counts: Dict[str, int] = {}
    for r in results:
        for d in list(r.persons) + list(r.traffic_lights) + list(r.vehicles):
            counts[d.label] = counts.get(d.label, 0) + 1
    by_label = [{'label': k, 'label_cn': LABEL_CN.get(k, k), 'boxes': v}
                for k, v in sorted(counts.items())]
    plates = sorted({v.plate for r in results for v in r.vehicles if v.plate})
    tracks = sorted({v.track_id for r in results for v in r.vehicles
                     if v.track_id >= 0})
    return {
        'frames': len(results),
        'boxes_by_label': by_label,
        'plates': plates,
        'vehicle_tracks': len(tracks),
    }


def _config_to_dict(cfg: Config) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in asdict(cfg).items():
        out[k] = str(v) if isinstance(v, Path) else v
    return out


# ---------------------------------------------------------------------------
# 单帧结果
# ---------------------------------------------------------------------------
@dataclass
class FrameResult:
    """一帧的最终产出。"""

    index: int
    #: 视频处理时挂上的元数据（图片/目录为 0），JSON 用它而不用再开一次 VideoCapture
    _source_fps: float = 0.0
    _source_frames: int = 0
    persons: List[Det] = field(default_factory=list)
    traffic_lights: List[Det] = field(default_factory=list)
    vehicles: List[Vehicle] = field(default_factory=list)
    #: 三个模块叠加后的标注图（BGR uint8）；``draw=False`` 时为 None
    image: Optional[np.ndarray] = None

    @property
    def plates(self) -> List[str]:
        return [v.plate for v in self.vehicles if v.plate]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'frame': self.index,
            'counts': {
                'person': len(self.persons),
                'traffic_light': len(self.traffic_lights),
                'vehicle': len(self.vehicles),
            },
            'persons': [d.to_dict() for d in self.persons],
            'traffic_lights': [d.to_dict() for d in self.traffic_lights],
            'vehicles': [v.to_dict() for v in self.vehicles],
        }


# ---------------------------------------------------------------------------
# 流水线
# ---------------------------------------------------------------------------
class AICarPipeline:
    """把人员、红绿灯、车辆+车牌三个模块串起来。

    典型用法::

        from aicar import AICarPipeline, Config
        pipe = AICarPipeline(Config(traffic_conf=0.5))
        pipe.process_image('街景.jpg', 'out/街景_标注.jpg')
        pipe.process_video('路口.mp4', 'out/路口_标注.mp4', stride=2, json_path='out/路口.json')

    同一个实例可以连续处理多张图；处理**下一个视频**前后不用手动 reset
    （``process_video`` 会自己重置车牌缓存）。
    """

    def __init__(self, cfg: Optional[Config] = None) -> None:
        self.cfg = (cfg or Config()).validate()
        c = self.cfg

        self.person: Optional[PersonDetector] = PersonDetector(c) if c.enable_person else None
        self.traffic: Optional[TrafficLightDetector] = (
            TrafficLightDetector(c) if c.enable_traffic else None)
        self.vehicle: Optional[VehiclePlateDetector] = (
            VehiclePlateDetector(c) if c.enable_vehicle else None)

        # 帧内三模块并行。实测（P40 / 640x480 / 三模块全开）：
        #   串行 101 ms/帧 → 2 线程 69 ms/帧（1.46x）→ 3 线程与 2 线程持平。
        # 三个模块分属两个框架、各自持有独立模型，所以线程间没有共享状态；
        # 真正被并行掉的是 Python 侧的前后处理（numpy / cv2 / PIL）与画图，
        # GPU 计算本身本来就会在同一个 device 上排队。
        self._pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=int(c.module_threads),
                               thread_name_prefix='aicar')
            if int(c.module_threads) > 1 else None)

        if c.warmup:
            self.warmup()

    # -- 生命周期 ---------------------------------------------------------
    def _named_modules(self):
        for name in LAYER_ORDER:
            m = getattr(self, name, None)
            if m is not None:
                yield name, m

    @property
    def enabled_modules(self) -> List[str]:
        return [name for name, _ in self._named_modules()]

    def warmup(self) -> 'AICarPipeline':
        """跑一遍空白图，把 CUDA/cuDNN/Paddle 的首次初始化开销挪到启动阶段。"""
        for _, m in self._named_modules():
            m.warmup()
        return self

    def reset(self) -> None:
        for _, m in self._named_modules():
            m.reset()

    @property
    def plate_summary(self) -> List[Dict[str, Any]]:
        """当前车辆跟踪器里的**最终车牌列表**（一条轨迹一个结论）。

        需要启用 ``vehicle`` 模块；否则返回空列表。列表按可靠度排序
        （票数 / 加权共识比 / 最佳单次置信度）。
        """
        if self.vehicle is None:
            return []
        return self.vehicle.plate_summary()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for _, m in self._named_modules():
            if hasattr(m, 'close'):
                m.close()

    def __enter__(self) -> 'AICarPipeline':
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- 单帧 -------------------------------------------------------------
    def process(self, bgr: np.ndarray, frame_idx: int = 0,
                draw: bool = True, modules=None) -> FrameResult:
        """处理一帧 BGR 图，返回结构化结果 + 合成标注图。

        Args:
            bgr: BGR uint8 ``(H, W, 3)``。
            frame_idx: 该帧在序列中的序号（``vehicle`` 用它决定要不要做 OCR）。
            draw: 是否生成 ``.image``。只要数据不要图时设 False，能省掉全部绘制开销。

        三个模块互不依赖，因此当 ``Config.module_threads > 1`` 时会丢给线程池
        并行执行。注意 ``bgr`` 是**只读**的：每个模块都先 ``copy`` 再画，
        所以并行不会串色；图层合成回到主线程，避免写竞争。
        """
        outs: Dict[str, ModuleOutput] = {}
        if modules is not None and not set(modules) <= set(LAYER_ORDER):
            raise ValueError('Unknown inference module')
        mods = [(name, module) for name, module in self._named_modules()
                if modules is None or name in modules]
        if self._pool is None or len(mods) < 2:
            for name, m in mods:
                outs[name] = m(bgr, frame_idx=frame_idx, draw=draw)
        else:
            futures = {name: self._pool.submit(m, bgr, frame_idx, draw)
                       for name, m in mods}
            for name, fut in futures.items():
                outs[name] = fut.result()

        image = None
        if draw:
            layers = [outs[n].layer for n in LAYER_ORDER if n in outs]
            image = overlay_layers(bgr, layers, tol=self.cfg.overlay_tol)

        return FrameResult(
            index=int(frame_idx),
            persons=outs['person'].dets if 'person' in outs else [],
            traffic_lights=outs['traffic'].dets if 'traffic' in outs else [],
            vehicles=outs['vehicle'].dets if 'vehicle' in outs else [],
            image=image,
        )

    # -- 单图 -------------------------------------------------------------
    def process_image(self, src: Union[str, os.PathLike, np.ndarray],
                      out: Optional[Union[str, os.PathLike]] = None,
                      json_path: Optional[Union[str, os.PathLike]] = None) -> FrameResult:
        """处理一张图。``out`` 给路径时把标注图写盘（自动建目录）。

        每张图都先清空车辆轨迹 —— 图片之间没有任何时间关系，让跟踪器跨图匹配
        只会把 A 图的车跟 B 图的车并成一条轨迹。清空后进入"单张"模式：
        一次无争议读数就直接显示车牌（图片只有一帧，没有多帧投票可言）。
        """
        if self.vehicle is not None:
            self.vehicle.reset()
            self.vehicle.set_single_shot(True)
        src_name = src if isinstance(src, (str, os.PathLike)) else '<ndarray>'
        res = self.process(read_image(src), 0)
        if out is not None:
            write_image(out, res.image)
        if json_path is not None:
            self._dump_json(json_path, 'image', str(src_name), [res])
        return res

    # -- 图片目录 ---------------------------------------------------------
    def process_dir(self,
                    src_dir: Union[str, os.PathLike],
                    out_dir: Union[str, os.PathLike],
                    exts: Sequence[str] = IMAGE_EXTS,
                    recursive: bool = False,
                    json_path: Optional[Union[str, os.PathLike]] = None,
                    progress: bool = True) -> List[FrameResult]:
        """批量处理一个目录下的所有图片，输出写到 ``out_dir``（保持相对目录结构）。"""
        src_dir = Path(src_dir)
        out_dir = Path(out_dir)
        exts = tuple(e.lower() for e in exts)
        it = src_dir.rglob('*') if recursive else src_dir.glob('*')
        files = sorted(p for p in it if p.is_file() and p.suffix.lower() in exts)
        if not files:
            raise FileNotFoundError('{} 里没有图片（扩展名 {}）'.format(src_dir, exts))

        results: List[FrameResult] = []
        for i, f in enumerate(_progress(files, progress, '图片')):
            rel = f.relative_to(src_dir)
            dst = out_dir / rel.with_name(rel.stem + '_标注' + (rel.suffix or '.jpg'))
            res = self.process_image(f, dst)
            res.index = i
            results.append(res)

        if json_path is not None:
            self._dump_json(json_path, 'dir', str(src_dir), results,
                            extra={'source_dir': str(src_dir)})
        return results

    # -- 视频 -------------------------------------------------------------
    def process_video(self,
                      src: Union[str, os.PathLike],
                      out: Optional[Union[str, os.PathLike]] = None,
                      stride: int = 1,
                      max_frames: Optional[int] = None,
                      json_path: Optional[Union[str, os.PathLike]] = None,
                      progress: bool = True,
                      finalize_plates: Optional[bool] = None) -> List[FrameResult]:
        """处理视频。

        Args:
            src: 视频路径。
            out: 输出视频路径（``.mp4``/``.avi``/``.mkv``）。为 None 则只出结构化结果。
            stride: 抽帧步长。**只处理**第 0、stride、2*stride... 帧，
                输出视频帧率取 ``源fps/stride``，所以**时长与源一致**。
            max_frames: 最多处理多少帧（已处理帧数），用于快速试跑。
            json_path: 每帧结构化结果的 JSON 落盘路径（帧多时文件会很大，按需开）。
            progress: 是否显示进度条。
            finalize_plates: 是否两遍渲染（见 :attr:`Config.finalize_plates`）。
                ``None`` 表示听 ``Config``；只在 **要出视频** 且启用了 ``vehicle``
                时才有意义。

        两遍渲染（默认开）的流程：

        1. **第一遍**：只推理、不画图，把每条车辆轨迹的 OCR 读数攒足；
        2. ``prepare_replay()`` 冻结每段轨迹的最终车牌；
        3. **第二遍**：重新跑一遍视频（车辆模块**不再做 OCR**），按冻结结论画图。

        这样车上从它**第一次出现**就带着最终正确的车牌，不会先闪一个错的再改。

        ⚠️ 跟踪器是确定性的（相同输入 → 相同检测 → 相同 track_id），所以第二遍
        能复现第一遍的轨迹编号，冻结表才查得上。
        """
        if finalize_plates is None:
            finalize_plates = bool(self.cfg.finalize_plates)
        two_pass = (finalize_plates and out is not None and self.vehicle is not None)

        if two_pass:
            self._run_video(src, None, stride, max_frames, progress, pass_no=1)
            self.vehicle.prepare_replay()
            results = self._run_video(src, out, stride, max_frames, progress, pass_no=2)
        else:
            results = self._run_video(src, out, stride, max_frames, progress, pass_no=0)

        if json_path is not None:
            total = results[0]._source_frames if results else 0
            self._dump_json(json_path, 'video', str(src), results, extra={
                'source_fps': round(results[0]._source_fps, 3) if results else 0.0,
                'output_fps': round(results[0]._source_fps / max(1, int(stride)), 3)
                              if results else 0.0,
                'stride': int(stride),
                'frames_in_source': total,
                # 整段视频的最终车牌结论：一条轨迹/时段一个车牌，
                # 已过格式/质量门控与多帧投票
                'plate_summary': self.plate_summary,
                'two_pass': bool(two_pass),
            })
        return results

    def _run_video(self, src, out, stride: int, max_frames: Optional[int],
                   progress: bool, pass_no: int = 0) -> List[FrameResult]:
        """视频处理主循环。``out=None`` 即只推理不写盘。

        ``pass_no`` 只用于日志（1=攒证据，2=按冻结车牌重画）。
        """
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise IOError('无法打开视频：{}'.format(src))

        # 第一遍必须从干净状态开始；第二遍要**保留**第一遍冻结的车牌表，
        # 只重置几何跟踪状态（否则 track_id 对不上，车牌一个也画不出来）
        if self.vehicle is not None and pass_no != 0:
            self.vehicle.begin_pass(replaying=(pass_no == 2))
        elif self.vehicle is not None:
            self.vehicle.reset()

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 1e-3:
            fps = 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, int(stride))

        writer: Optional[cv2.VideoWriter] = None
        results: List[FrameResult] = []
        idx_raw = 0
        idx_proc = 0
        label = {1: '第1遍(攒证据)', 2: '第2遍(按最终车牌重画)'}.get(pass_no, '视频')

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx_raw % stride != 0:
                    idx_raw += 1
                    continue
                if max_frames is not None and idx_proc >= max_frames:
                    break

                res = self.process(frame, idx_proc, draw=(out is not None))
                if res.image is None:      # 只推数据，不需要图
                    res.image = None

                if out is not None:
                    if writer is None:
                        h, w = frame.shape[:2]
                        out_path = Path(out)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(
                            str(out_path), _fourcc(out_path), fps / stride, (w, h))
                        if not writer.isOpened():
                            raise IOError('无法创建输出视频（检查扩展名/编码器）：{}'
                                          .format(out_path))
                    writer.write(res.image)

                results.append(res)
                idx_proc += 1
                idx_raw += 1

                if progress and total and idx_raw % 30 == 0:
                    _tick('{} {}/{} 帧（已处理 {})'.format(label, idx_raw, total, idx_proc))
        finally:
            cap.release()
            if writer is not None:
                writer.release()
                _clear_tick('已写出：{}'.format(out))
            elif pass_no:
                _clear_tick()

        # 把元数据挂在结果上，供 JSON 复用（避免再开一次 VideoCapture）
        for r in results:
            r._source_fps = fps
            r._source_frames = total
        return results

    # -- 通用入口 ---------------------------------------------------------
    def process_any(self,
                    src: Union[str, os.PathLike],
                    out: Optional[Union[str, os.PathLike]] = None,
                    stride: int = 1,
                    max_frames: Optional[int] = None,
                    recursive: bool = False,
                    json_path: Optional[Union[str, os.PathLike]] = None,
                    progress: bool = True,
                    finalize_plates: Optional[bool] = None) -> Union[FrameResult, List[FrameResult]]:
        """按类型自动分派到 :meth:`process_image` / :meth:`process_video` / :meth:`process_dir`。

        参数取三者并集，用不到的会被忽略（图片只认 ``out``，
        视频认 ``stride/max_frames/finalize_plates``，目录认 ``recursive``）。
        """
        src = Path(src)
        if src.is_dir():
            out_dir = out if out is not None else src.parent / (src.name + '_标注')
            return self.process_dir(src, out_dir, recursive=recursive,
                                    json_path=json_path, progress=progress)
        if is_video(src):
            return self.process_video(src, out, stride=stride, max_frames=max_frames,
                                      json_path=json_path, progress=progress,
                                      finalize_plates=finalize_plates)
        if is_image(src):
            return self.process_image(src, out, json_path=json_path)
        raise ValueError('不认识的输入类型（既不是图片也不是视频）：{}'.format(src))

    # -- 工具 -------------------------------------------------------------
    def _dump_json(self, path, kind: str, source: str,
                   results: Sequence[FrameResult],
                   extra: Optional[Dict[str, Any]] = None) -> Path:
        payload: Dict[str, Any] = {
            'kind': kind,
            'source': source,
            'modules': self.enabled_modules,
            'config': _config_to_dict(self.cfg),
            'summary': summarize(results),
            'frames': [r.to_dict() for r in results],
        }
        payload.update(extra or {})
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _fourcc(path: Path) -> int:
    """按输出扩展名挑个容器兼容性好的编码器。"""
    ext = path.suffix.lower()
    if ext in ('.avi', '.mkv', '.wmv'):
        return cv2.VideoWriter_fourcc(*'XVID')
    return cv2.VideoWriter_fourcc(*'mp4v')


def _progress(seq, enabled: bool, desc: str):
    if not enabled:
        return seq
    try:
        from tqdm import tqdm
    except ImportError:
        return seq
    return tqdm(seq, desc=desc, unit='帧' if desc != '图片' else '张')


def _tick(msg: str) -> None:
    if not _HAS_TQDM:
        print(msg, end='\r', flush=True)


def _clear_tick(msg: str = '') -> None:
    if not _HAS_TQDM:
        print(msg)


try:  # tqdm 存在时进度交给 tqdm，避免两种进度打架
    from tqdm import tqdm as _tqdm  # noqa: F401
    _HAS_TQDM = True
except ImportError:  # pragma: no cover
    _HAS_TQDM = False
