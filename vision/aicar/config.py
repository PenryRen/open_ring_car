"""ai_car 统一感知部署包的配置：路径、阈值、可视化开关。

所有默认值都指向本目录（``ai_car/deploy``）内的自带权重与 vendor 代码，
把整个 ``deploy`` 目录拷走即可独立运行，不需要 PaddleDetection 仓库，也不需要联网。

设计原则
--------
* 类别一律**按名字**声明，运行时从权重自带的 ``names`` 里解析成索引，
  绝不写死 class id —— 重新训练后类别顺序变了也不会错。
* 阈值/抽帧这类会因场景而异的参数全部集中在 :class:`Config`，用命令行或
  代码覆盖，不改源码。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
# 本文件位于 <PACKAGE_ROOT>/aicar/config.py（在 ai_car/deploy 里 PACKAGE_ROOT
# 就是 deploy/；整体拷进 Ros2_Car/vision/ 后就是 vision/）。
# vendor/ 是随代码一起走的，所以始终相对本文件定位。
PACKAGE_ROOT: Path = Path(__file__).resolve().parent.parent
VENDOR_DIR: Path = PACKAGE_ROOT / 'vendor'

#: 权重**根目录**：其下应有 ``person/``、``traffic/``、``ppvehicle/`` 三个子目录。
#:
#: 默认 ``<PACKAGE_ROOT>/models``（权重随代码一起拷进 vision/ 时的位置）。
#: 用环境变量 ``AICAR_WEIGHTS_DIR`` 可以把它指到别处，例如权重放在大盘上、
#: 而代码留在仓库里时::
#:
#:     AICAR_WEIGHTS_DIR=/mnt/models/aicar python -m patrol_vision ...
#:
#: ⚠️ 该环境变量在 **import aicar 之前**读取（与 ``FLAGS_enable_pir_api`` 同理）。
#:    车辆/车牌链路（PaddleDetection）走的是配置文件里的相对路径，
#:    由 ``vendor/pipeline/plate_api.py`` 读同一个环境变量解析，两处保持一致。
WEIGHTS_DIR_ENV = 'AICAR_WEIGHTS_DIR'

def _weights_dir() -> Path:
    override = os.environ.get(WEIGHTS_DIR_ENV, '').strip()
    if override:
        return Path(override).expanduser().resolve()
    return PACKAGE_ROOT / 'models'

MODELS_DIR: Path = _weights_dir()

#: 向后兼容别名：早期版本只有 ``DEPLOY_DIR`` 这个名字。
DEPLOY_DIR: Path = PACKAGE_ROOT

# ---------------------------------------------------------------------------
# 类别定义（与各权重的 names 严格对应）
# ---------------------------------------------------------------------------
# person 权重(best.pt) names = {0: 'person', 1: 'person_suspicious'}
#   训练数据说明见 ai_car/person/data640_v3.yaml
PERSON_CLASSES: Tuple[str, ...] = ('person', 'person_suspicious')

# complex 权重(best.pt) names = {
#     0: 'community_person', 1: 'non_community_person', 2: 'license_plate',
#     3: 'traffic_red', 4: 'traffic_yellow', 5: 'traffic_green'}
# 本部署按约定**只取红绿灯三类**：人物由 person 权重负责，
# 车牌由 PaddleDetection PP-Vehicle + PP-OCR 负责（比 complex 的 license_plate 强）。
TRAFFIC_CLASSES: Tuple[str, ...] = ('traffic_red', 'traffic_yellow', 'traffic_green')

#: 输出 JSON 时附带的中文名，方便下游直接展示
LABEL_CN: Dict[str, str] = {
    'person': '行人',
    'person_suspicious': '可疑人员',
    'traffic_red': '红灯',
    'traffic_yellow': '黄灯',
    'traffic_green': '绿灯',
    'vehicle': '车辆',
}

#: 三个模块图层叠加时的绘制顺序（列表靠后的画在上面）。
#: 车辆放最后，保证黄色车牌文字不会被行人/红绿灯的框压住。
LAYER_ORDER: Tuple[str, ...] = ('person', 'traffic', 'vehicle')

#: 支持的图片 / 视频扩展名（``run.py`` 靠它判断输入类型）
IMAGE_EXTS: Tuple[str, ...] = (
    '.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
VIDEO_EXTS: Tuple[str, ...] = (
    '.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.m4v', '.mpg', '.mpeg')


@dataclass
class Config:
    """一次推理会话的全部可调参数。

    典型用法::

        from aicar import Config, AICarPipeline
        pipe = AICarPipeline(Config(traffic_conf=0.5, ocr_interval=5))
        pipe.process_image('a.jpg', 'out.jpg')
    """

    # ---- 权重路径 ----
    person_weights: Path = MODELS_DIR / 'person' / 'best.pt'
    traffic_weights: Path = MODELS_DIR / 'traffic' / 'best.pt'
    #: 旧 complex 6 类权重（只在 ``traffic_ensemble=True`` 时加载）。
    #:
    #: 背景：``traffic_weights`` 来自真实街拍数据，在真实场景 mAP50 0.995，
    #: 但在 Gazebo 仿真贴图灯上会把红灯判成绿灯；旧权重正好相反
    #: （仿真 9/9 正确，真实 scene 几乎全错）。两者互补，可开安全网交叉校验。
    traffic_legacy_weights: Path = MODELS_DIR / 'traffic_legacy' / 'best.pt'
    #: 是否启用**新旧双模型安全网**。默认 ``False`` —— 只用新权重。
    #:
    #: 开启后会同时加载两个模型，判定规则见
    #: :func:`aicar.models.TrafficLightDetector.__call__` 与
    #: ``ai_car_algorithm._merge_traffic``：两者一致才采信，不一致时用框内颜色
    #: 仲裁；都说不清就返回 ``None``（停车等待）。
    #:
    #: ⚠️ 代价：每帧多一次推理（实测 62 → 75 ms/帧），启动多加载一份权重。
    traffic_ensemble: bool = False
    plate_config: Path = VENDOR_DIR / 'pipeline' / 'config' / 'infer_cfg_ppvehicle.yml'

    # ---- 设备 ----
    #: ultralytics 用（'cuda:0' / 'cpu'）
    yolo_device: str = 'cuda:0'
    #: Paddle Inference 用（'gpu' / 'cpu'）
    paddle_device: str = 'gpu'

    # ---- 阈值 ----
    person_conf: float = 0.35
    person_iou: float = 0.50
    traffic_conf: float = 0.35
    traffic_iou: float = 0.50
    #: PP-Vehicle 车辆检测阈值（对应 infer_cfg 里的 DET 阈值）
    vehicle_conf: float = 0.50
    #: YOLO 推理分辨率
    imgsz: int = 640

    # ---- 模块开关 ----
    enable_person: bool = True
    enable_traffic: bool = True
    enable_vehicle: bool = True

    # ---- 车牌 OCR 抽帧 + 缓存 ----
    #: 每 N 个**已处理帧**对同一条车辆轨迹做一次 OCR；1 = 每帧都做。
    #: 注意实际节奏由**轨迹**决定：新出现的车立刻做一次，之后按这个间隔复查。
    ocr_interval: int = 10
    #: 还没攒够票的轨迹重试间隔（已处理帧）。OCR 是整条链路里最贵的一步，
    #: 但**多采样才能投票**，所以这个值要比 ``ocr_interval`` 小很多。
    #: 实测一次裁剪重定位读数约 92 ms，每 3 帧试一次完全负担得起。
    plate_retry_interval: int = 3
    #: 单条轨迹的 OCR 尝试次数上限（防止轨迹长期存在的长视频无限采样）
    plate_max_attempts: int = 40
    #: 缓存命中阈值：新车框与缓存车框 IoU >= 此值即复用上次的车牌文本
    ocr_iou: float = 0.40
    #: 缓存有效期（已处理帧数）
    ocr_ttl: int = 30
    #: 是否保留车牌汉字。False 时只留字母数字（部分场景下更稳）
    keep_chinese: bool = True

    # ---- 车牌质量门控 + 多帧投票 ----
    # 背景：PP-OCRv3 对小车牌会给出**高置信度的错误结果**，上游 check_plate()
    # 只校验 2 < len(text) < 10，于是 '拳616'、'FG01' 这类碎片也当车牌输出。
    # 下面的阈值把这类噪声卡在源头，再靠跨帧投票收敛到唯一答案。
    #
    #: 车牌框最小宽度(px)。实测视频里车牌框宽度中位只有 35 px，
    #: 低于此值的读数一律丢弃（OCR 基本是瞎猜）
    plate_min_width: float = 24.0
    #: 把车框裁出来做"放大重定位"时向外扩的边距（相对车框宽/高的比例）。
    #:
    #: 为什么需要这一步：PP-Vehicle 在整帧 640x480 上给的车框很粗，
    #: 把车框裁出、加点边距再跑一次 `detect+OCR`，等价于把车放大后**重新定位**，
    #: 车牌框会明显变大，OCR 成功率跟着上来。实测同一辆车：
    #:
    #: * 整帧 predict：20 帧里读出 10 种不同结果，车牌框宽 ~26 px；
    #: * 裁剪重定位：同一批帧里有 8 次读出同一个正确车牌 ``冀D7B5Q2``，
    #:   车牌框宽涨到 ~43 px。
    #:
    #: 成本上反而更划算 —— 在 118x193 的小图上跑检测比整帧 640x480 便宜。
    plate_crop_pad: float = 0.15
    #: 单次 OCR 置信度下限
    plate_min_score: float = 0.75
    #: 是否启用**中国车牌格式校验**（省份汉字 + 字母 + 5/6 位序号，字母位不含 I/O）。
    #: 这是抑制幻觉最有效的一条，但依赖省份汉字 —— 所以要求 keep_chinese=True，
    #: 否则（上游会把 '苏' 换成 'JS-'）自动降级为关闭
    plate_strict: bool = True
    #: 单条轨迹至少要有几次通过门控的读数，才允许进入最终车牌汇总
    plate_min_votes: int = 2
    #: 最终结论中冠军文本占总票数（加权）的最低比例
    plate_consensus: float = 0.50
    #: 轨迹投票已经稳定（读数够多且共识够高）后，OCR 间隔放大多少倍以省算力
    plate_steady_factor: int = 3
    #: 是否用**通用 OCR 兜底校正车牌尾位特殊汉字**（挂 / 学 / 警 / 港澳 / 领使）。
    #:
    #: 车牌专用识别模型几乎没有这几字的训练样本（实测 ``学`` 的输出概率只有 1e-4，
    #: ``苏A1234学`` 会被读成 ``苏A12849``）。通用 PP-OCRv3 能读对，所以对**尾位
    #: 是字母/数字**且前 6 位一致的读数，用通用 OCR 的结果替换末位。
    #:
    #: 成本：每条车辆轨迹最多触发两次（约 85 ms/次），模型首次使用时加载。
    plate_special_tail: bool = True
    #: 是否把"票数不够、共识不足"的单次读数也画到图上。
    #: 默认 False —— 单帧读数可能在两三个候选之间跳，看上去像"车牌一变一个"，
    #: 宁可先不显示，等投票收敛出唯一答案再画。
    plate_show_weak: bool = False
    #: **视频**是否用两遍渲染，让每辆车从它第一次出现就带着**最终**车牌。
    #:
    #: 在线投票有个绕不过去的问题：轨迹早期证据不足。实测 ``front_camera.mp4``
    #: 轨迹 #14 第 1301~1309 帧只有一次读数 ``沪AD6057``，它当时占总权重 **100%**；
    #: 第 1310 帧又多一次 ``沪ADB057``，仍占 100%；直到第 1355 帧 ``苏AB8Q62``
    #: 才成为多数。这些早期闪现的支持度是 53%~100%，与正确答案（当时 53%）
    #: **无法用任何阈值区分**，所以只能两遍：
    #:
    #: 1. 第一遍只推理（不做 OCR、不画图）把证据攒足；
    #: 2. 冻结每段轨迹的最终车牌；
    #: 3. 第二遍重新跑一遍（不再 OCR），按冻结结果画图。
    #:
    #: 代价：推理跑两遍。但第二遍不做 OCR，所以总耗时约 **1.8x** 而不是 2x。
    #: 想省时间就设 False（单遍，但会看到几帧早期闪现的错标）。
    finalize_plates: bool = True

    # ---- 车辆轨迹跟踪（把同一辆车前后帧的 OCR 读数聚到一起投票） ----
    #: 相邻帧车辆框视为同一辆车的 IoU 阈值
    track_iou: float = 0.30
    #: 轨迹容忍多少帧连续匹配不上（遮挡/漏检）后丢弃
    track_max_age: int = 20

    # ---- 并行 ----
    #: 帧内三个模块的并行线程数。1 = 串行执行。
    #:
    #: 实测（Tesla P40, 640x480, 三模块全开）：串行 101 ms/帧，
    #: ``module_threads=2`` → 69 ms/帧（**1.46x**），3 线程与 2 线程持平。
    #: 原因：三个模块用两个框架、各自持有独立模型，Python 层的前后处理
    #: （numpy / cv2 / PIL）能真正并行，而 GPU 侧本来就会排队。
    #: 单纯加线程数不会有额外收益，GPU 是瓶颈。
    module_threads: int = 1

    # ---- 可视化 ----
    #: 图层叠加时判定"这个像素被改过"的通道差阈值（越大越宽松）
    overlay_tol: int = 8
    #: 车辆框上显示的类名。上游 PaddleDetection 用的是 'target'（见下方说明）
    vehicle_label: str = 'vehicle'
    #: 车辆框颜色在 ``get_color_map_list`` 里的索引，决定框线颜色。
    #:
    #: 上游 ``deploy/pipeline/pipeline.py`` 传的是 ``labels=['target']`` 且
    #: ``clsid=0`` → ``get_color_map_list`` 的第 0 项是 **纯黑 (0,0,0)**，
    #: 车辆框在深色画面上几乎看不见。这是本部署**唯一**有意偏离上游的地方：
    #: 取索引 5 → RGB(128,0,128) 紫色，与 ultralytics 给行人/红绿灯的颜色都不撞。
    #: 想完全还原上游外观就设 ``vehicle_label='target', vehicle_color_index=0``。
    vehicle_color_index: int = 5

    # ---- 其他 ----
    #: 初始化时用空白图跑一遍，避免第一帧慢（含 cuDNN/Paddle 预热）
    warmup: bool = True
    verbose: bool = True

    # ------------------------------------------------------------------
    def validate(self) -> 'Config':
        """检查所有必需的模型文件是否存在，并校验参数范围。

        错误信息会把缺失的文件一条条列出来，方便部署时定位。
        """
        needed: List[Tuple[str, Path]] = []
        if self.enable_person:
            needed.append(('person_weights', Path(self.person_weights)))
        if self.enable_traffic:
            needed.append(('traffic_weights', Path(self.traffic_weights)))
            if getattr(self, 'traffic_ensemble', False):
                needed.append(('traffic_legacy_weights',
                               Path(self.traffic_legacy_weights)))
        if self.enable_vehicle:
            needed.append(('plate_config', Path(self.plate_config)))
            needed.extend(_plate_model_files(Path(self.plate_config)))

        missing = [(name, p) for name, p in needed if not p.exists()]
        if missing:
            raise FileNotFoundError(
                '模型/配置文件缺失（请确认整个 deploy 目录被完整拷贝）：\n'
                + '\n'.join('  - {:<22} {}'.format(n, p) for n, p in missing))

        if self.ocr_interval < 1:
            raise ValueError('ocr_interval 必须 >= 1（1 表示每帧都做 OCR）')
        if self.plate_retry_interval < 1:
            raise ValueError('plate_retry_interval 必须 >= 1')
        if self.plate_max_attempts < 1:
            raise ValueError('plate_max_attempts 必须 >= 1')
        if not 0.0 <= self.ocr_iou <= 1.0:
            raise ValueError('ocr_iou 必须在 [0, 1] 之间')
        if self.ocr_ttl < 1:
            raise ValueError('ocr_ttl 必须 >= 1')
        if not 0.0 <= self.plate_consensus <= 1.0:
            raise ValueError('plate_consensus 必须在 [0, 1] 之间')
        if self.plate_min_votes < 1:
            raise ValueError('plate_min_votes 必须 >= 1')
        if self.plate_min_width < 0.0:
            raise ValueError('plate_min_width 不能为负')
        if not 0.0 <= self.plate_crop_pad <= 2.0:
            raise ValueError('plate_crop_pad 应在 [0, 2] 之间')
        if not 0.0 <= self.plate_min_score <= 1.0:
            raise ValueError('plate_min_score 必须在 [0, 1] 之间')
        if self.plate_steady_factor < 1:
            raise ValueError('plate_steady_factor 必须 >= 1')
        if not 0.0 <= self.track_iou <= 1.0:
            raise ValueError('track_iou 必须在 [0, 1] 之间')
        if self.track_max_age < 1:
            raise ValueError('track_max_age 必须 >= 1')
        if self.module_threads < 1:
            raise ValueError('module_threads 必须 >= 1')
        if self.plate_strict and not self.keep_chinese:
            # 格式校验靠省份**汉字**，keep_chinese=False 时上游会把 '苏' 换成 'JS-'，
            # 正则无法匹配，所以这里自动降级并提示一句。
            import warnings
            warnings.warn('keep_chinese=False 时无法做中国车牌格式校验，plate_strict 已自动关闭',
                          stacklevel=2)
            self.plate_strict = False
        if not self.enable_person and not self.enable_traffic and not self.enable_vehicle:
            raise ValueError('至少启用一个检测模块')
        return self


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
_PATH_KEYS = ('model_dir', 'det_model_dir', 'rec_model_dir', 'word_dict_path')

#: ``plate_api.VehiclePlateRecognizer`` **只用到**这两个小节（其余小节属于
#: 车辆属性/压线/逆行/车道线等本部署没提取的功能，路径指向官方 output_inference
#: 或 BOS URL，不应该拿来卡校验）。
_PLATE_USED_SECTIONS = ('DET', 'VEHICLE_PLATE')


def _resolve_weight_path(value: str, root: Path) -> Path:
    """按 ``plate_api._resolve_repo_path()`` 的同一套规则解析配置里的路径。

    * 以 ``models/`` 开头的路径是**权重**，受 ``AICAR_WEIGHTS_DIR`` 影响；
    * 其余路径（如 ``vendor/.../rec_word_dict.txt``）跟着代码根 ``root`` 走。

    两处必须一致，否则 ``Config.validate()`` 会在权重外置时报假的“文件缺失”。
    """
    override = os.environ.get(WEIGHTS_DIR_ENV, '').strip()
    is_weight = value.replace('\\', '/').lstrip('./').startswith('models')
    if override and is_weight:
        base = Path(override).expanduser()
        if value == 'models':
            return base
        return base / value[len('models/'):]
    return root / value


def _plate_model_files(plate_config: Path) -> List[Tuple[str, Path]]:
    """从 ``infer_cfg_ppvehicle.yml`` 里抽出车辆+车牌链路**真正会用到的**模型/字典路径。

    plate_api.py 里 ``_resolve_repo_path()`` 把它们按**相对包根**解析，
    所以这里也必须用同一个基准（``plate_config.parents[3]`` == 包根，
    即 ``vision/``）与同一条 ``AICAR_WEIGHTS_DIR`` 规则。
    """
    try:
        import yaml
    except ImportError:  # pragma: no cover - pyyaml 是 paddle 的必备依赖
        return []

    if not plate_config.exists():
        return []

    with open(plate_config, 'r', encoding='utf-8') as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    root = plate_config.resolve().parents[3]  # config -> pipeline -> vendor -> 包根
    out: List[Tuple[str, Path]] = []

    for section in _PLATE_USED_SECTIONS:
        sub = cfg.get(section)
        if not isinstance(sub, dict):
            continue
        for key in _PATH_KEYS:
            value = sub.get(key)
            if not isinstance(value, str) or not value:
                continue
            p = Path(value)
            out.append(('{}.{}'.format(section, key),
                        p if p.is_absolute() else _resolve_weight_path(value, root)))
    return out
