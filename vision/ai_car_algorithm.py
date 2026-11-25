"""四函数适配层：把 ai_car 统一感知包接到 `docs/vision_integration.md` 的接口上。

本文件就是 ROS 集成时 ``vision_algorithm`` 要指向的那个算法文件::

    ros2 launch patrol_sim mapping.launch.py \\
        vision:=true vision_algorithm:="$PWD/vision/ai_car_algorithm.py"

⚠️ **不要移动本文件的位置**。``patrol_vision.algorithm`` 会把算法文件所在目录插进
``sys.path``，而 ``aicar/`` 与 ``vendor/`` 是相对**本文件所在目录**定位的。
放到 ``vision/examples/`` 之类的子目录里会导致 ``import aicar`` 失败。

模型来源
--------
=========================  =========================================  ======================
函数                       底层模块                                    权重
=========================  =========================================  ======================
``classify_scene``         三者并集（见下）                             —
``detect_traffic_light``   ``TrafficLightDetector``（complex 权重）      traffic/best.pt
``detect_people``          ``PersonDetector``（person 权重）            person/best.pt
``recognize_plates``       ``VehiclePlateDetector``（PP-Vehicle+OCR）    ppvehicle/*
=========================  =========================================  ======================

语义映射
------------------------
* ``classify_scene``
    * 检出人员 → ``person``
    * 检出红/黄/绿灯 → ``traffic_light``
    * 有非空车牌读数 → ``license_plate``
    * 都没有 → ``set()``
* ``detect_traffic_light``：在红/黄/绿三类里取**置信度最高**的一个；一个都没有 →
  ``None``。**不抛异常** —— 抛异常会让整帧失败，ROS 侧只能发 ``unknown``。
  灯位与航点的关联由 ROS 适配层负责，算法只给"当前画面里最可信的那个信号"。
* ``detect_people``：``community`` = ``person`` 框数，
  ``non_community`` = 其余框数（即 ``person_suspicious``，按约定视为"非社区人员"）。
  ``total`` 恒等于本帧人员框总数，所以 ``total == community + non_community`` 恒成立。
* ``recognize_plates``：返回**本帧车辆轨迹的投票结论**（不是本帧原始 OCR 输出）。
  同一块车牌在整段视频里只会有一个结论，这是部署包里"轨迹跟踪 + 多帧加权投票"
  的直接复用（见 deploy/README.md §7.2）。同帧内按车辆保留条目。

性能与状态
----------
* ``patrol_vision.algorithm.Algorithm`` 对每个函数都传一份 ``image.copy()``，
  所以**同一帧会被调用四次**。本模块按图像内容做指纹缓存，一帧只真正推理一次
  （否则三模型会跑四遍，171 ms/帧 → 700 ms/帧）。
* 车牌投票是**跨帧有状态**的：帧序号只在图像内容变化时递增，这样"画面静止"
  不会白白消耗 OCR 调度预算。
* 跟踪器靠 ``Config.track_max_age``（默认 20 帧）自然淘汰陈旧轨迹。若 ROS 侧在
  **同一进程内**重启仿真，请调用本模块的 :func:`reset`，否则会把上一轮的投票
  带进新一轮。

环境变量（可选，全部有默认值）
------------------------------
================================  ==================  ====================================
变量                               默认                说明
================================  ==================  ====================================
``AICAR_WEIGHTS_DIR``              ``vision/models``   权重根目录（含 person/ traffic/ ppvehicle/）
``AICAR_YOLO_DEVICE``              ``cuda:0``          ultralytics 设备，可 ``cpu``
``AICAR_PADDLE_DEVICE``            ``gpu``             Paddle Inference 设备，可 ``cpu``
``AICAR_THREADS``                  ``2``               帧内三模块并行线程数（实测 1.46x）
================================  ==================  ====================================

本地自测（不需要 ROS、不需要串口）::

    # 四函数跑一段视频，逐帧结果写 JSONL
    PYTHONPATH=vision python -m patrol_vision \\
        --source front_camera.mp4 \\
        --algorithm vision/ai_car_algorithm.py \\
        --results /tmp/ai_car_results.jsonl

想要**带标注框的可视化**结果（四个函数不返回图），用部署包自带的命令行::

    cd vision && python run.py ../front_camera.mp4 -o /tmp/out.mp4 --json /tmp/out.json
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import threading
from pathlib import Path

# 与 patrol_vision.algorithm.Algorithm 的行为保持一致（它会插一份，这里再兜底一次，
# 这样直接 `python -c "import ai_car_algorithm"` 调试时也能找到 aicar/）。
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from aicar import AICarPipeline, Config  # noqa: E402
from patrol_vision import PeopleResult, PlateResult, DetectionResult  # noqa: E402

__all__ = [
    'classify_scene',
    'detect_traffic_light',
    'detect_people',
    'recognize_plates',
    'analyze_garbage',
    'read_gauge',
    'detect_fire',
    'detect_bike',
    'reset',
]


# ---------------------------------------------------------------------------
# 灯色映射：权重类别名 -> 接口要求的字符串
# ---------------------------------------------------------------------------
_LIGHT_STATE = {
    'traffic_red': 'red',
    'traffic_yellow': 'yellow',
    'traffic_green': 'green',
}


def _env_device(name: str, default: str) -> str:
    return (os.environ.get(name) or default).strip() or default


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# 模型只加载一次（模块导入时）
# ---------------------------------------------------------------------------
def _vehicle_enabled(cfg: Config) -> bool:
    """AICAR_ENABLE_VEHICLE=auto 时，缺 Paddle 或车牌权重就只跑人员/红绿灯。"""
    mode = (os.environ.get('AICAR_ENABLE_VEHICLE') or 'auto').strip().lower()
    if mode in ('0', 'false', 'no', 'off'):
        return False
    if mode not in ('1', 'true', 'yes', 'on', 'auto'):
        raise ValueError('AICAR_ENABLE_VEHICLE 只能是 auto/true/false')
    if mode != 'auto':
        return True
    if importlib.util.find_spec('paddle') is None:
        return False
    from aicar.config import _plate_model_files
    return all(path.exists() for _, path in _plate_model_files(Path(cfg.plate_config)))


def _build_pipeline() -> AICarPipeline:
    """构造并预热流水线。可用模型在这里一次性加载，之后逐帧复用。"""
    cfg = Config(
        yolo_device=_env_device('AICAR_YOLO_DEVICE', 'cuda:0'),
        paddle_device=_env_device('AICAR_PADDLE_DEVICE', 'gpu'),
        # 帧内三模块并行：实测 P40 / 640x480 下 101 ms/帧 -> 69 ms/帧（1.46x）。
        # 2 线程已经吃满（GPU 是瓶颈），加到 3 没有额外收益。
        module_threads=_env_int('AICAR_THREADS', 2),
        # 四函数不返回图像，绘制纯属浪费（README §6 实测绘制约 2 ms/帧，
        # 这里省掉是为了少一次整帧拷贝）。
        verbose=False,
        # 尾位特殊汉字（挂/学/警…）用通用 OCR 兜底；置 0 可关闭。
        plate_special_tail=os.environ.get('AICAR_PLATE_SPECIAL_TAIL', '1').strip() != '0',
        # 红绿灯双模型安全网：默认关闭（只跑新权重）；置 1 则新+旧权重交叉校验。
        traffic_ensemble=os.environ.get('AICAR_TRAFFIC_ENSEMBLE', '0').strip() == '1',
    )
    cfg.enable_vehicle = _vehicle_enabled(cfg)
    return AICarPipeline(cfg.validate())


_PIPE = _build_pipeline()


# ---------------------------------------------------------------------------
# 单帧缓存：四个函数共享一次推理结果
# ---------------------------------------------------------------------------
class _State:
    """当前帧的指纹、序号与推理结果。"""

    __slots__ = ('lock', 'key', 'index', 'result', 'legacy')

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.key = None
        self.index = -1
        self.result = None
        #: 双模型安全网里旧模型本帧的检测结果（未启用时为 []）
        self.legacy = []


_STATE = _State()
_TASKS = None


def set_inference_tasks(tasks):
    """Select actual models, so a traffic-only frame never runs people/OCR."""
    global _TASKS
    selected = None if tasks is None else frozenset(tasks)
    with _STATE.lock:
        if selected != _TASKS:
            if selected is not None and 'plates' in selected and (_TASKS is None or 'plates' not in _TASKS):
                # Camera movement between bays must not reuse another car's votes.
                if getattr(_PIPE, 'vehicle', None) is not None:
                    _PIPE.vehicle.reset()
            _TASKS = selected
            _STATE.key = None
            _STATE.result = None
            _STATE.legacy = []


def _frame(image):
    """按图像内容取本帧的 ``FrameResult``；内容没变则直接复用上一次的结果。

    指纹用 ``blake2b`` 而不是 ``hash()``：后者在同一进程里对 bytes 是随机化过的
    且跨进程不稳定，这里要的是"内容相同 → 指纹相同"的稳定判定。

    640x480x3 = 921 KB 的数据算指纹约 0.3 ms，相比 170 ms/帧的推理可忽略。
    """
    key = hashlib.blake2b(image.tobytes(), digest_size=16).digest()
    with _STATE.lock:
        if key != _STATE.key:
            if _TASKS is None:
                # None = 全部模块；红绿灯模块启用过就说明这一帧跑过了
                result = _PIPE.process(image, frame_idx=_STATE.index+1, draw=False)
                ran_traffic = getattr(_PIPE, 'traffic', None) is not None
            else:
                names = {'people':'person', 'plates':'vehicle', 'traffic_light':'traffic'}
                modules = tuple(names[t] for t in sorted(_TASKS) if t in names)
                result = _PIPE.process(image, frame_idx=_STATE.index+1, draw=False,
                                       modules=modules)
                ran_traffic = 'traffic' in modules
            _STATE.key = key
            _STATE.index += 1
            _STATE.result = result
            traffic = getattr(_PIPE, 'traffic', None)
            # 只有这一帧真的跑过红绿灯模块时才读旧模型结果，否则会串上一帧
            _STATE.legacy = (list(getattr(traffic, 'legacy_dets', []) or [])
                             if ran_traffic else [])
        return _STATE.result


def reset() -> None:
    """清空车牌轨迹与投票池，并从 0 重新计数。

    同一进程内**重启仿真**（画面回到起点）时应由 ROS 侧调用，否则上一轮的车辆
    轨迹可能和新一轮的车辆匹配上，把旧车牌票数带过来。
    ``track_max_age``（默认 20 帧）能兜住多数情况，这里给一个显式入口。
    """
    with _STATE.lock:
        _PIPE.reset()
        _STATE.key = None
        _STATE.index = -1
        _STATE.result = None
        _STATE.legacy = []


# ---------------------------------------------------------------------------
# 四个算法函数（接口见 docs/vision_integration.md §3）
# ---------------------------------------------------------------------------
def classify_scene(image):
    """本帧存在哪些目标类别，返回 ``set`` 的子集。

    成员只能是 ``traffic_light`` / ``person`` / ``license_plate``。
    这是"目标类别判断"，不是"路口/停车区"那种道路场景分类。
    """
    result = _frame(image)
    categories = set()
    if result.persons:
        categories.add('person')
    if result.traffic_lights:
        categories.add('traffic_light')
    if any(vehicle.plate for vehicle in result.vehicles):
        categories.add('license_plate')
    return categories


def _light_hue_ok(image, bbox, state: str) -> bool:
    """颜色一致性安全检查：框内主色必须与模型判定的灯色相符。

    为什么需要：实测 ``models/traffic/best.pt``（真实场景训练，真实 test 集
    mAP50 0.995）在**旧 Gazebo 仿真录像**上会把红灯判成绿灯且置信度 0.9+。
    红灯误判为绿灯会让车直接闯路口，代价远高于"少放行一次"，所以这里用一次
    廉价的 HSV 统计做兜底：

    * 判 ``green`` 但框内红像素占比 > 60% → 否决；
    * 判 ``red``   但框内绿像素占比 > 60% → 否决；
    * 其余情况（含黄灯、看不清）一律放行，不做额外约束。
    """
    import cv2
    x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
    h, w = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 6 or y2 - y1 < 6:
        return True
    hsv = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0].astype('int32')
    sat = hsv[..., 1].astype('int32')
    val = hsv[..., 2].astype('int32')
    lit = (sat > 80) & (val > 70)
    total = int(lit.sum())
    if total < 30:            # 灯太小或太暗，统计不可信，不否决
        return True
    red = float(((hue <= 10) | (hue >= 165))[lit].mean())
    green = float(((hue > 38) & (hue <= 95))[lit].mean())
    if state == 'green' and red > 0.60:
        return False
    if state == 'red' and green > 0.60:
        return False
    return True


def _best_light(dets):
    """从检测列表里取置信度最高的红/黄/绿，返回 ``(state, bbox)``。"""
    best_score = None
    best_state = None
    best_box = None
    for det in dets:
        state = _LIGHT_STATE.get(det.label)
        if state is None:      # 权重被 classes= 过滤过，这里只是防御
            continue
        if best_score is None or det.score > best_score:
            best_score = float(det.score)
            best_state = state
            best_box = det.bbox
    return best_state, best_box


def _merge_traffic(image, primary_dets, legacy_dets):
    """融合新旧两个模型的判定。返回 ``'red'|'yellow'|'green'|None``。

    规则（越靠前越保守）：

    1. 主模型没检出灯 → ``None``；
    2. 未启用安全网（``legacy_dets`` 为空）→ 主模型结论 + 颜色检查；
    3. 两个模型**一致** → 采信该结论，但仍过一遍颜色检查（双错也拦得住）；
    4. 两个模型**不一致** → 用框内颜色仲裁：
       * 只有一方与颜色相符 → 用那一方（例如仿真里旧模型判红、主模型判绿，
         而框内是纯红 → 判红）；
       * 双方都相符或都不相符 → ``None``（停车等待）。

    颜色仲裁只区分红/绿（见 :func:`_light_hue_ok`），红/黄分歧时会落到
    ``None`` —— 两者都要求停车，返回 ``None`` 不影响控制安全。
    """
    state, box = _best_light(primary_dets)
    if state is None:
        return None
    primary_ok = _light_hue_ok(image, box, state)
    if not legacy_dets:
        return state if primary_ok else None

    legacy_state, legacy_box = _best_light(legacy_dets)
    if legacy_state is None:
        # 旧模型本帧没认出灯，只信主模型 + 颜色检查
        return state if primary_ok else None

    legacy_ok = _light_hue_ok(image, legacy_box, legacy_state)
    if legacy_state == state:
        # 两个模型都说是同一灯色，只要有一方的框通过颜色检查就采信
        return state if (primary_ok or legacy_ok) else None
    # 不一致：谁与框内颜色相符就用谁
    if primary_ok and not legacy_ok:
        return state
    if legacy_ok and not primary_ok:
        return legacy_state
    return None


def detect_traffic_light(image):
    """当前行驶方向关注的信号，取置信度最高的那个灯；无有效信号返回 ``None``。

    只返回 ``'red'`` / ``'yellow'`` / ``'green'`` / ``None``，不含置信度。
    决定**哪个灯位**（north/south）由 ROS 适配层按航点负责。

    默认**只跑新权重** ``models/traffic/best.pt``，并用
    :func:`_light_hue_ok` 做颜色一致性检查：置信度最高的灯若与框内实际颜色明显
    矛盾，按 ``None`` 处理 —— 宁可停车等，也不把红灯当绿灯放行。

    环境变量 ``AICAR_TRAFFIC_ENSEMBLE=1`` 可开启**新旧双模型安全网**：两个模型
    都跑，一致才采信，不一致时用框内颜色仲裁（见 :func:`_merge_traffic`）。
    """
    result = _frame(image)
    legacy = getattr(_STATE, 'legacy', []) or []
    return _merge_traffic(image, result.traffic_lights, legacy)


def detect_people(image):
    """本帧人物总数与社区 / 非社区拆分。

    ``person`` 记为社区人员；``person_suspicious`` 按约定视为非社区人员。
    ``total`` 直接取本帧人员框总数，所以 ``total == community + non_community``
    是构造出来的恒等式，不依赖任何计数逻辑。
    """
    result = _frame(image)
    total = len(result.persons)
    community = sum(1 for det in result.persons if det.label == 'person')
    return PeopleResult(total=total,
                        community=community,
                        non_community=total - community)


def recognize_plates(image):
    """本帧车牌号码列表（跨帧投票后的结论，同帧内按车辆保留条目）。

    返回的是**轨迹的投票结论**而不是本帧原始 OCR 输出：单帧读数噪声很大
    （同一辆车 20 帧能读出 10 种结果），投票后才稳定成唯一答案。
    没有读到车牌就返回 ``PlateResult(0, [])``，不伪造、不补零。
    """
    result = _frame(image)
    numbers = []
    for vehicle in result.vehicles:
        text = (vehicle.plate or '').strip()
        if text:
            numbers.append(text)
    return PlateResult(total=len(numbers), plate_numbers=numbers)


def get_detections(image):
    """Optional display hook; reuse this frame's inference, without ROS dependencies."""
    result = _frame(image)
    detections = []
    height, width = image.shape[:2]

    def add(category, label, score, bbox, track_id=''):
        # Paddle/YOLO can return boxes slightly outside the source image.
        x1, y1, x2, y2 = map(float, bbox)
        x1, x2 = max(0., min(width, x1)), max(0., min(width, x2))
        y1, y2 = max(0., min(height, y1)), max(0., min(height, y2))
        if x2 > x1 and y2 > y1:
            detections.append(DetectionResult(category, label, float(score), (x1,y1,x2,y2), track_id))

    for det in result.persons:
        label = '社区人员' if det.label == 'person' else '非社区人员'
        add('person', label, det.score, det.bbox)
    for det in result.traffic_lights:
        label = {'traffic_red':'红灯', 'traffic_yellow':'黄灯', 'traffic_green':'绿灯'}.get(det.label, det.label)
        add('traffic_light', label, det.score, det.bbox)
    for vehicle in result.vehicles:
        add('license_plate', vehicle.plate or '车辆：车牌尚未读出',
            getattr(vehicle, 'plate_score', vehicle.score) if vehicle.plate else vehicle.score,
            vehicle.plate_bbox or vehicle.bbox, str(vehicle.track_id))
    return detections


# ---------------------------------------------------------------------------
# 可选扩展任务：垃圾分类 / 仪表读数
# ---------------------------------------------------------------------------
# 只有 ROS 观察站点显式选中 ``garbage`` / ``gauge`` 时才会被调用，导航途中不加载、
# 不推理。参数全部可用环境变量覆盖，默认值与 docs/inspection_garbage_gauge.md 一致。
def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _garbage_kwargs() -> dict:
    return dict(
        conf=_env_float('AICAR_GARBAGE_CONF', 0.25),
        imgsz=int(_env_float('AICAR_GARBAGE_IMGSZ', 1280)),
        expect_bins=int(_env_float('AICAR_GARBAGE_EXPECT_BINS', 4)),
        device=_env_device('AICAR_YOLO_DEVICE', 'cuda:0'),
        ocr_device=_env_device('AICAR_PADDLE_DEVICE', 'gpu'),
    )


def analyze_garbage(image):
    """四桶 + 卡片识别。返回 ``{'status': 'ok'|'failed', 'bins': [...], 'cards': [...]}``。

    模型与 OCR 在首次调用时才加载（约 2~4 秒），之后逐站点复用。
    """
    from aicar.garbage import analyze_garbage as _run
    return _run(image, **_garbage_kwargs())


def read_gauge(image):
    """指针式仪表读数。返回 ``{'status': 'ok'|'failed', 'value': .., 'unit': ..}``。

    量程可用 ``AICAR_GAUGE_MIN`` / ``AICAR_GAUGE_MAX`` 给已知值做合理性校验；
    不给则采用识别出的量程。

    双针温湿度计会额外返回 ``humidity_value`` / ``humidity_unit``（以及完整几何
    ``humidity``）；``AICAR_GAUGE_HUMIDITY=0`` 可关闭该分支以省时间。
    """
    from aicar.gauge import read_gauge as _run
    low = os.environ.get('AICAR_GAUGE_MIN', '').strip()
    high = os.environ.get('AICAR_GAUGE_MAX', '').strip()
    return _run(image,
                unit=os.environ.get('AICAR_GAUGE_UNIT', '°C'),
                device=_env_device('AICAR_PADDLE_DEVICE', 'gpu'),
                value_min=float(low) if low else None,
                value_max=float(high) if high else None,
                humidity=os.environ.get('AICAR_GAUGE_HUMIDITY', '1').strip() != '0')


def detect_fire(image):
    """火灾检测。返回 ``{'status': 'ok'|'failed', 'count': n, 'detections': [...]}``。

    模型 ``models/fire/best.pt``（1 类 ``fire``）在首次调用时加载。
    """
    from aicar.hazards import detect_fire as _run
    return _run(image,
                conf=_env_float('AICAR_FIRE_CONF', 0.35),
                imgsz=int(_env_float('AICAR_FIRE_IMGSZ', 640)),
                device=_env_device('AICAR_YOLO_DEVICE', 'cuda:0'))


def detect_bike(image):
    """单车倒伏检测。返回 ``{'status', 'fallen': n, 'normal': m, 'detections': [...]}``。

    ``bike_fallen`` 是倒伏，``motorcycle`` 是正常停放（训练数据用的是共享电单车，
    类别名沿用 ``motorcycle``）。``imgsz`` 默认 960，单车在整帧里通常较小。
    """
    from aicar.hazards import detect_bike as _run
    return _run(image,
                conf=_env_float('AICAR_BIKE_CONF', 0.35),
                imgsz=int(_env_float('AICAR_BIKE_IMGSZ', 960)),
                device=_env_device('AICAR_YOLO_DEVICE', 'cuda:0'))
