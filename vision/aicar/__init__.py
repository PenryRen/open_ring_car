"""ai_car 统一感知部署包：人员 + 红绿灯 + 车辆车牌，单进程一次推理全部输出。

对外只有四样东西
----------------
* :class:`~aicar.config.Config` —— 所有可调参数（权重路径、阈值、抽帧、可视化）
* :class:`~aicar.models.PersonDetector` / :class:`~aicar.models.TrafficLightDetector`
  / :class:`~aicar.models.VehiclePlateDetector` —— 想单独用某个模块时直接调
* :class:`~aicar.pipeline.AICarPipeline` —— 三者合一，处理图片/视频/目录
* :func:`~aicar.visualize.overlay_layers` —— 图层合成（一般不用自己调）

最小示例::

    from aicar import AICarPipeline
    with AICarPipeline() as pipe:
        pipe.process_image('街景.jpg', 'out/街景_标注.jpg')
        pipe.process_video('路口.mp4', 'out/路口_标注.mp4', stride=2)
"""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# [必须最先执行] Paddle 3.x 的 PIR 新 IR 开关
# ---------------------------------------------------------------------------
# PaddleDetection 官方发布的预测模型是**旧 IR**（model.pdmodel + model.pdiparams），
# 而 Paddle 3.x 默认走 PIR 去找 model.json，找不到就抛
#   RuntimeError: (NotFound) Cannot open file .../model.json
# 这个 FLAG 只在 **import paddle 之前**由环境变量读取，之后再设无效。
#
# 两道保险：
#   1. conda 环境钩子 ~/miniconda3/envs/aicar/etc/conda/activate.d/zz-aicar-pir.sh
#      （只在 `conda activate aicar` 时生效）
#   2. 本文件这里（用绝对路径 python 直接跑、被别的进程 import 时都生效）
# 用 setdefault 而不是直接赋值，是为了不覆盖用户显式设置的 '1'。
os.environ.setdefault('FLAGS_enable_pir_api', '0')

from .config import (  # noqa: E402
    DEPLOY_DIR,
    LABEL_CN,
    LAYER_ORDER,
    MODELS_DIR,
    PERSON_CLASSES,
    TRAFFIC_CLASSES,
    VENDOR_DIR,
    Config,
)
from .models import (  # noqa: E402
    Det,
    ModuleOutput,
    PersonDetector,
    TrafficLightDetector,
    Vehicle,
    VehiclePlateDetector,
    iou,
)
from .plate import (  # noqa: E402
    PlateRead,
    PlateTrack,
    VehicleTracker,
    normalize_plate,
    plate_format_ok,
    plate_kind,
    read_weight,
)
from .pipeline import (  # noqa: E402
    AICarPipeline,
    FrameResult,
    is_image,
    is_video,
    read_image,
    summarize,
    write_image,
)
from .visualize import layer_diff_mask, overlay_layers  # noqa: E402

__version__ = '1.1.0'

__all__ = [
    '__version__',
    # 配置与路径
    'Config', 'DEPLOY_DIR', 'MODELS_DIR', 'VENDOR_DIR',
    'PERSON_CLASSES', 'TRAFFIC_CLASSES', 'LABEL_CN', 'LAYER_ORDER',
    # 模块
    'PersonDetector', 'TrafficLightDetector', 'VehiclePlateDetector',
    # 流水线
    'AICarPipeline', 'FrameResult',
    # 数据结构
    'Det', 'Vehicle', 'ModuleOutput',
    # 车牌后处理（格式校验 / 轨迹跟踪 / 多帧投票）
    'PlateRead', 'PlateTrack', 'VehicleTracker',
    'normalize_plate', 'plate_kind', 'plate_format_ok', 'read_weight',
    # 可视化
    'overlay_layers', 'layer_diff_mask',
    # IO / 工具
    'read_image', 'write_image', 'is_image', 'is_video', 'summarize', 'iou',
]
