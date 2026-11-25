"""离线视觉识别与裁判上报流水线。

路线节点只负责停车连拍并写文件队列（:mod:`open_ring_car.perception.jobs`），
独立的 worker 进程负责推理、聚合与上报（:mod:`open_ring_car.perception.worker`）。
两边只通过目录里的 ``.job`` 交换数据，因此推理可以比拍照慢，也不影响行车。
"""

from .config import default_config_path, load_vision_config
from .aggregate import Decision, FrameObs, aggregate
from .jobs import JobWriter, claim_job, scan_queue

__all__ = [
    'Decision',
    'FrameObs',
    'JobWriter',
    'aggregate',
    'claim_job',
    'default_config_path',
    'load_vision_config',
    'scan_queue',
]
