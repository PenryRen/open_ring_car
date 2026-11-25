"""裁判机结果上传组件（供识别 / 决策 / 演示等各组件调用）。

最简用法::

    import referee
    referee.configure(base_url='http://192.168.1.100:8080', team='示例战队')
    referee.hello()
    referee.report('plate', '1号停车场车牌号为苏A12345',
                   img='plate.jpg', sub_id='1号停车位')
    referee.flush(5)

配置见 :class:`referee.RefereeSettings`；命令行工具见
``python -m referee --help``；ROS 2 桥接节点见 ``python -m referee.node``。
"""

from .api import (configure, flush, get_uploader, hello, report, send,
                  shutdown)
from .settings import RefereeSettings
from .uploader import (HelloResult, ReportResult, TASKS, RefereeUploader,
                       encode_image, encode_images)

__version__ = '1.0.0'

__all__ = [
    'TASKS',
    'HelloResult',
    'RefereeSettings',
    'RefereeUploader',
    'ReportResult',
    'configure',
    'encode_image',
    'encode_images',
    'flush',
    'get_uploader',
    'hello',
    'report',
    'send',
    'shutdown',
]
