"""进程级默认上传客户端，提供最简调用接口。

其他组件通常只需要::

    import referee
    referee.configure(base_url='http://192.168.1.100:8080', team='示例战队')

    referee.hello()                      # 赛前自检
    referee.report('plate', '1号停车场车牌号为苏A12345',
                   img=frame, sub_id='1号停车位')
    referee.flush(5)                     # 赛末等全部发完

所有函数共享同一个后台队列，多次调用不会创建多余线程。
"""

from __future__ import annotations

import threading
from concurrent.futures import Future
from typing import Any

from .settings import RefereeSettings
from .uploader import HelloResult, RefereeUploader, ReportResult

_uploader: RefereeUploader | None = None
_lock = threading.Lock()


def configure(settings: RefereeSettings | None = None,
              **overrides: Any) -> RefereeUploader:
    """创建（或替换）进程级默认客户端。

    不传参数时按「config.json → 环境变量 → 默认值」构造。
    旧客户端会被尽力清空队列后关闭。
    """
    global _uploader
    with _lock:
        previous = _uploader
        _uploader = RefereeUploader(settings, **overrides)
        current = _uploader
    if previous is not None:
        previous.close(timeout=2.0)
    return current


def get_uploader() -> RefereeUploader:
    """获取默认客户端；首次调用时自动创建。"""
    global _uploader
    with _lock:
        if _uploader is None:
            _uploader = RefereeUploader()
        return _uploader


def hello(team: str | None = None, *, timeout: float | None = None
          ) -> HelloResult:
    """赛前连通性自检（不会触发计时）。"""
    return get_uploader().hello(team, timeout=timeout)


def report(task: str, result: str, img: Any = None, imgs: Any = None,
           sub_id: str = '', extra: str = '', images: Any = None,
           team: str | None = None, blocking: bool = False
           ) -> Future | ReportResult:
    """上报一条识别结果。

    :param task: 任务 ID，见 :data:`referee.TASKS`
    :param result: 按规则拼好的播报文本
    :param img: 单张图片（路径 / bytes / NumPy BGR 数组 / ROS Image），
        也接受图片列表
    :param imgs: 多张图片列表，适合人群识别等多视角场景
    :param sub_id: 子点位，如 ``1号停车位``、``A街区``
    :param extra: 附注，大屏橙色小字显示
    :param team: 临时覆盖队伍名（一般不用传）
    :param blocking: ``True`` 时同步等待并返回 :class:`ReportResult`；
        默认 ``False``，立即返回 ``Future``，不阻塞主循环

    默认异步调用示例::

        future = referee.report('crowd', '社区内共有16人……', imgs=[a, b, c])
        # 需要确认结果时：
        result = future.result(timeout=10)
    """
    uploader = get_uploader()
    if blocking:
        return uploader.send(task, result, img=img, imgs=imgs, sub_id=sub_id,
                             extra=extra, images=images, team=team)
    return uploader.submit(task, result, img=img, imgs=imgs, sub_id=sub_id,
                           extra=extra, images=images, team=team)


def send(task: str, result: str, img: Any = None, imgs: Any = None,
         sub_id: str = '', extra: str = '', images: Any = None,
         team: str | None = None) -> ReportResult:
    """:func:`report` 的同步版本。"""
    return report(task, result, img=img, imgs=imgs, sub_id=sub_id,
                  extra=extra, images=images, team=team, blocking=True)


def flush(timeout: float | None = None) -> bool:
    """等待所有异步上报完成；返回是否在超时前清空。"""
    with _lock:
        uploader = _uploader
    if uploader is None:
        return True
    return uploader.flush(timeout)


def shutdown() -> None:
    """关闭默认客户端；之后再次调用会自动重建。"""
    global _uploader
    with _lock:
        uploader, _uploader = _uploader, None
    if uploader is not None:
        uploader.close(timeout=2.0)
