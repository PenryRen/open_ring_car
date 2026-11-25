"""裁判机上传客户端核心实现。

设计要点：

* **只依赖 requests**；OpenCV / NumPy 只在真正传入图像时才导入。
* **非阻塞**：``submit()`` 把任务放进后台队列后立即返回 ``Future``，不会卡住
  ROS 主循环；赛末用 ``flush()`` 等最后几条发完。
* **失败可观测**：网络错误和 5xx 按配置指数退避重试；4xx 不重试；每次结果都
  以 :class:`ReportResult` 返回，并写入日志。
* **图片类型宽松**：支持本地路径、已编码字节、NumPy BGR 数组以及
  ``sensor_msgs/Image``（鸭子类型，无需导入 ROS）。
"""

from __future__ import annotations

import atexit
import dataclasses
import logging
import os
import queue
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Iterable

try:  # 保持导入错误信息清晰
    import requests
except ImportError as error:  # pragma: no cover - 环境缺依赖时的提示
    raise RuntimeError('裁判机上传需要 requests：pip install requests') from error

from .settings import RefereeSettings

LOGGER = logging.getLogger('referee')

#: 任务 ID 与任务名称对照（红绿灯、泊车入位不上传）。
TASKS: dict[str, str] = {
    'crowd': '人群数量识别',
    'sign': '指示牌识别与响应',
    'trash': '垃圾桶状态识别',
    'fire': '楼宇火灾识别',
    'plate': '车辆车牌识别',
    'temperature': '楼宇异常温度识别',
    'meter': '站房仪表读取',
    'ebike': '电动车状态识别',
}

MIME_BY_SUFFIX = {
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.png': 'image/png',
    '.webp': 'image/webp',
    '.bmp': 'image/bmp',
}
EXT_BY_MIME = {
    'image/jpeg': 'jpg',
    'image/png': 'png',
    'image/webp': 'webp',
    'image/bmp': 'bmp',
}

#: 这些状态码可以重试；其余 4xx 视为请求本身有问题，不重试。
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


@dataclasses.dataclass(frozen=True)
class HelloResult:
    """``/api/hello`` 的返回。"""

    ok: bool
    status_code: int | None = None
    response: dict[str, Any] | None = None
    error: str | None = None
    attempts: int = 0

    def __bool__(self) -> bool:
        return self.ok

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ReportResult:
    """一次 ``/api/report`` 的最终结果。"""

    ok: bool
    task: str
    status_code: int | None = None
    response: dict[str, Any] | None = None
    error: str | None = None
    attempts: int = 0
    elapsed: float = 0.0
    image_count: int = 0

    def __bool__(self) -> bool:
        return self.ok

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ----------------------------------------------------------------------
# 图片归一化
# ----------------------------------------------------------------------
def _sniff_mime(payload: bytes) -> str:
    if payload.startswith(b'\xff\xd8\xff'):
        return 'image/jpeg'
    if payload.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'image/png'
    if payload.startswith(b'RIFF') and payload[8:12] == b'WEBP':
        return 'image/webp'
    if payload.startswith(b'BM'):
        return 'image/bmp'
    return 'image/jpeg'


def _looks_like_ros_image(value: Any) -> bool:
    return all(hasattr(value, name) for name in
               ('height', 'width', 'step', 'data', 'encoding'))


def _encode_ndarray(image: Any, quality: int) -> bytes:
    """把 NumPy 图像（默认 BGR）编码成 JPEG 字节。"""
    try:
        import cv2
        import numpy as np
    except ImportError as error:  # pragma: no cover - 无 OpenCV 环境
        raise RuntimeError('传入 NumPy/ROS 图像需要 numpy 和 opencv-python') from error

    array = np.asarray(image)
    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating):
            # 0–1 浮点图像自动放大；已经是 0–255 的浮点图直接裁剪。
            peak = float(np.max(array)) if array.size else 0.0
            if peak <= 1.0:
                array = array * 255.0
            array = np.clip(array, 0.0, 255.0).astype(np.uint8)
        elif array.dtype == np.uint16:
            array = (array >> 8).astype(np.uint8)
        else:
            raise TypeError(f'不支持的图像 dtype: {array.dtype}')

    if array.ndim == 3 and array.shape[2] == 4:
        array = cv2.cvtColor(array, cv2.COLOR_BGRA2BGR)
    if array.ndim not in (2, 3):
        raise ValueError(f'图像维度必须是 2 或 3，实际 shape={array.shape}')

    array = np.ascontiguousarray(array)
    ok, buffer = cv2.imencode(
        '.jpg', array, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError('OpenCV 无法把该图像编码为 JPEG')
    return buffer.tobytes()


def _ros_image_to_ndarray(message: Any) -> Any:
    """把 ``sensor_msgs/Image`` 转成 NumPy 数组（不导入 ROS）。

    支持常见的 rgb8 / bgr8 / rgba8 / bgra8 / mono8 / mono16 / 16UC1。
    """
    try:
        import numpy as np
    except ImportError as error:  # pragma: no cover
        raise RuntimeError('转换 ROS 图像需要 numpy') from error

    encoding = str(getattr(message, 'encoding', '')).lower()
    height = int(message.height)
    width = int(message.width)
    step = int(message.step)
    raw = bytes(message.data)

    if encoding in ('rgb8', 'bgr8', 'rgba8', 'bgra8'):
        channels = 4 if encoding in ('rgba8', 'bgra8') else 3
        dtype = np.uint8
    elif encoding in ('mono8', '8uc1'):
        channels = 1
        dtype = np.uint8
    elif encoding in ('mono16', '16uc1'):
        channels = 1
        dtype = np.uint16
    else:
        raise ValueError(f'不支持的 ROS 图像编码: {encoding!r}')

    itemsize = np.dtype(dtype).itemsize
    row_bytes = width * channels * itemsize
    if step < row_bytes or step % itemsize:
        raise ValueError(f'ROS 图像 step={step} 与行宽 {row_bytes} 不匹配')

    buffer = np.frombuffer(raw, dtype=dtype)
    if buffer.size < height * step // itemsize:
        raise ValueError('ROS 图像数据长度不足')
    rows = buffer[:height * (step // itemsize)].reshape(height, step // itemsize)
    array = rows[:, :width * channels]
    if channels > 1:
        array = array.reshape(height, width, channels)

    if encoding == 'rgb8':
        import cv2
        array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    elif encoding == 'rgba8':
        import cv2
        array = cv2.cvtColor(array, cv2.COLOR_RGBA2BGR)
    elif encoding == 'bgra8':
        import cv2
        array = cv2.cvtColor(array, cv2.COLOR_BGRA2BGR)
    return array


def encode_image(item: Any, quality: int, index: int = 1) -> tuple[str, bytes, str]:
    """把一张图片归一化成 ``(文件名, 字节, MIME)``。

    支持：``str``/``Path`` 本地文件、``bytes``/``bytearray``、NumPy 数组
    （BGR）、``sensor_msgs/Image``。
    """
    if isinstance(item, (str, os.PathLike)):
        path = Path(item).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'图片文件不存在: {path}')
        payload = path.read_bytes()
        mime = MIME_BY_SUFFIX.get(path.suffix.lower()) or _sniff_mime(payload)
        return path.name, payload, mime

    if isinstance(item, (bytes, bytearray, memoryview)):
        payload = bytes(item)
        mime = _sniff_mime(payload)
        return f'capture_{index}.{EXT_BY_MIME.get(mime, "jpg")}', payload, mime

    if hasattr(item, 'shape') and hasattr(item, 'dtype'):
        return f'capture_{index}.jpg', _encode_ndarray(item, quality), 'image/jpeg'

    if _looks_like_ros_image(item):
        return (f'capture_{index}.jpg',
                _encode_ndarray(_ros_image_to_ndarray(item), quality),
                'image/jpeg')

    raise TypeError(
        '不支持的图片类型: '
        f'{type(item).__name__}；可用 路径 / bytes / NumPy BGR 数组 / ROS Image')


def encode_images(items: Iterable[Any], quality: int = 85,
                  max_images: int = 9) -> list[tuple[str, bytes, str]]:
    """批量归一化图片，保持提交顺序（大屏按顺序编号）。"""
    encoded: list[tuple[str, bytes, str]] = []
    for item in items:
        if item is None:
            continue
        name, payload, mime = encode_image(item, quality, len(encoded) + 1)
        if not payload:
            raise ValueError('图片内容为空')
        encoded.append((name, payload, mime))
        if len(encoded) > max_images:
            raise ValueError(f'单次上报最多 {max_images} 张图片')
    return encoded


def flatten_images(img: Any = None, imgs: Any = None,
                   images: Any = None) -> list[Any]:
    """合并 ``img`` / ``imgs`` / ``images`` 三个入参，单个和列表都接受。"""
    result: list[Any] = []

    def add(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, (list, tuple)) and not isinstance(
                value, (str, bytes, bytearray, memoryview)):
            for item in value:
                add(item)
        else:
            result.append(value)

    add(img)
    add(imgs)
    add(images)
    return result


# ----------------------------------------------------------------------
# 上传客户端
# ----------------------------------------------------------------------
class RefereeUploader:
    """线程安全、非阻塞的裁判机上传客户端。

    典型用法::

        uploader = RefereeUploader(team='示例战队',
                                   base_url='http://192.168.1.100:8080')
        uploader.hello()
        uploader.submit('plate', '1号停车场车牌号为苏A12345',
                        img=frame, sub_id='1号停车位')
        uploader.flush(timeout=5)
        uploader.close()
    """

    def __init__(self, settings: RefereeSettings | None = None,
                 **overrides: Any) -> None:
        if settings is None:
            self.settings = RefereeSettings.from_env(**overrides)
        elif overrides:
            self.settings = settings.replace(**overrides)
        else:
            self.settings = settings

        self._queue: queue.Queue[Any] = queue.Queue(
            maxsize=self.settings.queue_size)
        self._condition = threading.Condition()
        self._outstanding = 0
        self._thread: threading.Thread | None = None
        self._session: requests.Session | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._closed = False

        self._setup_logging()
        atexit.register(self._atexit)

    # -- 日志 -----------------------------------------------------------
    def _setup_logging(self) -> None:
        if self.settings.quiet:
            LOGGER.setLevel(logging.CRITICAL + 1)
            return
        if LOGGER.handlers:
            return
        LOGGER.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('[裁判] %(levelname)s %(message)s'))
        LOGGER.addHandler(handler)
        if self.settings.log_file:
            try:
                path = Path(self.settings.log_file).expanduser()
                path.parent.mkdir(parents=True, exist_ok=True)
                file_handler = logging.FileHandler(path, encoding='utf-8')
                file_handler.setFormatter(
                    logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
                LOGGER.addHandler(file_handler)
            except OSError as error:
                LOGGER.warning('无法写入日志文件 %s: %s', self.settings.log_file, error)
        LOGGER.propagate = False

    # -- 会话 -----------------------------------------------------------
    def _get_session(self) -> requests.Session:
        with self._lock:
            if self._session is None:
                session = requests.Session()
                session.trust_env = self.settings.trust_env
                session.headers['User-Agent'] = self.settings.user_agent
                self._session = session
            return self._session

    # -- 校验 -----------------------------------------------------------
    def _validate(self, task: str, result: str,
                  team: str | None) -> tuple[str, str, str]:
        if not isinstance(task, str) or not task.strip():
            raise ValueError('task 不能为空')
        task = task.strip()
        if self.settings.strict_tasks and task not in TASKS:
            allowed = ' / '.join(TASKS)
            raise ValueError(f'未知 task: {task!r}；可选 {allowed}')

        if not isinstance(result, str) or not result.strip():
            raise ValueError('result（播报文本）不能为空')

        final_team = self.settings.team if team is None else str(team)
        final_team = final_team.strip()
        if not final_team:
            raise ValueError('未配置队伍名 team（REFEREE_TEAM / team= / config.json）')
        return task, result, final_team

    # -- HTTP -----------------------------------------------------------
    def _url(self, path: str) -> str:
        return f'{self.settings.base_url}{path}'

    def _backoff(self, attempt: int) -> None:
        delay = min(self.settings.retry_backoff * (2 ** attempt), 5.0)
        if delay > 0:
            time.sleep(delay)

    def _request(self, path: str, *, data: Any = None, files: Any = None,
                 json_body: Any = None, timeout: float | None = None,
                 ) -> tuple[requests.Response | None, int, str | None]:
        """带重试的 POST，返回 ``(响应, 尝试次数, 最后一次错误)``。"""
        url = self._url(path)
        total = self.settings.retries + 1
        last_error: str | None = None
        request_timeout = self.settings.timeout if timeout is None else timeout

        for attempt in range(total):
            try:
                response = self._get_session().post(
                    url, data=data, files=files, json=json_body,
                    timeout=request_timeout)
            except requests.RequestException as error:
                last_error = f'{type(error).__name__}: {error}'
                if attempt + 1 < total:
                    LOGGER.warning('请求 %s 失败，准备重试（%d/%d）: %s',
                                   path, attempt + 1, total - 1, last_error)
                    self._backoff(attempt)
                continue

            if response.status_code in RETRYABLE_STATUS and attempt + 1 < total:
                last_error = f'HTTP {response.status_code}'
                LOGGER.warning('裁判机返回 %s，准备重试（%d/%d）',
                               response.status_code, attempt + 1, total - 1)
                self._backoff(attempt)
                continue

            return response, attempt + 1, None

        return None, total, last_error

    @staticmethod
    def _parse_json(response: requests.Response) -> dict[str, Any] | None:
        try:
            payload = response.json()
        except ValueError:
            return None
        return payload if isinstance(payload, dict) else None

    # -- 公共 API -------------------------------------------------------
    def hello(self, team: str | None = None, *, timeout: float | None = None
              ) -> HelloResult:
        """赛前连通性自检；不会触发计时。"""
        final_team = self.settings.team if team is None else str(team).strip()
        if not final_team:
            raise ValueError('未配置队伍名 team')

        response, attempts, error = self._request(
            '/api/hello', json_body={'team': final_team}, timeout=timeout)

        if response is None:
            LOGGER.error('通信自检失败（%d 次尝试）: %s', attempts, error)
            return HelloResult(False, None, None, error, attempts=attempts)

        payload = self._parse_json(response)
        ok = 200 <= response.status_code < 300 and not (
            payload is not None and payload.get('ok') is False)
        result = HelloResult(ok, response.status_code, payload,
                             None if ok else f'HTTP {response.status_code}',
                             attempts=attempts)
        if ok:
            LOGGER.info('通信自检成功: %s', payload or response.text[:200])
        else:
            LOGGER.error('通信自检失败: HTTP %s %s',
                         response.status_code, response.text[:200])
        return result

    def _post_report(self, task: str, result: str,
                     encoded: list[tuple[str, bytes, str]], sub_id: str,
                     extra: str, team: str) -> ReportResult:
        """把已经编码好的图片和文本发给裁判机（同步，含重试）。"""
        payload = {
            'team': team,
            'task': task,
            'sub_id': str(sub_id or ''),
            'result': result,
            'extra': str(extra or ''),
        }
        files = [('images', (name, data, mime))
                 for name, data, mime in encoded] or None

        started = time.monotonic()
        response, attempts, error = self._request(
            '/api/report', data=payload, files=files)
        elapsed = time.monotonic() - started

        if response is None:
            LOGGER.error('[%s] 上报失败（%d 次尝试）: %s', task, attempts, error)
            return ReportResult(False, task, None, None, error, attempts,
                                elapsed, len(encoded))

        body = self._parse_json(response)
        ok = 200 <= response.status_code < 300 and not (
            body is not None and body.get('ok') is False)
        if ok:
            LOGGER.info('[%s] 上报成功（图片 %d 张）', task, len(encoded))
        else:
            LOGGER.error('[%s] 上报被拒绝: HTTP %s %s', task,
                         response.status_code, response.text[:300])
        return ReportResult(ok, task, response.status_code, body,
                            None if ok else f'HTTP {response.status_code}',
                            attempts, elapsed, len(encoded))

    def send(self, task: str, result: str, img: Any = None, imgs: Any = None,
             sub_id: str = '', extra: str = '', images: Any = None,
             team: str | None = None) -> ReportResult:
        """**同步**上报一条结果，等待裁判机返回。"""
        self._ensure_open()
        task, result, final_team = self._validate(task, result, team)
        raw_images = flatten_images(img, imgs, images)
        if len(raw_images) > self.settings.max_images:
            raise ValueError(f'单次上报最多 {self.settings.max_images} 张图片')

        encoded = encode_images(raw_images, self.settings.jpeg_quality,
                                self.settings.max_images)
        return self._post_report(task, result, encoded, sub_id, extra, final_team)

    def submit(self, task: str, result: str, img: Any = None, imgs: Any = None,
               sub_id: str = '', extra: str = '', images: Any = None,
               team: str | None = None) -> Future:
        """**非阻塞**上报：立即返回 ``Future``，编码与网络都在后台线程完成。

        ``Future.result()`` 得到 :class:`ReportResult`；图片编码失败等编程错误
        会通过 ``Future.set_exception`` 抛出。
        """
        self._ensure_open()
        task, result, final_team = self._validate(task, result, team)
        raw_images = flatten_images(img, imgs, images)
        if len(raw_images) > self.settings.max_images:
            raise ValueError(f'单次上报最多 {self.settings.max_images} 张图片')

        future: Future = Future()
        job = _Job(task=task, result=result, sub_id=str(sub_id or ''),
                   extra=str(extra or ''), team=final_team,
                   images=raw_images, future=future)

        self._ensure_open()
        self._ensure_worker()
        # 与 close() 争用同一把锁：保证「检查未关闭 + 入队」是原子的，
        # 不会在 close 已经排空并结束后台线程之后才把任务塞进队列。
        with self._lock:
            self._ensure_open()
            with self._condition:
                self._outstanding += 1
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                dropped = self._drop_oldest()
                if dropped is None:
                    with self._condition:
                        self._outstanding -= 1
                        self._condition.notify_all()
                    future.set_exception(RuntimeError('上报队列已满'))
                    return future
                LOGGER.warning('上报队列已满，丢弃最早的一条（task=%s）',
                               getattr(dropped, 'task', '?'))
                try:
                    self._queue.put_nowait(job)
                except queue.Full:  # pragma: no cover - 正常不会发生
                    with self._condition:
                        self._outstanding -= 1
                        self._condition.notify_all()
                    future.set_exception(RuntimeError('上报队列已满'))
        return future

    def flush(self, timeout: float | None = None) -> bool:
        """等待队列中的上报全部完成；返回是否在超时前清空。"""
        with self._condition:
            if self._outstanding == 0:
                return True
            deadline = None if timeout is None else time.monotonic() + timeout
            while self._outstanding > 0:
                remaining = None if deadline is None else max(
                    0.0, deadline - time.monotonic())
                if remaining == 0.0:
                    return False
                if not self._condition.wait(remaining):
                    return self._outstanding == 0
            return True

    def close(self, timeout: float | None = None) -> None:
        """清空队列并结束后台线程；之后不能再 ``submit``。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            self.flush(timeout)
            thread.join(timeout)
        with self._lock:
            if self._session is not None:
                self._session.close()
                self._session = None

    def __enter__(self) -> 'RefereeUploader':
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # -- 后台线程 -------------------------------------------------------
    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError('RefereeUploader 已关闭，不能再提交上报')

    def _ensure_worker(self) -> None:
        if self._thread is not None:
            return
        with self._lock:
            if self._thread is None:
                thread = threading.Thread(
                    target=self._worker, name='referee-uploader', daemon=True)
                self._thread = thread
                thread.start()

    def _drop_oldest(self) -> Any | None:
        try:
            dropped = self._queue.get_nowait()
        except queue.Empty:
            return None
        # 手动移除的条目也要补一次 task_done，并归还 outstanding 计数。
        self._queue.task_done()
        with self._condition:
            self._outstanding -= 1
            self._condition.notify_all()
        if isinstance(dropped, _Job):
            dropped.future.set_exception(RuntimeError('上报队列已满，该条被丢弃'))
        return dropped

    def _worker(self) -> None:
        while True:
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                if self._stop_event.is_set():
                    return
                continue
            try:
                self._run_job(job)
            except Exception:  # pragma: no cover - _run_job 内部已兜底
                LOGGER.exception('上报线程出现未处理异常')
            finally:
                self._queue.task_done()
                with self._condition:
                    self._outstanding -= 1
                    self._condition.notify_all()

    def _run_job(self, job: '_Job') -> None:
        try:
            encoded = encode_images(job.images, self.settings.jpeg_quality,
                                    self.settings.max_images)
        except Exception as error:
            LOGGER.error('[%s] 图片预处理失败: %s', job.task, error)
            job.future.set_exception(error)
            return

        report = self._post_report(job.task, job.result, encoded, job.sub_id,
                                   job.extra, job.team)
        job.future.set_result(report)

    def _atexit(self) -> None:
        try:
            self.close(timeout=2.0)
        except Exception:  # pragma: no cover - 解释器退出阶段
            pass


@dataclasses.dataclass
class _Job:
    task: str
    result: str
    sub_id: str
    extra: str
    team: str
    images: list[Any]
    future: Future
