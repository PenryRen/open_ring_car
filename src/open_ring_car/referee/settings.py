"""裁判机上传配置。

优先级：**显式参数 > 环境变量 > config.json > 内置默认值**。

`config.json` 可放在本目录下（可复制 `config.example.json` 修改），也可放在
``~/.config/referee/config.json``（pip 安装后使用）；字段名与
:class:`RefereeSettings` 完全一致，仅支持 JSON，避免额外依赖。

支持的环境变量（均以 ``REFEREE_`` 开头）：

===========================  ==========================================
``REFEREE_URL``              裁判机地址，例如 ``http://192.168.1.100:8080``
``REFEREE_TEAM``             队伍名称，自检与上报必须一致
``REFEREE_TIMEOUT``          单次请求超时（秒）
``REFEREE_RETRIES``          网络错误/5xx 的重试次数
``REFEREE_RETRY_BACKOFF``    首次重试等待（秒），之后指数退避
``REFEREE_QUEUE_SIZE``       异步上报队列长度
``REFEREE_JPEG_QUALITY``     OpenCV 图像转 JPEG 的质量（1-100）
``REFEREE_MAX_IMAGES``       单次上报最多图片张数
``REFEREE_STRICT_TASKS``     是否在本地校验 task 名称（默认开启）
``REFEREE_TRUST_ENV``        是否信任系统代理等 requests 环境变量（默认关闭）
``REFEREE_LOG_FILE``         日志文件路径（默认只输出到终端）
``REFEREE_QUIET``            静默模式：不打印常规日志
``REFEREE_USER_AGENT``       HTTP User-Agent
``REFEREE_CONFIG``           自定义 config.json 路径
===========================  ==========================================
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger('referee')

DEFAULT_BASE_URL = 'http://192.168.1.100:8080'

_TRUE = frozenset({'1', 'true', 'yes', 'on', 'y', 't'})
_FALSE = frozenset({'0', 'false', 'no', 'off', 'n', 'f'})


def parse_bool(value: Any) -> bool:
    """把配置文件/环境变量里的布尔写法统一成 ``bool``。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f'无法解析布尔值: {value!r}')


def parse_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _user_config_path() -> Path:
    base = Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config'))
    return base / 'referee' / 'config.json'


def default_config_path() -> Path:
    """默认配置文件位置。

    依次尝试包目录下的 ``config.json``（源码/仓库内运行）与
    ``~/.config/referee/config.json``（pip 安装后运行）。
    """
    candidates = [Path(__file__).resolve().with_name('config.json'),
                  _user_config_path()]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


@dataclass(frozen=True)
class RefereeSettings:
    """裁判机上传客户端的全部可调参数。"""

    base_url: str = DEFAULT_BASE_URL
    team: str = ''
    timeout: float = 6.0
    retries: int = 2
    retry_backoff: float = 0.5
    queue_size: int = 128
    jpeg_quality: int = 85
    max_images: int = 9
    strict_tasks: bool = True
    #: 局域网直连裁判机时通常不需要系统代理；默认关闭 requests 的环境变量读取。
    trust_env: bool = False
    log_file: str | None = None
    quiet: bool = False
    user_agent: str = 'BIT1-RefereeUploader/1.0'

    def __post_init__(self) -> None:
        base_url = str(self.base_url).strip().rstrip('/')
        if not base_url:
            raise ValueError('base_url（裁判机地址）不能为空')
        if '://' not in base_url:
            base_url = 'http://' + base_url
        if not base_url.startswith(('http://', 'https://')):
            raise ValueError(f'base_url 必须是 http(s) 地址: {self.base_url!r}')
        object.__setattr__(self, 'base_url', base_url)

        team = str(self.team).strip()
        object.__setattr__(self, 'team', team)

        timeout = float(self.timeout)
        if not timeout > 0:
            raise ValueError('timeout 必须大于 0')
        object.__setattr__(self, 'timeout', timeout)

        retries = int(self.retries)
        if retries < 0:
            raise ValueError('retries 不能为负数')
        object.__setattr__(self, 'retries', retries)

        backoff = float(self.retry_backoff)
        if backoff < 0:
            raise ValueError('retry_backoff 不能为负数')
        object.__setattr__(self, 'retry_backoff', backoff)

        queue_size = int(self.queue_size)
        if queue_size < 1:
            raise ValueError('queue_size 至少为 1')
        object.__setattr__(self, 'queue_size', queue_size)

        quality = int(self.jpeg_quality)
        if not 1 <= quality <= 100:
            raise ValueError('jpeg_quality 必须在 1-100 之间')
        object.__setattr__(self, 'jpeg_quality', quality)

        max_images = int(self.max_images)
        if max_images < 1:
            raise ValueError('max_images 至少为 1')
        object.__setattr__(self, 'max_images', max_images)

        object.__setattr__(self, 'strict_tasks', parse_bool(self.strict_tasks))
        object.__setattr__(self, 'trust_env', parse_bool(self.trust_env))
        object.__setattr__(self, 'quiet', parse_bool(self.quiet))
        object.__setattr__(self, 'log_file', parse_optional_str(self.log_file))
        object.__setattr__(self, 'user_agent', str(self.user_agent))

    # ------------------------------------------------------------------
    # 构造
    # ------------------------------------------------------------------
    @classmethod
    def from_env(cls, config_path: str | os.PathLike[str] | None = None,
                 **overrides: Any) -> 'RefereeSettings':
        """按「配置文件 → 环境变量 → 显式参数」的顺序构造配置。

        :param config_path: 显式指定 config.json；默认依次读取
            ``REFEREE_CONFIG`` 环境变量、本目录 ``config.json``。
        :param overrides: 覆盖任意字段，``None`` 表示不覆盖。
        """
        known = {field.name for field in dataclasses.fields(cls)}
        unknown_overrides = sorted(set(overrides) - known)
        if unknown_overrides:
            raise TypeError(f'未知的配置项: {", ".join(unknown_overrides)}')

        data: dict[str, Any] = {}

        path: Path | None
        if config_path is not None:
            path = Path(config_path).expanduser()
        else:
            env_path = os.environ.get('REFEREE_CONFIG')
            path = Path(env_path).expanduser() if env_path else default_config_path()

        if path is not None and path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError(f'读取配置文件失败 {path}: {error}') from error
            if not isinstance(loaded, dict):
                raise ValueError(f'配置文件必须是 JSON 对象: {path}')
            data.update(loaded)
        elif config_path is not None:
            raise FileNotFoundError(f'配置文件不存在: {path}')

        env_fields: dict[str, tuple[str, Any]] = {
            'base_url': ('REFEREE_URL', str),
            'team': ('REFEREE_TEAM', str),
            'timeout': ('REFEREE_TIMEOUT', float),
            'retries': ('REFEREE_RETRIES', int),
            'retry_backoff': ('REFEREE_RETRY_BACKOFF', float),
            'queue_size': ('REFEREE_QUEUE_SIZE', int),
            'jpeg_quality': ('REFEREE_JPEG_QUALITY', int),
            'max_images': ('REFEREE_MAX_IMAGES', int),
            'strict_tasks': ('REFEREE_STRICT_TASKS', parse_bool),
            'trust_env': ('REFEREE_TRUST_ENV', parse_bool),
            'log_file': ('REFEREE_LOG_FILE', parse_optional_str),
            'quiet': ('REFEREE_QUIET', parse_bool),
            'user_agent': ('REFEREE_USER_AGENT', str),
        }
        for field, (env_name, parser) in env_fields.items():
            if env_name not in os.environ:
                continue
            raw = os.environ[env_name]
            try:
                data[field] = parser(raw)
            except (TypeError, ValueError) as error:
                raise ValueError(f'环境变量 {env_name} 无效: {raw!r} ({error})') from error

        for field, value in overrides.items():
            if value is not None:
                data[field] = value

        unknown = sorted(set(data) - known)
        if unknown:
            LOGGER.warning('忽略配置文件中的未知字段: %s', ', '.join(unknown))

        return cls(**{key: value for key, value in data.items() if key in known})

    def replace(self, **changes: Any) -> 'RefereeSettings':
        return dataclasses.replace(self, **changes)
