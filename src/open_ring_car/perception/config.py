"""视觉流水线配置加载（不依赖 ROS，路线节点与 worker 共用）。"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

DEFAULTS = {
    'enabled': True,
    # capture 步骤拍完就继续走；推理和上报由 worker 后台完成。
    'evidence_dir': '~/.ros/open_ring_car/evidence',
    'retention_days': 7,
    # 同一站点的照片在静默多少秒后强制聚合，避免 final 漏配导致永远不报。
    'station_quiet_s': 8.0,
    # 少于该数量的有效帧一律判定不可信，不上报。
    'min_valid_frames': 3,
    'backend': 'aicar',
    'quality': {
        'enabled': True,
        # 拉普拉斯方差，低于该值视为模糊。
        'min_sharpness': 60.0,
        'min_mean': 35.0,
        'max_mean': 225.0,
        # dHash 汉明距离不超过该值视为重复帧。
        'dedup_hamming': 1,
    },
    'aggregate': {
        'people_consensus': 0.6,
        'people_total_spread': 1,
        'plate_min_votes': 2,
        'plate_consensus': 0.5,
        'plate_margin': 2.0,
        'sign_consensus': 0.6,
        'report_low_confidence': False,
    },
    'vision': {
        'algorithm': 'vision/ai_car_algorithm.py',
        'weights_dir': 'vision/models',
        'yolo_device': 'cpu',
        'paddle_device': 'cpu',
        'threads': 2,
    },
    'report': {
        'base_url': 'http://127.0.0.1:18080',
        'team': '本地调试战队',
        'timeout': 6.0,
        'retries': 2,
        'retry_backoff': 0.5,
        'queue_size': 128,
        'jpeg_quality': 85,
        'max_images': 4,
        'strict_tasks': True,
        'trust_env': False,
    },
}


def package_root():
    """定位 open_ring_car 包根目录（含 config/ 与 vision/ 的那一层）。"""
    override = os.environ.get('OPEN_RING_CAR_ROOT')
    if override:
        return Path(override).expanduser().resolve()
    # .../src/open_ring_car/perception/config.py -> .../open_ring_car
    return Path(__file__).resolve().parents[3]


def default_config_path():
    return package_root() / 'config' / 'vision.yaml'


def _merge(base, override):
    result = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _expand(value):
    if isinstance(value, str):
        return str(Path(value).expanduser()) if value.startswith('~') else value
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def load_vision_config(path=None, package=None):
    """读取并合并 ``config/vision.yaml``；缺失时返回默认值。"""
    target = Path(path).expanduser() if path else None
    if target is None:
        base = Path(package).expanduser() if package else package_root()
        target = base / 'config' / 'vision.yaml'

    data = {}
    if target.is_file():
        with target.open(encoding='utf-8') as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError('vision.yaml 顶层必须为映射: %s' % target)
        data = loaded

    cfg = _merge(DEFAULTS, data)
    cfg = _expand(cfg)

    root = Path(package).expanduser().resolve() if package else package_root()
    cfg['package_root'] = str(root)
    for key in ('algorithm', 'weights_dir'):
        value = Path(cfg['vision'][key])
        if not value.is_absolute():
            cfg['vision'][key] = str(root / value)
    cfg['evidence_dir'] = str(Path(cfg['evidence_dir']).expanduser())
    return cfg
