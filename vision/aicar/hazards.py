"""火灾与单车倒伏检测（两个独立的轻量 YOLO 检测器）。

两者都是"观察站点"才跑的可选扩展任务，接口与 ``aicar.garbage`` 一致：

    from aicar.hazards import detect_fire, detect_bike
    detect_fire(bgr)   # {'status','count','detections'}
    detect_bike(bgr)   # {'status','fallen','normal','detections'}

权重
----
``<models>/fire/best.pt``  1 类 ``fire``（mAP50 0.98）
``<models>/bike/best.pt``  2 类 ``bike_fallen`` / ``motorcycle``（mAP50 0.99）

单车模型的 ``motorcycle`` 是**正常停放的单车**（这批数据是共享电单车，COCO 的
``bicycle`` 类召回几乎为 0，训练时改用 ``motorcycle`` 标注），不是摩托车检测。
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

_PKG_ROOT = Path(__file__).resolve().parent.parent
_LOCK = threading.Lock()
_MODELS: dict[tuple[str, str], object] = {}

#: 类别中文名（画图 / 播报用）
LABEL_CN = {
    'fire': '火焰',
    'bike_fallen': '倒伏单车',
    'motorcycle': '正常单车',
}


def _weights_root() -> Path:
    override = os.environ.get('AICAR_WEIGHTS_DIR', '').strip()
    return Path(override).expanduser() if override else _PKG_ROOT / 'models'


def _model(name: str, device: str):
    """按 ``fire`` / ``bike`` 取模型；每个 (名称, 设备) 只加载一次。"""
    key = (name, device)
    with _LOCK:
        if key not in _MODELS:
            from ultralytics import YOLO
            path = _weights_root() / name / 'best.pt'
            if not path.is_file():
                raise FileNotFoundError('权重不存在：{}'.format(path))
            _MODELS[key] = YOLO(str(path))
        return _MODELS[key]


def _detect(kind: str, bgr: np.ndarray, conf: float, imgsz: int, device: str):
    """跑一次检测，返回 ``[(label, score, bbox_xyxy)]``。"""
    if bgr is None or getattr(bgr, 'size', 0) == 0:
        return None
    model = _model(kind, device)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    result = model.predict(bgr, imgsz=int(imgsz), conf=float(conf), verbose=False)[0]
    out = []
    for box in result.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        out.append((names[int(box.cls[0])], round(float(box.conf[0]), 4),
                    [round(x1), round(y1), round(x2), round(y2)]))
    out.sort(key=lambda item: item[2][0])
    return out


def _detections(items):
    return [dict(label=label, label_cn=LABEL_CN.get(label, label),
                 score=score, bbox=bbox) for label, score, bbox in items]


def detect_fire(bgr: np.ndarray, conf: float = 0.35, imgsz: int = 640,
                device: str = 'cuda:0') -> dict:
    """火灾检测。返回 ``{'status', 'count', 'detections'}``。"""
    try:
        items = _detect('fire', bgr, conf, imgsz, device)
    except Exception as error:
        return {'status': 'failed', 'reason': '{}: {}'.format(type(error).__name__, error)}
    if items is None:
        return {'status': 'failed', 'reason': '空图像'}
    return {'status': 'ok', 'count': len(items), 'detections': _detections(items)}


def detect_bike(bgr: np.ndarray, conf: float = 0.35, imgsz: int = 960,
                device: str = 'cuda:0') -> dict:
    """单车倒伏检测。

    返回 ``{'status', 'fallen', 'normal', 'detections'}``：

    * ``bike_fallen`` → 倒伏
    * ``motorcycle``  → 正常停放

    ``imgsz`` 默认 960：单车在整帧里通常只占一小块，640 下容易漏检。
    """
    try:
        items = _detect('bike', bgr, conf, imgsz, device)
    except Exception as error:
        return {'status': 'failed', 'reason': '{}: {}'.format(type(error).__name__, error)}
    if items is None:
        return {'status': 'failed', 'reason': '空图像'}
    fallen = sum(1 for label, _, _ in items if label == 'bike_fallen')
    return {'status': 'ok', 'fallen': fallen, 'normal': len(items) - fallen,
            'detections': _detections(items)}
