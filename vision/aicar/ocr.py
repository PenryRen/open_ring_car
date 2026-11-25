"""进程内通用 OCR：复用 vendor 里的 PP-OCRv3（与内网 8010 服务同一套通用模型）。

为什么不复用车牌 OCR
--------------------
``vendor/pipeline/ppvehicle`` 里的 ``ch_PP-OCRv3_{det,rec}_infer`` 是**车牌专用**
微调版，拿去读普通文字会大面积漏检（实测同一张卡片：车牌版给出 ``皖5``，
通用版给出 ``Carton/纸盒``）。可以复用的是**代码链路**（DB 检测、CTC 识别、
四点裁剪、字典 ``rec_word_dict.txt``），不是识别权重。

模型位置
--------
``<models>/ocr/general/{det,rec}``，共约 16 MB；``<models>`` 由
``AICAR_WEIGHTS_DIR`` 指定，默认 ``<pkg>/models``。字典沿用
``vendor/pipeline/ppvehicle/rec_word_dict.txt``（内容与 ``ppocr_keys_v1.txt`` 相同）。

用法
----
    from aicar.ocr import get_ocr
    ocr = get_ocr('gpu')                     # 首次调用才加载，之后复用
    lines = ocr.read(crop)                   # [{'text','score','box'}]
    text = ocr.read_text(crop)               # 'Carton\n纸盒'
    val, txt, score = ocr.read_number(crop)  # 仪表刻度用
"""

from __future__ import annotations

import os
import re
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

# 与 aicar/config.py 使用同一个权重根目录
_WEIGHTS_DIR_ENV = 'AICAR_WEIGHTS_DIR'
_PKG_ROOT = Path(__file__).resolve().parent.parent
_VENDOR = _PKG_ROOT / 'vendor'

# vendor/pipeline 里的模块按裸名互相 import，必须先加进 sys.path
for _p in (str(_VENDOR / 'pipeline'), str(_VENDOR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DIGIT_RE = re.compile(r'^-?\d+(\.\d+)?$')

_lock = threading.Lock()
_instances: dict[str, 'LocalOCR'] = {}


def _weights_root() -> Path:
    override = os.environ.get(_WEIGHTS_DIR_ENV, '').strip()
    return Path(override).expanduser() if override else _PKG_ROOT / 'models'


def get_ocr(device: str = 'gpu') -> 'LocalOCR':
    """按设备取单例；模型只加载一次（GPU 约 2~4 秒）。"""
    key = str(device).lower()
    with _lock:
        if key not in _instances:
            _instances[key] = LocalOCR(device=key)
        return _instances[key]


class LocalOCR:
    """通用 PP-OCRv3 的薄封装（非线程安全，调用方串行使用）。"""

    def __init__(self, device: str = 'gpu', quiet: bool = True) -> None:
        # Paddle 3.x 加载旧 IR 模型必须先关 PIR，且要在 import paddle 之前
        os.environ.setdefault('FLAGS_enable_pir_api', '0')
        from ocr_api import GeneralOCR  # noqa: E402  vendor/pipeline/ocr_api.py

        root = _weights_root() / 'ocr' / 'general'
        dict_path = _VENDOR / 'pipeline' / 'ppvehicle' / 'rec_word_dict.txt'
        self.engine = GeneralOCR(
            device=device,
            det_model_dir=str(root / 'det'),
            rec_model_dir=str(root / 'rec'),
            word_dict_path=str(dict_path),
            quiet=quiet,
        )

    # -- 基础接口 ---------------------------------------------------------
    def read(self, bgr: np.ndarray) -> list[dict]:
        """整图识别，返回 ``[{'text','score','box'}]``。"""
        if bgr is None or bgr.size == 0:
            return []
        result = self.engine.recognize(bgr, assume_bgr=True)
        return [{'text': str(line['text']),
                 'score': float(line['score']),
                 'box': np.asarray(line['box'], dtype=np.float32)}
                for line in result.get('lines', [])]

    def read_text(self, crop: np.ndarray, min_score: float = 0.3) -> str:
        """把裁剪图里的所有文字按行拼起来（换行分隔）。"""
        lines = [line['text'] for line in self.read(crop) if line['score'] >= min_score]
        return '\n'.join(text.strip() for text in lines if text.strip())

    def read_best_text(self, crop: np.ndarray, min_score: float = 0.3) -> str:
        """先原方向、再 180°，取“识别行多、平均分高”的一次。

        卡片常被倒着摆；只试 0°/180° 是为了把单次成本压在一百毫秒量级。
        """
        best_text, best_score = '', -1.0
        for rot in (None, cv2.ROTATE_180):
            image = crop if rot is None else cv2.rotate(crop, rot)
            lines = [line for line in self.read(image) if line['score'] >= min_score]
            if not lines:
                continue
            score = sum(line['score'] for line in lines) / len(lines) + 0.05 * len(lines)
            if score > best_score:
                best_score = score
                best_text = '\n'.join(line['text'].strip() for line in lines)
        return best_text

    def read_number(self, crop: np.ndarray, canvas_size: int = 800,
                    target_ratio: float = 0.35, min_score: float = 0.3):
        """识别单个数字块：贴到方形白底再送检测（小图直接送会漏检）。

        返回 ``(value|None, 原始文本, 置信度)``。
        """
        if crop is None or crop.size == 0:
            return None, '', 0.0
        height, width = crop.shape[:2]
        scale = (canvas_size * target_ratio) / max(height, 1)
        new_w = max(int(width * scale), 1)
        new_h = max(int(height * scale), 1)
        if new_w > canvas_size or new_h > canvas_size:   # 长条框不能超出画布
            k = min(canvas_size / new_w, canvas_size / new_h)
            new_w, new_h = max(int(new_w * k), 1), max(int(new_h * k), 1)
        resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        canvas = np.full((canvas_size, canvas_size, 3), 255, np.uint8)
        y0 = (canvas_size - resized.shape[0]) // 2
        x0 = (canvas_size - resized.shape[1]) // 2
        canvas[max(y0, 0):max(y0, 0) + resized.shape[0],
               max(x0, 0):max(x0, 0) + resized.shape[1]] = resized

        best = None
        for line in self.read(canvas):
            text = line['text'].replace(' ', '').replace('一', '-')
            if line['score'] < min_score or not DIGIT_RE.match(text):
                continue
            if best is None or line['score'] > best[2]:
                best = (text, line['text'], line['score'])
        if best is None:
            return None, '', 0.0
        try:
            value = float(best[0]) if '.' in best[0] else int(best[0])
        except ValueError:
            return None, best[1], best[2]
        return value, best[1], float(best[2])
