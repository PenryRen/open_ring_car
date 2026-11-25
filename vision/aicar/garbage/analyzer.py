"""垃圾四桶 + 卡片识别（四桶一排主路径）。

流程（与 `ai_car/class/tools/nb_predict.py` 的在线路径一致，去掉单桶分支）：

1. det3c 9 类：``可回收/其他/厨余/有害`` × ``合盖/开盖`` + ``卡片``；
2. **类别无关去重**——YOLO 的 NMS 是逐类的，同一颗桶会同时出“开盖/合盖”；
3. **假框过滤**——框内几乎没有黑色盖板（空地/黑幕）直接丢；
4. **开合**——四桶平视用整图中位：``top_body > 0.16 或 top_dark < 0.14``；
5. 卡片 OCR（通用 PP-OCRv3）→ 知识库归类 → 与所属桶类别比较。
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np

from ..ocr import get_ocr
from .categories import CATS, CAT2ID, EN2ZH, lookup, match_item

CARD_CLASS = '卡片'
CAT_EN = {'可回收': 'recyclable', '其他': 'other', '厨余': 'kitchen', '有害': 'hazardous'}

_PKG_ROOT = Path(__file__).resolve().parent.parent.parent
_MODEL_LOCK = threading.Lock()
_MODELS: dict[str, object] = {}


def _weights_root() -> Path:
    override = os.environ.get('AICAR_WEIGHTS_DIR', '').strip()
    return Path(override).expanduser() if override else _PKG_ROOT / 'models'


def _model(device: str = 'cuda:0'):
    """det3c 模型只加载一次，之后逐站点复用。"""
    with _MODEL_LOCK:
        if device not in _MODELS:
            from ultralytics import YOLO
            _MODELS[device] = YOLO(str(_weights_root() / 'garbage' / 'det3c_best.pt'))
        return _MODELS[device]


# ---------------------------------------------------------------------------
# 几何工具
# ---------------------------------------------------------------------------
def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _crop(img, box, pad=0.0):
    x1, y1, x2, y2 = [int(v) for v in box]
    px, py = int(pad * (x2 - x1)), int(pad * (y2 - y1))
    h, w = img.shape[:2]
    return img[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]


def _top_band(img, box, ratio=0.16):
    patch = _crop(img, box)
    if patch.size == 0:
        return None
    return patch[:max(1, int(patch.shape[0] * ratio))]


def _top_dark(img, box, ratio=0.16) -> float:
    """桶框顶部黑带占比：合盖是连续黑盖板（高），开盖能看到桶口（低）。"""
    band = _top_band(img, _to_xyxy(box), ratio)
    if band is None:
        return 1.0
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    return float(((hsv[..., 2] < 85) & (hsv[..., 1] < 135)).mean())


def _top_body(img, box, ratio=0.16) -> float:
    """顶部 16% 里红/蓝/绿饱和像素占比：开盖能看到桶口一圈彩色（高）。"""
    band = _top_band(img, _to_xyxy(box), ratio)
    if band is None:
        return 0.0
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    red = (((h <= 14) | (h >= 168)) & (s > 100) & (v > 45) & (v < 220))
    blue = ((h >= 95) & (h <= 130) & (s > 150) & (v > 45) & (v < 215))
    green = ((h >= 40) & (h <= 95) & (s > 90) & (v > 40) & (v < 215))
    return float((red | blue | green).mean())


# ---------------------------------------------------------------------------
# 检测后处理
# ---------------------------------------------------------------------------
def _parse_name(name: str):
    if name == CARD_CLASS:
        return CARD_CLASS, None
    if '_' in name:
        category, state = name.rsplit('_', 1)
        return category, state
    return name, '合盖'


def _to_xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def _dedup(bins, thr=0.45):
    """类别无关去重：YOLO 的 NMS 逐类，同一颗桶会被同时检成开盖/合盖。"""
    kept = []
    for box in sorted(bins, key=lambda item: -item['conf']):
        if all(_iou(_to_xyxy(box['bbox']), _to_xyxy(other['bbox'])) <= thr
               for other in kept):
            kept.append(box)
    return kept


def _trim_to_expect(bins, width, expect):
    """超过 expect 个时优先丢弃贴边的残桶（画面边缘只露一半的那种）。"""
    if len(bins) <= expect:
        return bins

    def margin(box):
        x, _, w, _ = box['bbox']
        return min(x, max(0, width - (x + w)))

    return sorted(bins, key=lambda b: -margin(b))[:expect]


def _fill_four(bins, shape, expect):
    """不足 expect 个桶时按等间距在**中间空缺**补一颗（只在中间缺时补）。"""
    if not bins or len(bins) >= expect:
        return bins
    width = shape[1]
    widths = [b['bbox'][2] for b in bins]
    heights = [b['bbox'][3] for b in bins]
    bottoms = [b['bbox'][1] + b['bbox'][3] for b in bins]
    mw, mh, bottom = float(np.median(widths)), float(np.median(heights)), float(np.median(bottoms))
    centers = sorted(b['bbox'][0] + b['bbox'][2] / 2 for b in bins)
    gaps = list(np.diff(centers))
    pitch = float(np.median(gaps)) if gaps else mw * 1.4
    out = list(bins)
    while len(out) < expect:
        centers = sorted(b['bbox'][0] + b['bbox'][2] / 2 for b in out)
        slots = []
        for left, right in zip(centers, centers[1:]):
            gap = right - left
            count = max(1, int(round(gap / pitch)))
            slots.extend(left + gap * i / count for i in range(1, count))
        slots = [s for s in slots
                 if 0.03 * width < s < 0.97 * width
                 and min(abs(s - c) for c in centers) > 0.45 * pitch]
        if not slots:
            break
        used = {b['category'] for b in out}
        category = next((c for c in CATS if c not in used), None)
        if category is None:
            break
        slot = slots[0]
        out.append(dict(bbox=[int(slot - mw / 2), int(bottom - mh), int(mw), int(mh)],
                        category=category, conf=0.0, inferred=True))
    return out


def _split_name(text: str):
    """从卡片 OCR 文本拆出 (英文名, 中文名)。"""
    english, chinese = [], []
    for line in (text or '').replace('\r', '').split('\n'):
        line = line.strip()
        if not line:
            continue
        cjk = ''.join(ch for ch in line if '\u4e00' <= ch <= '\u9fff')
        latin = ''.join(ch for ch in line if ch.isascii() and (ch.isalnum() or ch in " -'"))
        latin = ' '.join(latin.split())
        if cjk:
            chinese.append(cjk)
        if len(latin.replace(' ', '')) >= 3:
            english.append(latin)
    return ' '.join(english).strip(), ''.join(chinese).strip()


def _classify_card(text: str):
    english, chinese = _split_name(text)
    if not chinese:
        chinese = EN2ZH.get(english.lower(), '')
    category, conf = lookup(chinese, english)
    if category not in CAT2ID:
        matched = match_item(text or '')
        if matched:
            chinese, english, category, conf = matched[0], matched[1], matched[2], matched[3]
    return category if category in CAT2ID else None, chinese, english, float(conf or 0.0)


# ---------------------------------------------------------------------------
# 对外接口
# ---------------------------------------------------------------------------
def analyze_garbage(bgr: np.ndarray, conf: float = 0.25, imgsz: int = 1280,
                    expect_bins: int = 4, device: str = 'cuda:0',
                    ocr_device: str = 'gpu', detect_cards: bool = True) -> dict:
    """识别四桶与卡片，返回 JSON 安全的字典。

    Args:
        expect_bins: 4 = 四桶一排（比赛场景）；0 = 不补齐。
        detect_cards: 是否对卡片做 OCR（关掉可只统计桶）。
    """
    if bgr is None or getattr(bgr, 'size', 0) == 0:
        return {'status': 'failed', 'reason': '空图像'}

    model = _model(device)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    result = model.predict(bgr, imgsz=int(imgsz), conf=float(conf), verbose=False)[0]

    bins, cards = [], []
    for box in result.boxes:
        name = names[int(box.cls[0])]
        category, state = _parse_name(name)
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        record = dict(bbox=[int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                      category=category, state=state,
                      conf=round(float(box.conf[0]), 4))
        (cards if category == CARD_CLASS else bins).append(record)

    bins = _dedup(bins)
    if expect_bins:
        bins = _trim_to_expect(bins, bgr.shape[1], expect_bins)
        bins = _fill_four(bins, bgr.shape, expect_bins)
    bins.sort(key=lambda b: b['bbox'][0])
    cards.sort(key=lambda c: c['bbox'][0])

    # 开合：四桶一排 → 整图中位；否则逐桶按顶部黑带
    if bins and expect_bins >= 4:
        dark = float(np.median([_top_dark(bgr, b['bbox']) for b in bins]))
        body = float(np.median([_top_body(bgr, b['bbox']) for b in bins]))
        opened = (body > 0.16) or (dark < 0.14)
        votes = [opened] * len(bins)
    else:
        votes = [_top_dark(bgr, b['bbox']) < 0.32 for b in bins]
    for index, (box, is_open) in enumerate(zip(bins, votes), 1):
        box['idx'] = index
        box['state'] = '开盖' if is_open else '合盖'
        box['category_en'] = CAT_EN.get(box['category'], '')
        box['top_dark'] = round(_top_dark(bgr, box['bbox']), 3)
        box['top_body'] = round(_top_body(bgr, box['bbox']), 3)

    # 一桶一卡：按水平中心就近认领，一张卡只用一次
    picked = []
    if detect_cards and bins and cards:
        used = set()
        for box in bins:
            x, _, w, _ = box['bbox']
            center = x + w / 2.0
            candidates = [(c, i) for i, c in enumerate(cards)
                          if i not in used and abs(c['bbox'][0] + c['bbox'][2] / 2.0 - center) < 0.55 * w]
            if not candidates:
                continue
            card, index = max(candidates, key=lambda item: item[0]['conf'])
            used.add(index)
            picked.append(dict(card, own_idx=box['idx']))
        cards = sorted(picked, key=lambda c: c['bbox'][0])

    ocr = get_ocr(ocr_device) if (detect_cards and cards) else None
    for card in cards:
        text = ''
        if ocr is not None:
            crop = _crop(bgr, [card['bbox'][0] - 0.08 * card['bbox'][2],
                               card['bbox'][1] - 0.08 * card['bbox'][3],
                               card['bbox'][0] + card['bbox'][2] * 1.08,
                               card['bbox'][1] + card['bbox'][3] * 1.08])
            text = ocr.read_best_text(crop) if crop.size else ''
        category, chinese, english, score = _classify_card(text)
        owner = next((b for b in bins if b['idx'] == card.get('own_idx')), None)
        card.update(ocr_text=text.replace('\n', ' / '), item_cn=chinese, item_en=english,
                    item_category=category, item_score=round(score, 3),
                    bin_idx=owner['idx'] if owner else None,
                    bin_category=owner['category'] if owner else None)
        card['correct'] = (None if not (category and owner) else category == owner['category'])
        card.pop('own_idx', None)
        card.pop('state', None)

    correct = sum(1 for c in cards if c['correct'] is True)
    wrong = sum(1 for c in cards if c['correct'] is False)
    return {
        'status': 'ok',
        'bins': bins,
        'cards': cards,
        'summary': {
            'bins': len(bins),
            'open': sum(1 for b in bins if b['state'] == '开盖'),
            'closed': sum(1 for b in bins if b['state'] == '合盖'),
            'cards': len(cards),
            'correct': correct,
            'wrong': wrong,
            'unknown': len(cards) - correct - wrong,
        },
    }
