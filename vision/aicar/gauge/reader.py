"""仪表读数：把 meter/gauge 的几何流程接到 aicar 的统一接口上。

圆形表盘与方形面板表两个分支来自 `ai_car/meter`，此处只做三件事：

1. 把 OCR 客户端换成进程内的 ``aicar.ocr.LocalOCR``（不依赖 HTTP 服务）；
2. 失败统一转成 ``status: failed``，绝不返回看起来合理的错数；
3. 输出裁剪成 JSON 安全的结构（去掉 ``work_image`` / ``profile`` / ``ScaleMap``）。
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from .dial import detect_dial, ink_mask
from .needle import detect_needle
# 这几个工具函数已由上游上移到 scale.py（meter 2026-11-24 重构），直接复用
from .scale import (ScaleMap, _labels_from_whole_ocr, _ocr_labels,
                    _ransac_anchors, _valid_pairs, detect_number_labels,
                    detect_tick_ring, fit_uniform_sequence, order_major_angles)


def _prepare(img_bgr, min_side=900):
    """小图先放大（表盘只有一两百像素时圆检测与 OCR 都会失稳）。"""
    h0, w0 = img_bgr.shape[:2]
    if min_side and max(h0, w0) < min_side:
        sc = float(min_side) / max(h0, w0)
        return cv2.resize(img_bgr, (int(round(w0 * sc)), int(round(h0 * sc))),
                          interpolation=cv2.INTER_CUBIC), sc
    return img_bgr, 1.0


def analyze(img_bgr: np.ndarray, client, unit: str = "°C", verbose: bool = True,
            min_side: int = 900, humidity: bool = True):
    """圆形表盘优先；失败再尝试方形面板表分支。

    ``humidity=True`` 时，圆形表盘识别成功后再尝试识别**内圈湿度子表盘**
    （双针温湿度计）。湿度是附加信息，失败不影响温度读数。
    """
    work, _ = _prepare(img_bgr, min_side)
    try:
        res = _analyze_round(work, client, unit=unit, verbose=verbose)
    except RuntimeError as err_round:
        try:
            res = analyze_panel(work, client, unit=unit, verbose=verbose)
            if verbose:
                print("ℹ️ 圆形表盘流程失败，已改用【方形面板表】分支")
            return res
        except RuntimeError as err_panel:
            raise RuntimeError(f"{err_round}\n  方形面板表分支同样失败：{err_panel}")

    if humidity:
        # 双针温湿度计：再识别内圈湿度子表盘（失败只影响附加信息）
        try:
            from . import humidity as HB
            hum = HB.analyze_humidity(work, client, res["dial"]["center"],
                                      res["dial"]["radius"], verbose=verbose)
            if hum is not None:
                res["humidity"] = hum
                res["reading_temp"] = dict(res["reading"])
        except Exception as exc:      # noqa: BLE001 - 湿度绝不能拖垮温度结果
            if verbose:
                print(f"⚠️ 湿度分支异常：{exc}")
    return res


def analyze_panel(img_bgr: np.ndarray, client, unit: str = "V",
                  verbose: bool = True):
    """方形面板式仪表（V/A 表）：透视校正 -> 数字共弧定转轴 -> Hough 指针 -> OCR 标定。"""
    from . import panel as P
    from .dial import _fit_circle_least_squares
    import re as _re

    t_start = time.time()
    t = {}

    t0 = time.time()
    warped, M, side = P.rectify_panel(img_bgr)
    t["rectify"] = (time.time() - t0) * 1000

    # ---- 整图 OCR：拿刻度数字（这类表数字少而大，整图识别最稳）----
    t0 = time.time()
    lines = client.ocr(warped)
    nums = []
    for l in lines:
        txt = str(l.get("text", "")).replace(" ", "")
        if not _re.fullmatch(r"-?\d+(\.\d+)?", txt):
            continue
        box = np.asarray(l["box"], dtype=np.float64)
        cx, cy = float(box[:, 0].mean()), float(box[:, 1].mean())
        nums.append({"text": txt, "value": float(txt), "score": float(l["score"]),
                     "center": (cx, cy),
                     "bbox": (int(box[:, 0].min()), int(box[:, 1].min()),
                              int(np.ptp(box[:, 0])), int(np.ptp(box[:, 1])))})
    t["ocr"] = (time.time() - t0) * 1000
    if len(nums) < 3:
        raise RuntimeError(f"面板表刻度数字太少（OCR 只有 {len(nums)} 个）")

    # ---- 数字共弧 -> 指针转轴 ----
    t0 = time.time()
    pts = np.array([n["center"] for n in nums], dtype=np.float64)
    cx, cy, r = _fit_circle_least_squares(pts)
    resid = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
    keep = resid < max(8.0, 0.06 * r)
    if keep.sum() >= 3 and keep.sum() < len(nums):
        pts2 = pts[keep]
        cx, cy, r = _fit_circle_least_squares(pts2)
        nums = [n for n, k in zip(nums, keep) if k]
        resid = np.abs(np.hypot(pts2[:, 0] - cx, pts2[:, 1] - cy) - r)
    center = (float(cx), float(cy))
    if not np.all(np.isfinite(center)) or r <= 0:
        raise RuntimeError("无法由刻度数字反推转轴")
    for n in nums:
        n["angle"] = float(np.degrees(np.arctan2(n["center"][1] - cy,
                                                n["center"][0] - cx)) % 360)
    t["pivot"] = (time.time() - t0) * 1000

    # ---- 指针：Hough 直线，且必须经过转轴 ----
    t0 = time.time()
    nd = P.detect_needle_line(warped, center, r, max_dist_px=max(8.0, 0.02 * r))
    t["needle"] = (time.time() - t0) * 1000

    # ---- 由数字锚点标定量程 ----
    nums.sort(key=lambda n: n["angle"])
    ordered = order_major_angles([n["angle"] for n in nums])
    by_angle = {round(n["angle"], 4): n["value"] for n in nums}
    seq = [by_angle[round(a, 4)] for a in ordered]
    values, step, fit_resid = fit_uniform_sequence(
        [(len(seq) - 1 - i, v) for i, v in enumerate(seq)], len(seq))
    if not (0 < step <= 5000):
        raise RuntimeError(f"面板表量程标定异常（步长 {step:.1f}）")
    smap = ScaleMap(ordered, values)
    reading = smap.value_at(nd["angle"])
    if reading < smap.value_min - 2 * step or reading > smap.value_max + 2 * step:
        raise RuntimeError(f"指针角度 {nd['angle']:.1f}° 落在量程之外")

    labels = [{"angle": n["angle"], "tick_angle": n["angle"],
               "major_index": i, "bbox": n["bbox"], "ocr_text": n["text"],
               "ocr_value": n["value"], "ocr_score": n["score"]}
              for i, n in enumerate(nums)]
    t["total"] = (time.time() - t_start) * 1000
    res = {
        "image": "", "shape": "panel",
        "dial": {"center": [float(cx), float(cy)], "radius": float(r)},
        "needle": {"angle": float(nd["angle"]),
                   "length": float(min(nd["length"], 0.95 * r)),
                   "segment": nd["segment"], "profile": None},
        "tick_band": (0.0, 0.0), "ticks": [],
        "n_major": len(nums), "n_minor": 0,
        "major_angles": ordered, "labels": labels, "scale_map": smap,
        "reading": {"value": float(reading), "unit": unit,
                    "needle_angle": float(nd["angle"]),
                    "value_min": smap.value_min, "value_max": smap.value_max},
        "unit": unit, "minor_step": 0,
        "ocr_coverage": f"{len(nums)}/{len(nums)}",
        "fit_residual": fit_resid,
        "elapsed_ms": {k: float(v) for k, v in t.items()},
        "scale": 1.0, "work_image": warped,
    }
    if verbose:
        print(f"面板表: 转轴=({cx:.0f},{cy:.0f}) 刻度弧半径={r:.0f}px")
        print("刻度数字: " + "  ".join(
            f"{n['text']}@{n['angle']:.1f}°" for n in nums))
        print(f"指针: {nd['angle']:.2f}°  长度={nd['length']:.0f}px "
              f"（离转轴 {nd['dist_px']:.1f}px）")
        print(f"读数: {reading:.1f} {unit}  (量程 {smap.value_min:.0f}~"
              f"{smap.value_max:.0f})")
        print("耗时: " + "  ".join(f"{k}={v:.0f}ms" for k, v in t.items()))
    return res


def _analyze_round(img_bgr: np.ndarray, client, unit: str = "°C", verbose: bool = True,
                   min_side: int = 900):
    t_start = time.time()
    t = {}

    img_bgr, scale = _prepare(img_bgr, min_side)

    t0 = time.time()
    dial = detect_dial(img_bgr)
    center, R = dial["center"], dial["radius"]
    t["dial"] = (time.time() - t0) * 1000

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # 墨迹掩码：深色 ∪ 高饱和，兼容黑色指针/数字与彩色指针/彩色刻度
    ink = ink_mask(img_bgr, gray, hsv)

    t0 = time.time()
    needle = detect_needle(ink, center, R, binary=True)
    t["needle"] = (time.time() - t0) * 1000

    t0 = time.time()
    try:
        ring = detect_tick_ring(ink, center, R, needle_angle=needle["angle"],
                                binary=True)
        majors, minors = ring["majors"], ring["minors"]
        # 主刻度按顺时针排序，从量程缺口后开始（即最小值那一端）
        major_angles = order_major_angles([a for a, _ in majors])
        span = (major_angles[-1] - major_angles[0]) % 360.0
        minors_in_span = [a for a, _ in minors
                          if ((a - major_angles[0]) % 360.0) <= span]
    except RuntimeError:
        # 刻度带找不到（例如刻度画在彩色色带里、或表盘布局很特殊）时不让整个流程失败，
        # 后面用"数字块/整图 OCR"标定量程，只是画图时少一层刻度参考。
        ring = None
        major_angles = []
        minors_in_span = []
        print("⚠️ 未检测到刻度带，改用数字块/整图 OCR 标定量程")
    t["ticks"] = (time.time() - t0) * 1000

    t0 = time.time()
    labels = detect_number_labels(gray, hsv, center, R, major_angles,
                                  needle["angle"])
    if not major_angles and labels:
        # 刻度带没找到时，数字块本身就是锚点
        major_angles = [l["tick_angle"] for l in labels]
    t["labels"] = (time.time() - t0) * 1000

    # ---- OCR 每个刻度数字 ----
    t0 = time.time()
    labels = _ocr_labels(img_bgr, client, labels, R)

    # 同一主刻度若被分成多块，保留 OCR 置信度更高的那个
    best_by_major = {}
    for lab in labels:
        j = lab["major_index"]
        if j not in best_by_major or (lab["ocr_score"] or 0) > (
                best_by_major[j]["ocr_score"] or 0):
            best_by_major[j] = lab
    labels = [best_by_major[j] for j in sorted(best_by_major)]
    ocr_pairs = _valid_pairs(labels)

    # 兜底：主刻度判据不理想（刻度长短差别小、图很小）或锚点里有认不出的数字时，
    # 依次尝试"数字块直接标定"和"整图 OCR"两条路
    n_failed = len(labels) - len(ocr_pairs)
    if len(ocr_pairs) < 2 or n_failed > 0:
        alt = detect_number_labels(gray, hsv, center, R, None, needle["angle"])
        alt = _ocr_labels(img_bgr, client, alt, R)
        alt_pairs = _valid_pairs(alt)
        if len(alt_pairs) > len(ocr_pairs):
            labels, ocr_pairs = alt, alt_pairs
            major_angles = [l["tick_angle"] for l in labels]
            print(f"⚠️ 主刻度不足，改用数字块直接标定（{len(labels)} 个数字）")
        if len(ocr_pairs) < 2 or len(ocr_pairs) < len(labels) - 1:
            whole = _labels_from_whole_ocr(client, img_bgr, center, R,
                                          needle["angle"])
            if len(whole) > len(ocr_pairs):
                labels = whole
                ocr_pairs = _valid_pairs(whole)
                major_angles = [l["tick_angle"] for l in labels]
                print(f"⚠️ 改用整图 OCR 的 {len(whole)} 个数字作为刻度锚点")
    t["ocr"] = (time.time() - t0) * 1000

    n_major = len(major_angles)
    if n_major < 2:
        raise RuntimeError(f"主刻度太少（{n_major} 个）")
    if len(ocr_pairs) >= 2:
        # x = 距最后一个主刻度的格数（0 表示最右/最大值端）
        values_all, step, fit_resid = fit_uniform_sequence(
            [(n_major - 1 - j, v) for j, v in ocr_pairs], n_major)
    elif len(labels) >= 2:
        values_all = [10.0 * (i - n_major + 1) for i in range(n_major)]
        step, fit_resid = 10.0, float("nan")
        print("⚠️ OCR 有效数字不足，退化为等步长 10 假设")
    else:
        raise RuntimeError(f"刻度数字识别失败（OCR 命中 {len(ocr_pairs)} 个）")

    for lab in labels:
        lab["value"] = values_all[lab["major_index"]]

    raw = [(float(l["angle"]), float(l["ocr_value"])) for l in labels
           if l.get("ocr_value") is not None]
    if ring is None:
        # 刻度带都没找到时，锚点里混进品牌文字/误读的概率很高，
        # 用"读数随角度线性变化"的内点建映射最稳。
        inliers, _ = _ransac_anchors(raw)
        anchors = inliers if len(inliers) >= 3 else raw
    else:
        anchors = [(float(l["angle"]), float(l["value"])) for l in labels
                   if l.get("ocr_value") is not None] or raw
    if len(anchors) >= 2:
        smap = ScaleMap([a for a, _ in anchors], [v for _, v in anchors])
    else:
        smap = ScaleMap(major_angles, values_all)
    reading_value = smap.value_at(needle["angle"])

    # ---- 一致性校验：宁可报"识别失败"，也不要输出一个看起来很像的错数 ----
    ana = np.array([a for a, _ in anchors]) if anchors else np.array([])
    a_span = (ana.max() - ana.min()) % 360.0 if len(ana) > 1 else 0.0
    sig = ((needle["angle"] - ana.min()) % 360.0) if len(ana) else 360.0
    inside = (len(ana) > 1) and (sig <= a_span + 3.0)
    problems = []
    if len(anchors) < 3:
        problems.append(f"可信锚点只有 {len(anchors)} 个")
    if not (0 < step <= 500):
        problems.append(f"刻度步长异常（{step:.0f}）")
    if not inside:
        problems.append("指针落在刻度锚点覆盖的角度范围之外")
    if dial.get("shape") == "arc":
        problems.append("表盘不是正视图的圆形表盘（方形面板表/透视变形）")
    if problems:
        raise RuntimeError(
            "读数失败：" + "；".join(problems) +
            f"\n  指针={needle['angle']:.1f}° 锚点跨度={a_span:.1f}° "
            f"圆心=({center[0]:.0f},{center[1]:.0f}) "
            f"是否圆形={'是' if dial.get('shape') != 'arc' else '否'}"
            "\n  建议：正对表盘拍摄，或先对图像做透视校正后再识别。")

    # 次刻度步长：由主/次刻度角度间隔之比推断
    ticks_all = ring["ticks"] if ring is not None else []
    angs = np.sort(np.array([a for a, _ in ticks_all])) if ticks_all else np.array([])
    span0 = major_angles[0]
    span_len = (major_angles[-1] - major_angles[0]) % 360.0
    if len(angs):
        angs = angs[((angs - span0) % 360.0) <= span_len]  # 只看量程内的刻度
    diffs = np.diff(np.r_[angs, angs[0] + 360]) if len(angs) > 2 else np.array([])
    diffs = diffs[diffs < 12]
    minor_spacing = float(np.median(diffs)) if len(diffs) else 0.0
    major_spacing = float(np.median(np.diff(np.sort(np.r_[major_angles,
                                                         major_angles[0] + 360]))))
    divisions = int(round(major_spacing / minor_spacing)) if minor_spacing > 0 else 0
    if not (2 <= divisions <= 20):
        divisions = 10
    minor_step = step / divisions
    if not np.isfinite(minor_step) or minor_step <= 1e-6:
        minor_step = step if step > 1e-6 else 1.0

    # ---- 可视化用的刻度（按拟合出的量程均分，主刻度落到整步长上）----
    ticks = []
    if ring is None:
        # 没检出刻度带时不猜刻度半径，避免把刻度画到数字上
        minor_step = None
    v = smap.value_min
    for _ in range(2000 if minor_step else 0):
        if v > smap.value_max + 1e-9:
            break
        is_major = abs((v - smap.value_min) % step) < 1e-6 or \
            abs((v - smap.value_min) % step - step) < 1e-6
        ticks.append((smap.angle_of(v), float(v), is_major))
        v += minor_step

    reading = {"value": reading_value, "unit": unit,
               "needle_angle": needle["angle"],
               "value_min": smap.value_min, "value_max": smap.value_max}

    res = {
        "image": "",
        "tick_band": ring["band"] if ring is not None else (0.70, 0.85),
        "dial": {"center": [float(center[0]), float(center[1])], "radius": float(R)},
        "needle": {"angle": float(needle["angle"]), "length": float(needle["length"]),
                   "profile": needle["profile"]},
        "ticks": ticks,
        "n_major": len(major_angles), "n_minor": len(minors_in_span),
        "major_angles": major_angles,
        "labels": labels,
        "scale_map": smap,
        "reading": reading,
        "unit": unit,
        "minor_step": minor_step if minor_step else 0,
        "ocr_coverage": f"{len(ocr_pairs)}/{n_major}",
        "fit_residual": fit_resid,
        "elapsed_ms": {k: float(v) for k, v in t.items()},
        "scale": float(scale),
        "work_image": img_bgr,
    }
    res["elapsed_ms"]["total"] = (time.time() - t_start) * 1000

    if verbose:
        print(f"表盘: 圆心=({center[0]:.1f},{center[1]:.1f}) 半径={R:.1f}px")
        print(f"指针: {needle['angle']:.2f}°  长度={needle['length']:.0f}px "
              f"({needle['length'] / R:.2f}R)")
        band_txt = (f"{ring['band'][0]:.2f}~{ring['band'][1]:.2f}R"
                    if ring is not None else "未检出")
        print(f"刻度: 主={len(major_angles)} 次={len(minors_in_span)} 带={band_txt}"
              f" 小格步长={(minor_step if minor_step else 0):g}")
        print("刻度值(角度 -> OCR -> 重建):")
        for lab in labels:
            print(f"   θ={lab['tick_angle']:6.1f}°  OCR={str(lab['ocr_text']):>8s}"
                  f" ({lab['ocr_score'] or 0:.2f})  -> "
                  f"{(0.0 if abs(lab['value']) < 0.05 else lab['value']):6.1f}")
        print(f"读数: {reading_value:.2f} {unit}  (区间 {(0.0 if abs(smap.value_min) < 0.05 else smap.value_min):.0f}"
              f"~{smap.value_max:.0f}, 线性残差≤{smap.residual_max:.2f})")
        print(f"耗时: " + "  ".join(f"{k}={v:.0f}ms" for k, v in res["elapsed_ms"].items()))
    return res




# ---------------------------------------------------------------------------
# 对外接口：进程内 OCR + 失败语义 + JSON 安全输出
# ---------------------------------------------------------------------------
class _OcrAdapter:
    """把 aicar.ocr.LocalOCR 适配成 gauge 代码期望的 ``client`` 接口。"""

    def __init__(self, device: str = 'gpu') -> None:
        from ..ocr import get_ocr
        self._ocr = get_ocr(device)

    def ocr(self, img_bgr: np.ndarray):
        return self._ocr.read(img_bgr)

    def read_number(self, crop_bgr: np.ndarray, canvas_size: int = 800,
                    target_ratio: float = 0.35, min_score: float = 0.30):
        return self._ocr.read_number(crop_bgr, canvas_size=canvas_size,
                                     target_ratio=target_ratio, min_score=min_score)


def _plain(value):
    """递归转成纯 Python 对象：numpy 标量/数组 -> int/float/list，元组 -> list。

    面板表分支的 ``needle.segment`` 是 ``cv2.HoughLinesP`` 的输出，里面是
    ``np.int32``，直接 ``json.dumps`` 会报 "Object of type int32 is not
    JSON serializable"。
    """
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _json_safe(res: dict) -> dict:
    """去掉只有可视化才用的字段，保证可以直接 json.dumps。"""
    out = {k: v for k, v in res.items()
           if k not in ('work_image', 'scale_map', 'needle', 'ticks')}
    needle = dict(res.get('needle') or {})
    needle.pop('profile', None)
    out['needle'] = needle

    # 湿度子表盘：只保留读数与可视化需要的几何，丢掉 RANSAC 内点数组
    hum = res.get('humidity')
    if hum:
        clean = {k: v for k, v in hum.items()
                 if k not in ('crop_origin', 'crop_scale', 'labels')}
        line = dict(clean.get('line') or {})
        line.pop('inliers', None)          # numpy bool 数组，不能直接序列化
        if line:
            clean['line'] = line
        clean['center'] = [float(v) for v in clean.get('center', (0.0, 0.0))]
        clean['anchors'] = [[float(a), float(v)]
                            for a, v in clean.get('anchors', [])]
        out['humidity'] = clean
    return out


def read_gauge(img_bgr: np.ndarray, unit: str = '°C', device: str = 'gpu',
               min_side: int = 900, value_min=None, value_max=None,
               humidity: bool = True, verbose: bool = False) -> dict:
    """识别一张仪表图，返回 JSON 安全的字典。

    ``value_min`` / ``value_max`` 是该站点的已知量程；给了就做合理性校验，
    量程明显对不上时返回 ``status: failed``（小图上实测会把 -30~50 错标成 0~70）。

    ``humidity=True`` 时，若画面是双针温湿度计，额外返回 ``humidity``
    （``{"value": 55.0, "unit": "%RH", ...}``）；识别失败不含该键，不影响温度读数。
    """
    if img_bgr is None or getattr(img_bgr, 'size', 0) == 0:
        return {'status': 'failed', 'reason': '空图像'}
    try:
        res = analyze(img_bgr, _OcrAdapter(device), unit=unit, verbose=verbose,
                      min_side=min_side, humidity=humidity)
    except RuntimeError as error:
        return {'status': 'failed', 'reason': str(error)}
    except Exception as error:
        return {'status': 'failed', 'reason': '{}: {}'.format(type(error).__name__, error)}

    reading = res['reading']
    value = float(reading['value'])
    low = float(value_min if value_min is not None else reading['value_min'])
    high = float(value_max if value_max is not None else reading['value_max'])

    problems = []
    if value_min is not None and value_max is not None:
        span = max(1.0, abs(value_max - value_min))
        if abs(reading['value_min'] - value_min) > 0.05 * span or \
                abs(reading['value_max'] - value_max) > 0.05 * span:
            problems.append('量程与站点配置不符（识别 {}~{}，配置 {}~{}）'.format(
                round(reading['value_min'], 1), round(reading['value_max'], 1),
                value_min, value_max))
    if not low <= value <= high:
        problems.append('读数 {} 超出量程 {}~{}'.format(round(value, 1), low, high))
    if problems:
        return {'status': 'failed', 'reason': '；'.join(problems), 'value': value}

    payload = _json_safe(res)
    payload.update(status='ok', shape=res.get('shape', 'round'),
                   value=value, unit=unit, value_min=low, value_max=high)
    hum = payload.get('humidity')
    if hum:
        # 播报只需要这几个字段，完整几何仍在 payload['humidity'] 里
        payload['humidity_value'] = float(hum['value'])
        payload['humidity_unit'] = str(hum.get('unit', '%RH'))
    return _plain(payload)
