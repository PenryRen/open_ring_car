"""双针温湿度计的"内圈湿度子表盘"识别。

难点：内圈子表盘常常不是完整圆（有一段被外圈刻度/文字挡住），Hough 圆检测不可靠，
而且 0~100 的小数字挤在一起，连通域会粘连。

做法：
1. 整图 OCR（放大 + CLAHE）拿到数字文本；同一行被合并的多个数字按等分格拆开；
2. 先用主表盘已标定出的温度锚点，把"温度数字"从候选里剔除；
3. 剩下的数字（湿度 0~100）理论上落在同一段圆弧上 → RANSAC 圆拟合得到**子圆心**；
4. 在子圆心周围局部精修每个数字的中心（找最近的暗色块中心）；
5. 用 (角度, 数值) 做 RANSAC 直线拟合 value = a*θ + b；
6. 子指针：以子圆心为基准，"中心锚定连续暗段"测角，代入直线得读数。
"""
from __future__ import annotations

import re

import cv2
import numpy as np

from .dial import ink_mask, wrap_deg
from .needle import detect_needle
from .scale import (ScaleMap, detect_number_labels, fit_uniform_sequence,
                    order_major_angles)


def _ocr_labels_local(img_bgr, client, labels, radius):
    """对数字块逐个 OCR（多档裁剪余量，取置信度最高的读法）。"""
    for lab in labels:
        x, y, bw, bh = lab["bbox"]
        base = int(0.02 * radius) + 4
        best = (None, "", 0.0)
        for ratio in (0.2, 0.8):
            pad = base + int(ratio * bh)
            crop = img_bgr[max(0, y - pad):y + bh + pad,
                           max(0, x - pad):x + bw + pad]
            if crop.size == 0:
                continue
            val, txt, score = client.read_number(crop)
            if val is None:
                continue
            if (best[0] is None or score > best[2] + 0.03 or
                    (abs(score - best[2]) <= 0.03 and
                     len(str(txt)) > len(str(best[1])))):
                best = (val, txt, score)
            if best[2] >= 0.85:
                break
        lab["ocr_value"], lab["ocr_text"], lab["ocr_score"] = best
    return labels


def _ocr_tokens(img_bgr, client, upscale: float = 2.0, clahe: bool = True):
    """整图 OCR，返回 [(value, (x, y), score)]；合并行按等分格拆分。"""
    big = cv2.resize(img_bgr, None, fx=upscale, fy=upscale,
                     interpolation=cv2.INTER_CUBIC)
    if clahe:
        lab = cv2.cvtColor(big, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
        big = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    tokens = []
    for ln in client.ocr(big):
        nums = re.findall(r"-?\d+", str(ln.get("text", "")))
        if not nums or len(nums) > 4:
            continue
        box = np.asarray(ln["box"], dtype=np.float64) / upscale
        x0, x1 = box[:, 0].min(), box[:, 0].max()
        yc = box[:, 1].mean()
        cell = (x1 - x0) / len(nums)
        for i, t in enumerate(nums):
            # 同一行里的数字按从左到右等分格定位（近似）
            tokens.append({"value": float(t),
                           "center": (x0 + cell * (i + 0.5), yc),
                           "text": t, "score": float(ln["score"])})
    return tokens


def _refine_center(img_bgr, pt, search_r: float):
    """把 OCR 粗略位置吸附到最近的暗色连通块中心（数字笔画整体）。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    x, y = int(round(pt[0])), int(round(pt[1]))
    r = int(max(6, search_r))
    x0, x1 = max(0, x - r), min(w, x + r)
    y0, y1 = max(0, y - r), min(h, y + r)
    if x1 <= x0 or y1 <= y0:
        return pt
    patch = gray[y0:y1, x0:x1]
    m = (patch < 120).astype(np.uint8)
    if m.sum() < 10:
        return pt
    ys, xs = np.nonzero(m)
    return (x0 + float(xs.mean()), y0 + float(ys.mean()))


def _ransac_circle(pts, trials: int = 400, tol_ratio: float = 0.06):
    from .dial import _fit_circle_least_squares
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 3:
        return None
    best = None
    rng = np.random.default_rng(3)
    for _ in range(trials):
        idx = rng.choice(len(pts), 3, replace=False)
        try:
            cx, cy, r = _fit_circle_least_squares(pts[idx])
        except Exception:
            continue
        if not np.isfinite(r) or r <= 5:
            continue
        resid = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        inl = resid < max(4.0, tol_ratio * r)
        if inl.sum() < max(3, int(0.5 * len(pts))):
            continue
        if best is None or inl.sum() > best[0]:
            cx2, cy2, r2 = _fit_circle_least_squares(pts[inl])
            best = (int(inl.sum()), float(cx2), float(cy2), float(r2))
    return best


def _ransac_line(angles, values, tol: float = 8.0):
    """value = a*angle + b，按逆时针展开角度。"""
    a = np.asarray(angles, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    n = len(a)
    if n < 2:
        return None
    best = None
    for i in range(n):
        for j in range(i + 1, n):
            if abs(a[j] - a[i]) < 10:
                continue
            k = (v[j] - v[i]) / (a[j] - a[i])
            if abs(k) < 1e-6:
                continue
            b = v[i] - k * a[i]
            inl = np.abs(v - (k * a + b)) <= tol
            if best is None or inl.sum() > best[0]:
                best = (int(inl.sum()), float(k), float(b), inl)
    if best is None:
        return None
    cnt, k, b, inl = best
    ks = np.polyfit(a[inl], v[inl], 1)
    return {"cnt": cnt, "slope": float(ks[0]), "intercept": float(ks[1]),
            "inliers": inl}


def detect_sub_dial_candidates(img_bgr, main_center, main_R, top_k: int = 4):
    """用"刻度短线共弧"给出若干候选子表盘：黑色短笔画 -> 质心 RANSAC 圆拟合。"""
    from .dial import _fit_circle_least_squares

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cx0, cy0 = main_center
    cands = []
    for k, thr in ((7, 12), (9, 14), (11, 18), (13, 22), (15, 16)):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ker)
        m = (bh > thr).astype(np.uint8)
        n, _, st, ct = cv2.connectedComponentsWithStats(m, 8)
        pts = []
        for i in range(1, n):
            _, _, wd, ht, area = st[i]
            lo, hi = min(wd, ht), max(wd, ht)
            if not (18 < area < 900) or not (1.6 < hi / max(lo, 1) < 10):
                continue
            if not (5 < hi < 34):
                continue
            if np.hypot(ct[i][0] - cx0, ct[i][1] - cy0) > 0.75 * main_R:
                continue
            pts.append((ct[i][0], ct[i][1]))
        if len(pts) < 8:
            continue
        pts = np.asarray(pts, dtype=np.float64)
        rng = np.random.default_rng(5)
        found = []
        for _ in range(1500):
            idx = rng.choice(len(pts), 3, replace=False)
            try:
                cx, cy, r = _fit_circle_least_squares(pts[idx])
            except Exception:
                continue
            if not np.isfinite(r) or not (0.15 * main_R < r < 0.42 * main_R):
                continue
            resid = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
            inl = resid < 0.05 * r
            if inl.sum() < 6:
                continue
            cx2, cy2, r2 = _fit_circle_least_squares(pts[inl])
            found.append((int(inl.sum()), float(cx2), float(cy2), float(r2)))
        found.sort(key=lambda x: -x[0])
        for cnt, cx, cy, r in found:
            # 去重
            if all(np.hypot(cx - c[1], cy - c[2]) > 0.08 * main_R or
                   abs(r - c[3]) > 0.06 * main_R for c in cands):
                cands.append((cnt, cx, cy, r))
    cands.sort(key=lambda x: -x[0])
    return cands[:top_k]


SUBDIAL_DY = 0.43                     # 刻度弧圆心相对主盘圆心(× main_R)
SUBDIAL_FRACS = (0.36, 0.33, 0.39)    # 刻度弧半径 / 主盘半径


def _crop_subdial(img_bgr, hub, r_tick, target=300.0):
    """裁出湿度子盘并放大，返回 (big, 圆心, R_sub, 原点, 缩放)。"""
    R_sub = r_tick / 0.82
    k = float(np.clip(target / max(R_sub, 1e-6), 1.0, 4.0))
    h, w = img_bgr.shape[:2]
    x0 = max(0, int(round(hub[0] - 1.35 * R_sub)))
    y0 = max(0, int(round(hub[1] - 1.35 * R_sub)))
    x1 = min(w, int(round(hub[0] + 1.35 * R_sub)))
    y1 = min(h, int(round(hub[1] + 1.35 * R_sub)))
    crop = img_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None, None, None, None, None
    big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    return big, ((hub[0] - x0) * k, (hub[1] - y0) * k), R_sub * k, (x0, y0), k


def _fit_linear_anchors(anchors):
    """把 (角度, 读数) 拟合成单调递增直线，返回 (keep, fit)。"""
    if len(anchors) < 3:
        return anchors, None
    ang = np.array([a for a, _ in anchors], dtype=np.float64)
    val = np.array([v for _, v in anchors], dtype=np.float64)
    a0 = float(ang.min())
    rel = (ang - a0) % 360.0
    o = np.argsort(rel)
    d = np.abs(np.diff(val[o]))
    d = d[d > 1e-9]
    gap = float(np.median(d)) if len(d) else 10.0
    fit = _ransac_line(rel, val, tol=max(4.0, 0.55 * gap))
    if fit is None:
        return anchors, None
    inl = fit["inliers"]
    keep = [(float(anchors[o[i]][0]), float(anchors[o[i]][1]))
            for i in range(len(anchors)) if inl[i]]
    return keep, fit


def _refine_hub(ink, hub0, r_tick, span=0.22, step=0.11):
    """轴心 / 刻度弧圆心并不重合：用"从某点出发的最长径向墨迹 = 指针"
    做小网格搜索，取指针最长的那个圆心。"""
    best = None
    for dy in np.arange(-span, span + 1e-6, step):
        for dx in np.arange(-span, span + 1e-6, step):
            h = (hub0[0] + dx * r_tick, hub0[1] + dy * r_tick)
            nd = detect_needle(ink, h, r_tick, binary=True)
            score = nd["length"] / max(r_tick, 1e-6)
            if best is None or score > best[0]:
                best = (score, h, nd)
    return best[1], best[2], best[0]


def _labels_for(img_bgr, client, hub, r_tick, needle_angle, verbose=False):
    """在给定圆心/刻度半径下检测刻度数字，返回 (labels, anchors, fit, 几何)。"""
    big, nc, nr, org, k = _crop_subdial(img_bgr, hub, r_tick)
    if big is None:
        return None
    g2 = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    h2 = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
    best = None
    for r_lo, r_hi in ((0.60, 0.95), (0.45, 0.80), (0.70, 1.05)):
        lbs = detect_number_labels(g2, h2, nc, nr, None, needle_angle,
                                   r_lo=r_lo, r_hi=r_hi)
        if len(lbs) < 3:
            continue
        lbs = _ocr_labels_local(big, client, lbs, nr)
        # 相对湿度刻度必然落在 0~100，越界的基本都是把相邻数字粘在一起的误读
        anc = [(float(l["angle"]), float(l["ocr_value"])) for l in lbs
               if l.get("ocr_value") is not None and 0 <= float(l["ocr_value"]) <= 100]
        keep, fit = _fit_linear_anchors(anc)
        if fit is None:
            continue
        sc = (fit["cnt"], -abs(len(anc) - fit["cnt"]))
        if best is None or sc > best[0]:
            best = (sc, lbs, anc, keep, fit, big, nc, org, k)
    if best is None:
        return None
    return {"labels": best[1], "anchors": best[2], "keep": best[3],
            "fit": best[4], "canvas": best[5], "center": best[6],
            "origin": best[7], "scale": best[8]}


def analyze_humidity(img_bgr, client, main_center, main_R, verbose=True,
                     center_hint=None, radius_hint=None):
    """识别湿度子盘：定位刻度弧 -> 细化轴心 -> 测指针 -> 数字 OCR -> 线性标定。"""
    if center_hint is not None:
        hubs = [(float(center_hint[0]), float(center_hint[1]),
                 float(radius_hint or 0.36 * main_R))]
    else:
        hubs = []
        for frac in SUBDIAL_FRACS:
            hubs.append((float(main_center[0]),
                         float(main_center[1] + SUBDIAL_DY * main_R),
                         frac * main_R))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    ink = ink_mask(img_bgr, gray, hsv)

    best = None
    for hub0, rt in ((h[:2], h[2]) for h in hubs):
        hub, nd, _len = _refine_hub(ink, hub0, rt)
        hx, hy = hub
        res = _labels_for(img_bgr, client, (hx, hy), rt, nd["angle"])
        if res is None:
            continue
        sc = (res["fit"]["cnt"], nd["length"] / max(rt, 1e-6))
        if best is None or sc > best[0]:
            best = (sc, res, nd, (hx, hy), rt)
        if sc[0] >= 6:
            break
    if best is None or best[0][0] < 3:
        if verbose:
            print(f"⚠️ 湿度刻度数字识别不足"
                  f"（{0 if best is None else best[0][0]} 个）")
        return None
    sc, res, nd, hub, rt = best
    fit = res["fit"]
    ang = np.array([a for a, _ in res["anchors"]], dtype=np.float64)
    a0 = float(ang.min())
    value = fit["slope"] * ((nd["angle"] - a0) % 360.0) + fit["intercept"]
    vals = [v for _, v in res["keep"]]
    lo, hi = float(min(vals)), float(max(vals))
    step = abs(fit["slope"]) * 360.0 + 1.0
    if not (lo - step <= value <= hi + step) or not (-20 <= value <= 130):
        if verbose:
            print(f"⚠️ 湿度读数 {value:.0f} 超出标定区间 "
                  f"[{lo:.0f}, {hi:.0f}]，判为不可靠")
        return None
    if verbose:
        print(f"湿度子表盘: 轴心=({hub[0]:.0f},{hub[1]:.0f}) "
              f"刻度弧半径={rt:.0f}px")
        print("   数字: " + "  ".join(f"{l['ocr_text']}@{l['angle']:.0f}°"
                                    for l in res["labels"] if l.get("ocr_text")))
        print(f"   指针 {nd['angle']:.1f}° -> {value:.0f} %RH"
              f"（锚点 {len(res['anchors'])} 个，内点 {fit['cnt']}）")
    return {"value": float(value), "unit": "%RH",
            "needle_angle": float(nd["angle"]),
            "needle_length": float(nd["length"]),
            "center": (float(hub[0]), float(hub[1])),
            "radius": float(rt / 0.82),
            "crop_origin": res["origin"], "crop_scale": res["scale"],
            "anchors": res["keep"], "line": fit, "labels": res["labels"],
            "value_min": lo, "value_max": hi}
