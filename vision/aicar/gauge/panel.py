"""方形面板式仪表的读数识别（V / A 表这类"平面矩形面板 + 上方一段刻度弧"）。

与圆形表盘的差别
----------------
1. 面板是矩形且常有透视，需要先做**透视校正**；
2. 刻度只是圆心的**一段弧**，圆心（指针转轴）通常落在面板之外或底部；
3. 指针是细直线，用暗段法不稳，改用 **Hough 直线 + 必须过转轴** 的约束。

流程：面板四角 -> 透视校正 -> 由刻度短线共弧反推转轴 -> Hough 找指针 ->
OCR 刻度数字 -> 线性插值出读数。
"""
from __future__ import annotations

import cv2
import numpy as np

from .dial import _fit_circle_least_squares, ink_mask, regular_chain, wrap_deg


# ---------------------------------------------------------------- 透视校正
def detect_panel_quad(img_bgr: np.ndarray, thresh: int = 150):
    """取最亮的四边形（面板白底）四个角，顺序为 左上/右上/右下/左下。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    m = (gray > thresh).astype(np.uint8)
    k = max(9, int(0.012 * max(img_bgr.shape[:2])) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    if cv2.contourArea(hull) < 0.05 * img_bgr.shape[0] * img_bgr.shape[1]:
        return None
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    s = box.sum(1)
    d = np.diff(box, axis=1).ravel()
    return np.float32([box[np.argmin(s)], box[np.argmin(d)],
                       box[np.argmax(s)], box[np.argmax(d)]])


def rectify_panel(img_bgr: np.ndarray, quad=None, side: int = 760):
    if quad is None:
        quad = detect_panel_quad(img_bgr)
    if quad is None:
        raise RuntimeError("未找到面板四边形")
    dst = np.float32([[0, 0], [side, 0], [side, side], [0, side]])
    M = cv2.getPerspectiveTransform(np.float32(quad), dst)
    warped = cv2.warpPerspective(img_bgr, M, (side, side),
                                 flags=cv2.INTER_CUBIC)
    return warped, M, side


# ---------------------------------------------------------------- 转轴
def estimate_pivot(img_bgr: np.ndarray, max_trials: int = 600):
    """刻度短线质心共弧 -> RANSAC 圆拟合，圆心即指针转轴。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    short = min(h, w)
    best = None
    for k, thr in ((15, 16), (21, 20), (25, 24), (13, 24)):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ker)
        m = (bh > thr).astype(np.uint8)
        n, _, st, ct = cv2.connectedComponentsWithStats(m, 8)
        pts = []
        for i in range(1, n):
            _, _, wd, ht, area = st[i]
            lo, hi = min(wd, ht), max(wd, ht)
            if not (40 < area < 3000) or not (2.0 < hi / max(lo, 1) < 12):
                continue
            if not (0.010 * short < hi < 0.09 * short):
                continue
            pts.append((ct[i][0], ct[i][1]))
        if len(pts) < 12:
            continue
        pts = np.asarray(pts, np.float64)
        rng = np.random.default_rng(1)
        for _ in range(max_trials):
            idx = rng.choice(len(pts), 3, replace=False)
            try:
                cx, cy, r = _fit_circle_least_squares(pts[idx])
            except Exception:
                continue
            if not np.isfinite(r) or not (0.12 * short < r < 1.2 * short):
                continue
            resid = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
            inl = resid < 0.04 * r
            cnt = int(inl.sum())
            if cnt < 12:
                continue
            if best is None or cnt > best[0]:
                cx2, cy2, r2 = _fit_circle_least_squares(pts[inl])
                best = (cnt, float(cx2), float(cy2), float(r2))
    if best is None:
        raise RuntimeError("无法由刻度弧反推转轴")
    cnt, cx, cy, r = best
    return {"center": (cx, cy), "tick_radius": r, "inliers": cnt}


# ---------------------------------------------------------------- 指针
def detect_needle_line(img_bgr: np.ndarray, pivot, tick_radius: float,
                       max_dist_px: float = 10.0):
    """Hough 直线中挑"延长线穿过转轴、且最长"的一条当指针。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # 指针通常是深色或高饱和细线
    mask = ((gray < 130) | ((hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 40))) \
        .astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    min_len = max(30, int(0.12 * tick_radius))
    segs = cv2.HoughLinesP(mask, 1, np.pi / 720, threshold=max(25, min_len // 3),
                           minLineLength=min_len, maxLineGap=6)
    if segs is None:
        raise RuntimeError("未找到指针直线")
    # OpenCV 4 返回 (N,1,4)，OpenCV 5 直接返回 (N,4)；统一成 (N,4)
    segs = np.asarray(segs).reshape(-1, 4)
    cx, cy = pivot
    best = None
    for x1, y1, x2, y2 in segs:
        d = np.array([x2 - x1, y2 - y1], np.float64)
        n = np.linalg.norm(d)
        if n < 1e-6:
            continue
        # 点到直线距离
        dist = abs((cx - x1) * d[1] - (cy - y1) * d[0]) / n
        if dist > max_dist_px:
            continue
        # 远的那个端点决定方向
        r1 = np.hypot(x1 - cx, y1 - cy)
        r2 = np.hypot(x2 - cx, y2 - cy)
        far = (x2, y2) if r2 >= r1 else (x1, y1)
        if max(r1, r2) < 0.25 * tick_radius:
            continue
        score = n
        if best is None or score > best[0]:
            best = (score, far, (x1, y1, x2, y2), dist)
    if best is None:
        raise RuntimeError("指针直线都不经过转轴")
    _, far, seg, dist = best
    ang = float(np.degrees(np.arctan2(far[1] - cy, far[0] - cx)) % 360)

    # Hough 段可能顺带连到反光镜/边框上，沿射线重新量取指针实际长度
    h, w = mask.shape[:2]
    th = np.deg2rad(ang)
    last_ink, gap = 0.0, 0
    max_gap = max(6, int(0.05 * tick_radius))
    for rr in np.arange(0.08 * tick_radius, 1.15 * tick_radius, 1.0):
        hit = False
        for dth in (-1.5, -0.75, 0.0, 0.75, 1.5):
            t2 = th + np.deg2rad(dth)
            ix = int(round(cx + rr * np.cos(t2)))
            iy = int(round(cy + rr * np.sin(t2)))
            if 0 <= ix < w and 0 <= iy < h and mask[iy, ix]:
                hit = True
                break
        if hit:
            last_ink, gap = float(rr), 0
        else:
            gap += 1
            if gap > max_gap and last_ink > 0:
                break
    length = last_ink if last_ink > 0 else float(
        np.hypot(seg[2] - seg[0], seg[3] - seg[1]))
    return {"angle": ang, "segment": seg, "dist_px": float(dist),
            "length": float(length)}


# ---------------------------------------------------------------- 刻度数字
def find_number_boxes(img_bgr: np.ndarray, center, tick_radius: float,
                      needle_angle: float):
    """在弧内侧找数字块（暗色连通域），返回 [{angle, bbox}]。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, w = gray.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = center
    rad = np.hypot(xx - cx, yy - cy)
    ang = (np.degrees(np.arctan2(yy - cy, xx - cx))) % 360
    dneedle = np.abs((ang - needle_angle + 180) % 360 - 180)
    m = ((gray < 130) & (hsv[:, :, 1] < 120) &
         (rad > 0.35 * tick_radius) & (rad < 0.95 * tick_radius) &
         (dneedle > 1.5))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE,
                         np.ones((5, 5), np.uint8))
    n, _, st, ct = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for i in range(1, n):
        x, y, wd, ht, area = st[i]
        if area < 120 or not (0.02 * tick_radius < ht < 0.15 * tick_radius):
            continue
        gx, gy = ct[i]
        a = float(np.degrees(np.arctan2(gy - cy, gx - cx)) % 360)
        comps.append({"box": (int(x), int(y), int(wd), int(ht)), "angle": a,
                      "w": int(wd), "h": int(ht)})
    if not comps:
        return []
    # 按"同一条水平线上、左右相邻"合并成完整数字
    comps.sort(key=lambda c: (c["box"][1] // 6, c["box"][0]))
    groups = []
    for c in comps:
        merged = False
        for g in groups:
            x0 = min(k["box"][0] for k in g)
            x1 = max(k["box"][0] + k["box"][2] for k in g)
            y0 = min(k["box"][1] for k in g)
            y1 = max(k["box"][1] + k["box"][3] for k in g)
            bh = max(k["box"][3] for k in g)
            x, y, wd, ht = c["box"]
            if (x <= x1 + 0.9 * bh and x + wd >= x0 - 0.9 * bh and
                    y <= y1 + 0.3 * bh and y + ht >= y0 - 0.3 * bh):
                g.append(c)
                merged = True
                break
        if not merged:
            groups.append([c])
    out = []
    for g in groups:
        x0 = min(k["box"][0] for k in g)
        y0 = min(k["box"][1] for k in g)
        x1 = max(k["box"][0] + k["box"][2] for k in g)
        y1 = max(k["box"][1] + k["box"][3] for k in g)
        gx, gy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        a = float(np.degrees(np.arctan2(gy - cy, gx - cx)) % 360)
        out.append({"angle": a, "tick_angle": a, "major_index": 0,
                    "bbox": (x0, y0, x1 - x0, y1 - y0)})
    out.sort(key=lambda o: o["angle"])
    chain = regular_chain([o["angle"] for o in out], tol=0.25, min_len=3) \
        if len(out) > 6 else []
    if len(chain) >= 3:
        keep = [o for o in out if any(abs(wrap_deg(o["angle"] - a)) < 1.5 for a in chain)]
        if len(keep) >= 3:
            out = keep
    return out
