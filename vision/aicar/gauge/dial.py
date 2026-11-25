"""表盘定位与极坐标分析工具。"""
from __future__ import annotations

import cv2
import numpy as np


def _fit_circle_least_squares(points: np.ndarray):
    """代数最小二乘圆拟合 (Kasa)。points: (N,2)"""
    x, y = points[:, 0], points[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x ** 2 + y ** 2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0], sol[1]
    r = np.sqrt(sol[2] + cx ** 2 + cy ** 2)
    return float(cx), float(cy), float(r)


def detect_arc_center(img_bgr: np.ndarray, max_trials: int = 400):
    """无圆心表盘（方形面板表等）时，用"刻度短线的质心落在同一段圆弧上"反推指针转轴。

    做法：黑帽滤波找细长暗线（刻度）-> 取质心 -> RANSAC 圆拟合。
    返回 {'center','radius','tick_radius','shape'}，失败返回 None。
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    short = min(h, w)
    best = None
    for k, thr in ((15, 18), (25, 20), (21, 26)):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ker)
        m = (bh > thr).astype(np.uint8)
        n, _, stats, cents = cv2.connectedComponentsWithStats(m, 8)
        pts = []
        for i in range(1, n):
            _, _, wd, ht, area = stats[i]
            lo, hi = min(wd, ht), max(wd, ht)
            if not (50 < area < 2000):
                continue
            if not (2.0 < hi / max(lo, 1) < 10):
                continue
            if not (0.012 * short < hi < 0.08 * short):
                continue
            pts.append((cents[i][0], cents[i][1]))
        if len(pts) < 10:
            continue
        pts = np.asarray(pts, dtype=np.float64)
        rng = np.random.default_rng(0)
        for _ in range(max_trials):
            idx = rng.choice(len(pts), 3, replace=False)
            try:
                cx, cy, r = _fit_circle_least_squares(pts[idx])
            except Exception:
                continue
            if not np.isfinite(r) or not (0.15 * short < r < 0.9 * short):
                continue
            resid = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
            inl = resid < 0.05 * r
            cnt = int(inl.sum())
            if cnt < 8:
                continue
            if best is None or cnt > best[0]:
                cx2, cy2, r2 = _fit_circle_least_squares(pts[inl])
                best = (cnt, cx2, cy2, r2)
    if best is None:
        return None
    cnt, cx, cy, r = best
    return {"center": (float(cx), float(cy)), "radius": float(r / 0.82),
            "tick_radius": float(r), "shape": "arc", "inliers": cnt}


def detect_dial(img_bgr: np.ndarray):
    """检测圆形表盘：Hough 粗定位 + 径向梯度点最小二乘精修。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 7)
    h, w = gray.shape[:2]
    circles = None
    for lo, hi, p2 in ((0.28, 0.55, 60), (0.15, 0.60, 45)):
        circles = cv2.HoughCircles(
            blur, cv2.HOUGH_GRADIENT, dp=1.5, minDist=min(h, w) // 2,
            param1=120, param2=p2,
            minRadius=int(min(h, w) * lo), maxRadius=int(min(h, w) * hi))
        if circles is not None:
            break
    if circles is None:
        # 方形面板表 / 表盘不完整时没有明显圆，改用刻度弧反推转轴
        arc = detect_arc_center(img_bgr)
        if arc is not None:
            return arc
        raise RuntimeError("未检测到圆形表盘，也没能从刻度弧反推转轴")
    # 取半径最大的圆（外圈金属边框）
    cx, cy, r = max(circles[0], key=lambda c: c[2])
    cx, cy, r = float(cx), float(cy), float(r)

    # 精修：沿径向找梯度最强点，再做圆拟合
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 160)
    pts = []
    for ang in np.deg2rad(np.linspace(0, 360, 720, endpoint=False)):
        best, best_g = None, 0.0
        for rr in np.arange(r - 0.12 * r, r + 0.08 * r, 1.0):
            px, py = cx + rr * np.cos(ang), cy + rr * np.sin(ang)
            ix, iy = int(round(px)), int(round(py))
            if not (0 <= ix < w and 0 <= iy < h):
                continue
            if edges[iy, ix]:
                g = abs(float(gray[iy, ix]) - float(gray[min(h - 1, iy + 1), ix]))
                if g >= best_g:
                    best, best_g = (px, py), g
        if best is not None:
            pts.append(best)
    if len(pts) > 100:
        cx2, cy2, r2 = _fit_circle_least_squares(np.array(pts, dtype=np.float64))
        if 0.8 * r < r2 < 1.25 * r:
            cx, cy, r = cx2, cy2, r2
    return {"center": (cx, cy), "radius": r, "shape": "circle"}


def polar_unwrap(gray: np.ndarray, center, r0: float, r1: float,
                 n_angle: int = 1440, n_radius: int = 240):
    """把圆环区域展开成 (n_angle, n_radius)，行=角度(顺时针，0=+x)，列=半径。"""
    cx, cy = center
    th = np.deg2rad(np.linspace(0, 360, n_angle, endpoint=False))
    rr = np.linspace(r0, r1, n_radius)
    X = cx + np.outer(np.cos(th), rr)
    Y = cy + np.outer(np.sin(th), rr)
    return cv2.remap(gray, X.astype(np.float32), Y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def wrap_deg(a):
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def ink_mask(bgr: np.ndarray, gray: np.ndarray | None = None,
             hsv: np.ndarray | None = None, dark: int = 105,
             sat: int = 90, val: int = 50, dilate: int = 5):
    """前景"墨迹"掩码：深色像素 ∪ 高饱和像素。

    只靠灰度阈值会漏掉彩色指针/彩色刻度（橙、绿、蓝的灰度往往 >110）。
    返回 0/255 的 uint8 掩码，可直接当作二值图送给 remap/连通域。
    """
    if gray is None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if hsv is None:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = (gray < dark) | ((hsv[:, :, 1] > sat) & (hsv[:, :, 2] > val))
    out = m.astype(np.uint8) * 255
    if dilate and dilate > 1:
        # 指针/刻度常常只有 1~2 px 宽，二值化后做极坐标重采样容易被"采空"
        # 而断成几截，轻微膨胀能让它们连续（不影响长度排序）。
        out = cv2.dilate(out, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate, dilate)))
    return out


def regular_chain(angles, tol: float = 0.22, min_len: int = 5):
    """从一堆"疑似主刻度"角度里，取出间隔最规整的那一段连续链。"""
    a = np.sort(np.asarray(angles, dtype=np.float64) % 360.0)
    n = len(a)
    if n < 3:
        return list(a)
    d = np.diff(np.r_[a, a[0] + 360.0])
    med = float(np.median(d))
    ok = np.abs(d - med) < tol * med
    if ok.all():
        return list(a)
    ext = np.r_[ok, ok]
    best_len, best_start, i = 0, 0, 0
    while i < 2 * n:
        if ext[i]:
            j = i
            while j < 2 * n and ext[j]:
                j += 1
            if j - i > best_len:
                best_len, best_start = j - i, i
            i = j
        else:
            i += 1
    if best_len <= 0:
        return list(a)
    start = best_start % n
    idx = [(start + k) % n for k in range(best_len + 1)]
    chain = [float(a[i]) for i in idx]
    return chain if len(chain) >= min_len else list(a)


def circular_smooth(profile: np.ndarray, k: int):
    k = max(int(k) | 1, 1)
    pad = k // 2
    ext = np.r_[profile[-pad:], profile, profile[:pad]]
    ker = np.ones(k) / k
    return np.convolve(ext, ker, mode="same")[pad:pad + len(profile)]


def find_peaks_circular(profile: np.ndarray, min_dist: int, rel_thresh: float = 0.35):
    """环形数组峰值检测，返回索引列表（按强度降序去重）。"""
    n = len(profile)
    thr = rel_thresh * profile.max()
    cand = np.where(profile > thr)[0]
    if len(cand) == 0:
        return []
    order = cand[np.argsort(-profile[cand])]
    taken = []
    for i in order:
        if all(min(abs(i - j), n - abs(i - j)) >= min_dist for j in taken):
            taken.append(int(i))
    return sorted(taken)
