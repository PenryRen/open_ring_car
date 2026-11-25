"""表针（指针）检测：极坐标下"最长连续暗段"法。

指针是唯一贯穿很大半径范围（>0.4R）的深色细长目标；刻度线只有 ~0.07R 长，
数字块被限制在某一段半径带内，因此用"径向连续暗像素长度"就能稳定区分。
"""
from __future__ import annotations

import cv2
import numpy as np


def polar_samples(gray: np.ndarray, center, r0: float, r1: float,
                  n_angle: int, n_radius: int):
    cx, cy = center
    th = np.deg2rad(np.arange(n_angle) * 360.0 / n_angle)
    rr = np.linspace(r0, r1, n_radius)
    X = cx + np.outer(np.cos(th), rr)
    Y = cy + np.outer(np.sin(th), rr)
    img = cv2.remap(gray, X.astype(np.float32), Y.astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return img, rr


def _anchored_runs(mask: np.ndarray, inner: int = 5) -> np.ndarray:
    """只统计"从最内侧（圆心附近）就开始"的连续暗段长度。

    指针一定从中心出发，而内圈子表盘的指针、文字等干扰物都离中心较远，
    用"锚定在中心"的连续段可以把它们排除掉。
    """
    n = mask.shape[0]
    anchor = mask[:, :max(inner, 1)].any(1)
    cur = np.zeros(n, dtype=np.int32)
    best = np.zeros(n, dtype=np.int32)
    for j in range(mask.shape[1]):
        cur = np.where(mask[:, j], cur + 1, 0)
        best = np.maximum(best, cur)
    best[~anchor] = 0
    return best


def _longest_runs(mask: np.ndarray) -> np.ndarray:
    """mask: (n_angle, n_radius) bool -> 每个角度最长的连续 True 长度"""
    n_angle, n_r = mask.shape
    runs = np.zeros(n_angle, dtype=np.int32)
    cur = np.zeros(n_angle, dtype=np.int32)
    for j in range(n_r):
        cur = np.where(mask[:, j], cur + 1, 0)
        runs = np.maximum(runs, cur)
    return runs


def detect_needle(gray: np.ndarray, center, radius: float,
                  dark_thresh: int = 100,
                  r_min_ratio: float = 0.06, r_max_ratio: float = 0.95,
                  n_angle: int = 3600, binary: bool = False):
    """返回 {'angle': 角度(度, 0=右, 顺时针), 'length': 长度(px), 'profile': 长度剖面}

    binary=True 时输入应按视为 0/255 的前景掩码（见 dial.ink_mask）。
    """
    polar, rr = polar_samples(gray, center, r_min_ratio * radius,
                              r_max_ratio * radius, n_angle, 240)
    dark = (polar > 127) if binary else (polar < dark_thresh)
    runs = _anchored_runs(dark)
    if runs.max() < 0.2 * dark.shape[1]:
        # 指针没接到圆心（被亮色轴帽挡住等）时退回"最长暗段"
        runs = _longest_runs(dark)
    lens = runs / dark.shape[1] * (rr[-1] - rr[0])
    smooth = np.convolve(np.r_[lens[-9:], lens, lens[:9]], np.ones(9) / 9, "same")[9:-9]

    k = int(np.argmax(smooth))
    # 抛物线插值细化峰值
    y0, y1, y2 = smooth[(k - 1) % n_angle], smooth[k], smooth[(k + 1) % n_angle]
    denom = (y0 - 2 * y1 + y2)
    delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
    delta = float(np.clip(delta, -1, 1))
    angle = (k + delta) * 360.0 / n_angle

    # 用锥形窗口内的暗像素做一遍加权角度重心，进一步稳定
    win = 2.5
    idx = np.arange(n_angle)
    d = np.abs((idx * 360.0 / n_angle - angle + 180) % 360 - 180)
    sel = d < win
    w = np.where(sel, np.maximum(lens - 0.25 * lens.max(), 0), 0)
    if w.sum() > 0:
        ang_all = idx * 360.0 / n_angle
        ang_sel = ang_all[sel]
        # 避免 0/360 环绕：以 angle 为基准展开
        rel = (ang_sel - angle + 180) % 360 - 180
        angle = (angle + float((rel * w[sel]).sum() / w[sel].sum())) % 360
    return {"angle": angle, "length": float(lens[k]), "profile": lens}


def needle_mask(gray: np.ndarray, center, radius: float, angle_deg: float,
                dark_thresh: int = 100, half_width_deg: float = 1.6,
                r_min_ratio: float = 0.12):
    """返回指针像素掩码（用于可视化/精修）。"""
    h, w = gray.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = center
    rad = np.hypot(xx - cx, yy - cy)
    ang = (np.degrees(np.arctan2(yy - cy, xx - cx))) % 360
    d = np.abs((ang - angle_deg + 180) % 360 - 180)
    return (gray < dark_thresh) & (d < half_width_deg) & (rad > r_min_ratio * radius) & (rad < radius)
