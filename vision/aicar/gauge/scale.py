"""刻度环检测、刻度数字定位与"角度 -> 读数"映射。

思路
----
1. 在表盘极坐标上沿半径搜索"刻度带"：该半径带里出现大量等间隔的短径向暗条。
2. 用暗条的径向长度区分主刻度（长，对应标注数字）与次刻度（短）。
3. 主刻度所在角度即数字中心角度；数字本身的位置再用连通域精确定位，
   交给 OCR 识别出数值（负号不可靠，用"顺时针递增 + 等差"规则重建）。
4. 得到若干 (角度, 数值) 锚点后，指针角度即可分段线性插值出读数。
"""
from __future__ import annotations

import re

import cv2
import numpy as np

from .dial import circular_smooth, find_peaks_circular, regular_chain, wrap_deg


def _angular_profile(gray, center, r0, r1, n_angle=1440, n_radius=160,
                     binary=False):
    cx, cy = center
    th = np.deg2rad(np.arange(n_angle) * 360.0 / n_angle)
    rr = np.linspace(r0, r1, n_radius)
    X = cx + np.outer(np.cos(th), rr)
    Y = cy + np.outer(np.sin(th), rr)
    p = cv2.remap(gray, X.astype(np.float32), Y.astype(np.float32),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    dark = ((p > 127) if binary else (p < 105)).sum(1) / float(n_radius)
    return circular_smooth(dark, 3), n_angle


def refine_band(mask, center, radius, tick_angles, r_lo: float = 0.62,
                r_hi: float = 0.999, n_radius: int = 240, half_width: float = 0.4):
    """用"刻度角度处 vs 刻度间角度处"的墨水差异，精修刻度带的半径范围。

    只看某个半径上是否"有很多角度被墨水覆盖"会把彩色色带误当成刻度；
    改成比较刻度角度与刻度间隙角度的覆盖率差值：只有真正的刻度线才会出现
    "刻度角度全黑、间隔角度全白"的径向区间。
    """
    if not tick_angles:
        return None
    cx, cy = center
    ta = np.array(sorted(tick_angles), dtype=np.float64)
    gaps = (ta + np.roll(ta, -1)) / 2.0
    gaps = np.where(np.roll(ta, -1) < ta, (ta + np.roll(ta, -1) + 360) / 2.0, gaps) % 360

    def cov(angles):
        th = np.deg2rad(angles)
        rr = np.linspace(r_lo, r_hi, n_radius) * radius
        acc = np.zeros(n_radius, dtype=np.float32)
        for dt in (-half_width, 0.0, half_width):
            X = cx + np.outer(np.cos(th + np.deg2rad(dt)), rr)
            Y = cy + np.outer(np.sin(th + np.deg2rad(dt)), rr)
            p = cv2.remap(mask, X.astype(np.float32), Y.astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            acc += (p > 127).mean(axis=0)
        return acc / 3.0

    diff = cov(ta) - cov(gaps)
    if diff.max() <= 0.05:
        return None
    idx = np.where(diff > 0.5 * diff.max())[0]
    if len(idx) < 6:
        return None
    splits = np.split(idx, np.where(np.diff(idx) > 4)[0] + 1)
    seg = max(splits, key=len)
    if len(seg) < 6:
        return None
    rr_ratio = np.linspace(r_lo, r_hi, n_radius)
    return float(rr_ratio[seg[0]]), float(rr_ratio[seg[-1]])


def _split_by_periodicity(ticks, min_major: int = 5, min_inlier_frac: float = 0.75):
    """把刻度按径向长度分成主/次两类，判据是"主刻度必须等间隔"。

    ticks: [(angle, radial_length)]，返回 (majors, minors) 或 (None, ticks)。
    长度阈值逐个尝试，取"主刻度间隔变异系数最小"的那一档，这样能自动剔除
    指针、中文字符等偶然的长暗条。
    """
    ordered = sorted(ticks, key=lambda t: -t[1])
    all_mean = float(np.mean([h for _, h in ticks]))
    cands = []
    for i in range(min_major - 1, min(len(ordered) - 2, 50)):
        thr = 0.5 * (ordered[i - 1][1] + ordered[i][1])
        maj = [(a, h) for a, h in ticks if h >= thr]
        if len(maj) < min_major:
            continue
        # 主刻度必须"明显比一般刻度长"，否则说明阈值已放到次刻度上
        ratio = float(np.mean([h for _, h in maj]) / (all_mean + 1e-9))
        if ratio < 1.35:
            continue
        arr = np.array(sorted(a for a, _ in maj), dtype=np.float64)
        d = np.diff(np.r_[arr, arr[0] + 360.0])
        med = float(np.median(d))
        inl = np.abs(d - med) < 0.25 * med
        if inl.mean() < min_inlier_frac:
            continue
        cv = float(np.std(d[inl]) / (np.mean(d[inl]) + 1e-9))
        cands.append((len(maj), cv, thr))
    if not cands:
        return None, ticks
    # 在"长度显著 + 间隔规整"的候选里取刻度最多的那个（子集必然更规则，不能只看 cv）
    ok = [c for c in cands if c[1] < 0.08]
    n_sel, _, thr = max(ok, key=lambda c: (c[0], -c[1])) if ok else min(
        cands, key=lambda c: c[1])
    majors = [t for t in ticks if t[1] >= thr]
    minors = [t for t in ticks if t[1] < thr]
    return sorted(majors), sorted(minors)


def detect_tick_ring(gray: np.ndarray, center, radius: float,
                     needle_angle: float | None = None,
                     r_min: float = 0.70, r_max: float = 0.94,
                     band: float = 0.13, n_angle: int = 1440,
                     binary: bool = False):
    """自动定位刻度带并检测刻度线，返回刻度及主/次刻度划分。

    binary=True 时 gray 应传入 0/255 的前景墨迹掩码（见 dial.ink_mask）。
    """
    cands = []
    for lo in (r_min, 0.45):
      for r0 in np.arange(lo, r_max - band + 1e-6, 0.015):
        prof, na = _angular_profile(gray, center, r0 * radius,
                                    (r0 + band) * radius, n_angle,
                                    binary=binary)
        peaks = find_peaks_circular(prof, min_dist=8, rel_thresh=0.25)
        ticks = []
        for k in peaks:
            a = float(k * 360.0 / na)
            if needle_angle is not None and abs(wrap_deg(a - needle_angle)) < 2.5:
                continue  # 指针本身也是一条很长的暗条，先排除
            ticks.append((a, float(prof[k])))
        if len(ticks) < 12:
            continue
        majors, minors = _split_by_periodicity(ticks)
        if majors is None or len(majors) < 5:
            continue
        # 只保留间隔最规整的那段连续链，扔掉零星的伪主刻度
        chain = regular_chain([a for a, _ in majors])
        if len(chain) < 5:
            continue
        keep = set(round(x, 4) for x in chain)
        kept = [(a, h) for a, h in majors if round(a, 4) in keep]
        # 对比度：主刻度平均长度 / 全部刻度平均长度。越大说明主次分得越开
        all_mean = float(np.mean([h for _, h in ticks])) + 1e-9
        ratio = float(np.mean([h for _, h in kept]) / all_mean)
        cands.append((len(chain), ratio, r0, prof, ticks, kept, minors, na))
      if cands:
          break
    if not cands:
        raise RuntimeError("未找到刻度带")
    # 主/次对比度最高者优先，同时偏爱刻度更密（更靠内侧）的带，避免贴到边框上
    sel = max(cands, key=lambda c: c[1] + 0.004 * len(c[3]))
    _, _, r0, prof, ticks, majors, minors, na = sel
    band_ref = refine_band(gray, center, radius, [a for a, _ in ticks])
    if band_ref is not None and len(ticks) > 0:
        band = band_ref
    else:
        band = (r0, r0 + band)
    return {"ticks": ticks, "majors": majors, "minors": minors,
            "band": band, "profile": prof, "n_angle": na}


def order_major_angles(angles):
    """把主刻度按顺时针排序，并从量程缺口处（最大间隔后）开始。"""
    a = sorted(float(x) % 360.0 for x in angles)
    if len(a) < 2:
        return a
    d = np.diff(np.r_[a, a[0] + 360.0])
    k = int(np.argmax(d))          # 缺口在第 k 个与第 k+1 个之间
    return a[k + 1:] + a[:k + 1]


def detect_number_labels(gray: np.ndarray, hsv: np.ndarray, center, radius: float,
                         major_angles, needle_angle: float,
                         r_lo: float = 0.45, r_hi: float = 0.75,
                         max_offset_deg: float = 9.0):
    """在刻度内侧的圆环里找"数字块"，并按角度分组，吸附到最近的主刻度。"""
    h, w = gray.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = center
    rad = np.hypot(xx - cx, yy - cy)
    ang = (np.degrees(np.arctan2(yy - cy, xx - cx))) % 360

    # 去掉指针方向的细条，避免数字被指针"粘"在一起
    d_needle = np.abs((ang - needle_angle + 180) % 360 - 180)
    m = ((gray < 110) & (hsv[:, :, 1] < 90) &
         (rad > r_lo * radius) & (rad < r_hi * radius) & (d_needle > 1.8))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)

    comps = []
    for i in range(1, n):
        x, y, wd, ht, area = stats[i]
        if area < 90 or not (0.055 * radius < ht < 0.16 * radius):
            continue  # 高度太小的是内圈湿度数字，太大的是色带/文字块
        gx, gy = cents[i]
        a = float(np.degrees(np.arctan2(gy - cy, gx - cx)) % 360)
        comps.append({"box": (int(x), int(y), int(wd), int(ht)), "angle": a,
                      "center": (float(gx), float(gy)), "area": int(area)})
    if not comps:
        return []
    if not major_angles:
        # 主刻度不可靠（刻度长短对比不明显、或小图）时的兜底：纯数字驱动
        return _labels_from_components(comps, (cx, cy))

    # 直接把每个数字块吸到最近的主刻度再按主刻度归并 —— 比"角度差 < 6°"稳，
    # 不会把相邻的两个数字（如 10 与 20）粘成一组。
    buckets = {}
    for c in comps:
        diffs = [abs(wrap_deg(c["angle"] - ma)) for ma in major_angles]
        j = int(np.argmin(diffs))
        if diffs[j] <= max_offset_deg:
            buckets.setdefault(j, []).append(c)

    labels = []
    for j in sorted(buckets):
        g = buckets[j]
        # 剔除与同组数字高度差异过大的块（例如一旁的 "℃" 符号）
        med_h = float(np.median([c["box"][3] for c in g]))
        g2 = [c for c in g if abs(c["box"][3] - med_h) <= 0.25 * med_h]
        g = g2 or g
        x0 = min(c["box"][0] for c in g)
        y0 = min(c["box"][1] for c in g)
        x1 = max(c["box"][0] + c["box"][2] for c in g)
        y1 = max(c["box"][1] + c["box"][3] for c in g)
        gx = float(np.mean([c["center"][0] for c in g]))
        gy = float(np.mean([c["center"][1] for c in g]))
        a = float(np.degrees(np.arctan2(gy - cy, gx - cx)) % 360)
        labels.append({"angle": a, "bbox": (x0, y0, x1 - x0, y1 - y0),
                       "tick_angle": float(major_angles[j]),
                       "major_index": j,
                       "offset": float(abs(wrap_deg(a - major_angles[j])))})
    labels.sort(key=lambda l: l["major_index"])
    return labels


def _labels_from_components(comps, center):
    """无主刻度可依赖时：按 bbox 邻近并组，再用"等间隔链"滤掉伪数字块。"""
    cx, cy = center

    def union_box(g):
        return (min(c["box"][0] for c in g), min(c["box"][1] for c in g),
                max(c["box"][0] + c["box"][2] for c in g),
                max(c["box"][1] + c["box"][3] for c in g))

    groups = []
    for c in sorted(comps, key=lambda c: c["box"][0]):
        x, y, wd, ht = c["box"]
        placed = False
        for g in groups:
            x0, y0, x1, y1 = union_box(g)
            bh = max(x["box"][3] for x in g)
            if (x <= x1 + 0.95 * bh and x + wd >= x0 - 0.95 * bh and
                    y <= y1 + 0.35 * bh and y + ht >= y0 - 0.35 * bh):
                g.append(c)
                placed = True
                break
        if not placed:
            groups.append([c])

    items = []
    for g in groups:
        x0, y0, x1, y1 = union_box(g)
        gx = float(np.mean([c["center"][0] for c in g]))
        gy = float(np.mean([c["center"][1] for c in g]))
        a = float(np.degrees(np.arctan2(gy - cy, gx - cx)) % 360)
        items.append({"angle": a, "bbox": (x0, y0, x1 - x0, y1 - y0),
                      "center": (gx, gy)})
    if not items:
        return []

    # 组数不多时（一块表盘上通常就 5~20 个数字）不做"等间隔链"筛选，
    # 因为水平排版的两位数会让角度间隔不完全均匀；交给后续 OCR + 稳健拟合去剔异常。
    chain = (regular_chain([it["angle"] for it in items], tol=0.2, min_len=4)
             if len(items) > 20 else [])
    if len(chain) >= 4:
        keep = [it for it in items
                if any(abs(wrap_deg(it["angle"] - a)) < 1.5 for a in chain)]
        if len(keep) >= 4:
            items = keep

    # 从最大缺口后开始排序，使 index 0 对应量程最小端
    items.sort(key=lambda it: it["angle"])
    angs = np.array([it["angle"] for it in items])
    d = np.diff(np.r_[angs, angs[0] + 360.0])
    k = int(np.argmax(d))
    items = items[k + 1:] + items[:k + 1]
    for i, it in enumerate(items):
        it["tick_angle"] = float(it["angle"])
        it["major_index"] = i
        it["offset"] = 0.0
    return items


def rebuild_values(ocr_values, extra_step=None):
    """由 OCR 原始数字重建"顺时针递增"的真实数值序列。

    规则：末位（最大）值可信度最高，向前按等步长回推。
    步长优先用 OCR 相邻差的中位数，其次用少数服从多数的间隔。
    """
    n = len(ocr_values)
    if n == 0:
        return []
    if n == 1:
        return [float(ocr_values[0])]
    diffs = [ocr_values[i + 1] - ocr_values[i] for i in range(n - 1)]
    pos = [d for d in diffs if d > 0]
    step = float(np.median(pos)) if pos else (extra_step or 10.0)
    if step <= 0:
        step = extra_step or 10.0
    last = float(ocr_values[-1])
    return [last - step * (n - 1 - i) for i in range(n)]


class ScaleMap:
    """分段线性的 角度 <-> 数值 映射。

    输入要求：angles 从"量程最小端"开始按顺时针排列（见 order_major_angles）。
    """

    def __init__(self, angles, values, name: str = ""):
        a = np.asarray(angles, dtype=np.float64)
        v = np.asarray(values, dtype=np.float64)
        self.a0 = float(a[0])
        rel = (a - self.a0) % 360.0
        if not np.all(np.diff(rel) > 0):
            order = np.argsort(rel)
            rel, v, a = rel[order], v[order], a[order]
        self.rel = rel
        self.values = v
        self.angles = a
        self.name = name
        # 全局线性拟合（用于报告残差）
        k, b = np.polyfit(self.rel, self.values, 1) if len(a) > 1 else (0.0, v[0])
        self.slope, self.intercept = float(k), float(b)
        resid = self.values - (self.slope * self.rel + self.intercept)
        self.residual_max = float(np.max(np.abs(resid))) if len(a) > 1 else 0.0

    @property
    def value_min(self):
        return float(self.values.min())

    @property
    def value_max(self):
        return float(self.values.max())

    @property
    def span_deg(self):
        return float(self.rel[-1])

    def value_at(self, angle: float) -> float:
        r = (angle - self.a0) % 360.0
        v = float(np.interp(r, self.rel, self.values))
        if len(self.rel) < 2:
            return v
        # 端点外用端点两点的斜率线性外推（面板表锚点常常覆盖不到整段弧）
        if r < self.rel[0]:
            k = (self.values[1] - self.values[0]) / (self.rel[1] - self.rel[0])
            return float(v + k * (r - self.rel[0]))
        if r > self.rel[-1]:
            k = (self.values[-1] - self.values[-2]) / (self.rel[-1] - self.rel[-2])
            return float(v + k * (r - self.rel[-1]))
        return v

    def angle_of(self, value: float) -> float:
        return float(self.a0 + np.interp(value, self.values, self.rel)) % 360.0

    def ticks_for(self, minor_step: float):
        """按给定小刻度步长生成刻度角度，用于可视化。"""
        if len(self.values) < 2:
            return []
        out = []
        v = self.value_min
        while v <= self.value_max + 1e-9:
            out.append((self.angle_of(v), float(v)))
            v += minor_step
        return out


def fit_uniform_sequence(ocr_pairs, n):
    """ocr_pairs: [(x, value)]，x = n-1-j（0 表示最右/最大值端）。

    模型：value = v0 - step * x。只用相邻差的绝对值估计 step（负号会丢），
    再用中位数定 v0，最后迭代剔除离群点做最小二乘精修。
    """
    pairs = sorted(ocr_pairs, key=lambda p: p[0])
    diffs = []
    for (x0, v0), (x1, v1) in zip(pairs, pairs[1:]):
        d = abs(v1 - v0) / max(x1 - x0, 1)
        if d > 0:
            diffs.append(d)
    step = float(np.median(diffs)) if diffs else 10.0
    resid = float("nan")
    for _ in range(5):
        est = np.array([v + step * x for x, v in pairs], dtype=np.float64)
        # 取支持度最高的"众数簇"作为最大值端的估计（负号丢失会产生一批偏高的外推值）
        tol = max(0.5 * step, 0.5)
        best_grp = max(((abs(est - e) <= tol).sum() for e in est))
        cands = [float(np.mean(est[abs(est - e) <= tol]))
                 for e in est if (abs(est - e) <= tol).sum() == best_grp]
        v_top = float(np.median(cands))
        inl = np.abs(est - v_top) <= tol
        if inl.sum() < 2:
            break
        xs = np.array([pairs[i][0] for i in range(len(pairs)) if inl[i]], float)
        ys = np.array([pairs[i][1] for i in range(len(pairs)) if inl[i]], float)
        A = np.c_[-xs, np.ones(len(xs))]
        (s, b), *_ = np.linalg.lstsq(A, ys, rcond=None)
        if not np.isfinite(s) or s <= 0:
            break
        step, v_top = float(s), float(b)
        resid = float(np.max(np.abs(ys - (v_top - step * xs))))
    values = [v_top - step * (n - 1 - j) for j in range(n)]
    return values, step, resid


def _ocr_labels(img_bgr, client, labels, radius):
    """对每个数字块做 OCR；多试几档裁剪余量，取置信度最高的那次。

    数字框常常把负号或多位数的末位截掉（"−20" 被读成 "7"），
    适当外扩后重试能显著提升召回。
    """
    for lab in labels:
        x, y, bw, bh = lab["bbox"]
        base = int(0.01 * radius) + 4
        best = (None, "", 0.0)
        for ratio in (0.2, 0.9):
            pad = base + int(ratio * bh)
            crop = img_bgr[max(0, y - pad):y + bh + pad,
                           max(0, x - pad):x + bw + pad]
            val, txt, score = client.read_number(crop)
            if val is not None:
                cand = (val, txt, score)
                # 同样置信度时优先"位数更多"的读法（更可能是完整数字）
                if (best[0] is None or score > best[2] + 0.03 or
                        (abs(score - best[2]) <= 0.03 and
                         len(str(txt)) > len(str(best[1])))):
                    best = cand
            if best[0] is not None and best[2] >= 0.85:
                break          # 已经足够可信，不再试更大余量
        lab["ocr_value"], lab["ocr_text"], lab["ocr_score"] = best
    return labels


def _labels_from_whole_ocr(client, img_bgr, center, radius, needle_angle):
    """兜底之二：整图 OCR 一次，把每个"纯数字"文本行当作刻度锚点。

    小图/低对比时把数字单独裁出来反而容易读错，但整图识别常常是准的；
    数字行之间的相对位置就足够标定量程了。
    """
    cx, cy = center
    try:
        lines = client.ocr(img_bgr)
    except Exception:
        return []
    items = []
    for l in lines:
        txt = str(l.get("text", "")).replace(" ", "")
        if not re.fullmatch(r"-?\d+(\.\d+)?", txt):
            continue
        box = np.asarray(l["box"], dtype=np.float64)
        gx, gy = float(box[:, 0].mean()), float(box[:, 1].mean())
        r = float(np.hypot(gx - cx, gy - cy) / radius)
        if not (0.30 <= r <= 0.85):
            continue
        a = float(np.degrees(np.arctan2(gy - cy, gx - cx)) % 360)
        if abs(((a - needle_angle + 180) % 360) - 180) < 1.5:
            continue
        val = float(txt)
        items.append({"angle": a, "tick_angle": a,
                      "bbox": (int(box[:, 0].min()), int(box[:, 1].min()),
                               int(np.ptp(box[:, 0])), int(np.ptp(box[:, 1]))),
                      "ocr_value": val, "ocr_text": txt,
                      "ocr_score": float(l["score"]), "value": val})
    if len(items) < 2:
        return []
    chain = regular_chain([it["angle"] for it in items], tol=0.2, min_len=3)
    if len(chain) >= 3:
        kept = [it for it in items
                if any(abs(((it["angle"] - a + 180) % 360) - 180) < 1.5 for a in chain)]
        if len(kept) >= 3:
            items = kept
    items.sort(key=lambda it: it["angle"])
    angs = np.array([it["angle"] for it in items])
    d = np.diff(np.r_[angs, angs[0] + 360.0])
    k = int(np.argmax(d))
    items = items[k + 1:] + items[:k + 1]
    for i, it in enumerate(items):
        it["major_index"] = i
        it["offset"] = 0.0
    return items


def _ransac_anchors(pairs, tol_min: float = 2.0, tol_ratio: float = 0.6):
    """用"读数随角度线性变化"这一先验剔除离群锚点（品牌文字、误读等）。

    pairs: [(angle, value)]；返回保留下来的锚点。
    """
    if len(pairs) < 4:
        return pairs, None
    ang = np.array([a for a, _ in pairs], dtype=np.float64)
    val = np.array([v for _, v in pairs], dtype=np.float64)
    a0 = ang.min()
    rel = (ang - a0) % 360.0
    order = np.argsort(rel)
    rel, val = rel[order], val[order]
    d = np.abs(np.diff(val))
    d = d[d > 1e-9]
    step = float(np.median(d)) if len(d) else 1.0
    tol = max(tol_min, tol_ratio * step)
    best = None
    n = len(rel)
    for i in range(n):
        for j in range(i + 1, n):
            if rel[j] - rel[i] < 2.0:
                continue
            k = (val[j] - val[i]) / (rel[j] - rel[i])
            if k <= 0:
                continue
            b = val[i] - k * rel[i]
            inl = np.abs(val - (k * rel + b)) <= tol
            if best is None or inl.sum() > best[0]:
                best = (int(inl.sum()), inl, order)
    if best is None:
        return pairs, None
    cnt, inl, order = best
    if cnt < max(2, int(0.5 * len(pairs))):
        return pairs, None
    keep_sorted = np.array(pairs, dtype=object)[order][inl]
    keep = [(float(a), float(v)) for a, v in keep_sorted]
    rel_in = rel[inl]
    model = (float(k), float(b), float(rel_in.min()), float(rel_in.max()), a0)
    return keep, model


def _valid_pairs(labels):
    return [(l["major_index"], float(l["ocr_value"])) for l in labels
            if l.get("ocr_value") is not None]
