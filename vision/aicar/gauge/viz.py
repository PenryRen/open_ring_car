"""可视化：在表盘上标出表盘、刻度、指针与读数，并输出数据面板。"""
from __future__ import annotations

import os

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/home/mint/.local/share/fonts/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/home/mint/.local/share/fonts/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]

C_YELLOW = (255, 210, 40)
C_CYAN = (0, 225, 255)
C_RED = (255, 60, 60)
C_GREEN = (60, 220, 120)
C_MAGENTA = (255, 90, 220)
C_ORANGE = (255, 150, 40)
C_WHITE = (255, 255, 255)
C_INK = (25, 28, 33)


def _font(size: int):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _pt(center, r, ang_deg):
    t = np.deg2rad(ang_deg)
    return (center[0] + r * np.cos(t), center[1] + r * np.sin(t))


def _badge(draw, xy, txt, size, fg, bg=(255, 255, 255, 240),
           anchor="mb", pad=(12, 6), border=None):
    """带白底的文本框，保证在照片上清晰可读。"""
    font = _font(size)
    bbox = draw.textbbox((0, 0), txt, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = xy
    if anchor == "mm":
        x0, y0 = x - tw / 2 - pad[0], y - th / 2 - pad[1]
    else:
        x0, y0 = x - tw / 2 - pad[0], y - th - 2 * pad[1]
    draw.rounded_rectangle([x0, y0, x0 + tw + 2 * pad[0], y0 + th + 2 * pad[1]],
                           radius=8, fill=bg, outline=border or fg, width=2)
    draw.text((x, y0 + pad[1] - bbox[1]), txt, font=font, fill=fg, anchor="ma")


def _fmt(v):
    if abs(v) < 0.05:
        v = 0.0
    return f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"


def annotate(img_bgr: np.ndarray, res: dict, panel_width: int = 430):
    """返回标注后的 BGR 图像（右侧附带数据面板）。"""
    rgb = img_bgr[:, :, ::-1].copy()
    pil = Image.fromarray(rgb).convert("RGB")
    h, w = rgb.shape[:2]

    center = tuple(res["dial"]["center"])
    R = res["dial"]["radius"]
    needle_angle = res["needle"]["angle"]
    band = res.get("tick_band", (0.74, 0.86))
    smap = res.get("scale_map")

    # ---------- 量程扫过的弧（半透明，压在刻度带上，不遮挡原图细节） ----------
    if smap is not None:
        overlay = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        a0 = smap.a0
        a1 = a0 + (needle_angle - a0) % 360.0
        rc = 0.5 * (band[0] + band[1]) * R
        od.arc([center[0] - rc, center[1] - rc, center[0] + rc, center[1] + rc],
               start=a0, end=a1, fill=C_ORANGE + (140,), width=int(0.05 * R))
        pil = Image.alpha_composite(pil.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(pil)

    # ---------- 表盘外圈 / 圆心十字 ----------
    draw.ellipse([center[0] - R, center[1] - R, center[0] + R, center[1] + R],
                 outline=C_YELLOW, width=4)
    draw.line([(center[0] - 16, center[1]), (center[0] + 16, center[1])],
              fill=C_RED, width=2)
    draw.line([(center[0], center[1] - 16), (center[0], center[1] + 16)],
              fill=C_RED, width=2)

    # ---------- 刻度 ----------
    for ang, _, is_major in res.get("ticks", []):
        r0 = band[0] * R - (0.022 * R if is_major else 0)
        r1 = band[1] * R
        draw.line([_pt(center, r0, ang), _pt(center, r1, ang)],
                  fill=C_YELLOW if is_major else C_CYAN,
                  width=5 if is_major else 2)

    # ---------- 指针 ----------
    tip_r = min(max(res["needle"]["length"], 0.25 * R), 0.95 * R)
    tip = _pt(center, tip_r, needle_angle)
    tail = _pt(center, -0.05 * R, needle_angle)
    draw.line([tail, tip], fill=C_RED, width=9)
    draw.line([tail, tip], fill=(255, 255, 255), width=3)
    for k in range(2, 26):
        r_a = tip_r + k * 0.008 * R
        r_b = r_a + 0.005 * R
        if r_b > 0.99 * R:
            break
        draw.line([_pt(center, r_a, needle_angle), _pt(center, r_b, needle_angle)],
                  fill=C_RED, width=3)
    draw.ellipse([center[0] - 9, center[1] - 9, center[0] + 9, center[1] + 9],
                 fill=C_RED, outline=C_WHITE, width=2)

    mid = _pt(center, 0.30 * R, needle_angle)
    perp = np.deg2rad(needle_angle + 90)
    _badge(draw, (mid[0] + 0.14 * R * np.cos(perp),
                  mid[1] + 0.14 * R * np.sin(perp)),
           f"指针 {needle_angle:.1f}°", 19, C_RED)

    # ---------- 刻度数字框 ----------
    for lab in res.get("labels", []):
        x, y, bw, bh = lab["bbox"]
        draw.rectangle([x, y, x + bw, y + bh], outline=C_GREEN, width=2)

    # ---------- 读数 ----------
    reading = res["reading"]
    anchor_pt = _pt(center, band[1] * R + 0.025 * R, needle_angle)
    draw.line([tip, anchor_pt], fill=C_MAGENTA, width=2)
    draw.ellipse([anchor_pt[0] - 11, anchor_pt[1] - 11,
                  anchor_pt[0] + 11, anchor_pt[1] + 11],
                 outline=C_MAGENTA, width=4)
    _badge(draw, (anchor_pt[0], anchor_pt[1] - 18),
           f"{reading['value']:.1f} {res.get('unit', '')}".strip(), 34,
           (190, 20, 150), border=C_MAGENTA)

    # ---------- 湿度子表盘读数（双针温湿度计）----------
    hum = res.get("humidity")
    if hum:
        hp = hum["center"]
        hr = hum.get("radius", 0) * 0.82
        if hr > 4:      # 刻度弧
            draw.ellipse([hp[0] - hr, hp[1] - hr, hp[0] + hr, hp[1] + hr],
                         outline=C_CYAN, width=2)
        ha = math.radians(hum["needle_angle"])
        hl = max(hum.get("needle_length", 0.7 * hr), 0.45 * hr)
        tip = (hp[0] + hl * math.cos(ha), hp[1] + hl * math.sin(ha))
        draw.line([hp, tip], fill=C_CYAN, width=3)
        draw.ellipse([hp[0] - 8, hp[1] - 8, hp[0] + 8, hp[1] + 8],
                     outline=C_CYAN, width=3)
        _badge(draw, (hp[0], hp[1] - 22), f"湿度 {hum['value']:.0f} %RH", 24,
               (10, 120, 150), border=C_CYAN)

    # ---------- 右侧面板 ----------
    if panel_width <= 0:
        return np.array(pil)[:, :, ::-1]
    panel = Image.new("RGB", (panel_width, h), (18, 20, 24))
    pd = ImageDraw.Draw(panel)
    y = 24
    pd.text((26, y), "表盘读数识别", font=_font(30), fill=C_WHITE); y += 46
    sub = ("PaddleDetection PP-OCRv3 + 面板透视校正 + 弧刻度标定"
           if res.get("shape") == "panel"
           else "PaddleDetection PP-OCRv3 + 极坐标几何测量")
    pd.text((26, y), sub, font=_font(14), fill=(150, 158, 170)); y += 40

    pd.text((26, y), f"{reading['value']:.1f} {res.get('unit', '')}".strip(),
            font=_font(62), fill=C_YELLOW); y += 84
    if smap is not None:
        pd.text((26, y), f"量程 {_fmt(smap.value_min)} ~ {_fmt(smap.value_max)}"
                         f"　小格 {res.get('minor_step', 1):g}",
                font=_font(17), fill=(150, 210, 160)); y += 28
        pd.text((26, y), f"线性拟合残差 ≤ {smap.residual_max:.2f}（满量程 "
                         f"{smap.value_max - smap.value_min:.0f}）",
                font=_font(16), fill=(150, 160, 172)); y += 26
    if hum:
        pd.text((26, y), f"湿度 {hum['value']:.0f} %RH（子表盘指针 "
                         f"{hum['needle_angle']:.0f}°）",
                font=_font(19), fill=(120, 220, 240)); y += 30
    pd.text((26, y), f"指针角度 {needle_angle:.2f}°（0°=3 点钟，顺时针）",
            font=_font(16), fill=(200, 206, 216)); y += 24
    pd.text((26, y), f"指针长度 {res['needle']['length']:.0f} px "
                     f"({res['needle']['length'] / R:.2f}R)",
            font=_font(16), fill=(200, 206, 216)); y += 24
    pd.text((26, y), f"表盘圆心 ({center[0]:.0f}, {center[1]:.0f})　半径 {R:.0f} px",
            font=_font(16), fill=(200, 206, 216)); y += 24
    if res.get("shape") == "panel":
        pd.text((26, y), f"刻度弧半径 {R:.0f} px　数字锚点 {res.get('n_major', 0)} 个",
                font=_font(16), fill=(200, 206, 216))
    else:
        pd.text((26, y), f"刻度带 {band[0]:.2f}~{band[1]:.2f}R　主刻度 "
                         f"{res.get('n_major', 0)} / 次刻度 {res.get('n_minor', 0)}",
                font=_font(16), fill=(200, 206, 216))
    y += 30
    pd.line([(26, y), (panel_width - 26, y)], fill=(60, 68, 80), width=1); y += 16

    pd.text((26, y), "OCR 刻度值（内网 PP-OCRv3）", font=_font(18), fill=C_GREEN)
    y += 28
    for lab in res.get("labels", []):
        txt = f"θ={lab['tick_angle']:6.1f}°  {_fmt(lab.get('value', 0)):>4s}"
        if lab.get("ocr_text"):
            txt += f"  OCR:{lab['ocr_text']} ({lab.get('ocr_score') or 0:.2f})"
        pd.text((34, y), txt, font=_font(15), fill=(196, 202, 212))
        y += 24
        if y > h - 120:
            break
    y = max(y + 12, h - 96)
    pd.line([(26, y), (panel_width - 26, y)], fill=(60, 68, 80), width=1); y += 14
    el = res.get("elapsed_ms", {})
    pd.text((26, y), f"耗时 {el.get('total', 0):.0f} ms（OCR {el.get('ocr', 0):.0f} ms）",
            font=_font(15), fill=(140, 148, 160)); y += 22
    pd.text((26, y), os.path.basename(res.get("image", "")), font=_font(13),
            fill=(120, 128, 140))

    out = Image.new("RGB", (w + panel_width, h), (18, 20, 24))
    out.paste(pil, (0, 0))
    out.paste(panel, (w, 0))
    return np.array(out)[:, :, ::-1]


def save_steps(img_bgr, res, path):
    """输出四联过程图：表盘定位 / 指针剖面 / 刻度展开 + 刻度检测 / 最终标注。"""
    import cv2
    import numpy as np2

    h, w = img_bgr.shape[:2]
    a = img_bgr.copy()
    c = tuple(res["dial"]["center"])
    R = res["dial"]["radius"]
    cv2.circle(a, (int(c[0]), int(c[1])), int(R), (0, 255, 255), 4)
    cv2.drawMarker(a, (int(c[0]), int(c[1])), (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
    cv2.putText(a, "1) dial detection", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (0, 255, 255), 3)

    # 2) 指针剖面
    b = np2.zeros((h, 900, 3), np2.uint8)
    prof = res["needle"].get("profile")
    if prof is not None:
        p = prof / (prof.max() + 1e-9)
        pts = np2.array([[int(i * 860 / len(p)) + 20,
                          int(h - 70 - v * (h - 190))]
                         for i, v in enumerate(p)], np2.int32)
        cv2.polylines(b, [pts], False, (0, 255, 0), 2)
        for deg in range(0, 360, 90):
            x = int(deg / 360 * 860) + 20
            cv2.line(b, (x, h - 70), (x, h - 40), (120, 120, 120), 2)
            cv2.putText(b, str(deg), (x - 14, h - 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (150, 150, 150), 1)
        xa = int((res["needle"]["angle"] % 360) / 360 * 860) + 20
        cv2.line(b, (xa, 60), (xa, h - 70), (0, 0, 255), 2)
        cv2.putText(b, "2) needle radial dark-run profile", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(b, f"{res['needle']['angle']:.1f} deg", (xa - 90, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # 3) 刻度带极坐标展开 + 检测结果
    from .dial import polar_unwrap
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    band = res.get("tick_band", (0.74, 0.86))
    pol = polar_unwrap(gray, c, band[0] * R, band[1] * R, 720, 120)
    pol = cv2.cvtColor(cv2.resize(pol, (860, 700)), cv2.COLOR_GRAY2BGR)
    cc = np2.zeros((h, 900, 3), np2.uint8)
    cc[60:760, 20:880] = pol
    for ang, _, is_major in res.get("ticks", []):
        y = int(60 + ang / 360 * 700)
        cv2.line(cc, (20, y), (880, y),
                 (0, 220, 255) if is_major else (120, 90, 0), 1)
    for lab in res.get("labels", []):
        y = int(60 + lab["tick_angle"] / 360 * 700)
        txt = lab.get("ocr_text") or (
            f"{lab['value']:.0f}" if lab.get("value") is not None else "")
        cv2.putText(cc, str(txt), (884, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 120), 1)
    cv2.putText(cc, "3) tick band unwrap (rows=angle, cols=radius)", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    cv2.putText(cc, "cyan=major  blue=minor", (20, 800),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    d = annotate(img_bgr, res, panel_width=0)
    d = cv2.resize(d, (int(d.shape[1] * h / d.shape[0]), h))
    cv2.putText(d, "4) final reading", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (0, 255, 255), 3)
    top = np2.hstack([a, b])
    bot = np2.hstack([cc, d])
    bot = cv2.resize(bot, (top.shape[1],
                           int(bot.shape[0] * top.shape[1] / bot.shape[1])))
    cv2.imwrite(path, np2.vstack([top, bot]))
    return path
