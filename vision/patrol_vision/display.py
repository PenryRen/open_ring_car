"""Readable output and same-frame overlays; independent of ROS."""
from pathlib import Path
from functools import lru_cache


def summary_text(result):
    people, plates = result['people'], result['plates']
    light = {'red':'红灯','yellow':'黄灯','green':'绿灯',None:'未知'}.get(result['traffic_light'],'未知')
    numbers = '、'.join(plates['plate_numbers']) or '无'
    tasks = result.get('inference_tasks', ('people','plates','traffic_light'))
    person_text = f"人员总数={people['total']}，社区人员={people['community']}，非社区人员={people['non_community']}" if 'people' in tasks else '人物识别：未执行'
    plate_text = f"车牌数量={plates['total']}，号码={numbers}" if 'plates' in tasks else '车牌识别：未执行'
    light_text = f'信号={light}' if 'traffic_light' in tasks else '信号识别：未执行'
    return f'{person_text} | {plate_text} | {light_text}'


@lru_cache(maxsize=1)
def font():
    from PIL import ImageFont
    paths = ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
             '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc']
    for path in paths:
        if Path(path).is_file():
            return ImageFont.truetype(path, 19)
    return ImageFont.load_default()


def annotate(image, result, detections):
    import numpy as np
    from PIL import Image, ImageDraw
    canvas = Image.fromarray(image[:,:,::-1])
    draw = ImageDraw.Draw(canvas)
    colors = {'person':'#4de396','traffic_light':'#ffd166','license_plate':'#68c8ff'}
    placed_labels = []
    for detection in detections:
        if detection.category == 'person' and detection.confidence < 0.60:
            continue
        x1,y1,x2,y2 = detection.bbox
        color = colors[detection.category]
        draw.rectangle((x1,y1,x2,y2), outline=color, width=2)
        text = f'{detection.label} {detection.confidence:.1%}'
        bounds = draw.textbbox((0,0),text,font=font(),stroke_width=1)
        width,height = bounds[2]-bounds[0],bounds[3]-bounds[1]
        left = min(max(0,x1),max(0,canvas.width-width-2))
        candidates = [y1-height-4, y2+4]
        candidates.extend(y1-height-4-offset for offset in range(height+4,canvas.height,height+4))
        candidates.extend(y2+4+offset for offset in range(height+4,canvas.height,height+4))
        top = max(0,min(y1-height-4,canvas.height-height-2))
        for candidate in candidates:
            if candidate < 0 or candidate+height > canvas.height-2:
                continue
            rectangle = (left,candidate,left+width,candidate+height)
            if all(rectangle[2]+3 <= old[0] or old[2]+3 <= rectangle[0]
                   or rectangle[3]+3 <= old[1] or old[3]+3 <= rectangle[1]
                   for old in placed_labels):
                top = candidate
                break
        placed_labels.append((left,top,left+width,top+height))
        draw.text((left-bounds[0],top-bounds[1]),text,fill=color,font=font(),stroke_width=1,stroke_fill='black')
    # 扩展站点：四桶 / 卡片 / 仪表读数（仅在该站点选中对应任务时出现）
    bins = (result.get('garbage') or {}).get('bins') or []
    for item in bins:
        x, y, w, h = item['bbox']
        color = '#ffd166' if item['state'] == '开盖' else '#4de396'
        draw.rectangle((x, y, x + w, y + h), outline=color, width=3)
        draw.text((x + 4, y + 4), f"{item['category']}·{item['state']}",
                  fill=color, font=font(), stroke_width=2, stroke_fill='black')
    for card in (result.get('garbage') or {}).get('cards') or []:
        x, y, w, h = card['bbox']
        color = '#68c8ff' if card.get('correct') is True else '#ff6b6b'
        draw.rectangle((x, y, x + w, y + h), outline=color, width=2)
        draw.text((x + 4, y + 4), card.get('item_cn') or '未识别',
                  fill=color, font=font(), stroke_width=2, stroke_fill='black')
    gauge = result.get('gauge') or {}
    if gauge.get('status') == 'ok':
        text = f"读数 {gauge['value']:.1f} {gauge['unit']}"
        if 'humidity_value' in gauge:
            text += f"  湿度 {gauge['humidity_value']:.0f} {gauge.get('humidity_unit', '%RH')}"
        draw.text((8, 8), text, fill='#ffd166', font=font(),
                  stroke_width=2, stroke_fill='black')
    # 火灾 / 单车倒伏：bbox 是 xyxy
    hazard_colors = {'fire': '#ff5c33', 'bike_fallen': '#ff6b6b', 'motorcycle': '#4de396'}
    for key in ('fire', 'bike'):
        for item in (result.get(key) or {}).get('detections') or []:
            x1, y1, x2, y2 = item['bbox']
            color = hazard_colors.get(item['label'], '#ffd166')
            draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
            draw.text((x1 + 4, y1 + 4), f"{item['label_cn']} {item['score']:.0%}",
                      fill=color, font=font(), stroke_width=2, stroke_fill='black')
    return np.asarray(canvas)[:,:,::-1].copy()
