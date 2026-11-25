"""四分类知识库（上海《生活垃圾分类管理条例》口径）。

CATS 顺序与 YOLO/分类模型类别索引一致，请勿随意调整：
    0 可回收  1 其他  2 厨余  3 有害
"""
from __future__ import annotations

import re

CATS = ["可回收", "其他", "厨余", "有害"]
CAT2ID = {c: i for i, c in enumerate(CATS)}
CAT_EN = {"可回收": "recyclable", "其他": "other", "厨余": "kitchen", "有害": "hazardous"}

# 中文名 -> (类别, 置信度)。置信度 1.0=标准答案；0.6~0.8=常见但各地口径有差异
ZH_MAP = {
    # ---------------- 厨余
    "蘑菇": ("厨余", 1.0), "辣椒": ("厨余", 1.0), "西梅核": ("厨余", 1.0), "桃核": ("厨余", 1.0),
    "西红柿": ("厨余", 1.0), "马铃薯": ("厨余", 1.0), "香蕉皮": ("厨余", 1.0), "玉米": ("厨余", 1.0),
    "大蒜": ("厨余", 1.0), "鱼骨": ("厨余", 1.0), "西瓜皮": ("厨余", 1.0), "番茄酱": ("厨余", 0.8),
    "饼干": ("厨余", 1.0), "面包": ("厨余", 1.0), "橙皮": ("厨余", 1.0), "豌豆皮": ("厨余", 1.0),
    "巧克力": ("厨余", 1.0), "茄子": ("厨余", 1.0), "甘蔗": ("厨余", 1.0), "葱": ("厨余", 1.0),
    "虾壳": ("厨余", 1.0), "苹果": ("厨余", 1.0), "废弃茶叶": ("厨余", 1.0),
    "草莓": ("厨余", 1.0), "菜叶": ("厨余", 1.0), "蛋糕": ("厨余", 1.0), "鸡蛋壳": ("厨余", 1.0),
    "梨": ("厨余", 1.0),
    # ---------------- 可回收
    "废锁头": ("可回收", 1.0), "旧铁锅": ("可回收", 1.0), "旧夹子": ("可回收", 1.0),
    "旧纸袋": ("可回收", 1.0), "旧水槽": ("可回收", 1.0), "香水瓶": ("可回收", 0.7),
    "玻璃壶": ("可回收", 1.0), "玻璃瓶": ("可回收", 1.0), "纸盒": ("可回收", 1.0),
    "书本": ("可回收", 1.0), "废电脑": ("可回收", 1.0), "螺丝钉": ("可回收", 1.0),
    "旧塑料篮子": ("可回收", 1.0), "塑料瓶": ("可回收", 1.0), "报纸": ("可回收", 1.0),
    "易拉罐": ("可回收", 1.0),
    # ---------------- 有害
    "发胶": ("有害", 0.8), "漆桶": ("有害", 0.9), "注射器": ("有害", 1.0),
    "蓄电池": ("有害", 1.0), "酒精": ("有害", 0.8), "胶水": ("有害", 0.8),
    "农药瓶": ("有害", 1.0), "废温度计": ("有害", 1.0), "煤气罐": ("有害", 0.8),
    "过期药片": ("有害", 1.0), "过期药片 ": ("有害", 1.0), "油漆": ("有害", 1.0),
    "过期的胶囊药物": ("有害", 1.0), "过期指甲油": ("有害", 1.0),
    "过期的化妆品": ("有害", 1.0), "荧光灯": ("有害", 1.0),
    # ---------------- 其他
    "砖块": ("其他", 1.0), "一次性筷子": ("其他", 1.0), "坏的花盆": ("其他", 1.0),
    "调色板": ("其他", 1.0), "水彩笔": ("其他", 1.0), "脏污衣服": ("其他", 1.0),
    "瓦片": ("其他", 1.0), "陶瓷碗": ("其他", 1.0), "杯子": ("其他", 0.8),
    "菜板": ("其他", 1.0), "篮球": ("其他", 1.0), "勺子": ("其他", 0.8),
    "毛巾": ("其他", 1.0), "骨头": ("其他", 0.7), "牙刷": ("其他", 1.0),
    "木质梳子": ("其他", 1.0), "旧玩偶": ("其他", 1.0), "旧鞋子": ("其他", 1.0),
    "扫把": ("其他", 1.0), "旧玩具": ("其他", 1.0), "烟蒂": ("其他", 1.0),
    "渣土": ("其他", 1.0), "创可贴": ("其他", 1.0), "打火机": ("其他", 1.0),
    "坏垃圾桶": ("其他", 1.0), "贝壳": ("其他", 1.0), "旧帽子": ("其他", 1.0),
    "盘子": ("其他", 1.0), "旧浴缸": ("其他", 1.0), "化妆刷": ("其他", 1.0),
    "雨伞骨架": ("其他", 0.6), "旧书包": ("其他", 1.0), "塑料袋": ("其他", 0.7),
    "旧镜子": ("其他", 1.0), "坏马桶": ("其他", 1.0), "医用棉签": ("其他", 0.8),
    "牙膏皮": ("其他", 0.8), "荧光棒": ("其他", 1.0), "坛子": ("其他", 1.0),
    "医用手套": ("其他", 1.0), "蟹壳": ("其他", 0.9),
    # ---------------- real/ 里出现的卡片
    "一次性纸杯": ("其他", 0.9), "一次性餐巾": ("其他", 1.0), "一次性餐具": ("其他", 1.0),
    # ---------------- 第二轮 OCR 补出的条目
    "废旧电池": ("有害", 1.0), "卫生纸": ("其他", 1.0), "医用纱布": ("其他", 0.8),
    "口服液瓶": ("可回收", 0.7), "花生壳": ("厨余", 1.0), "杀虫剂": ("有害", 1.0),
    "海绵": ("其他", 1.0), "牛奶盒": ("可回收", 1.0), "易拉罐": ("可回收", 1.0),
}

# 英文兜底（OCR 中文失败时）
EN_MAP = {
    "mushroom": "厨余", "chilli": "厨余", "prune kernel": "厨余", "kernel": "厨余",
    "brick": "其他", "one-off chopsticks": "其他", "bad flowerpots": "其他",
    "hair gel": "有害", "palette": "其他", "watercolor pen": "其他",
    "paint bucket": "有害", "waste lock": "可回收", "dirty clothes": "其他",
    "syringe": "有害", "battery": "有害", "tiles": "其他", "ceramic bowl": "其他",
    "cup": "其他", "chopping board": "其他", "basketball": "其他", "alcohol": "有害",
    "tomatoes": "厨余", "potato": "厨余", "banana peel": "厨余", "corn": "厨余",
    "garlic": "厨余", "spoon": "其他", "glue": "有害", "fishbone": "厨余",
    "pesticide bottle": "有害", "waste thermometer": "有害", "watermelon rind": "厨余",
    "old iron pot": "可回收", "gas tank": "有害", "expired tablets": "有害",
    "ketchup": "厨余", "towel": "其他", "old clip": "可回收", "old paper bags": "可回收",
    "biscuits": "厨余", "bone": "其他", "old water tank": "可回收", "bread": "厨余",
    "orange peel": "厨余", "toothbrush": "其他", "wooden comb": "其他",
    "perfume bottle": "可回收", "peas peel": "厨余", "old dolls": "其他",
    "old shoes": "其他", "glass kettle": "可回收", "broom": "其他",
    "glass bottles": "可回收", "old toys": "其他", "cigarette end": "其他",
    "muck": "其他", "chocolates": "厨余", "woundplast": "其他", "lighter": "其他",
    "paint": "有害", "eggplant": "厨余", "bad trash can": "其他", "shell": "其他",
    "carton": "可回收", "book": "可回收", "sugar cane": "厨余", "scallion": "厨余",
    "shrimp shell": "厨余", "old hat": "其他", "dish": "其他", "old bathtub": "其他",
    "cosmetic brush": "其他", "waste computers": "可回收", "screw": "可回收",
    "umbrella skeleton": "其他", "apple": "厨余", "old plastic basket": "可回收",
    "old schoolbag": "其他", "abandoned tea": "厨余", "plastic bag": "其他",
    "old mirror": "其他", "strawberry": "厨余", "bad closestool": "其他",
    "medical cotton swab": "其他", "toothpaste tube": "其他", "plastic bottles": "可回收",
    "fluorescent lamp": "有害", "light stick": "其他", "earthen jar": "其他",
    "medical gloves": "其他", "newspaper": "可回收", "crab shell": "其他",
    "vegetable leaf": "厨余", "cake": "厨余", "egg shell": "厨余", "pear": "厨余",
    "zip-top can": "可回收", "disposable cup": "其他", "disposable napkin": "其他",
    "waste battery": "有害", "toilet paper": "其他", "medical gauze": "其他",
    "oral liquid bottle": "可回收", "peanut shell": "厨余", "pesticide": "有害",
    "sponge": "其他", "milk box": "可回收",
}

# 英文名 -> 规范中文名（OCR 中文漏识别时补齐）
EN2ZH = {
    "mushroom": "蘑菇", "chilli": "辣椒", "prune kernel": "西梅核", "kernel": "桃核",
    "brick": "砖块", "one-off chopsticks": "一次性筷子", "bad flowerpots": "坏的花盆",
    "hair gel": "发胶", "palette": "调色板", "watercolor pen": "水彩笔",
    "paint bucket": "漆桶", "waste lock": "废锁头", "dirty clothes": "脏污衣服",
    "syringe": "注射器", "battery": "蓄电池", "tiles": "瓦片", "ceramic bowl": "陶瓷碗",
    "cup": "杯子", "chopping board": "菜板", "basketball": "篮球", "alcohol": "酒精",
    "tomatoes": "西红柿", "potato": "马铃薯", "banana peel": "香蕉皮", "corn": "玉米",
    "garlic": "大蒜", "spoon": "勺子", "glue": "胶水", "fishbone": "鱼骨",
    "pesticide bottle": "农药瓶", "waste thermometer": "废温度计", "watermelon rind": "西瓜皮",
    "old iron pot": "旧铁锅", "gas tank": "煤气罐", "expired tablets": "过期药片",
    "ketchup": "番茄酱", "towel": "毛巾", "old clip": "旧夹子", "old paper bags": "旧纸袋",
    "biscuits": "饼干", "bone": "骨头", "old water tank": "旧水槽", "bread": "面包",
    "orange peel": "橙皮", "toothbrush": "牙刷", "wooden comb": "木质梳子",
    "perfume bottle": "香水瓶", "peas peel": "豌豆皮", "old dolls": "旧玩偶",
    "old shoes": "旧鞋子", "glass kettle": "玻璃壶", "broom": "扫把",
    "glass bottles": "玻璃瓶", "old toys": "旧玩具", "cigarette end": "烟蒂",
    "muck": "渣土", "chocolates": "巧克力", "woundplast": "创可贴", "lighter": "打火机",
    "paint": "油漆", "eggplant": "茄子", "bad trash can": "坏垃圾桶", "shell": "贝壳",
    "carton": "纸盒", "book": "书本", "sugar cane": "甘蔗", "scallion": "葱",
    "shrimp shell": "虾壳", "old hat": "旧帽子", "dish": "盘子", "old bathtub": "旧浴缸",
    "cosmetic brush": "化妆刷", "waste computers": "废电脑", "screw": "螺丝钉",
    "umbrella skeleton": "雨伞骨架", "apple": "苹果", "old plastic basket": "旧塑料篮子",
    "old schoolbag": "旧书包", "abandoned tea": "废弃茶叶", "plastic bag": "塑料袋",
    "old mirror": "旧镜子", "strawberry": "草莓", "bad closestool": "坏马桶",
    "medical cotton swab": "医用棉签", "toothpaste tube": "牙膏皮",
    "plastic bottles": "塑料瓶", "fluorescent lamp": "荧光灯", "light stick": "荧光棒",
    "earthen jar": "坛子", "medical gloves": "医用手套", "newspaper": "报纸",
    "crab shell": "蟹壳", "vegetable leaf": "菜叶", "cake": "蛋糕", "egg shell": "鸡蛋壳",
    "pear": "梨", "zip-top can": "易拉罐", "disposable cup": "一次性纸杯",
    "disposable napkin": "一次性餐巾", "waste battery": "废旧电池",
    "toilet paper": "卫生纸", "medical gauze": "医用纱布", "oral liquid bottle": "口服液瓶",
    "peanut shell": "花生壳", "pesticide": "杀虫剂", "sponge": "海绵", "milk box": "牛奶盒",
}

# 关键词兜底规则（子串命中，按顺序优先）
KW_RULES = [
    (("荧光灯", "灯管", "节能灯", "温度计", "药品", "药片", "胶囊", "注射", "农药", "杀虫",
      "油漆", "指甲油", "化妆品", "蓄电池", "电池", "水银", "消毒剂", "胶水"), "有害"),
    (("玻璃", "塑料瓶", "易拉罐", "报纸", "纸盒", "书本", "杂志", "金属", "铁", "铝",
      "电脑", "手机", "电路板", "纸箱", "饮料瓶"), "可回收"),
    (("皮", "核", "叶", "菜", "果", "骨", "壳", "茶叶", "剩饭", "面包", "蛋糕", "饼干",
      "巧克力", "葱", "蒜", "玉米", "甘蔗"), "厨余"),
]


def lookup(zh: str, en: str = "") -> tuple[str, float]:
    """返回 (类别, 置信度)。未能判定返回 ("待定", 0.0)"""
    zh = (zh or "").strip()
    if zh in ZH_MAP:
        return ZH_MAP[zh]
    # 去掉「旧/废/过期(的)/坏(的)/脏污/废弃」等前缀再查
    stripped = zh
    for p in ("过期的", "过期", "废弃", "脏污", "旧的", "旧", "废", "坏的", "坏"):
        if stripped.startswith(p) and len(stripped) > len(p):
            stripped = stripped[len(p):]
            break
    if stripped in ZH_MAP:
        cat, conf = ZH_MAP[stripped]
        return cat, round(conf * 0.95, 2)
    e = (en or "").strip().lower()
    if e in EN_MAP:
        cat = EN_MAP[e]
        conf = ZH_MAP.get(EN2ZH.get(e, ""), (cat, 0.85))[1]
        return cat, round(min(conf, 0.9), 2)
    for kw, cat in KW_RULES:
        if any(k in zh for k in kw):
            return cat, 0.5
    if e:
        for kw, cat in KW_RULES:
            if any(k in e for k in kw):
                return cat, 0.4
    return "待定", 0.0


# ---------------------------------------------------------------- 模糊匹配
def _vocab():
    """(中文名, 英文名) 词表，来自知识库"""
    zh2en = {}
    for zh in ZH_MAP:
        zh2en.setdefault(zh, "")
    for en, zh in EN2ZH.items():
        zh2en.setdefault(zh, en)
    return [(zh, en) for zh, en in zh2en.items()]


def _norm_en(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def match_item(text, min_score=0.62):
    """OCR 原文 -> 最可能的 (中文名, 英文名, 类别, 分数)

    三级策略：整串包含 -> 拼音/英文 token 重叠 -> difflib 相似度
    """
    import difflib

    if not text:
        return None
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    best = (None, None, None, 0.0)
    for zh_name, en_name in _vocab():
        cat = ZH_MAP.get(zh_name, ("待定", 0))[0]
        if cat == "待定" and en_name in EN_MAP:
            cat = EN_MAP[en_name]
        if cat == "待定":
            continue
        sc = 0.0
        for l in lines:
            lz = "".join(ch for ch in l if "\u4e00" <= ch <= "\u9fff")
            le = _norm_en(l)
            # 中文：包含关系
            if lz and zh_name:
                if lz == zh_name:
                    sc = max(sc, 1.0)
                elif len(lz) >= 2 and (lz in zh_name or zh_name in lz):
                    sc = max(sc, 0.92)
                else:
                    sc = max(sc, difflib.SequenceMatcher(None, lz, zh_name).ratio())
            # 英文：token 重叠 + 相似度
            if le and en_name:
                tz = set(t for t in le.split() if len(t) >= 3)
                te = set(t for t in _norm_en(en_name).split() if len(t) >= 3)
                if tz and te and tz & te:
                    sc = max(sc, 0.75 + 0.25 * len(tz & te) / len(te))
                sc = max(sc, difflib.SequenceMatcher(None, le, _norm_en(en_name)).ratio())
        if sc > best[3]:
            best = (zh_name, en_name, cat, sc)
    if best[3] < min_score:
        return None
    return best
