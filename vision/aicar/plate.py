"""车牌后处理：归一化、格式校验、车辆轨迹跟踪与多帧投票。

为什么需要这一层
----------------
PP-OCRv3 对**小车牌**会给出高置信度的错误结果。本机对 ``front_camera.mp4``
（640x480 行车视频）的实测分布：

* 车牌框宽度中位 **35 px**、高度中位 **15 px**，57% 的框只有 20~40 px 宽；
* 上游 :meth:`PlateRecognizer.check_plate` 只校验 ``2 < len(text) < 10``，
  于是 ``'皖616'``、``'FG01'``、``'苏AP'`` 这类 3~4 字符的碎片也会被当成
  有效车牌；
* 旧实现按车框 IoU 把**单次** OCR 结果复制到后续 ``ocr_interval`` 帧，
  于是一次误读会被放大成 10 帧错误 —— 实测 1931 帧里出现了 40 个互不相同
  的"车牌"，而画面里只有 3 辆车。

本模块用三层手段把噪声压掉：

1. **归一化**：去空白、全角转半角、`I/O` 修正为 `1/0`（中国大陆车牌字母位
   本来就不使用 I 和 O）。
2. **格式校验**：按中国车牌规则做正则匹配 —— 省份汉字 + 发牌机关字母 +
   5 位序号（新能源 6 位），尾位允许 ``挂学警港澳领使``。
3. **多帧投票**：用轻量 IoU 跟踪器把逐帧车框串成轨迹，每条轨迹累计所有
   **通过校验**的 OCR 结果（按 ``置信度 x 车牌框大小`` 加权），最终取加权众数。
   单帧的偶发误读会被多数读法压过。

.. note::
   格式校验依赖**省份汉字**，所以需要 ``Config.keep_chinese = True``
   （默认值）。若设成 ``False``，上游会把 ``'苏'`` 换成 ``'JS-'``，
   此时只能退化成"长度 + 字符集"的宽松校验，见 :func:`plate_kind`。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    'PROVINCE_CHARS', 'SPECIAL_CHARS',
    'normalize_plate', 'plate_kind', 'plate_format_ok', 'read_weight',
    'refine_special_tail',
    'PlateRead', 'PlateTrack', 'VehicleTracker',
]

#: 省 / 直辖市 / 自治区简称
PROVINCE_CHARS = '京津冀晋蒙辽吉黑沪苏浙皖闽赣鲁豫鄂湘粤桂琼渝川贵云藏陕甘青宁新'

#: 尾位特殊汉字（挂车 / 教练车 / 警车 / 港澳出入境 / 领事馆 / 使馆）
SPECIAL_CHARS = '挂学警港澳领使'

#: 车牌上的字母数字位。**不含 I 和 O** —— 中国大陆车牌刻意避开这两个字母，
#: 就是为了不和 1/0 混淆。这条规则同时也是 OCR 幻觉的过滤器。
_ALNUM = 'A-HJ-NP-Z0-9'

# 7 位普通车牌：省 + 发牌机关字母 + 5 位序号（尾位可为特殊汉字）
_RE_STD = re.compile(r'^[%s][%s][%s]{4}[%s%s]$'
                     % (PROVINCE_CHARS, _ALNUM, _ALNUM, _ALNUM, SPECIAL_CHARS))
# 8 位新能源车牌：省 + 发牌机关字母 + 6 位序号
_RE_NEW = re.compile(r'^[%s][%s][%s]{6}$' % (PROVINCE_CHARS, _ALNUM, _ALNUM))
# 宽松：OCR 偶尔会漏掉省份汉字，只剩 6 位（或 7 位）主体
_RE_LOOSE = re.compile(r'^[%s%s][%s%s]{5,6}$'
                       % (PROVINCE_CHARS, _ALNUM, _ALNUM, SPECIAL_CHARS))

#: 全角 -> 半角
_FULLWIDTH = str.maketrans(
    '０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ'
    'ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ－．·　',
    '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-.. ')
#: OCR 结果里常见的分隔符/噪点
_SEP = re.compile(r'[\s\-–—_.·,，、|/\\*#]+')


def normalize_plate(text: Any) -> str:
    """把 OCR 原始输出整理成适合比对的形式。

    做四件事：去分隔符、去空白、全角转半角、把 ``I``/``O`` 修回 ``1``/``0``。

    >>> normalize_plate(' 苏 AB8Q62 ')
    '苏AB8Q62'
    >>> normalize_plate('苏AB8O62')      # OCR 把 0 读成 O
    '苏AB8062'
    """
    if text is None:
        return ''
    t = str(text).translate(_FULLWIDTH)
    t = _SEP.sub('', t).upper()
    # 中国大陆车牌的字母位不使用 I / O，OCR 常见的混淆可以直接修回来
    return t.replace('I', '1').replace('O', '0')


def plate_kind(text: str) -> str:
    """判断车牌串属于哪种形态。

    Returns:
        ``'std'``   7 位普通车牌
        ``'new'``   8 位新能源车牌
        ``'loose'`` 缺省份汉字的 6~7 位主体（宽松接受，权重更低）
        ``''``      不符合任何中国车牌形态
    """
    if not text:
        return ''
    if _RE_STD.match(text):
        return 'std'
    if _RE_NEW.match(text):
        return 'new'
    if _RE_LOOSE.match(text):
        return 'loose'
    return ''


def plate_format_ok(text: str, allow_loose: bool = True) -> bool:
    """格式是否合格。"""
    k = plate_kind(text)
    return bool(k) if allow_loose else k in ('std', 'new')


def refine_special_tail(text: Any, other: Any) -> str:
    """用另一路 OCR 的结果校正**尾位特殊汉字**（挂 / 学 / 警 / 港澳 / 领使）。

    车牌专用识别模型对这几个字几乎没有样本（实测``学``的输出概率只有 1e-4），
    会把``苏A1234学``读成``苏A12849``。通用 PP-OCRv3 能读对，所以这里只做
    ``只换末位``的最小干预：

    * 两串归一化后长度必须相同（>= 7）；
    * ``other`` 末位必须是特殊汉字，``text`` 末位是字母/数字（说明被误读）；
    * **省份 + 发牌机关字母必须一致**，其余序号位最多差 1 位；
    * 命中后**只替换末位**，主体仍用 ``text`` —— 主体靠多帧投票，这里不动它。

    不满足任一条就原样返回 ``text``。
    """
    main = normalize_plate(text)
    alt = normalize_plate(other)
    if not main or not alt or len(main) != len(alt) or len(main) < 7:
        return main
    if alt[-1] not in SPECIAL_CHARS or main[-1] in SPECIAL_CHARS:
        return main
    # 省份 + 发牌机关字母必须一致（否则很可能是另一块车牌）
    if main[:2] != alt[:2]:
        return main
    if sum(1 for a, b in zip(main[2:-1], alt[2:-1]) if a != b) > 1:
        return main
    return main[:-1] + alt[-1]


def read_weight(score: float, width: float, ref_width: float = 50.0) -> float:
    """给单次读数打分，用作投票权重。

    思路：**又清晰又大**的车牌更可信。置信度是主项，车牌框宽度作为调制 ——
    宽度达到 ``ref_width`` 后不再加分（OCR 本来就会把输入 resize 到固定高度，
    再大也不提升），小于 ``ref_width`` 时线性衰减。
    """
    s = max(0.0, min(1.0, float(score)))
    w = max(0.0, float(width))
    return s * min(1.0, w / float(ref_width))


# ---------------------------------------------------------------------------
# 投票
# ---------------------------------------------------------------------------
def tally_reads(reads: Sequence['PlateRead']) -> List[Tuple[str, int, float]]:
    """整体字符串投票：``[(text, 次数, 权重和), ...]``，按加权票数从多到少。"""
    n: Counter = Counter()
    w: Dict[str, float] = {}
    for r in reads:
        n[r.text] += 1
        w[r.text] = w.get(r.text, 0.0) + r.weight
    return sorted(((t, n[t], w[t]) for t in n),
                  key=lambda x: (x[2], x[1]), reverse=True)


def _total_weight(reads: Sequence['PlateRead']) -> float:
    return sum(r.weight for r in reads) or 1e-9


def whole_consensus(reads: Sequence['PlateRead'], min_votes: int = 1,
                    min_share: float = 0.0) -> Optional[Dict[str, Any]]:
    """整体字符串投票。最稳，但容忍不了 OCR 抖动。"""
    rank = tally_reads(reads)
    if not rank:
        return None
    text, votes, weight = rank[0]
    if votes < min_votes:
        return None
    s = weight / _total_weight(reads)
    if s < min_share:
        return None
    return {'plate': text, 'votes': int(votes), 'share': round(s, 4),
            'weight': round(weight, 3), 'kind': plate_kind(text),
            'method': 'whole',
            'runners_up': [t for t, _n, _w in rank[1:4]]}


def char_consensus(reads: Sequence['PlateRead'], min_votes: int = 1,
                   min_share: float = 0.0) -> Optional[Dict[str, Any]]:
    """**逐位**加权投票，专治"每次只错一两个字符"的 OCR。

    为什么需要它：同一块车牌连续读成 ``苏07B5Q2`` / ``赣D7B5Q2`` / ``皖TB5Q2`` /
    ``DT85Q2`` 时，整体字符串投票**没有**哪个串能拿到多数，投票全废；
    但逐位看会发现"第 0 位在飘、后面 5 位稳定"，拼起来就能得到正确车牌。

    做法：

    1. 按**长度**分组（车牌长度是关键先验：普通 7 位、新能源 8 位），取总权重最大的那组；
    2. 组内逐位取加权众数，拼出候选串；
    3. 拼出来的串必须过 :func:`plate_format_ok`；
    4. 支持度取**近邻占比** —— 组内与候选串汉明距离 <= 1 的读数，占该组总权重的比例。

    为什么第 4 步不用"逐位最低占比"：省份汉字（第 0 位）天生最难读，很容易出现
    冀/鄂/皖/赣 各占一部分、谁都不超过一半的情况。实测 ``front_camera.mp4`` 里
    一次 10 个 7 位读数：冀 4 次 (43%)、皖 2 次、鄂/赣/沪 各 1 次，
    逐位最低占比只有 0.43 会被否掉；但**与 ``冀D7B5Q2`` 相差不超过一个字符**的
    读数占了总权重的 **76%**，这才是真正说明"大家其实读的是同一块牌"的证据。
    """
    groups: Dict[int, List['PlateRead']] = {}
    for r in reads:
        groups.setdefault(len(r.text), []).append(r)
    if not groups:
        return None
    # 先按"组总权重"选长度，再按该组的最高单次权重做平手判别
    ln = max(groups, key=lambda k: (sum(r.weight for r in groups[k]),
                                    max(r.weight for r in groups[k])))
    grp = groups[ln]
    if len(grp) < min_votes:
        return None
    total = _total_weight(grp)
    chars: List[str] = []
    detail: List[Dict[str, float]] = []
    for i in range(ln):
        w: Dict[str, float] = {}
        for r in grp:
            w[r.text[i]] = w.get(r.text[i], 0.0) + r.weight
        ch = max(w, key=lambda c: w[c])
        chars.append(ch)
        detail.append({c: round(v, 3) for c, v in
                       sorted(w.items(), key=lambda kv: -kv[1])[:3]})
    text = ''.join(chars)
    if not plate_format_ok(text, allow_loose=True):
        return None
    # 近邻支持度：与拼出的串最多差一个字符的读数占多少权重
    near = sum(r.weight for r in grp if _hamming_near(r.text, text, 1))
    support = near / total
    if min_share and support < min_share:
        return None
    min_pos = min(max(p.values()) for p in detail)
    return {'plate': text, 'votes': len(grp), 'share': round(support, 4),
            'weight': round(near, 3), 'kind': plate_kind(text),
            'method': 'char', 'support': round(support, 4),
            'min_pos_share': round(min_pos, 4), 'len': ln,
            'positions': detail,
            'runners_up': [t for t, _n, _w in tally_reads(grp)[1:4]]}


def _hamming_near(a: str, b: str, max_d: int = 1) -> bool:
    """两个等长字符串是否"最多差 ``max_d`` 个字符"。"""
    if len(a) != len(b):
        return False
    d = 0
    for x, y in zip(a, b):
        if x != y:
            d += 1
            if d > max_d:
                return False
    return True


def best_consensus(reads: Sequence['PlateRead'], min_votes: int = 1,
                   min_share: float = 0.0) -> Optional[Dict[str, Any]]:
    """整体投票优先，不行就退到逐位投票。"""
    c = whole_consensus(reads, min_votes=min_votes, min_share=min_share)
    if c is not None:
        return c
    return char_consensus(reads, min_votes=min_votes, min_share=min_share)


def segment_reads(reads: Sequence['PlateRead'],
                  gap: int) -> List[List['PlateRead']]:
    """把读数按时间切成若干段：相邻读数间隔超过 ``gap`` 帧就断开。

    为什么需要：IoU 跟踪器只看几何位置，**跟不住"同一位置换了辆车"** ——
    实测 ``front_camera.mp4`` 里一条轨迹先后读出了 ``D7B5Q2`` 和 ``APL12A``
    两组完全不同的车牌，中间隔着几十帧没有检测。按时间切段后，
    两辆车各自投票，不会互相稀释。
    """
    segs: List[List['PlateRead']] = []
    cur: List['PlateRead'] = []
    prev: Optional[int] = None
    for r in sorted(reads, key=lambda x: x.frame):
        if prev is not None and int(r.frame) - prev > gap:
            if cur:
                segs.append(cur)
            cur = []
        cur.append(r)
        prev = int(r.frame)
    if cur:
        segs.append(cur)
    return segs


# ---------------------------------------------------------------------------
# 单车牌的读数与投票
# ---------------------------------------------------------------------------
@dataclass
class PlateRead:
    """一次成功的 OCR 读数。"""

    text: str
    score: float
    width: float
    frame: int
    kind: str = 'std'
    weight: float = 0.0
    #: 车牌框在整图里的位置 ``[x1, y1, x2, y2]``，用于画黄底车牌标签
    plate_bbox: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {'text': self.text, 'score': round(self.score, 4),
                'width': round(self.width, 1), 'frame': int(self.frame),
                'kind': self.kind, 'weight': round(self.weight, 4)}


@dataclass
class PlateTrack:
    """一条车辆轨迹上累积的全部车牌读数。

    轨迹是"同一辆车"的代理：只要 IoU 跟得上，就认为前后帧是同一辆车，
    它的多次 OCR 读数就可以互相投票。
    """

    track_id: int
    bbox: List[float]
    first_frame: int
    last_frame: int
    hits: int = 1
    age: int = 0                      # 连续多少帧没匹配上
    attempts: int = 0                 # 发起过多少次 OCR（含失败/被拒）
    last_ocr_frame: int = -1 << 30
    #: 最近一次**通过门控**的读数所在帧；等于当前帧说明这帧真的读到了东西
    last_read_frame: int = -1 << 30
    reads: List[PlateRead] = field(default_factory=list)
    #: 被拒原因计数，便于诊断（'empty' / 'small' / 'low_score' / 'bad_format'）
    rejected: Counter = field(default_factory=Counter)
    best: Optional[PlateRead] = None  # 单次质量最高的读数（兜底/展示用）
    #: 尾位特殊汉字校正：尝试次数（通用 OCR 较贵，每条轨迹最多两次）
    tail_checked: int = 0
    #: 校正结果 ``(判定时的主体, 尾位汉字)``；同一主体的后续读数沿用它
    tail_fix: Optional[Tuple[str, str]] = None

    # -- 记账 -------------------------------------------------------------
    def observe(self, bbox: Sequence[float], frame: int) -> None:
        """这一帧又匹配上了。"""
        self.bbox = [float(v) for v in bbox]
        self.last_frame = int(frame)
        self.hits += 1
        self.age = 0

    def add_read(self, read: PlateRead) -> None:
        self.reads.append(read)
        self.last_read_frame = int(read.frame)
        if self.best is None or read.weight > self.best.weight:
            self.best = read

    def latest(self) -> Optional[PlateRead]:
        """最近一次有效读数（车牌框位置最贴合当前帧）。"""
        return self.reads[-1] if self.reads else None

    def reject(self, reason: str) -> None:
        self.rejected[reason] += 1

    # -- 投票 -------------------------------------------------------------
    def tally(self) -> List[Tuple[str, int, float]]:
        """整体字符串投票：``[(text, 次数, 权重和), ...]``。"""
        return tally_reads(self.reads)

    def share(self, text: str) -> float:
        """某个文本占总权重（含其它候选）的比例，衡量"读得一致不一致"。"""
        return (sum(r.weight for r in self.reads if r.text == text)
                / _total_weight(self.reads))

    def consensus(self, min_votes: int = 1,
                  min_share: float = 0.0) -> Optional[Dict[str, Any]]:
        """当前投票结论（整体投票优先，不行退逐位投票）；不达标返回 ``None``。

        Args:
            min_votes: 至少要几次有效读数。
            min_share: 冠军文本至少要占总权重多大比例。
        """
        return best_consensus(self.reads, min_votes=min_votes,
                              min_share=min_share)

    def conclusions(self, gap: int = 20, min_votes: int = 1,
                    min_share: float = 0.0) -> List[Dict[str, Any]]:
        """按时间切段后分别投票，每段一个结论。

        一条轨迹只能给**一个**结论是错的 —— 跟踪器可能把"同一位置换车"
        并进同一条轨迹。切段后每段独立投票，两辆车各自出结果。
        """
        out: List[Dict[str, Any]] = []
        for seg in segment_reads(self.reads, gap=gap):
            c = best_consensus(seg, min_votes=min_votes, min_share=min_share)
            if c is None:
                continue
            c = dict(c)
            c.update({
                'track_id': int(self.track_id),
                'first_frame': int(min(r.frame for r in seg)),
                'last_frame': int(max(r.frame for r in seg)),
                'reads': len(seg),
                'best_score': round(max(r.score for r in seg), 4),
                'best_width': round(max(r.width for r in seg), 1),
                'candidates': [{'text': t, 'votes': n, 'weight': round(w, 3)}
                               for t, n, w in tally_reads(seg)[:6]],
                'rejected': dict(self.rejected),
                'frames_seen': int(self.hits),
            })
            out.append(c)
        return out

    def to_dict(self, min_votes: int = 1, min_share: float = 0.0) -> Dict[str, Any]:
        """整条轨迹的结论（不分段，只用于诊断）。"""
        c = self.consensus(min_votes=min_votes, min_share=min_share)
        return {
            'track_id': int(self.track_id),
            'plate': c['plate'] if c else '',
            'votes': c['votes'] if c else 0,
            'share': c['share'] if c else 0.0,
            'method': c['method'] if c else '',
            'candidates': [{'text': t, 'votes': n, 'weight': round(w, 3)}
                           for t, n, w in self.tally()[:6]],
            'reads': len(self.reads),
            'attempts': int(self.attempts),
            'rejected': dict(self.rejected),
            'first_frame': int(self.first_frame),
            'last_frame': int(self.last_frame),
            'frames_seen': int(self.hits),
            'best_score': round(self.best.score, 4) if self.best else 0.0,
            'best_frame': int(self.best.frame) if self.best else -1,
            'best_width': round(self.best.width, 1) if self.best else 0.0,
            'rejected_total': int(sum(self.rejected.values())),
        }


# ---------------------------------------------------------------------------
# 跟踪器
# ---------------------------------------------------------------------------
class VehicleTracker:
    """极简贪心 IoU 跟踪器（不依赖任何外部追踪库）。

    对"画面里只有几辆车"的场景，贪心 IoU 匹配足够稳：车辆框在相邻帧之间
    IoU 通常远大于阈值，而车辆之间距离也不至于重叠。

    这里刻意**不**用卡尔曼滤波/匈牙利算法 —— 引入复杂度但收益有限，
    而本部署的目标是"把同一辆车前后帧的 OCR 读数聚到一起投票"。
    """

    def __init__(self, iou_thr: float = 0.30, max_age: int = 20,
                 max_history: int = 500,
                 read_gap: Optional[int] = None) -> None:
        self.iou_thr = float(iou_thr)
        self.max_age = int(max_age)
        #: 已结束的轨迹最多保留几条（防止超长视频把内存吃掉）
        self.max_history = int(max_history)
        #: 分段阈值：相邻两次读数隔了多少帧就认为"换了一辆车"。
        #: **必须与 OCR 调度对齐** —— 太小会把同一辆车切成好几段，
        #: 太大又会把"同一位置换了辆车"并成一段。默认取 ``max_age * 2``，
        #: 调用方（VehiclePlateDetector）会按实际 ``ocr_interval`` 覆盖它。
        self.read_gap = int(read_gap) if read_gap else int(max_age) * 2
        self._tracks: List[PlateTrack] = []   # 活跃轨迹
        self._done: List[PlateTrack] = []     # 已结束的轨迹（保留下来供最终汇总）
        self._next_id = 1

    # -- 生命周期 ---------------------------------------------------------
    def reset(self) -> None:
        self._tracks.clear()
        self._done.clear()
        self._next_id = 1

    def __len__(self) -> int:
        return len(self._tracks)

    @property
    def tracks(self) -> List[PlateTrack]:
        """当前仍活跃的轨迹。"""
        return list(self._tracks)

    def all_tracks(self) -> List[PlateTrack]:
        """全部轨迹：已结束的 + 还活跃的。最终车牌汇总必须用这个。

        ⚠️ 不能只用 :attr:`tracks` —— 车开出画面后轨迹会被归档，
        而它的投票结论恰恰是我们要输出的东西。
        """
        return list(self._done) + list(self._tracks)

    def summary(self, min_votes: int = 1, min_share: float = 0.0,
                require_plate: bool = True) -> List[Dict[str, Any]]:
        """输出所有轨迹（含已结束的）的车牌结论，按可信度排序。

        每条轨迹先按时间切段（见 :func:`segment_reads`）再逐段投票，
        所以"同一位置换了辆车"会产出两条结论。最后按车牌文本**去重合并**：
        同一块车牌在几段里被重复认出时票数累加，不会在输出里重复出现。
        """
        entries: List[Dict[str, Any]] = []
        for t in self.all_tracks():
            entries.extend(t.conclusions(gap=self.read_gap, min_votes=min_votes,
                                         min_share=min_share))

        merged: Dict[str, Dict[str, Any]] = {}
        for e in entries:
            key = e['plate']
            if not key:
                continue
            old = merged.get(key)
            if old is None:
                e['track_ids'] = [int(e['track_id'])]
                merged[key] = e
                continue
            old['votes'] += int(e['votes'])
            old['reads'] += int(e['reads'])
            old['first_frame'] = min(old['first_frame'], e['first_frame'])
            old['last_frame'] = max(old['last_frame'], e['last_frame'])
            old['share'] = max(old['share'], e['share'])
            old['best_score'] = max(old['best_score'], e['best_score'])
            old['best_width'] = max(old['best_width'], e['best_width'])
            if int(e['track_id']) not in old['track_ids']:
                old['track_ids'].append(int(e['track_id']))

        out = list(merged.values())
        if require_plate:
            out = [e for e in out if e['plate']]
        out.sort(key=lambda d: (d['votes'], d['share'], d['best_score']),
                 reverse=True)
        return out

    # -- 每帧更新 ---------------------------------------------------------
    def update(self, boxes: Sequence[Sequence[float]],
               frame: int) -> List[PlateTrack]:
        """把这一帧的车辆框匹配到已有轨迹，返回与 ``boxes`` **一一对应**的轨迹列表。

        匹配不上的框会新建轨迹（新车第一次出现），返回的列表里同样有一条，
        调用方可以直接用它决定"这辆车要不要立刻做 OCR"。
        """
        boxes = [[float(v) for v in b] for b in boxes]
        for t in self._tracks:
            t.age += 1

        # 所有 (轨迹, 框) 候选对，按 IoU 从高到低贪心占用
        pairs: List[Tuple[float, int, int]] = []
        for ti, t in enumerate(self._tracks):
            for bi, b in enumerate(boxes):
                v = _iou(t.bbox, b)
                if v >= self.iou_thr:
                    pairs.append((v, ti, bi))
        pairs.sort(key=lambda p: p[0], reverse=True)

        taken_t, taken_b = set(), set()
        assigned: Dict[int, PlateTrack] = {}
        for _v, ti, bi in pairs:
            if ti in taken_t or bi in taken_b:
                continue
            taken_t.add(ti)
            taken_b.add(bi)
            assigned[bi] = self._tracks[ti]

        out: List[PlateTrack] = []
        fresh: List[PlateTrack] = []
        for bi, b in enumerate(boxes):
            t = assigned.get(bi)
            if t is None:
                t = PlateTrack(track_id=self._next_id, bbox=b, first_frame=frame,
                               last_frame=frame)
                self._next_id += 1
                fresh.append(t)
            else:
                t.observe(b, frame)
            out.append(t)

        self._tracks.extend(fresh)
        # 掉队太久的轨迹从活跃列表里移出，但**不能丢掉** —— 车开出画面时它的
        # 投票池里往往已经攒够了读数，正是最终要输出的车牌。归档到 _done。
        if self._tracks:
            alive, dead = [], []
            for t in self._tracks:
                (dead if t.age > self.max_age else alive).append(t)
            if dead:
                self._done.extend(dead)
                if len(self._done) > self.max_history:
                    del self._done[:len(self._done) - self.max_history]
            self._tracks = alive
        return out


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    """两个 ``[x1, y1, x2, y2]`` 框的 IoU。"""
    ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0
