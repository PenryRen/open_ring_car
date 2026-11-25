"""多帧 / 多机位结果聚合（纯逻辑，不依赖 ROS、OpenCV、网络）。

误差控制分三层，这里负责后两层：

1. 单次停车连拍：由 worker 的质量门控与去重过滤（见 backends）。
2. 同一 ``station`` 的多批照片合并投票（本模块）。
3. 投票不稳定时降低结论等级：``ok=False`` 只写盘不上报，避免把错误结论送大屏。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

_PLATE_NOISE = re.compile(r'[\s·.\-_:：]')


def normalize_plate(text):
    """车牌投票前统一格式：去分隔符、转大写。"""
    if not text:
        return ''
    return _PLATE_NOISE.sub('', str(text)).upper()


@dataclass
class FrameObs:
    """一帧的识别结果。未识别到的字段保持 None / 空。"""

    image: str = ''
    score: float = 0.0
    people: Optional[Tuple[int, int, int]] = None
    plates: Tuple[str, ...] = ()
    sign: Optional[str] = None
    note: str = ''


@dataclass
class Decision:
    """一次站点聚合的最终结论。"""

    ok: bool
    task: str
    sub_id: str
    text: str
    extra: str = ''
    images: List[str] = field(default_factory=list)
    votes: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            'ok': self.ok,
            'task': self.task,
            'sub_id': self.sub_id,
            'text': self.text,
            'extra': self.extra,
            'images': self.images,
            'votes': self.votes,
        }


def _pick_images(obs, limit):
    """按置信度取前 N 张作为证据图。"""
    if limit <= 0:
        return []
    ordered = sorted(obs, key=lambda item: item.score, reverse=True)
    result = []
    for item in ordered:
        if item.image and item.image not in result:
            result.append(item.image)
        if len(result) >= limit:
            break
    return result


def _ratio(votes, total):
    return float(votes) / float(total) if total else 0.0


def _people_counter(obs):
    return Counter(item.people for item in obs if item.people is not None)


def vote_people(obs, job, cfg):
    options = cfg['aggregate']
    minimum = cfg['min_valid_frames']
    votes = _people_counter(obs)
    if not votes:
        return Decision(False, 'crowd', job['sub_id'],
                        '%s未识别到人员' % job['sub_id'],
                        '无有效帧', _pick_images(obs, cfg['report']['max_images']))

    winner, count = votes.most_common(1)[0]
    total_frames = sum(votes.values())
    # 极差看的是各帧的“总人数”，不是候选票数；后者永远无法发现 16 与 9 的分裂。
    totals = [item.people[0] for item in obs if item.people is not None]
    spread = (max(totals) - min(totals)) if len(totals) > 1 else 0
    ratio = _ratio(count, total_frames)

    total, community, non_community = winner
    stable = (ratio >= options['people_consensus']
              or spread <= options['people_total_spread'])
    ok = total_frames >= minimum and stable

    text = '%s共识别到%d人，其中社区人员%d人、非社区人员%d人' % (
        job['sub_id'], total, community, non_community)
    extra = '有效帧%d，一致率%.0f%%' % (total_frames, ratio * 100)
    if not stable:
        extra += '，多帧不完全一致'
    if total_frames < minimum:
        extra += '，有效帧不足'
    return Decision(ok, 'crowd', job['sub_id'], text, extra,
                    _pick_images(obs, cfg['report']['max_images']),
                    {'counts': {'%d/%d/%d' % key: value
                                for key, value in votes.items()},
                     'ratio': ratio, 'frames': total_frames})


def vote_plates(obs, job, cfg):
    options = cfg['aggregate']
    minimum = cfg['min_valid_frames']
    processed = max(1, len(obs))
    votes = Counter()
    for item in obs:
        seen = set()
        for plate in item.plates:
            key = normalize_plate(plate)
            if key and key not in seen:
                seen.add(key)
                votes[key] += 1

    if not votes:
        return Decision(False, 'plate', job['sub_id'],
                        '%s未识别到车牌' % job['sub_id'],
                        '无有效车牌', _pick_images(obs, cfg['report']['max_images']))

    ordered = votes.most_common()
    winner, count = ordered[0]
    second = ordered[1][1] if len(ordered) > 1 else 0
    ratio = _ratio(count, processed)
    ok = (count >= options['plate_min_votes']
          and count >= options['plate_consensus'] * processed
          and count >= options['plate_margin'] * second
          and len(obs) >= minimum)

    text = '%s车牌：%s' % (job['sub_id'], winner)
    extra = '票数%d/%d，一致率%.0f%%' % (count, processed, ratio * 100)
    if not ok:
        extra += '，结论不稳定（仅留档）'
    return Decision(ok, 'plate', job['sub_id'], text, extra,
                    _pick_images(obs, cfg['report']['max_images']),
                    {'votes': dict(ordered), 'ratio': ratio,
                     'frames': processed})


_SIGN_TEXT = {'sign_left': '左侧', 'sign_right': '右侧', 'nogo': '前方'}


def vote_sign(obs, job, cfg):
    options = cfg['aggregate']
    minimum = cfg['min_valid_frames']
    votes = Counter(item.sign for item in obs if item.sign)
    if not votes:
        return Decision(False, 'sign', job['sub_id'],
                        '%s未识别到禁行牌' % job['sub_id'],
                        '无有效帧', _pick_images(obs, cfg['report']['max_images']))

    winner, count = votes.most_common(1)[0]
    second = votes.most_common(2)[1][1] if len(votes) > 1 else 0
    total_frames = sum(votes.values())
    ratio = _ratio(count, total_frames)
    need = max(2, int(options['sign_consensus'] * total_frames))
    # 平票不能当作稳定结论，否则左右各一半也会被上报。
    ok = total_frames >= minimum and count >= need and count > second

    text = '%s禁行牌位于%s' % (job['sub_id'], _SIGN_TEXT.get(winner, winner))
    extra = '有效帧%d，一致率%.0f%%' % (total_frames, ratio * 100)
    if not ok:
        extra += '，结论不稳定（仅留档）'
    return Decision(ok, 'sign', job['sub_id'], text, extra,
                    _pick_images(obs, cfg['report']['max_images']),
                    {'votes': dict(votes), 'ratio': ratio,
                     'frames': total_frames})


_SUPPORTED = {
    'crowd': vote_people,
    'plate': vote_plates,
    'sign': vote_sign,
}


def aggregate(task, obs, job, cfg):
    """按任务类型聚合。未知任务返回不可上报结论。"""
    handler = _SUPPORTED.get(task)
    if handler is None:
        return Decision(False, task, job.get('sub_id', ''), '',
                        '暂不支持的任务类型: %s' % task)
    return handler(obs, job, cfg)


def should_report(decision, cfg):
    """不稳定结论默认只留档，可用 report_low_confidence 打开。"""
    return bool(decision.ok or cfg['aggregate']['report_low_confidence'])
