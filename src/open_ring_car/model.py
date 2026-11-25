"""Configuration, calibration curves and route preflight (independent of ROS)."""
import math
import os
import re
import tempfile
from pathlib import Path

import yaml

AXES = {'forward': (1, 0, 0), 'backward': (-1, 0, 0),
        'left': (0, 1, 0), 'right': (0, -1, 0),
        'ccw': (0, 0, 1), 'cw': (0, 0, -1)}
DISTANCES = (0.5, 1.0, 2.0, 3.0)
ANGLES = (90, 180)


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('需要有限数值，收到 %r' % value)
    return value


def positive(value):
    if number(value) <= 0:
        raise ValueError('参数必须大于零，收到 %r' % value)
    return value


def read_yaml(path):
    with Path(path).expanduser().open() as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError('YAML 顶层必须为映射: %s' % path)
    return data


def save_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with tmp.open('w') as handle:
            yaml.safe_dump(data, handle, sort_keys=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def validate_config(cfg):
    for key in ('linear_speed_mps', 'angular_speed_radps', 'distance_tolerance_m',
                'angle_tolerance_deg', 'publish_hz', 'settle_s', 'sensor_timeout_s', 'max_action_s'):
        positive(cfg[key])
    for key in ('cmd_topic', 'odom_topic', 'imu_topic', 'camera_topic', 'calibration_file'):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError('配置缺失: ' + key)
    distances = cfg.get('linear_distances_m', DISTANCES)
    if not isinstance(distances, (list, tuple)) or len(distances) < 2:
        raise ValueError('linear_distances_m 至少需要两个标定距离')
    for distance in distances:
        positive(distance)
    if any(a >= b for a, b in zip(distances, distances[1:])):
        raise ValueError('linear_distances_m 必须严格递增')


def calibration_goals(cfg, direction):
    return ANGLES if AXES[direction][2] else cfg.get('linear_distances_m', DISTANCES)


def speed(cfg, direction):
    return cfg['angular_speed_radps' if AXES[direction][2] else 'linear_speed_mps']


def duration(points, goal):
    positive(goal)
    previous = None
    result = None
    for point in points:
        size, seconds = map(positive, point)
        if previous is not None:
            a, t = previous
            if size <= a or seconds <= t:
                raise ValueError('标定结果未单调递增，请检查反馈与行驶方向')
            if a <= goal <= size:
                result = t + (goal - a) * (seconds - t) / (size - a)
        previous = size, seconds
    if result is None:
        raise ValueError('目标 %g 超出实测范围，请补测' % goal)
    return result


def calibrated_row(cfg, records, direction):
    row = records.get(direction)
    if not isinstance(row, dict) or 'speed' not in row:
        raise ValueError('缺少当前方向的标定曲线，请重新标定 ' + direction)
    angular = bool(AXES[direction][2])
    tolerance = cfg['angle_tolerance_deg' if angular else 'distance_tolerance_m']
    if row['speed'] != speed(cfg, direction):
        raise ValueError('速度已更改，请重新标定 ' + direction)
    for target in calibration_goals(cfg, direction):
        if target not in row['validation_errors']:
            raise ValueError('%s 缺少目标 %g 的复测结果，请重新标定' % (direction, target))
        if not 0 <= number(row['validation_errors'][target]) <= tolerance:
            raise ValueError(direction + ' 标定结果未达到当前误差要求')
    return row


CAPTURE_TASKS = frozenset(('crowd', 'plate', 'sign', 'fire', 'ebike',
                           'trash', 'meter'))


def plan_capture(step):
    """``capture`` 只停车连拍并写文件队列，不产生运动，因此不需要标定预检。"""
    options = {'type', 'station', 'task', 'shots', 'interval_s',
               'confidence', 'roi', 'final', 'timeout_s'}
    if set(step) - options:
        raise ValueError('capture 步骤含未知字段')

    station = step.get('station')
    if not isinstance(station, str) or not re.fullmatch(r'[\w-]{1,64}', station):
        raise ValueError('station 需要 1-64 位字母、数字、汉字、下划线或连字符')

    task = step.get('task', 'crowd')
    if task not in CAPTURE_TASKS:
        raise ValueError('未知 capture 任务: %s' % task)

    shots = step.get('shots', 5)
    if type(shots) is not int or not 1 <= shots <= 12:
        raise ValueError('shots 需要 1-12 的整数')

    interval = number(step.get('interval_s', 0.3))
    if not 0.1 <= interval <= 1.0:
        raise ValueError('interval_s 需要在 0.1-1.0 秒之间')

    final = step.get('final', False)
    if type(final) is not bool:
        raise ValueError('final 只能是 true 或 false')

    result = dict(station=station, task=task, shots=shots,
                  interval_s=interval, final=final,
                  confidence=positive(step.get('confidence', 0.4)),
                  timeout_s=positive(step.get('timeout_s',
                                              shots * interval + 5.0)))
    if result['confidence'] > 1:
        raise ValueError('confidence 必须在 (0, 1] 内')

    if task == 'sign':
        roi = step.get('roi', [0, 0, 1, 1])
        if not isinstance(roi, list) or len(roi) != 4:
            raise ValueError('roi 需要 [左, 上, 右, 下] 四个坐标')
        x1, y1, x2, y2 = map(number, roi)
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError('roi 必须是归一化坐标范围内的非空矩形')
        result['roi'] = roi
    elif 'roi' in step:
        raise ValueError('只有 sign 任务支持 roi')
    return result


def plan_visual(step, cfg, records):
    kind = step['type']
    options = {'type', 'timeout_s', 'stable_frames', 'confidence'}
    options.update(('branches', 'default_branch', 'default_angle_deg') if kind == 'decide' else ('roi',))
    if set(step) - options:
        raise ValueError('视觉步骤含未知字段')
    frames = step.get('stable_frames', 2 if kind == 'decide' else 3)
    if type(frames) is not int or frames < 1:
        raise ValueError('stable_frames 需要正整数')
    confidence = positive(step.get('confidence', 0.4))
    if confidence > 1:
        raise ValueError('confidence 必须在 (0, 1] 内')
    result = dict(stable_frames=frames, confidence=confidence,
                  timeout_s=positive(step.get('timeout_s', 15 if kind == 'decide' else 60)))
    if kind == 'wait_for_green':
        roi = step.get('roi', [0, 0, 1, 1])
        if not isinstance(roi, list) or len(roi) != 4:
            raise ValueError('roi 需要 [左, 上, 右, 下] 四个坐标')
        x1, y1, x2, y2 = map(number, roi)
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError('roi 必须是归一化坐标范围内的非空矩形')
        result['roi'] = roi
    else:
        branches = step.get('branches')
        if not isinstance(branches, dict) or set(branches) != {'sign_left', 'sign_right'}:
            raise ValueError('decide 需要 sign_left 和 sign_right 两个禁行牌位置分支')
        result['branches'] = {}
        for side, steps in branches.items():
            try:
                result['branches'][side] = plan(steps, cfg, records)
            except ValueError as exc:
                raise ValueError('%s 分支: %s' % (side, exc)) from exc
        if 'default_angle_deg' in step:
            if 'default_branch' in step:
                raise ValueError('default_branch 和 default_angle_deg 只能设置一个')
            angle = number(step['default_angle_deg'])
            fallback = plan([{'type': 'turn', 'angle_deg': angle}], cfg, records) if angle else []
            description = '转角 %g°' % angle
        else:
            side = step.get('default_branch', 'sign_left')
            if side not in branches:
                raise ValueError('default_branch 必须对应已配置的分支')
            fallback = result['branches'][side]
            description = '分支 %s' % side
        result['fallback'] = fallback
        result['fallback_description'] = description
    return result


def plan(steps, cfg, records):
    if not isinstance(steps, list) or not steps:
        raise ValueError('路线 steps 必须是非空列表')
    actions = []
    for idx, step in enumerate(steps, 1):
        try:
            kind = step['type']
            if kind in ('decide', 'wait_for_green'):
                actions.append((kind, plan_visual(step, cfg, records)))
                continue
            if kind == 'capture':
                actions.append(('capture', plan_capture(step)))
                continue
            if kind == 'photo' and set(step) <= {'type', 'name'}:
                name = step.get('name', 'photo')
                if not isinstance(name, str) or not re.fullmatch(r'[\w-]{1,64}', name):
                    raise ValueError('照片名称只能包含字母、数字、下划线或连字符')
                actions.append(('photo', name))
                continue
            if kind == 'move' and set(step) == {'type', 'distance_m', 'direction'}:
                direction = step['direction']
                if direction not in AXES or AXES[direction][2]:
                    raise ValueError('未知平移方向')
                goal = positive(step['distance_m'])
            elif kind == 'turn' and set(step) == {'type', 'angle_deg'}:
                angle = number(step['angle_deg'])
                direction, goal = ('ccw' if angle > 0 else 'cw'), abs(angle)
            else:
                raise ValueError('节点类型或字段不正确')
            row = calibrated_row(cfg, records, direction)
            t = duration(row['points'], goal)
            if t > cfg['max_action_s']:
                raise ValueError('动作时长超限')
            actions.append(('turn', (angle, t)) if kind == 'turn' else (direction, t))
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError('第 %d 步配置或标定无效: %s' % (idx, exc)) from exc
    return actions
