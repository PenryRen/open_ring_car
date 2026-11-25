import argparse
import math
from pathlib import Path

import rospy

from .model import AXES, calibration_goals, duration, read_yaml, save_yaml, speed
from .minimum_motion import scan_times
from .minimum_turn import qualified_pulse, scan_settings, validate_turn_calibrations
from .lateral import lateral_settings, strafe_pulse
from .robot import Drive, Feedback, settings


def displacement(direction, start, end):
    x, y, heading, angle, _ = start
    x2, y2, _, angle2, _ = end
    ax, ay, az = AXES[direction]
    if az:
        measured, lateral = az*math.degrees(angle2-angle), 0
    else:
        dx, dy = x2-x, y2-y
        forward = dx*math.cos(heading) + dy*math.sin(heading)
        left = -dx*math.sin(heading) + dy*math.cos(heading)
        measured, lateral = ax*forward + ay*left, ax*left - ay*forward
    return measured, lateral


def trial(drive, feedback, direction, seconds):
    if seconds > drive.cfg['max_action_s']:
        raise ValueError('试跑时长超限，请检查速度与 max_action_s')
    input('%s 将运行 %.3f 秒；请放好小车、留足空间，按回车开始：' % (direction, seconds))
    start = feedback.sample()
    generation = start[-1]
    elapsed = drive.move(direction, seconds, lambda: feedback.sample(generation))
    measured, lateral = displacement(direction, start, feedback.sample(generation))
    if measured <= 0:
        raise ValueError('测得位移或角度未沿指令方向增加')
    print('发令 %.3f s，停稳后沿指令方向 %.4f，横向偏差 %.4f m' % (elapsed, measured, lateral))
    return measured, elapsed, lateral


def calibrate_curve(drive, sensor, direction):
    cfg = drive.cfg
    angular = bool(AXES[direction][2])
    magnitude = speed(cfg, direction)
    goals = calibration_goals(cfg, direction)
    tolerance = cfg['angle_tolerance_deg' if angular else 'distance_tolerance_m']
    times = [1, 2, 3, 4, 5] if angular else [g/magnitude for g in goals]
    points = []

    for seconds in times:
        size, elapsed, _ = trial(drive, sensor, direction, seconds)
        points.append([size, elapsed])
    # Expand a measured endpoint only when the requested range lies outside it.
    for index, goal in [(0, goals[0]), (-1, goals[-1])]:
        for _ in range(3):
            size, elapsed = points[index]
            if (index == 0 and size <= goal) or (index == -1 and size >= goal):
                break
            scale = 0.85 if index == 0 else 1.15
            seconds = elapsed * goal / size * scale
            value, actual, _ = trial(drive, sensor, direction, seconds)
            point = [value, actual]
            if index == 0:
                points.insert(0, point)
            else:
                points.append(point)
    timings = {g: duration(points, g) for g in goals}
    errors = {}
    for goal, seconds in timings.items():
        measured, _, lateral = trial(drive, sensor, direction, seconds)
        errors[goal] = math.hypot(measured-goal, lateral)
        if errors[goal] > tolerance:
            raise ValueError('目标 %g 复测误差 %.4f，超过配置阈值 %.4f，本次结果未保存'
                             % (goal, errors[goal], tolerance))
    return dict(speed=magnitude, points=points, target_seconds=timings, validation_errors=errors)


def main(angular):
    rospy.init_node('calibrate_turn' if angular else 'calibrate_linear', anonymous=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('direction', choices=[d for d in AXES if bool(AXES[d][2]) == angular])
    direction = parser.parse_args(rospy.myargv()[1:]).direction
    cfg = settings()
    path = Path(cfg['calibration_file']).expanduser()
    drive = Drive(cfg)
    drive.ready()
    sensor = Feedback(cfg, angular)
    records = read_yaml(path) if path.exists() else {}
    row = calibrate_curve(drive, sensor, direction)
    records[direction] = row
    save_yaml(path, records)
    print('已保存 %s 标定至 %s，目标时长 %s' % (direction, path, row['target_seconds']))


def measure_minimum(drive, sensor, direction, scan):
    best = None
    turning = bool(AXES[direction][2])
    repeats = scan['repeats'] if turning else 3
    quantity, unit = ('angle_deg', '°') if turning else ('distance_m', ' m')
    qualify = qualified_pulse if turning else strafe_pulse
    magnitude = None if turning else scan['speed_mps']
    input('%s 将自动逐档测试，每档 %d 次。请留足连续运动空间，按回车开始：'
          % (direction, repeats))
    for seconds in scan_times(scan):
        samples = []
        elapsed_times = []
        for _ in range(repeats):
            start = sensor.next_sample()
            elapsed = drive.move(direction, seconds, lambda: sensor.sample(start[-1]),
                                 magnitude=magnitude)
            end = sensor.next_sample(start[-1])
            measured, _ = displacement(direction, start, end)
            samples.append(measured)
            elapsed_times.append(elapsed)
        pulse = qualify(seconds, samples, elapsed_times, scan)
        print('%s %.3f s，实测 %s%s，%s' %
              (direction, seconds, ', '.join('%.4f' % v for v in samples), unit,
               '通过' if pulse else '跳过'))
        if pulse and (best is None or pulse[quantity] < best[quantity]):
            best = pulse
    if best is None:
        raise ValueError('%s 在测试范围内没有合格的档位，本次结果未保存' % direction)
    if best['seconds'] > drive.cfg['max_action_s']:
        raise ValueError('%s 实测发令时长超过 max_action_s，本次结果未保存' % direction)
    return best


def minimum_main():
    rospy.init_node('calibrate_min_turn', anonymous=True)
    cfg = settings()
    scan = scan_settings(cfg)
    drive = Drive(cfg)
    path = Path(cfg['calibration_file']).expanduser()
    records = read_yaml(path) if path.exists() else {}
    validate_turn_calibrations(cfg, records)
    drive.ready()
    sensor = Feedback(cfg, True)
    try:
        for direction in ('ccw', 'cw'):
            pulse = measure_minimum(drive, sensor, direction, scan)
            records[direction]['min_turn'] = pulse
        save_yaml(path, records)
    finally:
        drive.stop()
    print('已保存到 %s' % path)
    for direction in ('ccw', 'cw'):
        pulse = records[direction]['min_turn']
        print('%s 最小可转角 %.2f°，实测发令 %.4f s' % (direction, pulse['angle_deg'], pulse['seconds']))


def minimum_strafe_main():
    rospy.init_node('calibrate_min_strafe', anonymous=True)
    cfg = settings()
    scan = lateral_settings(cfg)
    drive = Drive(cfg)
    path = Path(cfg['calibration_file']).expanduser()
    records = read_yaml(path) if path.exists() else {}
    drive.ready()
    sensor = Feedback(cfg, False)
    pulses = {}
    try:
        for direction in ('left', 'right'):
            pulse = measure_minimum(drive, sensor, direction, scan)
            pulses[direction] = dict(pulse, speed_mps=scan['speed_mps'])
        records['min_strafe'] = pulses
        save_yaml(path, records)
    finally:
        drive.stop()
    for direction, pulse in pulses.items():
        print('已保存 %s 最小横移 %.4f m，实测发令 %.4f s 至 %s' %
              (direction, pulse['distance_m'], pulse['seconds'], path))
