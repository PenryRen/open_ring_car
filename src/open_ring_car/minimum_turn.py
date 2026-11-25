"""Select repeatable turn pulses from paired IMU angles and measured drive times."""
from decimal import Decimal

from .model import ANGLES, calibrated_row, duration, number, positive


def scan_settings(cfg):
    settings = dict(start_s=0.5, end_s=1.5, step_s=0.1, repeats=3,
                    tolerance_deg=3.0, motion_floor_deg=0.5)
    settings.update(cfg.get('min_turn', {}))
    for key in ('start_s', 'end_s', 'step_s'):
        positive(settings[key])
    for key in ('tolerance_deg', 'motion_floor_deg'):
        if number(settings[key]) < 0:
            raise ValueError('min_turn.%s 必须为非负数' % key)
    if not settings['start_s'] <= settings['end_s'] <= cfg['max_action_s']:
        raise ValueError('最小转角测试时间须满足 start_s ≤ end_s ≤ max_action_s')
    if type(settings['repeats']) is not int or settings['repeats'] < 2:
        raise ValueError('min_turn.repeats 至少为 2')
    return settings


def scan_times(settings):
    start, end, step = (Decimal(str(settings[key])) for key in ('start_s', 'end_s', 'step_s'))
    for i in range(int((end - start) // step) + 1):
        yield float(start + i * step)
    if (end - start) % step:
        yield float(end)


def validate_turn_calibrations(cfg, records):
    for direction in ('ccw', 'cw'):
        try:
            points = calibrated_row(cfg, records, direction)['points']
            for angle in ANGLES:
                duration(points, angle)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('请先完成有效的左右转标定（%s）：%s' % (direction, exc)) from exc


def qualified_pulse(command_s, samples, elapsed_times, settings):
    if len(samples) < settings['repeats'] or len(elapsed_times) != len(samples):
        return None
    trials = sorted((number(angle), positive(elapsed)) for angle, elapsed in zip(samples, elapsed_times))
    spread = trials[-1][0] - trials[0][0]
    if trials[0][0] <= settings['motion_floor_deg'] or spread > settings['tolerance_deg']:
        return None
    angle, measured_s = trials[(len(trials) - 1) // 2]
    return dict(angle_deg=angle, seconds=measured_s, command_s=command_s, spread_deg=spread,
                samples_deg=list(samples), elapsed_samples_s=list(elapsed_times))


def correction_pulses(cfg, records):
    settings = scan_settings(cfg)
    validate_turn_calibrations(cfg, records)
    pulses = {}
    for direction in ('ccw', 'cw'):
        try:
            saved = records[direction]['min_turn']
            if 'elapsed_samples_s' not in saved:
                raise ValueError('旧记录缺少每次试转的实测发令时长')
            command_s = positive(saved['command_s'])
            pulse = qualified_pulse(command_s, saved['samples_deg'], saved['elapsed_samples_s'], settings)
            if (pulse is None or pulse['angle_deg'] != saved['angle_deg']
                    or pulse['seconds'] != saved['seconds'] or pulse['seconds'] > cfg['max_action_s']
                    or not settings['start_s'] <= command_s <= settings['end_s']):
                raise ValueError('记录未达到当前测量要求')
            pulses[direction] = pulse
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('%s 缺少有效的最小转角，请运行 calibrate_min_turn.py：%s'
                             % (direction, exc)) from exc
    return pulses
