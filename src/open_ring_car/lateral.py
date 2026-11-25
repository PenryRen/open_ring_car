"""Short strafe calibration and signed, per-step lateral motion estimation."""
from .minimum_motion import qualify
from .model import number, positive


def lateral_settings(cfg):
    scan = dict(start_s=0.1, end_s=0.5, step_s=0.1, speed_mps=0.2,
                tolerance_m=0.005, motion_floor_m=0.005, accel_deadband_mps2=0.05)
    scan.update(cfg.get('min_strafe', {}))
    for key in ('start_s', 'end_s', 'step_s', 'speed_mps'):
        positive(scan[key])
    for key in ('motion_floor_m', 'tolerance_m', 'accel_deadband_mps2'):
        if number(scan[key]) < 0:
            raise ValueError('min_strafe.%s 必须为非负数' % key)
    if not scan['start_s'] <= scan['end_s'] <= cfg['max_action_s']:
        raise ValueError('横移测试时间须满足 start_s ≤ end_s ≤ max_action_s')
    return scan


def strafe_pulse(command_s, samples, elapsed_times, scan):
    if len(samples) != 3:
        return None
    return qualify(command_s, samples, elapsed_times, 3, scan['motion_floor_m'],
                   scan['tolerance_m'], 'distance_m', 'm')


def lateral_pulses(cfg, records, scan):
    pulses = {}
    for direction in ('left', 'right'):
        try:
            saved = records['min_strafe'][direction]
            command_s = positive(saved['command_s'])
            pulse = strafe_pulse(command_s, saved['samples_m'], saved['elapsed_samples_s'], scan)
            if (pulse is None or saved['speed_mps'] != scan['speed_mps']
                    or saved['distance_m'] != pulse['distance_m'] or saved['seconds'] != pulse['seconds']
                    or pulse['seconds'] > cfg['max_action_s']
                    or not scan['start_s'] <= command_s <= scan['end_s']):
                raise ValueError('横移记录与当前速度或测量要求不符')
            pulses[direction] = pulse
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('%s 缺少有效的最小横移距离，请运行 calibrate_min_strafe.py：%s'
                             % (direction, exc)) from exc
    return pulses


class LateralDrift:
    def __init__(self, stamp, deadband):
        self.stamp = stamp
        self.deadband = deadband
        self.acceleration = self.velocity = self.distance = 0.0

    def add(self, stamp, acceleration):
        dt = stamp - self.stamp
        acceleration = 0.0 if abs(acceleration) <= self.deadband else acceleration
        velocity = self.velocity + 0.5 * (self.acceleration + acceleration) * dt
        self.distance += 0.5 * (self.velocity + velocity) * dt
        self.acceleration, self.velocity, self.stamp = acceleration, velocity, stamp
