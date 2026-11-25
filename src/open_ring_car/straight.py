"""IMU feedback and timed lateral corrections for one forward/backward step."""
import math
import time
from collections import deque
from threading import Condition

import rospy
from sensor_msgs.msg import Imu

from .lateral import LateralDrift
from .model import AXES


class LateralFeedback:
    def __init__(self, cfg):
        self.timeout = cfg['sensor_timeout_s']
        self.condition = Condition()
        self.stationary = deque(maxlen=3)
        self.stamp = None
        self.received = None
        self.error = None
        self.drift = None
        self.sub = rospy.Subscriber(cfg['imu_topic'], Imu, self.receive, queue_size=100)

    def receive(self, msg):
        with self.condition:
            stamp = msg.header.stamp.to_sec()
            now = time.monotonic()
            acceleration = msg.linear_acceleration.y
            age = rospy.Time.now().to_sec() - stamp
            if (msg.linear_acceleration_covariance[0] == -1 or not math.isfinite(acceleration)
                    or stamp <= 0 or not 0 <= age <= self.timeout):
                self.error = 'IMU 横向加速度无效或时间戳过期'
            elif self.stamp is not None and (not 0 < stamp - self.stamp <= self.timeout
                                             or now - self.received > self.timeout):
                self.error = 'IMU 横向加速度采样中断'
            elif self.drift is None:
                self.stationary.append(acceleration)
            elif stamp > self.drift.stamp:
                self.drift.add(stamp, acceleration - self.bias)
            self.stamp, self.received = stamp, now
            self.condition.notify_all()

    def begin(self, deadband):
        with self.condition:
            deadline = time.monotonic() + 3 * self.timeout
            while len(self.stationary) < 3 and self.error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or rospy.is_shutdown():
                    raise RuntimeError('等待直行前静止 IMU 样本超时')
                self.condition.wait(min(remaining, 0.1))
            self.check()
            self.bias = sum(self.stationary) / len(self.stationary)
            self.drift = LateralDrift(rospy.Time.now().to_sec(), deadband)

    def check(self):
        if self.error:
            raise RuntimeError(self.error)
        if (self.received is None or time.monotonic() - self.received > self.timeout
                or not 0 <= rospy.Time.now().to_sec() - self.stamp <= self.timeout):
            raise RuntimeError('IMU 横向加速度没有新鲜数据')

    def sample(self):
        with self.condition:
            self.check()
            return self.drift.stamp, self.drift.distance


class StrafeCorrection:
    def __init__(self, sensor, pulses, speed):
        self.sensor = sensor
        self.pulses = pulses
        self.speed = speed
        self.pulse_end = None
        self.wait_after = 0.0

    def update(self, cmd, deadline):
        stamp, distance = self.sensor.sample()
        now = time.monotonic()
        if self.pulse_end is not None:
            if now < self.pulse_end:
                return self.pulse_end
            cmd.linear.y = 0.0
            self.pulse_end = None
            self.wait_after = rospy.Time.now().to_sec()

        # On this chassis, positive displacement in the IMU frame needs a left pulse.
        direction = 'left' if distance > 0 else 'right'
        pulse = self.pulses[direction]
        if (stamp > self.wait_after and abs(distance) > pulse['distance_m']
                and now + pulse['seconds'] <= deadline):
            cmd.linear.y = AXES[direction][1] * self.speed
            self.pulse_end = now + pulse['seconds']
            return self.pulse_end
        return deadline


def move_straight(drive, direction, seconds, scan, pulses, check=None):
    sensor = LateralFeedback(drive.cfg)
    try:
        sensor.begin(scan['accel_deadband_mps2'])
        correction = StrafeCorrection(sensor, pulses, scan['speed_mps'])
        drive.move(direction, seconds, check, update=correction.update)
    finally:
        sensor.sub.unregister()
