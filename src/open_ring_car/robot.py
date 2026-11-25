import fcntl
import math
import time
from pathlib import Path
from threading import Lock

import rospkg
import rospy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu

from .model import AXES, read_yaml, speed, validate_config


def settings():
    default = Path(rospkg.RosPack().get_path('open_ring_car')) / 'config/motion.yaml'
    cfg = read_yaml(rospy.get_param('~config', str(default)))
    validate_config(cfg)
    return cfg


def yaw(q):
    values = (q.x, q.y, q.z, q.w)
    norm = math.sqrt(sum(v*v for v in values))
    if not math.isfinite(norm) or norm < 0.001:
        raise ValueError('姿态四元数无效')
    x, y, z, w = (v / norm for v in values)
    return math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))


class Feedback:
    """Track fresh poses and accumulate signed heading increments across ±π."""
    def __init__(self, cfg, angular):
        self.lock = Lock()
        self.angular = angular
        self.timeout = cfg['sensor_timeout_s']
        self.last = None
        self.stamp = None
        self.received = 0
        self.angle = 0
        self.breaks = 0
        topic = cfg['imu_topic'] if angular else cfg['odom_topic']
        self.sub = rospy.Subscriber(topic, Imu if angular else Odometry, self.callback, queue_size=100)

    def callback(self, msg):
        with self.lock:
            now = time.monotonic()
            stamp = msg.header.stamp.to_sec()
            try:
                if self.angular:
                    if msg.orientation_covariance[0] == -1:
                        raise ValueError('IMU 姿态不可用')
                    x, y, heading = 0, 0, yaw(msg.orientation)
                else:
                    pose = msg.pose.pose
                    x, y, heading = pose.position.x, pose.position.y, yaw(pose.orientation)
                if not all(map(math.isfinite, (x, y, stamp))) or stamp <= 0:
                    raise ValueError('反馈数据无效')
                age = rospy.Time.now().to_sec() - stamp
                if abs(age) > self.timeout:
                    raise ValueError('反馈时间戳过期')
            except ValueError:
                self.breaks += 1
                self.last = None
                return
            if self.last is not None:
                dt = stamp - self.stamp
                if not 0 < dt <= self.timeout or now-self.received > self.timeout:
                    self.breaks += 1
                else:
                    delta = heading - self.last[2]
                    self.angle += math.atan2(math.sin(delta), math.cos(delta))
            self.last = (x, y, heading)
            self.stamp, self.received = stamp, now

    def sample(self, generation=None, after=None):
        with self.lock:
            if self.last is None or time.monotonic()-self.received > self.timeout:
                raise RuntimeError('传感器没有新鲜数据')
            if generation is not None and self.breaks != generation:
                raise RuntimeError('动作期间传感器反馈中断')
            if after is not None and self.stamp <= after:
                return None
            return (*self.last, self.angle, self.breaks)

    def next_sample(self, generation=None):
        """Get a sensor reading stamped after the call, including after settling."""
        after = rospy.Time.now().to_sec()
        deadline = time.monotonic() + self.timeout
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            try:
                reading = self.sample(generation, after)
            except RuntimeError:
                if generation is not None:
                    raise
                reading = None  # Subscriber may still be connecting at startup.
            if reading is not None:
                return reading
            time.sleep(0.01)
        raise RuntimeError('等待新传感器读数超时')


class HeadingControl:
    def __init__(self, drive, sensor, pulses, limit):
        self.drive = drive
        self.sensor = sensor
        self.pulses = pulses
        self.limit = limit
        _, _, heading, _, self.generation = sensor.next_sample()
        self.target = math.degrees(heading)
        rospy.loginfo('起步 IMU 航向 %.2f°', self.target)

    def check(self):
        self.sensor.sample(self.generation)

    def turn(self, angle, seconds):
        self.target = math.remainder(self.target + angle, 360.0)
        direction = 'ccw' if angle > 0 else 'cw'
        self.drive.move(direction, seconds, self.check)
        for attempt in range(self.limit + 1):
            _, _, heading, _, _ = self.sensor.next_sample(self.generation)
            actual = math.degrees(heading)
            error = math.remainder(self.target - actual, 360.0)
            direction = 'ccw' if error > 0 else 'cw'
            pulse = self.pulses[direction]
            rospy.loginfo('目标 %.2f°，实测 %.2f°，偏差 %+.2f°，%s 最小转角 %.2f°',
                          self.target, actual, error, direction, pulse['angle_deg'])
            if abs(error) <= pulse['angle_deg'] + 1e-9:
                return
            if attempt == self.limit:
                raise RuntimeError('转向修正达到次数上限，仍偏差 %+.2f°' % error)
            self.drive.move(direction, pulse['seconds'], self.check)


class Drive:
    def __init__(self, cfg):
        self.cfg = cfg
        lockfile = Path.home() / '.ros/open_ring_car.lock'
        lockfile.parent.mkdir(parents=True, exist_ok=True)
        self.lock = lockfile.open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise SystemExit(
                '底盘控制锁已被占用。请在小车终端运行 fuser -v ~/.ros/open_ring_car.lock '
                '查看占用进程，等该任务完成或在其终端退出后重试。'
            ) from None
        self.pub = rospy.Publisher(cfg['cmd_topic'], Twist, queue_size=1)
        self.period = 1.0/cfg['publish_hz']
        rospy.on_shutdown(self.stop)

    def ready(self):
        deadline = time.monotonic()+5
        while self.pub.get_num_connections() == 0:
            if time.monotonic() >= deadline or rospy.is_shutdown():
                raise RuntimeError('底盘速度话题没有订阅者')
            time.sleep(0.05)

    def stop(self):
        for _ in range(3):
            self.pub.publish(Twist())
            time.sleep(0.025)

    def hold(self, msg, seconds, check=None, update=None):
        start = time.monotonic()
        deadline = start + seconds
        while time.monotonic() < deadline:
            if rospy.is_shutdown() or not self.pub.get_num_connections():
                raise RuntimeError('控制连接中断')
            if check:
                check()
            wake = min(time.monotonic() + self.period, deadline)
            if update:
                wake = min(wake, update(msg, deadline))
            self.pub.publish(msg)
            time.sleep(max(0, wake-time.monotonic()))
        return time.monotonic()-start

    def move(self, direction, seconds, check=None, *, magnitude=None, update=None):
        if not 0 < seconds <= self.cfg['max_action_s']:
            raise ValueError('动作时长无效或超过 max_action_s')
        if magnitude is None:
            magnitude = speed(self.cfg, direction)
        cmd = Twist()
        cmd.linear.x, cmd.linear.y, cmd.angular.z = (
            axis * magnitude for axis in AXES[direction])
        try:
            elapsed = self.hold(cmd, seconds, check, update)
        finally:
            self.stop()
        self.hold(Twist(), self.cfg['settle_s'], check)
        return elapsed
