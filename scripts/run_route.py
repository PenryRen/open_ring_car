#!/usr/bin/env python3
import argparse
import time
from concurrent.futures import Future
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

import rospkg
import rospy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image

from open_ring_car.model import plan, read_yaml
from open_ring_car.minimum_turn import correction_pulses
from open_ring_car.perception.config import load_vision_config
from open_ring_car.perception.jobs import JobWriter
from open_ring_car.robot import Drive, Feedback, HeadingControl, settings
from open_ring_car.vision import Detector, WEIGHTS


def fresh_image(topic, after, timeout=3.0):
    deadline = time.monotonic() + timeout
    while not rospy.is_shutdown():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            msg = rospy.wait_for_message(topic, Image, timeout=remaining)
        except rospy.ROSInterruptException:
            raise
        except rospy.ROSException as exc:
            raise TimeoutError('相机未能返回图像') from exc
        if after < msg.header.stamp <= rospy.Time.now():
            return msg
    if rospy.is_shutdown():
        raise rospy.ROSInterruptException('节点已关闭')
    raise TimeoutError('超时，未收到停车后的相机帧')


def action_kinds(actions):
    kinds = set()
    for kind, value in actions:
        kinds.add(kind)
        if kind == 'decide':
            for branch in value['branches'].values():
                kinds.update(action_kinds(branch))
            kinds.update(action_kinds(value['fallback']))
    return kinds


class CameraFrames:
    """Keep only the newest fresh frame, including while inference is running."""

    def __init__(self, after, max_age):
        self.stamp = after
        self.max_age = max_age
        self.lock = Lock()
        self.latest = (time.monotonic(), None)

    def receive(self, msg):
        stamp = msg.header.stamp
        with self.lock:
            if stamp > self.stamp and 0 <= (rospy.Time.now() - stamp).to_sec() <= self.max_age:
                self.stamp = stamp
                self.latest = (time.monotonic(), msg)

    def snapshot(self):
        with self.lock:
            return self.latest


def infer_while_stopped(drive, detector, bridge, msg, step):
    result = Future()

    def infer():
        try:
            image = bridge.imgmsg_to_cv2(msg, 'bgr8')
            result.set_result(detector.label(image, step['confidence'], step.get('roi')))
        except Exception as exc:
            result.set_exception(exc)

    deadline = time.monotonic() + step['timeout_s']
    Thread(target=infer, daemon=True).start()
    while not result.done():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError('视觉推理超时，路线终止')
        drive.hold(Twist(), min(0.05, remaining))
    return result.result()


def stationary_observation(kind, step, cfg, drive, bridge, detector):
    drive.hold(Twist(), cfg['settle_s'])
    last_stamp = rospy.Time.now()
    max_age = cfg['sensor_timeout_s']
    frames = CameraFrames(last_stamp, max_age)
    started = time.monotonic()
    sub = rospy.Subscriber(cfg['camera_topic'], Image, frames.receive, queue_size=1,
                           buff_size=2**24)
    previous = None
    count = 0
    try:
        while not rospy.is_shutdown():
            received, msg = frames.snapshot()
            # Signs have an overall deadline. A light's outage clock restarts on every fresh frame.
            since = started if kind == 'decide' else received
            remaining = since + step['timeout_s'] - time.monotonic()
            if remaining <= 0:
                return None
            if msg is None or msg.header.stamp == last_stamp:
                drive.hold(Twist(), min(0.05, remaining))
                continue
            stamp = msg.header.stamp
            if (stamp - last_stamp).to_sec() > max_age:
                count = 0
            last_stamp = stamp
            label = infer_while_stopped(drive, detector, bridge, msg, step)
            if not 0 <= (rospy.Time.now() - stamp).to_sec() <= max_age:
                label = None
            rospy.loginfo_throttle(1.0, '%s 观察结果: %s' % (kind, label or '未确认'))
            if label is None or (kind == 'wait_for_green' and label != 'green'):
                count = 0
            elif label == previous:
                count += 1
            else:
                count = 1
            previous = label
            if count >= step['stable_frames'] and time.monotonic() < since + step['timeout_s']:
                return label
    finally:
        sub.unregister()
    raise rospy.ROSInterruptException('节点已关闭')


def capture_burst(drive, bridge, cfg, writer, index, step):
    """停车连拍并写队列。拍完立即返回，推理与上报交给后台 worker。"""
    drive.hold(Twist(), cfg['settle_s'])
    frames = CameraFrames(rospy.Time(0), cfg['sensor_timeout_s'])
    sub = rospy.Subscriber(cfg['camera_topic'], Image, frames.receive,
                           queue_size=1, buff_size=2**24)
    folder = writer.begin(index, step)
    saved = 0
    last = None
    try:
        deadline = time.monotonic() + step['timeout_s']
        while (saved < step['shots'] and time.monotonic() < deadline
               and not rospy.is_shutdown()):
            _, msg = frames.snapshot()
            if msg is None or msg is last:
                drive.hold(Twist(), 0.02)
                continue
            last = msg
            if not writer.save(folder, bridge, msg, saved + 1):
                drive.hold(Twist(), 0.05)
                continue
            saved += 1
            if saved < step['shots']:
                drive.hold(Twist(), step['interval_s'])
    finally:
        sub.unregister()

    if saved:
        target = writer.commit(folder, index, step, saved)
        rospy.loginfo('步骤 %d 已写入 %d 张照片: %s', index, saved, target.name)
        return target
    writer.abort(folder)
    rospy.logwarn('步骤 %d 未取到可用图像，跳过上报', index)
    return None


def main():
    rospy.init_node('open_ring_route', anonymous=True)
    parser = argparse.ArgumentParser()
    package = Path(rospkg.RosPack().get_path('open_ring_car'))
    parser.add_argument('route', nargs='?', default=rospy.get_param('~route', str(package / 'config/route.yaml')))
    args = parser.parse_args(rospy.myargv()[1:])
    cfg = settings()
    drive = Drive(cfg)
    path = Path(cfg['calibration_file']).expanduser()
    records = read_yaml(path) if path.exists() else {}
    actions = plan(read_yaml(args.route)['steps'], cfg, records)
    kinds = action_kinds(actions)
    if 'turn' in kinds:
        pulses = correction_pulses(cfg, records)
        limit = cfg.get('max_turn_corrections', 8)
        if type(limit) is not int or limit < 1:
            raise ValueError('max_turn_corrections 必须为正整数')
    if 'photo' in kinds or kinds.intersection(WEIGHTS) or 'capture' in kinds:
        from cv_bridge import CvBridge
        bridge = CvBridge()
    if 'photo' in kinds:
        import cv2
        out = Path('/tmp/p')
        out.mkdir(parents=True, exist_ok=True)
    detectors = {kind: Detector(kind, package / 'models') for kind in WEIGHTS if kind in kinds}
    drive.ready()
    run = uuid4().hex[:12]

    writer = None
    if 'capture' in kinds:
        vision_cfg = load_vision_config(package=package)
        if not vision_cfg['enabled']:
            rospy.logwarn('vision.yaml 已关闭 enabled，capture 步骤将被跳过')
        else:
            writer = JobWriter(vision_cfg, run)
            rospy.loginfo('证据目录: %s', writer.root)

    pending = list(reversed(actions))
    index = 0
    status = 'done'
    detail = ''
    try:
        heading = (HeadingControl(drive, Feedback(cfg, True), pulses, limit)
                   if 'turn' in kinds else None)
        while pending and not rospy.is_shutdown():
            kind, value = pending.pop()
            index += 1
            rospy.loginfo('步骤 %d: %s', index, kind)
            if kind in WEIGHTS:
                label = stationary_observation(kind, value, cfg, drive, bridge, detectors[kind])
                if rospy.is_shutdown():
                    break
                if label is None:
                    if kind == 'decide':
                        rospy.logwarn('选路超时，执行默认%s', value['fallback_description'])
                        pending.extend(reversed(value['fallback']))
                    else:
                        rospy.logwarn('信号灯相机已连续 %.2f 秒无新帧，继续下一步', value['timeout_s'])
                else:
                    rospy.loginfo('步骤 %d 确认: %s', index, label)
                    if kind == 'decide':
                        pending.extend(reversed(value['branches'][label]))
            elif kind == 'capture':
                if writer is None:
                    rospy.logwarn('视觉上报未启用，跳过 capture: %s', value['station'])
                    continue
                capture_burst(drive, bridge, cfg, writer, index, value)
            elif kind == 'photo':
                drive.hold(Twist(), cfg['settle_s'])
                try:
                    msg = fresh_image(cfg['camera_topic'], rospy.Time.now())
                except TimeoutError as exc:
                    rospy.logwarn('跳过步骤 %d 的拍照: %s', index, exc)
                    continue
                image = bridge.imgmsg_to_cv2(msg, 'bgr8')
                target = out / ('%s_%03d_%s.jpg' % (run, index, value))
                if not cv2.imwrite(str(target), image):
                    raise IOError('照片写入失败: %s' % target)
                rospy.loginfo('已保存 %s', target)
            elif kind == 'turn':
                heading.turn(*value)
            else:
                drive.move(kind, value, heading.check if heading else None)
    except BaseException as exc:
        status = 'failed'
        detail = '%s: %s' % (type(exc).__name__, exc)
        raise
    finally:
        drive.stop()
        if writer is not None:
            writer.finish_run(status, detail)


if __name__ == '__main__':
    main()
