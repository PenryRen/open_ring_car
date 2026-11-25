"""推理后端：把 job 目录里的照片变成 :class:`FrameObs`。

三个后端：

* ``AICarBackend`` —— 复用 Ros2_Car 的四函数算法文件（人员 / 车牌 / 扩展任务）。
* ``SignBackend``  —— 复用本包 ``open_ring_car.vision`` 的禁行牌 YOLO。
* ``FakeBackend``  —— 不加载任何模型，按固定规则造结果，用于本机验证链路。

所有后端都先做质量门控与去重，模糊/过曝/重复帧会被丢弃；若全部不合格则回退
使用全部可解码帧，避免因环境偏暗直接丢掉一次上报。
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

from .aggregate import FrameObs


# --------------------------------------------------------------------------- #
# 图像质量
# --------------------------------------------------------------------------- #
def _cv2():
    import cv2

    return cv2


def dhash(image, size=8):
    cv2 = _cv2()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for value in diff.flatten().tolist():
        bits = (bits << 1) | int(value)
    return bits


def hamming(left, right):
    return bin(left ^ right).count('1')


def metrics(image):
    cv2 = _cv2()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return sharpness, float(gray.mean())


def select_frames(paths, cfg):
    """返回 ``(frames, stats)``；frames 为 ``[(path, image)]``。"""
    cv2 = _cv2()
    quality = cfg['quality']
    decoded = []
    for name in paths:
        image = cv2.imread(str(name))
        if image is not None:
            decoded.append((name, image))

    stats = {'decoded': len(decoded), 'kept': 0, 'blurred': 0, 'exposed': 0,
             'duplicate': 0, 'fallback': False}
    if not quality.get('enabled', True):
        stats['kept'] = len(decoded)
        return decoded, stats

    kept = []
    hashes = []
    for name, image in decoded:
        sharpness, mean = metrics(image)
        if sharpness < quality['min_sharpness']:
            stats['blurred'] += 1
            continue
        if not quality['min_mean'] <= mean <= quality['max_mean']:
            stats['exposed'] += 1
            continue
        fingerprint = dhash(image)
        if any(hamming(fingerprint, other) <= quality['dedup_hamming']
               for other in hashes):
            stats['duplicate'] += 1
            continue
        hashes.append(fingerprint)
        kept.append((name, image))

    if not kept and decoded:
        stats['fallback'] = True
        stats['kept'] = len(decoded)
        return decoded, stats

    stats['kept'] = len(kept)
    return kept, stats


# --------------------------------------------------------------------------- #
# 后端
# --------------------------------------------------------------------------- #
class Backend:
    name = 'base'

    def __init__(self, cfg):
        self.cfg = cfg

    def run(self, job_dir, job):
        raise NotImplementedError

    def close(self):
        pass


def _best_score(module, image):
    """用 get_detections 的最高置信度作为证据图排序依据。"""
    try:
        detections = module.get_detections(image)
    except Exception:  # noqa: BLE001 - 绘图钩子是可选能力
        return 0.0
    return max([float(item.confidence) for item in detections] or [0.0])


class AICarBackend(Backend):
    """四函数算法适配（人员 / 车牌 / 垃圾 / 仪表 / 火焰 / 电动车）。"""

    name = 'aicar'
    _TASKS = {
        'crowd': 'people',
        'plate': 'plates',
    }

    def __init__(self, cfg):
        super().__init__(cfg)
        self.module = None

    def load(self):
        if self.module is not None:
            return self.module
        vcfg = self.cfg['vision']
        algorithm = Path(vcfg['algorithm'])
        if not algorithm.is_file():
            raise FileNotFoundError(
                '找不到视觉算法文件: %s（可用 tools/sync_vision.py 从 Ros2_Car 同步）'
                % algorithm)

        os.environ.setdefault('AICAR_WEIGHTS_DIR', vcfg['weights_dir'])
        os.environ.setdefault('AICAR_YOLO_DEVICE', vcfg['yolo_device'])
        os.environ.setdefault('AICAR_PADDLE_DEVICE', vcfg['paddle_device'])
        os.environ.setdefault('AICAR_THREADS', str(vcfg['threads']))
        if str(algorithm.parent) not in sys.path:
            sys.path.insert(0, str(algorithm.parent))

        spec = importlib.util.spec_from_file_location(
            'open_ring_ai_car_algorithm', str(algorithm))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.module = module
        return module

    def run(self, job_dir, job):
        module = self.load()
        task = job['task']
        selection = self._TASKS.get(task)
        if selection is None:
            raise ValueError('AICar 后端不支持任务: %s' % task)

        if selection == 'plates':
            # 相机移到新位置后，不能复用上一辆车的投票。
            module.reset()
        setter = getattr(module, 'set_inference_tasks', None)
        if callable(setter):
            setter((selection,))

        frames, stats = select_frames(
            [Path(job_dir) / name for name in job['images']], self.cfg)
        obs = []
        for path, image in frames:
            if task == 'crowd':
                result = module.detect_people(image)
                people = (int(result.total), int(result.community),
                          int(result.non_community))
                obs.append(FrameObs(image=str(path),
                                    score=_best_score(module, image),
                                    people=people))
            elif task == 'plate':
                result = module.recognize_plates(image)
                numbers = tuple(str(item) for item in result.plate_numbers)
                obs.append(FrameObs(image=str(path),
                                    score=_best_score(module, image),
                                    plates=numbers))
        for item in obs:
            item.note = 'frames=%d' % stats['kept']
        return obs


class SignBackend(Backend):
    """禁行牌左右判断，复用本包 ``vision.Detector``（jinzhi.pt）。"""

    name = 'sign'

    def __init__(self, cfg):
        super().__init__(cfg)
        self.detector = None

    def load(self):
        if self.detector is not None:
            return self.detector
        from open_ring_car.vision import Detector

        models = Path(self.cfg['package_root']) / 'models'
        self.detector = Detector('decide', models)
        return self.detector

    def run(self, job_dir, job):
        detector = self.load()
        frames, stats = select_frames(
            [Path(job_dir) / name for name in job['images']], self.cfg)
        obs = []
        for path, image in frames:
            label = detector.label(image, job.get('confidence', 0.4),
                                   job.get('roi'))
            obs.append(FrameObs(image=str(path),
                                score=1.0 if label else 0.0,
                                sign=label, note='frames=%d' % stats['kept']))
        return obs


class FakeBackend(Backend):
    """不加载模型，用于本机验证文件队列、聚合与上报链路。

    ``job.json`` 里可写 ``fake`` 字段覆盖结果::

        {"fake": {"people": [16, 14, 2], "score": 0.9}}
        {"fake": {"plates": ["苏A12345"]}}
        {"fake": {"sign": "sign_left"}}

    未提供时按 station 名派生一个稳定结果，重复运行结论一致。
    """

    name = 'fake'

    def run(self, job_dir, job):
        # 不读像素，也就不需要 OpenCV：本后端只验证队列、聚合与上报。
        names = [str(Path(job_dir) / name) for name in job['images']]
        preset = job.get('fake') or {}
        seed = int(hashlib.blake2b(
            str(job['station']).encode('utf-8'), digest_size=4).hexdigest(), 16)
        obs = []
        for path in names:
            item = FrameObs(image=path, note='frames=%d' % len(names))
            if job['task'] == 'crowd':
                default = [16, 14, 2]
                item.people = tuple(preset.get('people', default))
            elif job['task'] == 'plate':
                default = ['苏A%05d' % (seed % 100000)]
                item.plates = tuple(preset.get('plates', default))
            elif job['task'] == 'sign':
                default = 'sign_left' if seed % 2 else 'sign_right'
                item.sign = preset.get('sign', default)
            item.score = float(preset.get('score', 0.9))
            obs.append(item)
        return obs


_BUILDERS = {
    'aicar': AICarBackend,
    'sign': SignBackend,
    'fake': FakeBackend,
}


class CompositeBackend(Backend):
    """按任务类型分派到不同后端。"""

    name = 'composite'

    def __init__(self, cfg, override=None):
        super().__init__(cfg)
        self.override = override
        self.cache = {}

    def _pick(self, task):
        if self.override:
            return self.override
        if task == 'sign':
            return 'sign'
        return 'aicar'

    def backend_for(self, task):
        name = self._pick(task)
        if name not in self.cache:
            builder = _BUILDERS.get(name)
            if builder is None:
                raise ValueError('未知后端: %s' % name)
            self.cache[name] = builder(self.cfg)
        return self.cache[name]

    def run(self, job_dir, job):
        return self.backend_for(job['task']).run(job_dir, job)

    def close(self):
        for backend in self.cache.values():
            backend.close()


def build_backend(cfg, override=None):
    return CompositeBackend(cfg, override=override)
