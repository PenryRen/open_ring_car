"""Load four algorithm functions once and validate their plain Python results."""
import importlib.util
from pathlib import Path
import sys
import uuid

from .types import SceneResult, PeopleResult, PlateResult, validate_light

FUNCTIONS = {
    'scene': 'classify_scene',
    'traffic_light': 'detect_traffic_light',
    'people': 'detect_people',
    'plates': 'recognize_plates',
}

#: 可选扩展任务（垃圾分类 / 仪表读数 / 火灾 / 单车倒伏）。只在被显式选中时运行，
#: 默认工况与四函数完全一致，结果通过同名键附加在 summary 里。
EXTENSIONS = {'garbage': 'analyze_garbage', 'gauge': 'read_gauge',
              'fire': 'detect_fire', 'bike': 'detect_bike'}
ALL_TASKS = {**FUNCTIONS, **EXTENSIONS}
FAILED_EXTRA = {'status': 'failed', 'reason': '未执行'}


class Algorithm:
    def __init__(self, path, task='all'):
        if task != 'all' and task not in ALL_TASKS:
            raise ValueError('Unknown recognition task')
        self.tasks = tuple(FUNCTIONS) if task == 'all' else (task,)
        self.session = None
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        # Permit sibling helpers and dataclasses in the developer's module.
        if str(path.parent) not in sys.path:
            sys.path.insert(0, str(path.parent))
        name = '_patrol_algorithm_' + uuid.uuid4().hex
        spec = importlib.util.spec_from_file_location(name, path)
        self.module = importlib.util.module_from_spec(spec)
        sys.modules[name] = self.module
        try:
            spec.loader.exec_module(self.module)
            self.functions = {}
            for task_name in self.tasks:
                function = getattr(self.module, ALL_TASKS[task_name], None)
                if not callable(function):
                    raise ValueError(f'Missing function: {ALL_TASKS[task_name]}(image)')
                self.functions[task_name] = function
            if task == 'all':
                # 扩展任务是可选的：算法没提供就只在被选中时报缺少函数。
                for task_name, function_name in EXTENSIONS.items():
                    function = getattr(self.module, function_name, None)
                    if callable(function):
                        self.functions[task_name] = function
        except Exception:
            sys.modules.pop(name, None)
            raise

    def run(self, image, tasks=None, session=None):
        import numpy as np
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError('image must be a nonempty H x W x 3 uint8 BGR array')
        if tasks is not None:
            if not isinstance(tasks, (list, tuple)) or not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= set(ALL_TASKS):
                raise ValueError('Invalid selected inference tasks')
            selected = tuple(tasks)
            if not set(selected) <= self.functions.keys():
                raise ValueError('Selected task is not loaded')
        else:
            selected = self.tasks
        if session is not None and (not isinstance(session,str) or not session):
            raise ValueError('Invalid inference session')
        if session != self.session:
            reset = getattr(self.module, 'reset', None)
            if callable(reset):
                reset()
            self.session = session
        hook = getattr(self.module, 'set_inference_tasks', None)
        if hook is not None:
            hook(tasks)
        result = {} if tasks is None else {
            'scene': {'categories': []}, 'traffic_light': None,
            'people': PeopleResult(0,0,0).to_dict(), 'plates': PlateResult(0,[]).to_dict(),
            **{key: dict(FAILED_EXTRA) for key in EXTENSIONS if key in selected}}
        classes = {'scene': SceneResult, 'people': PeopleResult, 'plates': PlateResult}
        for task in selected:
            # One function's in-place preprocessing must not affect another.
            value = self.functions[task](image.copy())
            if task in EXTENSIONS:
                if not isinstance(value, dict) or value.get('status') not in ('ok', 'failed'):
                    raise TypeError(f'{EXTENSIONS[task]} must return a dict with status ok/failed')
                result[task] = value
                continue
            if task == 'scene' and not isinstance(value, SceneResult):
                value = SceneResult(value)
            if task == 'traffic_light':
                result[task] = validate_light(value)
            else:
                if not isinstance(value, classes[task]):
                    raise TypeError(f'{FUNCTIONS[task]} must return {classes[task].__name__}')
                result[task] = value.to_dict()
        if tasks is not None:
            result['scene']['categories'] = sorted(
                category for task, category in (('people','person'),('plates','license_plate'),('traffic_light','traffic_light'))
                if task in selected and (result['people']['total'] if task=='people' else result['plates']['total'] if task=='plates' else result['traffic_light'] is not None))
        return result

    def detections(self, image, tasks=None):
        """Optional drawing metadata; four-function-only algorithms remain valid."""
        from dataclasses import asdict
        from .types import DetectionResult
        hook = getattr(self.module, 'get_detections', None)
        if hook is None:
            return []
        values = hook(image.copy())
        if not isinstance(values, (list, tuple)) or any(not isinstance(v, DetectionResult) for v in values):
            raise TypeError('get_detections must return a list of DetectionResult')
        allowed = None if tasks is None else {
            dict(people='person', plates='license_plate', traffic_light='traffic_light')[t]
            for t in tasks if t in FUNCTIONS}
        return [asdict(value) for value in values if allowed is None or value.category in allowed]
