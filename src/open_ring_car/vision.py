"""Official community demo models for stationary route observations."""
from math import ceil, isfinite


WEIGHTS = {
    'decide': ('jinzhi.pt', {'nogo'}),
    'wait_for_green': ('ryg.pt', {'red', 'yellow', 'green'}),
}


def frame_label(kind, detections):
    """Each detection is (class name, normalized horizontal box center)."""
    labels = set()
    for name, x in detections:
        if kind == 'wait_for_green':
            labels.add(name)
        elif name != 'nogo' or not isfinite(x) or not 0 <= x <= 1 or 0.4 <= x <= 0.6:
            return None
        else:
            labels.add('sign_left' if x < 0.4 else 'sign_right')
    if len(labels) == 1:
        return labels.pop()
    return None


class Detector:
    def __init__(self, kind, model_dir):
        import numpy as np
        from ultralytics import YOLO

        filename, expected = WEIGHTS[kind]
        path = model_dir / filename
        if not path.is_file():
            raise FileNotFoundError('找不到官方模型: %s' % path)
        self.kind = kind
        self.model = YOLO(str(path))
        if set(self.model.names.values()) != expected:
            raise ValueError('%s 模型标签不匹配: %s' % (filename, self.model.names))
        # Initialize the inference backend before the first movement.
        self.label(np.zeros((640, 640, 3), dtype=np.uint8), 0.4)

    def label(self, frame, confidence, roi=None):
        if roi is not None:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = roi
            frame = frame[int(y1*h):ceil(y2*h), int(x1*w):ceil(x2*w)]
        result = self.model(frame, conf=confidence, verbose=False)[0]
        boxes = result.boxes
        detections = ((result.names[int(cls)], xywh[0])
                      for cls, xywh in zip(boxes.cls.tolist(), boxes.xywhn.tolist()))
        return frame_label(self.kind, detections)
