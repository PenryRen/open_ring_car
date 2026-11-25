"""Run independent recognition functions on local images, videos or a camera."""
import argparse
import json
from pathlib import Path
import time
from .algorithm import Algorithm, FUNCTIONS, ALL_TASKS
from .output import configure_output, close_output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='Image/video path, or camera:0 for a USB camera')
    parser.add_argument('--algorithm', required=True, help='Python file defining the four recognition functions')
    parser.add_argument('--task', choices=['all', *ALL_TASKS], default='all')
    parser.add_argument('--show', action='store_true', help='Show input frames (press q to stop)')
    parser.add_argument('--results', help='New JSONL file; existing files are not overwritten')
    parser.add_argument('--serial', help='Local serial port, e.g. COM3 or /dev/ttyUSB0')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--max-frames', type=int, default=0, help='0 means unlimited')
    args = parser.parse_args(argv)
    if args.max_frames < 0:
        parser.error('--max-frames must be nonnegative')
    import cv2
    import numpy as np
    algorithm = Algorithm(args.algorithm, args.task)
    output = configure_output(args.serial, args.baud)
    capture = log = None
    count = 0
    try:
        if args.results:
            log = open(args.results, 'x', encoding='utf-8')
        image = None
        if args.source.startswith('camera:'):
            capture = cv2.VideoCapture(int(args.source.split(':', 1)[1]))
        else:
            path = Path(args.source)
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'):
                image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f'Cannot decode image: {path}')
            else:
                capture = cv2.VideoCapture(str(path))
        if capture is not None and not capture.isOpened():
            raise ValueError('Cannot open video or camera')
        while not args.max_frames or count < args.max_frames:
            frame_id = count
            if capture is not None:
                ok, bgr = capture.read()
                if not ok:
                    if args.source.startswith('camera:') or count == 0:
                        raise RuntimeError('Camera/video returned no frame')
                    break
            else:
                bgr = image
            started = time.monotonic()
            result = algorithm.run(bgr)
            elapsed = (time.monotonic()-started)*1000
            record = dict(frame=frame_id, elapsed_ms=round(elapsed, 2), **result)
            encoded = json.dumps(record, ensure_ascii=False, allow_nan=False)
            output.printf(encoded)
            if log:
                log.write(encoded+'\n')
                log.flush()
            count += 1
            if args.show:
                cv2.imshow('Patrol vision', bgr)
                if cv2.waitKey(0 if image is not None else 1) & 0xff == ord('q'):
                    break
            if image is not None:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if capture is not None:
            capture.release()
        if log is not None:
            log.close()
        if args.show:
            cv2.destroyAllWindows()
        close_output()
    return 0
