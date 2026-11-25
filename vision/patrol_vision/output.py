"""Terminal / serial output for vision algorithms; importing this needs no ROS."""
import atexit
import json
import math
import os
import sys
import threading
from pathlib import Path


class VisionOutput:
    """UTF-8, newline-delimited output. Serial defaults to 115200 baud, 8N1.

    No port means terminal only. Serial errors raise OSError after terminal
    output; a failed or partial transmission is never reported as successful.
    """
    def __init__(self, port=None, baudrate=115200, stream=None, write_timeout=0.5, log_file=None):
        self.stream = sys.stdout if stream is None else stream
        self.serial = None
        self.closed = False
        self.lock = threading.RLock()
        self.log = None
        if port:
            try:
                import serial
            except ImportError as error:
                raise RuntimeError('Serial output requires python3-serial (pyserial)') from error
            self.serial = serial.Serial(
                port=port, baudrate=int(baudrate), bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE,
                timeout=0, write_timeout=write_timeout,
                xonxoff=False, rtscts=False, dsrdtr=False,
            )
        try:
            if log_file:
                path = Path(log_file).expanduser()
                path.parent.mkdir(parents=True, exist_ok=True)
                self.log = path.open('a', encoding='utf-8', buffering=1)
        except OSError:
            if self.serial is not None:
                self.serial.close()
            raise

    @classmethod
    def from_env(cls):
        return cls(port=os.environ.get('VISION_SERIAL_PORT') or None,
                   baudrate=int(os.environ.get('VISION_SERIAL_BAUD', '115200')))

    def printf(self, fmt, *args):
        """Python %-formatting, with a trailing newline added automatically.

        Returns UTF-8 byte count sent (or printed in terminal-only mode).
        A literal percent in a formatted string is written as %%.
        """
        text = (fmt % args) if args else str(fmt)
        text = text.rstrip('\r\n') + '\n'
        payload = text.encode('utf-8')
        with self.lock:
            if self.closed:
                raise RuntimeError('VisionOutput is closed')
            self.stream.write(text)
            self.stream.flush()
            if self.log is not None:
                self.log.write(text)
                self.log.flush()
            if self.serial is not None:
                try:
                    sent = self.serial.write(payload)
                    if sent != len(payload):
                        raise OSError(f'Partial serial write: {sent}/{len(payload)} bytes')
                except OSError as error:
                    raise OSError(f'Vision serial output failed: {error}') from error
        return len(payload)

    def result(self, category, label, confidence, **fields):
        """Print one structured result as a single JSON line to both outputs."""
        if not isinstance(label, str) or not label:
            raise ValueError('label must be nonempty text')
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('confidence must be within 0..1')
        payload = dict(category=category, label=label, confidence=confidence, **fields)
        return self.printf(json.dumps(payload, ensure_ascii=False, allow_nan=False))

    def person(self, label, confidence, track_id=''):
        return self.result('person', label, confidence, track_id=str(track_id))

    def plate(self, text, confidence):
        return self.result('license_plate', text, confidence)

    def traffic_light(self, state):
        from .types import validate_light
        return self.printf(json.dumps({'traffic_light': validate_light(state)}, ensure_ascii=False))

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                if self.serial is not None:
                    self.serial.close()
                if self.log is not None:
                    self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


_default = None
_default_lock = threading.RLock()


def configure_output(port=None, baudrate=115200, log_file=None):
    """Configure the module-level printf. Call once before starting workers."""
    global _default
    with _default_lock:
        if _default is not None:
            _default.close()
            _default = None
        _default = VisionOutput(port=port, baudrate=baudrate, log_file=log_file)
        return _default


def printf(fmt, *args):
    """Print to terminal and the configured serial port without any ROS calls."""
    global _default
    with _default_lock:
        if _default is None:
            _default = VisionOutput.from_env()
        return _default.printf(fmt, *args)


def close_output():
    global _default
    with _default_lock:
        if _default is not None:
            _default.close()
            _default = None


atexit.register(close_output)
