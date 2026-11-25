"""Synchronous client for an independently selected Python interpreter."""
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from .ipc import VERSION, MAX_IMAGE, ProcessFailure, InferenceFailure, send, receive, transfer, validate_result


class VisionProcess:
    def __init__(self, algorithm, python='', output=None, startup_timeout=120., frame_timeout=10.):
        for timeout in (startup_timeout, frame_timeout):
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError('Vision timeouts must be finite and positive')
        self.output = output
        self.frame_timeout = frame_timeout
        self.lock = threading.Lock()
        self.closed = False
        self.number = 0
        self.last_detections = []
        self.child = None
        self.read_fd = self.write_fd = None
        executable = os.path.abspath(os.path.expanduser(python or sys.executable))
        if not os.path.isfile(executable) or not os.access(executable, os.X_OK):
            raise FileNotFoundError(f'Vision Python is not executable: {executable}')
        algorithm = str(Path(algorithm).expanduser().resolve(strict=True))
        env = os.environ.copy()
        for key in list(env):
            if key.startswith(('PYTHON', 'CONDA_', 'VIRTUAL_ENV', 'VISION_SERIAL_')) or key in ('AMENT_PREFIX_PATH', 'COLCON_PREFIX_PATH', 'ROS_PACKAGE_PATH'):
                env.pop(key, None)
        # Do not resolve the executable symlink: its venv location selects the environment.
        env['PATH'] = os.path.dirname(executable) + os.pathsep + os.defpath
        for key in ('LD_LIBRARY_PATH', 'CMAKE_PREFIX_PATH'):
            if key in env:
                env[key] = os.pathsep.join(p for p in env[key].split(os.pathsep) if not p.startswith('/opt/ros/'))
        request_read, self.write_fd = os.pipe()
        self.read_fd, response_write = os.pipe()
        command = [executable, '-I', '-u', '-m', 'patrol_vision.worker', str(request_read), str(response_write)]
        if not python:
            # ROS installs this pure Python package in its overlay, outside system site-packages.
            root = str(Path(__file__).resolve().parent.parent)
            command = [executable, '-I', '-u', '-c',
                       'import sys,runpy; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module("patrol_vision.worker",run_name="__main__")',
                       root, str(request_read), str(response_write)]
        try:
            try:
                self.child = subprocess.Popen(command, pass_fds=(request_read, response_write),
                                              env=env, stdin=subprocess.DEVNULL)
            finally:
                os.close(request_read)
                os.close(response_write)
            os.set_blocking(self.read_fd, False)
            os.set_blocking(self.write_fd, False)
            deadline = time.monotonic() + startup_timeout
            hello = self._receive(deadline)
            if hello.get('type') != 'hello' or hello.get('version') != VERSION:
                raise ProcessFailure('Vision protocol version mismatch; reinstall the same repository vision package')
            self.python_version = hello.get('python', '')
            send(self.write_fd, {'type': 'start', 'version': VERSION, 'algorithm': algorithm}, deadline)
            response = self._receive(deadline)
            if response.get('type') == 'startup_error':
                raise ProcessFailure(f"Vision worker failed to initialize: {response.get('error')}")
            if response.get('type') != 'ready':
                raise ProcessFailure('Vision worker failed to initialize')
        except BaseException:
            self.close()
            raise

    def _receive(self, deadline):
        while True:
            message = receive(self.read_fd, deadline)
            if message.get('type') != 'output':
                return message
            if not isinstance(message.get('text'), str):
                raise ProcessFailure('Invalid output event')
            error = None
            try:
                if self.output is None:
                    print(message['text'], end='', flush=True)
                else:
                    self.output.printf('%s', message['text'])
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            send(self.write_fd, {'type': 'output_ack', 'error': error}, deadline)

    def run(self, image, tasks=None, session=None):
        import numpy as np
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size or image.nbytes > MAX_IMAGE:
            raise ValueError('Expected nonempty uint8 BGR image within 128 MiB')
        with self.lock:
            if self.closed:
                raise ProcessFailure('Vision worker is closed')
            deadline = time.monotonic() + self.frame_timeout
            self.number += 1
            try:
                send(self.write_fd, {'type': 'frame', 'id': self.number, 'shape': list(image.shape), 'size': image.nbytes, 'tasks': tasks, 'session': session}, deadline)
                transfer(self.write_fd, image.tobytes(), deadline=deadline)
                response = self._receive(deadline)
                if response.get('id') != self.number:
                    raise ProcessFailure('Vision response request ID mismatch')
                if response.get('type') == 'error' and isinstance(response.get('error'), str):
                    raise InferenceFailure(response['error'])
                if response.get('type') != 'result':
                    raise ProcessFailure('Unexpected vision response')
                from .types import DetectionResult
                try:
                    values = response.get('detections', [])
                    if not isinstance(values, list):
                        raise ValueError('detections must be a list')
                    self.last_detections = [DetectionResult(**v) for v in values]
                except (TypeError, ValueError, KeyError) as exc:
                    raise ProcessFailure(f'Invalid display detections: {exc}') from exc
                return validate_result(response.get('result'))
            except (ProcessFailure, OSError):
                self.close()
                raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.child is not None and self.child.poll() is None:
            try:
                send(self.write_fd, {'type': 'close'}, time.monotonic()+.1)
                # GPU runtimes may need several seconds to release contexts at exit.
                self.child.wait(timeout=3)
            except (ProcessFailure, OSError, subprocess.TimeoutExpired):
                self.child.terminate()
                try:
                    self.child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.child.kill()
                    self.child.wait(timeout=1)
        for fd in (self.read_fd, self.write_fd):
            if fd is not None:
                os.close(fd)
        self.read_fd = self.write_fd = None
