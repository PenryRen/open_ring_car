"""Private subprocess entry point; algorithm authors use the ordinary four functions."""
import os
import queue
import sys
import threading

from .ipc import VERSION, MAX_IMAGE, ProcessFailure, receive, send, transfer


class ForwardOutput:
    def __init__(self, request_fd, response_fd):
        self.request_fd, self.response_fd = request_fd, response_fd
        self.lock = threading.RLock()
        self.send_lock = threading.Lock()
        self.acks = queue.Queue()
        self.serial = None
        self.closed = False

    def send(self, message):
        with self.send_lock:
            send(self.response_fd, message)

    def printf(self, fmt, *args):
        text = ((fmt % args) if args else str(fmt)).rstrip('\r\n') + '\n'
        with self.lock:
            if self.closed:
                raise RuntimeError('Vision output is closed')
            self.send({'type': 'output', 'text': text})
            response = self.acks.get() if getattr(self, 'async_reader', False) else receive(self.request_fd)
            if isinstance(response, Exception):
                raise response
            if response.get('type') != 'output_ack':
                raise ProcessFailure('Expected output acknowledgement')
            if response.get('error'):
                raise OSError(response['error'])
            return len(text.encode('utf-8'))

    def close(self):
        self.closed = True


def main():
    request_fd, response_fd = int(sys.argv[1]), int(sys.argv[2])
    from . import output
    sink = ForwardOutput(request_fd, response_fd)
    output._default = sink
    try:
        if sys.version_info < (3, 10):
            raise RuntimeError('Vision requires Python >= 3.10')
        send(response_fd, {'type': 'hello', 'version': VERSION, 'python': sys.version})
        startup = receive(request_fd)
        if startup.get('type') != 'start' or startup.get('version') != VERSION:
            raise ProcessFailure('Protocol version mismatch; reinstall vision package')
        try:
            from .algorithm import Algorithm
            algorithm = Algorithm(startup['algorithm'])
            import numpy as np
        except Exception as exc:
            send(response_fd, {'type': 'startup_error', 'error': f'{type(exc).__name__}: {exc}'})
            return
        send(response_fd, {'type': 'ready'})
        requests = queue.Queue(maxsize=1)

        def read_requests():
            try:
                while True:
                    message = receive(request_fd)
                    kind = message.get('type')
                    if kind == 'output_ack':
                        sink.acks.put(message)
                        continue
                    if kind == 'close':
                        requests.put((message, None))
                        return
                    shape = message.get('shape')
                    if (kind != 'frame' or not isinstance(shape, list) or len(shape) != 3
                            or any(type(v) is not int or v <= 0 for v in shape) or shape[2] != 3):
                        raise ProcessFailure('Invalid image metadata')
                    size = shape[0] * shape[1] * 3
                    if size > MAX_IMAGE or message.get('size') != size:
                        raise ProcessFailure('Invalid image size')
                    requests.put((message, transfer(request_fd, size=size)))
            except Exception as exc:
                sink.acks.put(exc)
                requests.put((exc, None))

        sink.async_reader = True
        threading.Thread(target=read_requests, daemon=True).start()
        while True:
            message, raw = requests.get()
            if isinstance(message, Exception):
                raise message
            if message.get('type') == 'close':
                break
            image = np.frombuffer(raw, dtype=np.uint8).reshape(message['shape']).copy()
            try:
                tasks = message.get('tasks')
                result = algorithm.run(image, tasks=tasks, session=message.get('session'))
                sink.send({'type': 'result', 'id': message['id'], 'result': result, 'detections': algorithm.detections(image, tasks=tasks)})
            except Exception as exc:
                sink.send({'type': 'error', 'id': message['id'], 'error': f'{type(exc).__name__}: {exc}'})
    finally:
        output.close_output()
        os.close(request_fd)
        os.close(response_fd)


if __name__ == '__main__':
    main()
