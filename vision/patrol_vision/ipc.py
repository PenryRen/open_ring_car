"""Versioned local pipe framing. No ROS, sockets, pickle or image compression."""
import json
import os
import select
import struct
import time

VERSION = 3
MAX_JSON = 1024 * 1024
MAX_IMAGE = 128 * 1024 * 1024


class ProcessFailure(RuntimeError):
    pass


class InferenceFailure(RuntimeError):
    pass


def transfer(fd, data=None, size=0, deadline=None):
    chunks = []
    offset = 0
    length = len(data) if data is not None else size
    while offset < length:
        timeout = None if deadline is None else max(0, deadline - time.monotonic())
        ready = select.select([fd] if data is None else [], [fd] if data is not None else [], [], timeout)
        if not (ready[0] or ready[1]):
            raise ProcessFailure('Vision pipe timed out')
        try:
            if data is None:
                chunk = os.read(fd, min(length-offset, 65536))
                if not chunk:
                    raise ProcessFailure('Vision worker pipe closed; check worker logs and installed dependencies')
                chunks.append(chunk)
                offset += len(chunk)
            else:
                offset += os.write(fd, data[offset:offset+65536])
        except BlockingIOError:
            continue
        except OSError as exc:
            raise ProcessFailure(f'Vision pipe failed: {exc}') from exc
    return b''.join(chunks) if data is None else None


def send(fd, message, deadline=None):
    payload = json.dumps(message, ensure_ascii=False, allow_nan=False).encode('utf-8')
    if len(payload) > MAX_JSON:
        raise ProcessFailure('Vision JSON message is too large')
    transfer(fd, struct.pack('!I', len(payload)) + payload, deadline=deadline)


def receive(fd, deadline=None):
    size = struct.unpack('!I', transfer(fd, size=4, deadline=deadline))[0]
    if not 0 < size <= MAX_JSON:
        raise ProcessFailure('Invalid vision message size')
    try:
        value = json.loads(transfer(fd, size=size, deadline=deadline).decode('utf-8'))
        if not isinstance(value, dict):
            raise ValueError('Expected object')
        return value
    except (ValueError, UnicodeError) as exc:
        raise ProcessFailure('Invalid vision JSON') from exc


def validate_result(value):
    from .types import SceneResult, PeopleResult, PlateResult, validate_light
    required = {'scene', 'traffic_light', 'people', 'plates'}
    optional = {'garbage', 'gauge', 'fire', 'bike'}
    try:
        if not required <= set(value) or set(value) - required - optional:
            raise ValueError('Invalid result fields')
        scene = value['scene']
        if set(scene) != {'categories'} or not isinstance(scene['categories'], list):
            raise ValueError('Invalid categories')
        return dict(scene=SceneResult(set(scene['categories'])).to_dict(),
                    traffic_light=validate_light(value['traffic_light']),
                    people=PeopleResult(**value['people']).to_dict(),
                    plates=PlateResult(**value['plates']).to_dict(),
                    **{key: _validate_extra(key, value[key])
                       for key in optional & set(value)})
    except (ValueError, TypeError, KeyError) as exc:
        raise ProcessFailure(f'Invalid vision result: {exc}') from exc


def _validate_extra(key, value):
    """扩展任务结果：必须是含 ``status`` 的普通字典（``ok`` / ``failed``）。"""
    if not isinstance(value, dict) or value.get('status') not in ('ok', 'failed'):
        raise ValueError(f'Invalid {key} result')
    return value
