"""路线节点与 worker 之间的文件队列协议。

目录结构::

    <evidence>/<run_id>/
    ├── run.json               运行元数据与配置快照
    ├── queue/<seq>-<station>.job   原子出现，worker 只认 .job
    ├── work/                  worker 领取后 rename 到此
    ├── done/<seq>-<station>/ 每帧原始结果与聚合结论
    ├── failed/
    ├── reports.jsonl         已提交的上报账本（防重复）
    └── ROUTE_DONE            路线结束标记

写入顺序是「先建 ``<seq>-<station>.tmp/`` 目录 → 逐张写图 → 最后写 job.json →
整个目录 rename 成 ``.job``」。worker 不会读到半成品，进程被 kill 也只留下 .tmp。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

JOB_VERSION = 1
_UNSAFE = re.compile(r'[^\w\u4e00-\u9fff.-]+')


def safe_name(text, fallback='station'):
    cleaned = _UNSAFE.sub('_', str(text or '')).strip('._')
    return (cleaned or fallback)[:64]


def _write_json(path, payload):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


class JobWriter:
    """路线侧写队列。一次 ``run`` 对应一个实例。"""

    def __init__(self, cfg, run_id):
        self.cfg = cfg
        self.run_id = run_id
        self.root = Path(cfg['evidence_dir']).expanduser() / run_id
        self.queue = self.root / 'queue'
        self.work = self.root / 'work'
        self.done = self.root / 'done'
        self.failed = self.root / 'failed'
        for folder in (self.queue, self.work, self.done, self.failed):
            folder.mkdir(parents=True, exist_ok=True)
        _write_json(self.root / 'run.json', {
            'version': JOB_VERSION,
            'run_id': run_id,
            'started_at': time.time(),
            'config': {
                'min_valid_frames': cfg['min_valid_frames'],
                'quality': cfg['quality'],
                'aggregate': cfg['aggregate'],
                'backend': cfg['backend'],
            },
        })

    # -- 写入 -------------------------------------------------------------- #
    def begin(self, index, step):
        """建立临时目录，返回写入路径。"""
        folder = self.queue / ('%04d-%s.tmp' % (index, safe_name(step['station'])))
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        return folder

    def save(self, folder, bridge, msg, number):
        """把 ROS 图像消息存成 JPEG；失败返回 False（不中断路线）。"""
        import cv2

        try:
            image = bridge.imgmsg_to_cv2(msg, 'bgr8')
            target = folder / ('%02d.jpg' % number)
            if not cv2.imwrite(str(target), image):
                return False
            return True
        except Exception:  # noqa: BLE001 - 单帧失败不应终止路线
            return False

    def commit(self, folder, index, step, saved, extra=None):
        """写 job.json 并把整个目录原子 rename 成 ``.job``。"""
        images = ['%02d.jpg' % number for number in range(1, saved + 1)]
        payload = {
            'version': JOB_VERSION,
            'job_id': '%s-%04d' % (self.run_id, index),
            'run_id': self.run_id,
            'seq': index,
            'station': step['station'],
            'task': step['task'],
            'sub_id': step['station'],
            'final': bool(step.get('final', False)),
            'shots': saved,
            'confidence': step.get('confidence', 0.4),
            'roi': step.get('roi'),
            'timeout_s': step.get('timeout_s'),
            'captured_at': time.time(),
            'images': images,
        }
        if extra:
            payload.update(extra)
        _write_json(folder / 'job.json', payload)
        target = self.queue / ('%04d-%s.job' % (index, safe_name(step['station'])))
        if target.exists():
            target = self.queue / ('%04d-%s-%s.job'
                                   % (index, safe_name(step['station']),
                                      self.run_id))
        os.replace(folder, target)
        return target

    def abort(self, folder):
        shutil.rmtree(folder, ignore_errors=True)

    # -- 收尾 -------------------------------------------------------------- #
    def finish_run(self, status='done', detail=''):
        _write_json(self.root / 'ROUTE_DONE', {
            'status': status,
            'detail': detail,
            'finished_at': time.time(),
        })


# --------------------------------------------------------------------------- #
# worker 侧
# --------------------------------------------------------------------------- #
def scan_queue(run_dir):
    """按序号返回待处理的 .job 路径（job 本身是一个目录）。"""
    queue = Path(run_dir) / 'queue'
    if not queue.is_dir():
        return []
    jobs = [path for path in queue.iterdir() if path.suffix == '.job']
    return sorted(jobs, key=lambda path: path.name)


def claim_job(job_path, work_dir):
    """把 .job 原子 rename 到 work/；已被别的 worker 拿走则返回 None。"""
    job_path = Path(job_path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    target = work_dir / job_path.name
    if target.exists():
        # 已有同名条目说明另一个 worker 正在处理，绝不能删掉它。
        return None
    try:
        os.replace(job_path, target)
    except (FileNotFoundError, OSError):
        return None
    return target


def load_job(job_dir):
    with (Path(job_dir) / 'job.json').open(encoding='utf-8') as handle:
        return json.load(handle)


def finish_job(job_dir, payload):
    """把结果写进 done/<name>/ 并从 work/ 移走。"""
    job_dir = Path(job_dir)
    done_dir = job_dir.parent.parent / 'done' / job_dir.name
    if done_dir.exists():
        shutil.rmtree(done_dir, ignore_errors=True)
    done_dir.parent.mkdir(parents=True, exist_ok=True)
    _write_json(job_dir / 'result.json', payload)
    os.replace(job_dir, done_dir)
    return done_dir


def fail_job(job_dir, payload):
    job_dir = Path(job_dir)
    failed_dir = job_dir.parent.parent / 'failed' / job_dir.name
    if failed_dir.exists():
        shutil.rmtree(failed_dir, ignore_errors=True)
    failed_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_json(job_dir / 'error.json', payload)
    except OSError:
        pass
    try:
        os.replace(job_dir, failed_dir)
    except OSError:
        pass
    return failed_dir


def route_done(run_dir):
    return (Path(run_dir) / 'ROUTE_DONE').is_file()


def append_ledger(run_dir, entry):
    path = Path(run_dir) / 'reports.jsonl'
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def read_ledger(run_dir):
    path = Path(run_dir) / 'reports.jsonl'
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def prune_old_runs(evidence_dir, keep_days):
    """删除超过保留期的旧 run 目录（只在 worker 启动时执行）。"""
    if not keep_days or keep_days <= 0:
        return []
    root = Path(evidence_dir).expanduser()
    if not root.is_dir():
        return []
    deadline = time.time() - keep_days * 86400
    removed = []
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        stamp = folder.stat().st_mtime
        if stamp < deadline:
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(folder.name)
    return removed
