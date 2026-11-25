"""后台 worker：领取 job → 推理 → 聚合 → 上报。

独立于 ROS 进程运行，因此推理慢、网络卡都不会影响行车。用法见
``scripts/vision_worker.py`` 或 ``python -m open_ring_car.perception.worker``。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .aggregate import aggregate, should_report
from .config import load_vision_config
from .jobs import (append_ledger, claim_job, fail_job, finish_job, load_job,
                   prune_old_runs, read_ledger, route_done, safe_name,
                   scan_queue)


def log(text, quiet=False):
    if not quiet:
        print('[vision-worker %s] %s' % (time.strftime('%H:%M:%S'), text),
              flush=True)


# --------------------------------------------------------------------------- #
# 运行目录
# --------------------------------------------------------------------------- #
def latest_run(evidence_dir):
    root = Path(evidence_dir).expanduser()
    if not root.is_dir():
        return None
    candidates = [path for path in root.iterdir()
                  if path.is_dir() and (path / 'queue').is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def wait_for_run(evidence_dir, timeout, quiet=False):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = latest_run(evidence_dir)
        if found is not None:
            return found
        time.sleep(0.5)
    raise SystemExit('等待运行目录超时: %s' % evidence_dir)


# --------------------------------------------------------------------------- #
# 上报
# --------------------------------------------------------------------------- #
class Reporter:
    def __init__(self, cfg, run_dir, quiet=False):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.quiet = quiet
        self.sent = {(row.get('station'), row.get('task'))
                     for row in read_ledger(run_dir) if row.get('ok')}
        from open_ring_car import referee

        referee.configure(**cfg['report'])
        self.referee = referee

    def report(self, decision, job):
        key = (decision.sub_id, decision.task)
        if key in self.sent:
            log('跳过重复上报: %s/%s' % key, self.quiet)
            return None

        if not should_report(decision, self.cfg):
            entry = {
                'time': time.time(), 'station': decision.sub_id,
                'task': decision.task, 'ok': False, 'skipped': True,
                'reason': '结论不稳定，仅留档', 'text': decision.text,
                'extra': decision.extra, 'images': decision.images,
                'status_code': None, 'attempts': 0, 'error': None,
            }
            append_ledger(self.run_dir, entry)
            log('结论不稳定，未上报: %s/%s | %s'
                % (decision.sub_id, decision.task, decision.extra), self.quiet)
            return entry

        result = self.referee.send(
            task=decision.task,
            result=decision.text,
            imgs=decision.images or None,
            sub_id=decision.sub_id,
            extra=decision.extra,
        )
        entry = {
            'time': time.time(), 'station': decision.sub_id,
            'task': decision.task, 'ok': bool(result.ok),
            'status_code': result.status_code, 'attempts': result.attempts,
            'error': result.error, 'text': decision.text,
            'extra': decision.extra, 'images': decision.images,
        }
        append_ledger(self.run_dir, entry)
        if result.ok:
            self.sent.add(key)
            log('上报成功: %s/%s 图片%d张'
                % (decision.sub_id, decision.task, result.image_count),
                self.quiet)
        else:
            log('上报失败: %s/%s %s'
                % (decision.sub_id, decision.task,
                   result.error or result.status_code), self.quiet)
        return entry

    def close(self):
        try:
            self.referee.flush(30)
        except Exception:  # noqa: BLE001 - 收尾失败不应影响退出码
            pass
        try:
            self.referee.shutdown()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
# 站点累加器
# --------------------------------------------------------------------------- #
def _remap_images(obs, work_dir, done_dir):
    """把证据图路径从 work/ 换成 done/。"""
    source = str(work_dir)
    target = str(done_dir)
    for item in obs:
        if item.image.startswith(source):
            item.image = target + item.image[len(source):]


class StationState:
    def __init__(self, job):
        self.job = job
        self.obs = []
        self.jobs = 0
        self.last = time.monotonic()

    def extend(self, obs):
        self.obs.extend(obs)
        self.jobs += 1
        self.last = time.monotonic()


def save_station(run_dir, state, decision, report_entry):
    folder = Path(run_dir) / 'stations'
    folder.mkdir(parents=True, exist_ok=True)
    name = '%s__%s.json' % (safe_name(decision.sub_id), decision.task)
    payload = {
        'station': decision.sub_id,
        'task': decision.task,
        'jobs': state.jobs,
        'frames': len(state.obs),
        'frames_detail': [
            {'image': item.image, 'score': item.score,
             'people': list(item.people) if item.people else None,
             'plates': list(item.plates),
             'sign': item.sign}
            for item in state.obs
        ],
        'decision': decision.to_dict(),
        'report': report_entry,
    }
    with (folder / name).open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def flush_station(key, state, cfg, reporter, run_dir, quiet=False):
    decision = aggregate(state.job['task'], state.obs, state.job, cfg)
    report_entry = reporter.report(decision, state.job)
    save_station(run_dir, state, decision, report_entry)
    log('站点 %s/%s 聚合完成: ok=%s %s'
        % (key[0], key[1], decision.ok, decision.extra), quiet)
    return decision


# --------------------------------------------------------------------------- #
# 主循环
# --------------------------------------------------------------------------- #
def process_queue(run_dir, backend, cfg, stations, reporter, quiet=False):
    handled = 0
    for job_path in scan_queue(run_dir):
        work = claim_job(job_path, Path(run_dir) / 'work')
        if work is None:
            continue
        handled += 1
        try:
            job = load_job(work)
            obs = backend.run(work, job)
        except Exception as exc:  # noqa: BLE001 - 单个 job 失败不影响后续
            fail_job(work, {'error': '%s: %s' % (type(exc).__name__, exc),
                            'time': time.time()})
            log('job 失败 %s: %s' % (job_path.name, exc), quiet)
            continue

        done_dir = finish_job(work, {
            'frames': len(obs),
            'backend': getattr(backend, 'name', '?'),
            'observations': [
                {'image': item.image, 'score': item.score,
                 'people': list(item.people) if item.people else None,
                 'plates': list(item.plates), 'sign': item.sign}
                for item in obs
            ],
        })
        # job 已从 work/ 移到 done/，证据图路径必须跟着改，否则上报时找不到文件。
        _remap_images(obs, work, done_dir)

        key = (job['station'], job['task'])
        state = stations.get(key)
        if state is None:
            state = StationState(job)
            stations[key] = state
        state.extend(obs)

        if job.get('final'):
            flush_station(key, stations.pop(key), cfg, reporter, run_dir, quiet)
    return handled


def run(args):
    cfg = load_vision_config(args.config, args.package)
    if args.backend:
        cfg['backend'] = args.backend

    if args.run:
        run_dir = Path(args.run).expanduser().resolve()
        if not (run_dir / 'queue').is_dir():
            raise SystemExit('运行目录缺少 queue/: %s' % run_dir)
    else:
        run_dir = wait_for_run(cfg['evidence_dir'], args.wait, args.quiet)
    log('跟随运行目录 %s' % run_dir, args.quiet)
    log('后端 %s，裁判机 %s'
        % (cfg['backend'], cfg['report']['base_url']), args.quiet)

    removed = prune_old_runs(cfg['evidence_dir'], cfg.get('retention_days'))
    if removed:
        log('清理过期运行目录 %d 个' % len(removed), args.quiet)

    from .backends import build_backend

    backend = build_backend(cfg, override=args.backend)
    reporter = Reporter(cfg, run_dir, quiet=args.quiet)
    stations = {}
    started = time.monotonic()
    idle_limit = args.idle_exit
    last_activity = time.monotonic()

    try:
        while True:
            handled = process_queue(run_dir, backend, cfg, stations,
                                    reporter, args.quiet)
            if handled:
                last_activity = time.monotonic()

            quiet_s = cfg['station_quiet_s']
            for key, state in list(stations.items()):
                if time.monotonic() - state.last >= quiet_s:
                    flush_station(key, stations.pop(key), cfg, reporter,
                                  run_dir, args.quiet)

            done = route_done(run_dir)
            pending = scan_queue(run_dir)
            if done and not pending and not stations:
                log('路线已结束，队列清空，退出', args.quiet)
                break

            if args.once and not handled:
                log('--once 且当前无待处理任务，退出', args.quiet)
                break

            if idle_limit and time.monotonic() - last_activity > idle_limit:
                log('空闲超过 %.0f 秒，退出' % idle_limit, args.quiet)
                break

            time.sleep(args.interval)
    except KeyboardInterrupt:
        log('收到 Ctrl+C，处理剩余任务后退出', args.quiet)
        process_queue(run_dir, backend, cfg, stations, reporter, args.quiet)
        for key, state in list(stations.items()):
            flush_station(key, stations.pop(key), cfg, reporter, run_dir,
                          args.quiet)
    finally:
        backend.close()
        reporter.close()

    log('累计运行 %.1f 秒' % (time.monotonic() - started), args.quiet)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description='视觉识别与裁判上报后台 worker')
    parser.add_argument('--config', help='vision.yaml 路径')
    parser.add_argument('--package', help='open_ring_car 包根目录')
    parser.add_argument('--run', help='指定 evidence/<run_id> 目录')
    parser.add_argument('--wait', type=float, default=120.0,
                        help='等待运行目录出现的秒数，默认 120')
    parser.add_argument('--backend', choices=['aicar', 'sign', 'fake'],
                        help='强制后端；默认按任务自动选择')
    parser.add_argument('--once', action='store_true',
                        help='处理完当前队列后退出（离线回放用）')
    parser.add_argument('--idle-exit', type=float, default=0.0,
                        help='无活动超过该秒数后退出，默认 0 表示不退出')
    parser.add_argument('--interval', type=float, default=0.2,
                        help='队列轮询间隔，默认 0.2 秒')
    parser.add_argument('--quiet', action='store_true')
    return parser


def main(argv=None):
    return run(build_parser().parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
