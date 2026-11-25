#!/usr/bin/env python3
"""造一次假的运行目录：不接相机也能验证 worker → 裁判机链路。

    python3 tools/make_fake_run.py --out /tmp/evidence --run demo1

会生成 ``<out>/<run>/queue/*.job``（含占位 jpg）与 ``ROUTE_DONE``，
随后用 ``vision_worker.py --backend fake --once --run <out>/<run>`` 消费。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from open_ring_car.perception.jobs import JobWriter
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
    from open_ring_car.perception.jobs import JobWriter

PLAN = [
    # (station, task, final, shots, fake)
    ('A街区', 'crowd', False, 3, {'people': [16, 14, 2]}),
    ('A街区', 'crowd', True, 3, {'people': [16, 14, 2]}),
    ('1号停车位', 'plate', True, 3, {'plates': ['苏A12345']}),
    ('分岔口', 'sign', True, 3, {'sign': 'sign_left'}),
]


def make_cfg(evidence_dir):
    return {
        'evidence_dir': evidence_dir,
        'min_valid_frames': 3,
        'quality': {'enabled': False},
        'aggregate': {
            'people_consensus': 0.6,
            'people_total_spread': 1,
            'plate_min_votes': 2,
            'plate_consensus': 0.5,
            'plate_margin': 2.0,
            'sign_consensus': 0.6,
            'report_low_confidence': False,
        },
        'backend': 'fake',
        'report': {'max_images': 4},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description='生成假运行目录')
    parser.add_argument('--out', default='/tmp/open_ring_evidence')
    parser.add_argument('--run', default='demo')
    args = parser.parse_args(argv)

    writer = JobWriter(make_cfg(args.out), args.run)
    for index, (station, task, final, shots, fake) in enumerate(PLAN, 1):
        step = {'station': station, 'task': task, 'final': final,
                'confidence': 0.4, 'roi': None}
        folder = writer.begin(index, step)
        for number in range(1, shots + 1):
            # 占位数据；fake 后端不读像素。
            (folder / ('%02d.jpg' % number)).write_bytes(b'\xff\xd8\xff\xd9')
        writer.commit(folder, index, step, shots, extra={'fake': fake})

    writer.finish_run('done')
    print('已生成 %d 个 job: %s' % (len(PLAN), writer.root))
    print('消费命令: PYTHONPATH=src python3 scripts/vision_worker.py '
          '--backend fake --once --run %s' % writer.root)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
