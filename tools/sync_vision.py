#!/usr/bin/env python3
"""从 Ros2_Car 同步视觉代码（不含权重）到本包 ``vision/``。

权重体积大，默认不复制；用 ``--with-models`` 或 ``AICAR_WEIGHTS_DIR`` 单独提供。

    python3 tools/sync_vision.py --source ~/jupyter/ai_car/Ros2_Car/vision
    python3 tools/sync_vision.py --source ... --with-models
    python3 tools/sync_vision.py --check        # 只检查现有文件是否齐全

复制后 ``config/vision.yaml`` 的 ``vision.algorithm`` 仍指向
``vision/ai_car_algorithm.py``，无需修改。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
TARGET = PACKAGE / 'vision'

SKIP_NAMES = {'__pycache__', '.git', 'models.zip', 'models.tar.gz'}
SKIP_SUFFIXES = {'.pyc', '.pyo'}

REQUIRED = [
    'ai_car_algorithm.py',
    'aicar/__init__.py',
    'patrol_vision/__init__.py',
]


def iter_source(source, with_models):
    for path in source.rglob('*'):
        if any(part in SKIP_NAMES for part in path.parts):
            continue
        if path.suffix in SKIP_SUFFIXES:
            continue
        relative = path.relative_to(source)
        if relative.parts[0] == 'models' and not with_models:
            continue
        if path.is_file():
            yield path, relative


def check():
    problems = []
    for name in REQUIRED:
        target = TARGET / name
        if not target.is_file():
            problems.append('缺少 %s' % target)
    models = TARGET / 'models'
    if not models.is_dir() or not any(models.iterdir()):
        problems.append('缺少权重目录 %s（用 --with-models 或设置 '
                        'AICAR_WEIGHTS_DIR）' % models)
    if problems:
        for item in problems:
            print('✗ ' + item)
        return 1
    print('✓ 视觉代码与权重齐全: %s' % TARGET)
    return 0


def sync(source, with_models, force):
    if not (source / 'ai_car_algorithm.py').is_file():
        print('源目录不是 Ros2_Car/vision: %s' % source, file=sys.stderr)
        return 2
    copied = 0
    skipped = 0
    for path, relative in iter_source(source, with_models):
        target = TARGET / relative
        if target.exists() and not force:
            skipped += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied += 1
    print('已复制 %d 个文件到 %s（跳过已存在 %d 个）'
          % (copied, TARGET, skipped))
    if not with_models:
        print('提示：权重未复制。用 --with-models 复制，或设置 '
              'AICAR_WEIGHTS_DIR 指向已有权重目录。')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description='同步 Ros2_Car 视觉代码')
    parser.add_argument('--source', default='',
                        help='Ros2_Car/vision 绝对路径')
    parser.add_argument('--with-models', action='store_true',
                        help='同时复制 models/ 权重（约 270 MB）')
    parser.add_argument('--force', action='store_true',
                        help='覆盖已存在的文件')
    parser.add_argument('--check', action='store_true',
                        help='只检查必需文件是否存在')
    args = parser.parse_args(argv)

    if args.check:
        return check()
    if not args.source:
        parser.error('需要 --source 或 --check')
    return sync(Path(args.source).expanduser().resolve(),
                args.with_models, args.force)


if __name__ == '__main__':
    raise SystemExit(main())
