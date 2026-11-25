#!/usr/bin/env python3
"""切换裁判机配置：本地模拟 / 实际比赛。

裁判机客户端的配置优先级是「显式参数 > 环境变量 > config.json > 默认值」，
本脚本只负责把选中的配置档写入 ``config.json`` 的默认读取位置
（``~/.config/referee/config.json``，或 ``$XDG_CONFIG_HOME/referee/config.json``），
这样 worker、命令行自测、临时脚本都会自动用同一份配置。

用法::

    python3 tools/use_referee.py --list
    python3 tools/use_referee.py local          # 切到本地模拟裁判机
    python3 tools/use_referee.py match          # 切到实际比赛裁判机
    python3 tools/use_referee.py ./my.json       # 用任意配置文件
    python3 tools/use_referee.py --show          # 只打印当前生效配置

切换后如需临时覆盖，仍可用环境变量（优先级更高）::

    REFEREE_URL=http://10.0.0.5:8080 REFEREE_TEAM=我们的队伍 python3 ...
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
PROFILES = {
    'local': PACKAGE / 'config' / 'referee.local.json',
    'match': PACKAGE / 'config' / 'referee.match.json',
}
REQUIRED = {'base_url', 'team'}


def target_path():
    base = Path(os.environ.get('XDG_CONFIG_HOME') or
                (Path.home() / '.config'))
    return base / 'referee' / 'config.json'


def load(path):
    data = json.loads(Path(path).expanduser().read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('配置文件必须是 JSON 对象: %s' % path)
    missing = sorted(REQUIRED - set(data))
    if missing:
        raise ValueError('配置缺少字段 %s: %s' % (','.join(missing), path))
    return data


def describe(path):
    try:
        data = load(path)
    except (OSError, ValueError) as exc:
        return '无法读取 %s: %s' % (path, exc)
    return json.dumps(data, ensure_ascii=False, indent=2)


def show():
    path = target_path()
    print('配置文件: %s' % path)
    if not path.is_file():
        print('（尚未生成，请先运行 use_referee.py local|match）')
        return 1
    print(describe(path))
    for key in ('REFEREE_URL', 'REFEREE_TEAM', 'REFEREE_CONFIG'):
        if os.environ.get(key):
            print('环境变量 %s=%s（优先级高于配置文件）'
                  % (key, os.environ[key]))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='切换裁判机配置（local / match / 自定义 JSON）')
    parser.add_argument('profile', nargs='?',
                        help='local、match 或任意 JSON 路径')
    parser.add_argument('--list', action='store_true', help='列出可用配置档')
    parser.add_argument('--show', action='store_true', help='显示当前配置')
    parser.add_argument('--dry-run', action='store_true',
                        help='只打印将写入的内容，不实际写入')
    args = parser.parse_args(argv)

    if args.list:
        for name, path in PROFILES.items():
            print('%-6s %s' % (name, path))
            print(describe(path))
        return 0

    if args.show or not args.profile:
        return show()

    name = args.profile
    source = PROFILES.get(name, Path(name).expanduser())
    if not source.is_file():
        print('找不到配置档: %s' % source, file=sys.stderr)
        print('可用: %s' % '、'.join(sorted(PROFILES)), file=sys.stderr)
        return 2

    data = load(source)
    if data.get('team', '').startswith('这里填'):
        print('⚠️ %s 里的队伍名还是占位符，请先填真实队伍名' % source,
              file=sys.stderr)

    if args.dry_run:
        print('将写入 %s：\n%s' % (target_path(),
                                  json.dumps(data, ensure_ascii=False,
                                             indent=2)))
        return 0

    destination = target_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        shutil.copy2(destination, destination.with_suffix('.json.bak'))
    destination.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n',
                           encoding='utf-8')

    print('已切换裁判机配置 → %s' % destination)
    print('base_url: %s' % data['base_url'])
    print('team    : %s' % data['team'])
    print('配置文件备份在 %s' % destination.with_suffix('.json.bak'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
