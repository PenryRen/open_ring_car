"""命令行工具：自检、单条上报、整链路自测。

用法::

    # 需要先把 <包>/src 加进 PYTHONPATH，或在 catkin devel 环境里运行
    python -m open_ring_car.referee hello
    python -m open_ring_car.referee report --task plate \
        --result "1号停车位车牌号为苏A12345" --sub-id 1号停车位 --image plate.jpg
    python -m open_ring_car.referee selftest

配置优先级：命令行参数 > 环境变量（REFEREE_URL 等）> config.json。
``--config`` 可显式指定 JSON 配置文件（对应环境变量 REFEREE_CONFIG）。
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Sequence

from .settings import RefereeSettings
from .uploader import TASKS, RefereeUploader


def _utf8_streams() -> None:
    """Windows 控制台默认 GBK，这里强制 UTF-8 避免中文播报乱码。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, 'reconfigure', None)
        if reconfigure is not None:
            try:
                reconfigure(encoding='utf-8', errors='replace')
            except (ValueError, OSError):  # pragma: no cover
                pass


def _make_png(color: tuple = (235, 242, 252),
              border_color: tuple = (47, 107, 255),
              width: int = 640, height: int = 360, border: int = 8) -> bytes:
    """用标准库生成一张示意 PNG，自测不依赖 Pillow / OpenCV。"""
    line = bytes(border_color) * width
    middle = (bytes(border_color) * border
              + bytes(color) * (width - 2 * border)
              + bytes(border_color) * border)
    rows = [line] * border + [middle] * (height - 2 * border) + [line] * border
    raw = b''.join(b'\x00' + row for row in rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack('>I', len(data)) + tag + data
                + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF))

    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
            + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


def _build_uploader(args: argparse.Namespace) -> RefereeUploader:
    overrides: dict = {}
    if getattr(args, 'url', None):
        overrides['base_url'] = args.url
    if getattr(args, 'team', None):
        overrides['team'] = args.team
    if getattr(args, 'timeout', None):
        overrides['timeout'] = args.timeout
    if getattr(args, 'retries', None) is not None:
        overrides['retries'] = args.retries
    if getattr(args, 'quiet', False):
        overrides['quiet'] = True
    settings = RefereeSettings.from_env(
        config_path=getattr(args, 'config', None), **overrides)
    return RefereeUploader(settings)


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _cmd_hello(uploader: RefereeUploader, _args: argparse.Namespace) -> int:
    result = uploader.hello()
    _print_json(result.to_dict())
    return 0 if result.ok else 1


def _read_result(args: argparse.Namespace) -> str:
    if args.result_file:
        return Path(args.result_file).expanduser().read_text(
            encoding='utf-8').strip()
    return args.result or ''


def _cmd_report(uploader: RefereeUploader, args: argparse.Namespace) -> int:
    result = uploader.send(
        task=args.task,
        result=_read_result(args),
        imgs=args.image or None,
        sub_id=args.sub_id,
        extra=args.extra,
    )
    _print_json(result.to_dict())
    return 0 if result.ok else 1


def _cmd_selftest(uploader: RefereeUploader, args: argparse.Namespace) -> int:
    print('目标裁判机: %s | 队伍: %s'
          % (uploader.settings.base_url, uploader.settings.team))
    failures = 0

    if not args.skip_hello:
        hello = uploader.hello()
        _print_json(hello.to_dict())
        if not hello.ok:
            failures += 1

    if not args.no_images:
        palette = [(235, 242, 252), (232, 246, 238), (252, 240, 232)]
        for index in (1, 2, 3):
            result = uploader.send(
                'plate', '%d号停车场车牌号为苏A1234%d' % (index, index),
                img=_make_png(palette[(index - 1) % len(palette)]),
                sub_id='%d号停车位' % index, extra='自测单图')
            print('[plate %d号位] ok=%s 图片数=%d %s'
                  % (index, result.ok, result.image_count, result.error or ''))
            failures += 0 if result.ok else 1

        images = [_make_png(palette[i % len(palette)], border=12 + i * 4)
                  for i in range(3)]
        result = uploader.send(
            'crowd', '社区内共有16人，其中A街8人、B街8人，发现2名非社区人员',
            imgs=images, sub_id='A街区', extra='自测多图')
        print('[crowd 多图] ok=%s 图片数=%d %s'
              % (result.ok, result.image_count, result.error or ''))
        failures += 0 if result.ok else 1
    else:
        result = uploader.send(
            'sign', '前方是禁止直行指示牌', sub_id='自测', extra='仅文字')
        print('[sign 纯文字] ok=%s %s' % (result.ok, result.error or ''))
        failures += 0 if result.ok else 1

    print('\n自测结束：失败 %d 项' % failures)
    return 0 if failures == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    # SUPPRESS 保证子命令没重新给出参数时，不会用默认值覆盖写在子命令前的值。
    common.add_argument('--url', default=argparse.SUPPRESS,
                        help='裁判机地址，如 http://192.168.1.100:8080')
    common.add_argument('--team', default=argparse.SUPPRESS,
                        help='队伍名称（自检与上报必须一致）')
    common.add_argument('--timeout', type=float, default=argparse.SUPPRESS,
                        help='单次请求超时（秒）')
    common.add_argument('--retries', type=int, default=argparse.SUPPRESS,
                        help='网络错误/5xx 重试次数')
    common.add_argument('--config', default=argparse.SUPPRESS,
                        help='JSON 配置文件路径，默认读 ~/.config/referee/config.json')
    common.add_argument('--quiet', action='store_true',
                        default=argparse.SUPPRESS,
                        help='只输出结果，不打日志')

    parser = argparse.ArgumentParser(
        prog='python -m open_ring_car.referee',
        description='社区裁判机结果上传工具',
        parents=[common])
    subparsers = parser.add_subparsers(dest='command', required=True)

    hello = subparsers.add_parser('hello', parents=[common],
                                  help='通信自检 /api/hello')
    hello.set_defaults(func=_cmd_hello)

    report = subparsers.add_parser('report', parents=[common],
                                   help='上报一条识别结果 /api/report')
    report.add_argument('--task', required=True, choices=sorted(TASKS),
                        help='任务 ID：' + '、'.join(TASKS))
    report.add_argument('--result', help='播报文本')
    report.add_argument('--result-file',
                        help='从 UTF-8 文件读取播报文本（避免 shell 引号问题）')
    report.add_argument('--sub-id', default='', help='子点位，如 1号停车位')
    report.add_argument('--extra', default='', help='附注（可选）')
    report.add_argument('--image', action='append', default=[],
                        help='图片路径，可重复传入多张')
    report.set_defaults(func=_cmd_report)

    selftest = subparsers.add_parser(
        'selftest', parents=[common], help='依次自检、单图、多图上报')
    selftest.add_argument('--skip-hello', action='store_true',
                          help='跳过 /api/hello')
    selftest.add_argument('--no-images', action='store_true',
                          help='只发一条纯文字，不生成示意图片')
    selftest.set_defaults(func=_cmd_selftest)
    return parser


def main(argv: Sequence = None) -> int:
    _utf8_streams()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == 'report' and not (args.result or args.result_file):
        parser.error('report 需要 --result 或 --result-file')

    uploader = _build_uploader(args)
    try:
        if not uploader.settings.team:
            parser.error('未配置队伍名，请用 --team、REFEREE_TEAM 或 '
                         'config/referee.*.json 设置')
        return int(args.func(uploader, args))
    finally:
        uploader.close(timeout=3.0)


if __name__ == '__main__':  # pragma: no cover
    raise SystemExit(main())
