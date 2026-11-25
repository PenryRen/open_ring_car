#!/usr/bin/env python3
"""本地模拟裁判机：接收 ``/api/hello`` 与 ``/api/report``，把收到的数据落盘。

只依赖 Python 标准库，车上（Python 3.8）和开发机（3.13）都能直接跑。
用途是**在没有真实裁判机时验证上报链路**，行为尽量贴近真实接口：

* ``POST /api/hello``  —— 返回 ``{"ok": true, "message": "通信正常", ...}``
* ``POST /api/report`` —— ``multipart/form-data``，普通字段
  ``team/task/sub_id/result/extra`` + 重复文件字段 ``images``
* 队伍名不一致或裁判台锁定 → **403**（真实裁判机语义）
* ``task`` 不在任务表里 → **400**
* 图片按 ``images/0001_capture_1.jpg`` 落盘，元数据写 ``reports.jsonl``
* 浏览器打开 ``http://127.0.0.1:18080/`` 可以看到收件箱和大图

典型用法::

    python3 tools/mock_judge.py --port 18080 --out /tmp/mock_judge

    # 另开终端，用客户端自测
    PYTHONPATH=src python3 -m open_ring_car.referee selftest \
        --url http://127.0.0.1:18080 --team 本地调试战队

调试失败路径::

    python3 tools/mock_judge.py --lock                 # 全部 403
    python3 tools/mock_judge.py --team 别的队伍          # 队伍不匹配 403
    python3 tools/mock_judge.py --fail-first 2         # 前 2 次请求返回 500，验证重试
    python3 tools/mock_judge.py --slow 3               # 每次请求延迟 3 秒，验证超时
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlparse

# 与 referee.uploader.TASKS 保持一致（此处复制一份，避免依赖包导入路径）。
TASKS = {
    'crowd': '人群数量识别',
    'sign': '指示牌识别与响应',
    'trash': '垃圾桶状态识别',
    'fire': '楼宇火灾识别',
    'plate': '车辆车牌识别',
    'temperature': '楼宇异常温度识别',
    'meter': '站房仪表读取',
    'ebike': '电动车状态识别',
}

_NAME_RE = re.compile(r'name="([^"]*)"')
_FILENAME_RE = re.compile(r'filename="([^"]*)"')


# ---------------------------------------------------------------------------
# multipart/form-data 解析（标准库，无 cgi 依赖，兼容 3.13）
# ---------------------------------------------------------------------------
def parse_boundary(content_type):
    for piece in (content_type or '').split(';'):
        piece = piece.strip()
        if piece.lower().startswith('boundary='):
            value = piece[len('boundary='):].strip()
            return value.strip('"').encode('utf-8', 'replace')
    return None


def parse_multipart(body, boundary):
    """把 multipart 请求体拆成 ``[(name, filename, data), ...]``。"""
    delim = b'--' + boundary
    positions = []
    index = body.find(delim)
    while index != -1:
        after = index + len(delim)
        tail = body[after:after + 2]
        if tail == b'\r\n' or tail == b'--':
            positions.append(index)
        index = body.find(delim, index + 1)

    parts = []
    for order, start in enumerate(positions):
        head_end = start + len(delim)
        if body[head_end:head_end + 2] == b'--':
            break
        head_end += 2
        end = positions[order + 1] if order + 1 < len(positions) else len(body)
        if end < head_end:
            continue
        segment = body[head_end:end]
        if segment.endswith(b'\r\n'):
            segment = segment[:-2]
        header_blob, separator, data = segment.partition(b'\r\n\r\n')
        if not separator:
            continue
        headers = header_blob.decode('utf-8', 'replace')
        name_match = _NAME_RE.search(headers)
        if name_match is None:
            continue
        filename_match = _FILENAME_RE.search(headers)
        parts.append((name_match.group(1),
                      filename_match.group(1) if filename_match else None,
                      data))
    return parts


def sniff_suffix(data, filename):
    """按魔数定扩展名，避免客户端把 PNG 起名成 .jpg。"""
    if data.startswith(b'\xff\xd8\xff'):
        return '.jpg'
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        return '.png'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return '.webp'
    if data.startswith(b'BM'):
        return '.bmp'
    suffix = Path(filename or '').suffix.lower()
    return suffix if suffix in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'} else '.bin'


def now_text():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def parse_form(content_type, body):
    """同时支持 multipart/form-data 与 urlencoded（无图片时 requests 用后者）。"""
    ctype = (content_type or '').lower()
    boundary = parse_boundary(ctype)
    if boundary is not None:
        fields = {}
        files = []
        for name, filename, data in parse_multipart(body, boundary):
            if filename is not None:
                files.append((name, filename, data))
            else:
                fields[name] = data.decode('utf-8', 'replace')
        return fields, files, None

    if 'application/x-www-form-urlencoded' in ctype or not ctype:
        try:
            pairs = parse_qsl(body.decode('utf-8'), keep_blank_values=True)
        except UnicodeDecodeError as exc:
            return None, None, '请求体不是合法 UTF-8: %s' % exc
        return dict(pairs), [], None

    return None, None, '需要 multipart/form-data 或 urlencoded'


# ---------------------------------------------------------------------------
# 状态
# ---------------------------------------------------------------------------
class Store:
    def __init__(self, out_dir):
        self.out = Path(out_dir).expanduser().resolve()
        self.images = self.out / 'images'
        self.images.mkdir(parents=True, exist_ok=True)
        self.ledger = self.out / 'reports.jsonl'
        self.lock = threading.Lock()
        self.seq = 0
        self.reports = []
        self.requests = 0
        self.fail_first = 0

    def next_seq(self):
        with self.lock:
            self.seq += 1
            return self.seq

    def record(self, entry):
        with self.lock:
            self.reports.append(entry)
        line = json.dumps(entry, ensure_ascii=False)
        with self.lock, self.ledger.open('a', encoding='utf-8') as handle:
            handle.write(line + '\n')

    def should_fail(self):
        with self.lock:
            self.requests += 1
            if self.requests <= self.fail_first:
                return True
            return False


# ---------------------------------------------------------------------------
# HTTP 处理
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = 'MockJudge/1.0'
    protocol_version = 'HTTP/1.1'

    # -- 由 main() 注入 ---------------------------------------------------- #
    store = None
    options = None

    # -- 工具 -------------------------------------------------------------- #
    def log_message(self, fmt, *args):  # 默认日志太吵，改走 _log
        pass

    def _log(self, text):
        if not self.options.quiet:
            print('[%s] %s' % (now_text(), text), flush=True)

    def _json(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        length = self.headers.get('Content-Length')
        if length is None:
            self._json(411, {'ok': False, 'message': '需要 Content-Length'})
            return None
        try:
            length = int(length)
        except ValueError:
            self._json(400, {'ok': False, 'message': 'Content-Length 非法'})
            return None
        if length <= 0:
            return b''
        return self.rfile.read(length)

    def _throttle(self):
        if self.options.slow > 0:
            time.sleep(self.options.slow)
        if self.store.should_fail():
            self._log('模拟故障：返回 500（第 %d 次请求）' % self.store.requests)
            self._json(500, {'ok': False, 'message': 'mock 故障注入'})
            return False
        return True

    # -- 路由 -------------------------------------------------------------- #
    def _guard(self, handler):
        """任何未捕获异常都回 500 并打印栈，避免连接被直接重置。"""
        try:
            handler()
        except BrokenPipeError:
            pass
        except Exception as exc:  # noqa: BLE001 - 模拟机只求可观测
            import traceback
            traceback.print_exc()
            try:
                self._json(500, {'ok': False,
                                 'message': 'mock 内部错误: %s' % exc})
            except Exception:  # pragma: no cover
                pass

    def do_GET(self):
        self._guard(self._route_get)

    def do_POST(self):
        self._guard(self._route_post)

    def _route_get(self):
        path = urlparse(self.path).path
        if path in ('/', '/index.html'):
            self._dashboard()
        elif path == '/api/health':
            self._json(200, {'ok': True, 'reports': len(self.store.reports)})
        elif path == '/api/reports':
            with self.store.lock:
                payload = list(self.store.reports)
            self._json(200, {'ok': True, 'count': len(payload),
                             'reports': payload})
        elif path.startswith('/images/'):
            self._image(path[len('/images/'):])
        else:
            self._json(404, {'ok': False, 'message': '未知路径'})

    def _route_post(self):
        path = urlparse(self.path).path
        if path == '/api/hello':
            self._hello()
        elif path == '/api/report':
            self._report()
        else:
            self._json(404, {'ok': False, 'message': '未知路径'})

    # -- /api/hello -------------------------------------------------------- #
    def _hello(self):
        body = self._body()
        if body is None:
            return
        team = ''
        try:
            payload = json.loads(body.decode('utf-8')) if body else {}
            if isinstance(payload, dict):
                team = str(payload.get('team') or '')
        except (UnicodeDecodeError, ValueError):
            self._json(400, {'ok': False, 'message': '请求体不是合法 JSON'})
            return
        if not self._throttle():
            return

        expected = self.options.team
        if self.options.lock:
            self._log('hello 被拒绝：裁判台已锁定')
            self._json(403, {'ok': False, 'message': '裁判台已锁定'})
            return
        if expected and team != expected:
            self._log('hello 被拒绝：team=%r 期望 %r' % (team, expected))
            self._json(403, {'ok': False, 'message': '队伍名不一致'})
            return

        self._log('hello ok team=%s' % (team or '(未提供)'))
        self._json(200, {'ok': True, 'message': '通信正常', 'team': team,
                         'server': 'mock-judge', 'time': now_text()})

    # -- /api/report ------------------------------------------------------- #
    def _report(self):
        body = self._body()
        if body is None:
            return
        if not self._throttle():
            return

        fields, files, problem = parse_form(
            self.headers.get('Content-Type', ''), body)
        if fields is None:
            self._json(400, {'ok': False, 'message': problem})
            return

        team = fields.get('team', '')
        task = fields.get('task', '')
        sub_id = fields.get('sub_id', '')
        result = fields.get('result', '')
        extra = fields.get('extra', '')

        if self.options.lock:
            self._log('report 被拒绝：裁判台已锁定')
            self._json(403, {'ok': False, 'message': '裁判台已锁定'})
            return
        expected = self.options.team
        if expected and team != expected:
            self._log('report 被拒绝：team=%r 期望 %r' % (team, expected))
            self._json(403, {'ok': False, 'message': '队伍名不一致'})
            return
        if self.options.strict_task and task not in TASKS:
            self._log('report 被拒绝：未知 task=%r' % task)
            self._json(400, {'ok': False, 'message': '未知任务: %s' % task})
            return
        if not result:
            self._json(400, {'ok': False, 'message': 'result 不能为空'})
            return
        if len(files) > 32:
            self._json(400, {'ok': False, 'message': '图片过多'})
            return

        seq = self.store.next_seq()
        saved = []
        for order, (_name, filename, data) in enumerate(files, 1):
            suffix = sniff_suffix(data, filename)
            stem = Path(filename or 'image').name
            stem = re.sub(r'[^\w.-]', '_', stem)
            if stem.lower().endswith(suffix):
                stem = stem[:-len(suffix)]
            target = self.store.images / ('%04d_%02d_%s%s'
                                          % (seq, order, stem, suffix))
            target.write_bytes(data)
            saved.append({
                'field': _name,
                'filename': filename,
                'mime_suffix': suffix,
                'bytes': len(data),
                'sha256': hashlib.sha256(data).hexdigest()[:16],
                'saved': str(target.relative_to(self.store.out)),
            })

        entry = {
            'seq': seq,
            'time': now_text(),
            'remote': self.client_address[0],
            'team': team,
            'task': task,
            'task_name': TASKS.get(task, ''),
            'sub_id': sub_id,
            'result': result,
            'extra': extra,
            'image_count': len(saved),
            'images': saved,
            'ok': True,
        }
        self.store.record(entry)
        self._log('#%d report task=%s sub=%s team=%s images=%d | %s'
                  % (seq, task or '-', sub_id or '-', team or '-', len(saved),
                     result[:40]))
        self._json(200, {'ok': True, 'message': '接收成功', 'seq': seq,
                         'image_count': len(saved),
                         'images': [item['saved'] for item in saved],
                         'time': now_text()})

    # -- 静态图片 ---------------------------------------------------------- #
    def _image(self, name):
        name = unquote(name)
        target = (self.store.images / Path(name).name)
        if not target.is_file():
            self._json(404, {'ok': False, 'message': '图片不存在'})
            return
        data = target.read_bytes()
        suffix = target.suffix.lower()
        mime = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                '.png': 'image/png', '.webp': 'image/webp',
                '.bmp': 'image/bmp'}.get(suffix, 'application/octet-stream')
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # -- 收件箱页面 -------------------------------------------------------- #
    def _dashboard(self):
        with self.store.lock:
            reports = list(reversed(self.store.reports))
        rows = []
        for entry in reports:
            images = ''.join(
                '<a href="/images/%s" target="_blank">'
                '<img src="/images/%s" alt="%s"></a>'
                % (html.escape(Path(item['saved']).name),
                   html.escape(Path(item['saved']).name),
                   html.escape(item['filename'] or ''))
                for item in entry['images'])
            rows.append(
                '<tr><td>%d</td><td>%s</td><td>%s</td><td>%s</td>'
                '<td>%s</td><td>%s</td><td>%d</td><td class="imgs">%s</td></tr>'
                % (entry['seq'], html.escape(entry['time']),
                   html.escape(entry['task'] or '-'),
                   html.escape(entry['sub_id'] or '-'),
                   html.escape(entry['team'] or '-'),
                   html.escape(entry['result'] or ''),
                   entry['image_count'], images))
        body = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>模拟裁判机收件箱</title>
<style>
body{font-family:system-ui,"Noto Sans CJK SC",sans-serif;margin:24px;color:#1f2937}
h1{font-size:20px;margin:0 0 4px}
p.meta{color:#6b7280;margin:0 0 16px;font-size:13px}
table{border-collapse:collapse;width:100%%;font-size:13px}
th,td{border-bottom:1px solid #e5e7eb;padding:8px;text-align:left;vertical-align:top}
th{background:#f9fafb;position:sticky;top:0}
td.imgs img{height:64px;margin-right:6px;border:1px solid #e5e7eb;border-radius:4px}
td.imgs a{display:inline-block}
</style></head><body>
<h1>模拟裁判机收件箱</h1>
<p class="meta">共 %d 条上报 · 数据目录 %s · 本页每 2 秒自动刷新</p>
<table><thead><tr><th>#</th><th>时间</th><th>task</th><th>sub_id</th>
<th>队伍</th><th>result</th><th>图片</th><th>证据</th></tr></thead>
<tbody>%s</tbody></table>
<script>setTimeout(function(){location.reload()},2000)</script>
</body></html>''' % (len(reports), html.escape(str(self.store.out)),
                     ''.join(rows) or
                     '<tr><td colspan="8">还没有收到上报</td></tr>')
        data = body.encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        description='本地模拟裁判机（只依赖标准库）')
    parser.add_argument('--host', default='0.0.0.0',
                        help='监听地址，默认 0.0.0.0')
    parser.add_argument('--port', type=int, default=18080,
                        help='监听端口，默认 18080；0 表示随机端口')
    parser.add_argument('--out', default='~/.ros/open_ring_car/mock_judge',
                        help='数据目录，默认 ~/.ros/open_ring_car/mock_judge')
    parser.add_argument('--team', default='',
                        help='只接受该队伍名；留空接受任意队伍')
    parser.add_argument('--lock', action='store_true',
                        help='模拟裁判台锁定，所有请求返回 403')
    parser.add_argument('--strict-task', action='store_true', default=True,
                        help='校验 task 是否在任务表内（默认开启）')
    parser.add_argument('--no-strict-task', dest='strict_task',
                        action='store_false', help='关闭 task 校验')
    parser.add_argument('--fail-first', type=int, default=0, metavar='N',
                        help='前 N 次请求返回 500，用于验证客户端重试')
    parser.add_argument('--slow', type=float, default=0.0, metavar='SEC',
                        help='每次请求延迟指定秒数，用于验证超时')
    parser.add_argument('--quiet', action='store_true', help='不打印每条请求')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    store = Store(args.out)
    store.fail_first = max(0, int(args.fail_first))

    Handler.store = store
    Handler.options = args

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    host, port = server.server_address[:2]
    shown = '127.0.0.1' if host in ('0.0.0.0', '::') else host

    print('模拟裁判机已启动: http://%s:%d/' % (shown, port))
    print('数据目录: %s' % store.out)
    print('收件箱  : http://%s:%d/    (自动刷新)' % (shown, port))
    print('自检    : PYTHONPATH=src python3 -m open_ring_car.referee '
          'hello --url http://%s:%d --team %s'
          % (shown, port, args.team or '本地调试战队'))
    if args.team:
        print('只接受队伍: %s' % args.team)
    if args.lock:
        print('⚠️ 已开启 --lock，所有请求都会返回 403')
    if store.fail_first:
        print('⚠️ 前 %d 次请求将返回 500' % store.fail_first)
    print('Ctrl+C 退出\n', flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n收到 Ctrl+C，正在关闭…')
    finally:
        server.shutdown()
        server.server_close()
        print('已收到 %d 条上报，数据在 %s'
              % (len(store.reports), store.out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
