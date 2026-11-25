#!/usr/bin/env bash
# 一键本地联调：拉起模拟裁判机 → 跑客户端自测 → 校验落盘 → 结束进程。
#
#   tools/test_referee_local.sh                # 正常链路
#   tools/test_referee_local.sh --with-negative # 额外验证队伍不匹配返回 403
#   PORT=18081 tools/test_referee_local.sh
#
# 退出码 0 表示全部通过。
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE="$(cd "$HERE/.." && pwd)"
PYTHON="${PYTHON:-python3}"
PORT="${PORT:-18080}"
TEAM="${TEAM:-本地调试战队}"
OUT="${OUT:-$HOME/.ros/open_ring_car/mock_judge_selftest}"
WITH_NEGATIVE=0

for arg in "$@"; do
  case "$arg" in
    --with-negative) WITH_NEGATIVE=1 ;;
    -h|--help)
      sed -n '2,10p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "未知参数: $arg" >&2; exit 2 ;;
  esac
done

rm -rf "$OUT"
mkdir -p "$OUT"

MOCK_PID=""
cleanup() {
  if [ -n "$MOCK_PID" ] && kill -0 "$MOCK_PID" 2>/dev/null; then
    kill -INT "$MOCK_PID" 2>/dev/null
    for _ in $(seq 1 30); do
      kill -0 "$MOCK_PID" 2>/dev/null || break
      sleep 0.1
    done
    kill -9 "$MOCK_PID" 2>/dev/null
  fi
}
trap cleanup EXIT

echo "== 1/4 启动模拟裁判机 (:${PORT}) =="
"$PYTHON" "$HERE/mock_judge.py" --port "$PORT" --out "$OUT" --team "$TEAM" \
  >"$OUT/mock.log" 2>&1 &
MOCK_PID=$!

READY=0
for _ in $(seq 1 50); do
  if "$PYTHON" - "$PORT" <<'PY' >/dev/null 2>&1
import sys, urllib.request
port = sys.argv[1]
urllib.request.urlopen('http://127.0.0.1:%s/api/health' % port, timeout=0.5)
PY
  then READY=1; break; fi
  sleep 0.2
done
if [ "$READY" -ne 1 ]; then
  echo "模拟裁判机启动失败：" >&2
  cat "$OUT/mock.log" >&2
  exit 1
fi
echo "   http://127.0.0.1:${PORT}/"

echo
echo "== 2/4 客户端自测（hello + 3 张单图 + 1 条多图）=="
PYTHONPATH="$PACKAGE/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON" -m open_ring_car.referee selftest \
  --url "http://127.0.0.1:${PORT}" --team "$TEAM" --timeout 5
RESULT=$?
if [ "$RESULT" -ne 0 ]; then
  echo "自测失败，退出码 $RESULT" >&2
  exit "$RESULT"
fi

if [ "$WITH_NEGATIVE" -eq 1 ]; then
  echo
  echo "== 附加：队伍名不匹配应被拒绝（403）=="
  set +e
  OUTPUT=$(PYTHONPATH="$PACKAGE/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON" -m open_ring_car.referee report --task sign \
    --result '负向用例' --url "http://127.0.0.1:${PORT}" --team '错误队伍' \
    --timeout 5 2>&1)
  NEG=$?
  set -e
  echo "$OUTPUT" | sed 's/^/   /'
  if [ "$NEG" -eq 0 ] || ! echo "$OUTPUT" | grep -q '403'; then
    echo "❌ 预期被 403 拒绝，实际退出码 $NEG" >&2
    exit 1
  fi
  echo "✓ 已按预期拒绝"
fi

echo
echo "== 3/4 校验落盘 =="
"$PYTHON" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
ledger = out / 'reports.jsonl'
if not ledger.is_file():
    print('❌ 没有 reports.jsonl'); sys.exit(1)
rows = [json.loads(line) for line in ledger.read_text(encoding='utf-8').splitlines() if line.strip()]
images = sorted((out / 'images').glob('*'))
ok_rows = [r for r in rows if r.get('ok')]
print('   上报 %d 条，其中成功 %d 条，图片 %d 张' % (len(rows), len(ok_rows), len(images)))
for r in rows:
    print('   #%d %-6s %-8s 图%d | %s' % (r['seq'], r['task'], r['sub_id'], r['image_count'], r['result'][:36]))
problems = []
if len(ok_rows) < 4:
    problems.append('成功上报少于 4 条')
if len(images) < 6:
    problems.append('图片少于 6 张（期望 3+3）')
for row in ok_rows:
    for item in row['images']:
        path = out / item['saved']
        if not path.is_file() or path.stat().st_size != item['bytes']:
            problems.append('图片缺失或大小不符: %s' % item['saved'])
    if row['task'] == 'crowd' and row['image_count'] != 3:
        problems.append('crowd 多图数量不是 3')
if problems:
    print('❌ ' + '；'.join(problems)); sys.exit(1)
print('   ✓ 数据与文件一致')
PY
CHECK=$?
if [ "$CHECK" -ne 0 ]; then
  exit "$CHECK"
fi

echo
echo "== 4/4 结束 =="
echo "收件箱页面地址：http://127.0.0.1:${PORT}/  （进程退出后页面关闭，数据仍保留）"
echo "原始数据：$OUT/reports.jsonl"
echo "证据图片：$OUT/images/"

cleanup
trap - EXIT
echo
echo "✅ 本地模拟裁判机联调通过"
echo "提示：现有数据不会自动清空；重新运行前会删除 $OUT"
