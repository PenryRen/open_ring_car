#!/usr/bin/env bash
# 端到端验证：假运行目录 → fake 后端 → 聚合 → 模拟裁判机。
#
#   tools/test_pipeline_local.sh
#   PYTHON=~/miniconda3/envs/aicar/bin/python tools/test_pipeline_local.sh
#   PORT=18086 tools/test_pipeline_local.sh
#
# 不需要相机、模型、ROS。退出码 0 表示整条链路通过。
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE="$(cd "$HERE/.." && pwd)"
PYTHON="${PYTHON:-python3}"
PORT="${PORT:-18085}"
TEAM="${TEAM:-本地调试战队}"
WORK="${WORK:-$(mktemp -d /tmp/ring_pipeline.XXXXXX)}"
EVIDENCE="$WORK/evidence"
RUN_ID="demo$(date +%H%M%S)"
CONFIG="$WORK/vision.yaml"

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

echo "工作目录: $WORK"

echo
echo "== 1/5 启动模拟裁判机 (:${PORT}) =="
"$PYTHON" "$HERE/mock_judge.py" --port "$PORT" --out "$WORK/judge" \
  --team "$TEAM" --quiet >"$WORK/judge.log" 2>&1 &
MOCK_PID=$!
READY=0
for _ in $(seq 1 50); do
  if "$PYTHON" - "$PORT" <<'PY' >/dev/null 2>&1
import sys, urllib.request
urllib.request.urlopen('http://127.0.0.1:%s/api/health' % sys.argv[1], timeout=0.5)
PY
  then READY=1; break; fi
  sleep 0.2
done
if [ "$READY" -ne 1 ]; then
  echo "模拟裁判机启动失败：" >&2; cat "$WORK/judge.log" >&2; exit 1
fi

cat >"$CONFIG" <<YAML
report:
  base_url: http://127.0.0.1:${PORT}
  team: ${TEAM}
  timeout: 5.0
  retries: 1
YAML

echo
echo "== 2/5 生成假运行目录 =="
PYTHONPATH="$PACKAGE/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON" "$HERE/make_fake_run.py" --out "$EVIDENCE" --run "$RUN_ID"
RUN_DIR="$EVIDENCE/$RUN_ID"

echo
echo "== 3/5 运行 worker（fake 后端）=="
PYTHONPATH="$PACKAGE/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON" "$PACKAGE/scripts/vision_worker.py" \
  --config "$CONFIG" --backend fake --run "$RUN_DIR" --once
WORKER=$?
if [ "$WORKER" -ne 0 ]; then
  echo "worker 退出码 $WORKER" >&2
  exit "$WORKER"
fi

echo
echo "== 4/5 校验流水线产物 =="
"$PYTHON" - "$RUN_DIR" "$WORK/judge" <<'PY'
import json, sys
from pathlib import Path

run_dir, judge_dir = Path(sys.argv[1]), Path(sys.argv[2])
problems = []

ledger = run_dir / 'reports.jsonl'
if not ledger.is_file():
    print('❌ 缺少 reports.jsonl'); sys.exit(1)
rows = [json.loads(line) for line in ledger.read_text(encoding='utf-8').splitlines() if line.strip()]
ok_rows = [row for row in rows if row.get('ok')]

done = sorted((run_dir / 'done').glob('*'))
stations = sorted((run_dir / 'stations').glob('*.json'))
queue_left = list((run_dir / 'queue').glob('*.job'))
work_left = list((run_dir / 'work').glob('*'))

print('   队列已清空        : %s' % (not queue_left and not work_left))
print('   job 归档          : %d' % len(done))
print('   站点结论文件      : %d' % len(stations))
print('   上报成功          : %d 条' % len(ok_rows))
for row in rows:
    print('   - %-5s %-8s ok=%-5s %s' % (row['task'], row['station'], row['ok'], row.get('error') or ''))

if queue_left or work_left:
    problems.append('队列未清空')
if len(done) != 4:
    problems.append('job 归档应为 4 个，实际 %d' % len(done))
if len(stations) != 3:
    problems.append('站点结论应为 3 个，实际 %d' % len(stations))
if len(ok_rows) != 3:
    problems.append('成功上报应为 3 条，实际 %d' % len(ok_rows))
if not (run_dir / 'ROUTE_DONE').is_file():
    problems.append('缺少 ROUTE_DONE')

# 同一 station 两批照片只应产生一次 crowd 上报
crowd = [row for row in ok_rows if row['task'] == 'crowd']
if len(crowd) != 1:
    problems.append('crowd 应合并为 1 条，实际 %d' % len(crowd))
elif '16人' not in crowd[0]['text']:
    problems.append('crowd 文案异常: %s' % crowd[0]['text'])

judge_ledger = judge_dir / 'reports.jsonl'
if not judge_ledger.is_file():
    problems.append('裁判机没收到上报')
else:
    received = [json.loads(line) for line in judge_ledger.read_text(encoding='utf-8').splitlines() if line.strip()]
    print('   裁判机收到        : %d 条' % len(received))
    if len(received) != 3:
        problems.append('裁判机收到应为 3 条，实际 %d' % len(received))
    for row in received:
        if row.get('team') != '本地调试战队':
            problems.append('队伍名不符: %s' % row.get('team'))
            break

if problems:
    print('❌ ' + '；'.join(problems))
    sys.exit(1)
print('   ✓ 队列、归档、聚合、上报均符合预期')
PY
CHECK=$?
if [ "$CHECK" -ne 0 ]; then
  echo "产物校验失败" >&2
  exit "$CHECK"
fi

echo
echo "== 5/5 结束 =="
echo "上报账本: $RUN_DIR/reports.jsonl"
echo "站点结论: $RUN_DIR/stations/"
echo "裁判机数据: $WORK/judge/"
cleanup
trap - EXIT
echo
echo "✅ 视觉流水线端到端验证通过"
