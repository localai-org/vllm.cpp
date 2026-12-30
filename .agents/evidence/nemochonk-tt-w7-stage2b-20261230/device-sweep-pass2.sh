#!/usr/bin/env bash
# W7 stage-2b pass 2: the TT-enabled-build CPU tier (the binaries the pass-1
# script called did not exist in /tmp/nk-w7b-tt — see the pass-1 deviations
# note). Runs strictly after the pass-1 sweep releases $HOME/gpu.lock; this
# script queues on the same flock. Proper per-command exit capture this time.
set -u
LOGS=/tmp/nemochonk-tt-w7-logs
WT=/home/lu_zero/Sources/vllm.cpp-stage2b
TT=/tmp/nk-w7b-tt/tests
LUWEN_RESET=/home/lu_zero/Sources/tt/luwen/target/release/reset
export TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium

exec 9>"$HOME/gpu.lock"
if ! flock -x -w 10800 9; then
  echo "$(date -Is) FLOCK_TIMEOUT — BLOCKED" >> "$LOGS/device-exits2.log"
  exit 42
fi
echo "$(date -Is) flock acquired (pass 2, pid $$)" >> "$LOGS/device-exits2.log"

cd "$WT"
for t in test_nemochonk test_model_registry test_nemochonk_forward; do
  "$LUWEN_RESET" > "$LOGS/reset2-$t.log" 2>&1
  r=$?
  sleep 15
  rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory* 2>/dev/null
  taskset -c 32-63 "$TT/$t" > "$LOGS/dev2-$t.log" 2>&1
  rc=$?
  echo "$(date -Is) $t reset_exit=$r run_exit=$rc" >> "$LOGS/device-exits2.log"
done
echo "$(date -Is) pass-2 complete" >> "$LOGS/device-exits2.log"
