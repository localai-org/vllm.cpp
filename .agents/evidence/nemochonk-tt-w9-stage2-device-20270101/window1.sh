#!/usr/bin/env bash
# W9 stage-2 DEVICE WINDOW 1 (leg 1): the FP8 rig cases at the recorded-crash
# shape + the stage-1 probe family re-proof. Ritual per the spec's device
# window list and the stage-1 recorded countermeasure: the fuser gap-poll
# loop (a foreign metalium-rs suite holds /dev/tenstorrent/0 WITHOUT the
# flock), then flock, luwen reset + 15 s settle, shm cleanup, cache wipe,
# source-root CWD, TT_METAL_RUNTIME_ROOT, taskset -c 32-63.
set -u
LOGS=/tmp/nemochonk-tt-w9-logs
export WT=/home/lu_zero/Sources/vllm.cpp-w9wave
export BUILD=/tmp/nemochonk-tt-w9-device-build
export PROBE=/tmp/nemochonk-tt-w9-device-probe/probe_sdpa_exec
export LUWEN_RESET=/home/lu_zero/Sources/tt/luwen/target/release/reset
export TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium

for attempt in 1 2 3 4 5; do
  waited=0
  while true; do
    holders=$(fuser /dev/tenstorrent/0 2>/dev/null | tr -d ' [:space:]')
    [ -z "$holders" ] && break
    waited=$((waited+15))
    [ $waited -ge 1500 ] && { echo "$(date -Is) FUSER_GAP_TIMEOUT after ${waited}s — BLOCKED holders=[$holders]"; exit 2; }
    sleep 15
  done
  flock -x -w 300 "$HOME/gpu.lock" /tmp/nemochonk-tt-w9-logs/window1-inner.sh && break
  echo "$(date -Is) flock attempt $attempt failed; re-poll"
done
echo "$(date -Is) window1 complete"
