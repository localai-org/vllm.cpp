#!/usr/bin/env bash
# W9 stage-2 DEVICE WINDOW 3 (leg 4, the card mutation): the composed-row
# scale corruption must go RED on the card through the REAL kernel.
set -u
LOGS=/tmp/nemochonk-tt-w9-logs
export WT=/home/lu_zero/Sources/vllm.cpp-w9wave
export BUILD=/tmp/nemochonk-tt-w9-device-build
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
  flock -x -w 300 "$HOME/gpu.lock" /tmp/nemochonk-tt-w9-logs/window3-inner.sh && break
  echo "$(date -Is) flock attempt $attempt failed; re-poll"
done
echo "$(date -Is) window3 complete"
