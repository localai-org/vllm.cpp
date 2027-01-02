#!/usr/bin/env bash
# W9 stage-2 DEVICE WINDOW 2 (leg 2): the FULL TT-tier sweep — one flock hold,
# per-gate reset (the W7 stage-2b pattern, device-sweep.sh). Gates in the
# spec's queued order: FULL test_nemochonk_tt at the byte-path state, FULL
# test_tenstorrent_backend (the dispositioned set is the only allowed
# failures), canaries w1/w2/w3, then the TT-build CPU tier.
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
  flock -x -w 300 "$HOME/gpu.lock" /tmp/nemochonk-tt-w9-logs/window2-inner.sh && break
  echo "$(date -Is) flock attempt $attempt failed; re-poll"
done
echo "$(date -Is) window2 complete"
