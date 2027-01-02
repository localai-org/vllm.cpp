#!/usr/bin/env bash
# Window-1 inner: runs INSIDE the exclusive flock hold.
set -u
LOGS=/tmp/nemochonk-tt-w9-logs
cd "$WT" || exit 3
echo "$(date -Is) window1 open (flock held, pid $$)" >> "$LOGS/run1-exits.log"
"$LUWEN_RESET" > "$LOGS/run1-reset.log" 2>&1
echo "$(date -Is) reset_exit=$?" >> "$LOGS/run1-exits.log"
sleep 15
rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory*
rm -rf "$HOME"/.cache/tt-metal-cache/*
echo "$(date -Is) shm cleared, tt-metal-cache wiped (window open)" >> "$LOGS/run1-exits.log"

# Leg 1a: the stage-1 probe family (fp8 q, S=64) — the probe-proven arm.
taskset -c 32-63 "$PROBE" > "$LOGS/run1-probe.log" 2>&1
echo "$(date -Is) probe_exit=$?" >> "$LOGS/run1-exits.log"

# Leg 1b: the rig's W9 stage-2 cases at the recorded-crash shape
# (bf16 q, S=12, topk 8): case 5 (byte path), 5b (geometry refusal), 5c
# (deep-underflow floor). The select_plan question for case 5 lives here.
taskset -c 32-63 "$BUILD/tests/test_nemochonk_tt" -tc='*W9 stage-2*' \
  > "$LOGS/run1-rig-w9.log" 2>&1
echo "$(date -Is) rig_w9_exit=$?" >> "$LOGS/run1-exits.log"
echo "$(date -Is) window1 close" >> "$LOGS/run1-exits.log"
