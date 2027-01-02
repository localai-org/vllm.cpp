#!/usr/bin/env bash
# Window-3b inner: the restored tree's focused case-5 gate, GREEN, on the card.
set -u
LOGS=/tmp/nemochonk-tt-w9-logs
cd "$WT" || exit 3
echo "$(date -Is) window3b open (flock held, pid $$)" >> "$LOGS/run4-exits.log"
"$LUWEN_RESET" > "$LOGS/run4-reset-green.log" 2>&1
echo "$(date -Is) reset_exit=$?" >> "$LOGS/run4-exits.log"
sleep 15
rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory*
taskset -c 32-63 "$BUILD/tests/test_nemochonk_tt" \
  -tc='*an FP8 ** pattern consumes the packed FP8 rows*' \
  > "$LOGS/run4-green-rerun.log" 2>&1
echo "$(date -Is) green_rerun_exit=$?" >> "$LOGS/run4-exits.log"
echo "$(date -Is) window3b close" >> "$LOGS/run4-exits.log"
