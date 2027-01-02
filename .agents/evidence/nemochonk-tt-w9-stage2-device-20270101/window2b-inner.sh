#!/usr/bin/env bash
# Window-2b inner: the sanitized FULL rig on the card.
set -u
LOGS=/tmp/nemochonk-tt-w9-logs
cd "$WT" || exit 3
echo "$(date -Is) window2b open (flock held, pid $$)" >> "$LOGS/run3-exits.log"
"$LUWEN_RESET" > "$LOGS/run3-reset.log" 2>&1
echo "$(date -Is) reset_exit=$?" >> "$LOGS/run3-exits.log"
sleep 15
rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory*
VT_POOL_BYPASS=1 taskset -c 32-63 "$SAN/tests/test_nemochonk_tt" \
  > "$LOGS/run3-san-rig.log" 2>&1
echo "$(date -Is) san_rig_exit=$?" >> "$LOGS/run3-exits.log"
echo "$(date -Is) window2b close" >> "$LOGS/run3-exits.log"
