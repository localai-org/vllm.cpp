#!/usr/bin/env bash
# Window-3 inner: runs INSIDE the exclusive flock hold. The binary was built
# from the MUTATED source before this window; the restore + sha check +
# rebuild happen after this window closes (host-side, no card needed).
set -u
LOGS=/tmp/nemochonk-tt-w9-logs
cd "$WT" || exit 3
echo "$(date -Is) window3 open (flock held, pid $$)" >> "$LOGS/run4-exits.log"
"$LUWEN_RESET" > "$LOGS/run4-reset.log" 2>&1
echo "$(date -Is) reset_exit=$?" >> "$LOGS/run4-exits.log"
sleep 15
rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory*
echo "$(date -Is) shm cleared" >> "$LOGS/run4-exits.log"
# The focused case-5 gate under the mutated compose: expect RED (the band).
taskset -c 32-63 "$BUILD/tests/test_nemochonk_tt" \
  -tc='*an FP8 ** pattern consumes the packed FP8 rows*' \
  > "$LOGS/run4-mut-rig.log" 2>&1
echo "$(date -Is) mut_rig_exit=$?" >> "$LOGS/run4-exits.log"
echo "$(date -Is) window3 close" >> "$LOGS/run4-exits.log"
