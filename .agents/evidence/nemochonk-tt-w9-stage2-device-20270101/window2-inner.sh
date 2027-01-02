#!/usr/bin/env bash
# Window-2 inner: runs INSIDE the exclusive flock hold; per-gate reset.
set -u
LOGS=/tmp/nemochonk-tt-w9-logs
cd "$WT" || exit 3
echo "$(date -Is) window2 open (flock held, pid $$)" >> "$LOGS/run2-exits.log"
rm -rf "$HOME"/.cache/tt-metal-cache/*
echo "$(date -Is) tt-metal-cache wiped (window open)" >> "$LOGS/run2-exits.log"

reset_card() {
  "$LUWEN_RESET" > "$LOGS/run2-reset-$1.log" 2>&1
  echo "$(date -Is) reset($1)_exit=$?" >> "$LOGS/run2-exits.log"
  sleep 15
  rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory*
}

reset_card nemochonktt
taskset -c 32-63 "$BUILD/tests/test_nemochonk_tt" > "$LOGS/run2-nemochonk-tt-full.log" 2>&1
echo "$(date -Is) nemochonk_tt_exit=$?" >> "$LOGS/run2-exits.log"

reset_card backend
taskset -c 32-63 "$BUILD/tests/test_tenstorrent_backend" > "$LOGS/run2-full-backend.log" 2>&1
echo "$(date -Is) full_backend_exit=$?" >> "$LOGS/run2-exits.log"

for w in w1 w2 w3; do
  reset_card "$w"
  taskset -c 32-63 "$BUILD/tests/test_qwen4_exp_tt_$w" > "$LOGS/run2-$w.log" 2>&1
  echo "$(date -Is) canary_${w}_exit=$?" >> "$LOGS/run2-exits.log"
done

# The TT-build CPU tier (the spec's queued list; runs with the card present).
for t in test_nemochonk test_model_registry test_nemochonk_forward; do
  taskset -c 32-63 "$BUILD/tests/$t" > "$LOGS/run2-ttbuild-$t.log" 2>&1
  echo "$(date -Is) ttbuild_${t}_exit=$?" >> "$LOGS/run2-exits.log"
done
echo "$(date -Is) window2 close" >> "$LOGS/run2-exits.log"
