#!/usr/bin/env bash
# W7 stage-2b device gate sweep on the P150 — one flock hold for the whole sweep.
# Ritual per spec nemochonk-nano-tt-w7-dsa.md ## Gates (lines 286-312):
# flock -x $HOME/gpu.lock; luwen reset + 15 s settle; TT_UMD_LOCK + tt_device shm
# cleanup; tt-metal-cache wipe (window open); worktree source root CWD;
# TT_METAL_RUNTIME_ROOT; taskset -c 32-63 per gate run.
set -u
LOGS=/tmp/nemochonk-tt-w7-logs
WT=/home/lu_zero/Sources/vllm.cpp-stage2b
TT=/tmp/nk-w7b-tt/tests
LUWEN_RESET=/home/lu_zero/Sources/tt/luwen/target/release/reset
CKPT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview
export TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium

exec 9>"$HOME/gpu.lock"
if ! flock -x -w 900 9; then
  echo "$(date -Is) FLOCK_TIMEOUT(900s) — BLOCKED, not fighting the lock" | tee -a "$LOGS/device-exits.log"
  exit 42
fi
echo "$(date -Is) flock acquired (pid $$)" >> "$LOGS/device-exits.log"

reset_card() {
  "$LUWEN_RESET" > "$LOGS/reset-$1.log" 2>&1
  echo "$(date -Is) reset($1) exit=$?" >> "$LOGS/device-exits.log"
  sleep 15
  rm -f /dev/shm/TT_UMD_LOCK.*
  rm -f /dev/shm/tt_device_*_memory*
}

cd "$WT"
rm -rf "$HOME"/.cache/tt-metal-cache/* 2>/dev/null
echo "$(date -Is) tt-metal-cache wiped (window open)" >> "$LOGS/device-exits.log"

# 1. FULL test_tenstorrent_backend — the dispositioned set is the only allowed failures.
reset_card full
taskset -c 32-63 "$TT/test_tenstorrent_backend" > "$LOGS/dev-full-backend.log" 2>&1
echo "$(date -Is) full exit=$?" >> "$LOGS/device-exits.log"

# 2. Blast-radius canaries (the W4 w1/w2/w3 binaries).
for w in w1 w2 w3; do
  reset_card "$w"
  taskset -c 32-63 "$TT/test_qwen4_exp_tt_$w" > "$LOGS/dev-$w.log" 2>&1
  echo "$(date -Is) $w exit=$?" >> "$LOGS/device-exits.log"
done

# 3. test_nemochonk_tt at HEAD with the card present (the static-init device
#    probe runs; no VT_TT_DISABLE).
reset_card nemochonktt
taskset -c 32-63 "$TT/test_nemochonk_tt" > "$LOGS/dev-nemochonk_tt.log" 2>&1
echo "$(date -Is) nemochonk_tt exit=$?" >> "$LOGS/device-exits.log"

# 4. The CPU tier from the TT-enabled build (the W4 canary set, at HEAD).
reset_card ttcpu
taskset -c 32-63 "$TT/test_nemochonk" > "$LOGS/dev-tt-test_nemochonk.log" 2>&1
echo "$(date -Is) tt-test_nemochonk exit=$?" >> "$LOGS/device-exits.log"
taskset -c 32-63 "$TT/test_model_registry" > "$LOGS/dev-tt-test_model_registry.log" 2>&1
echo "$(date -Is) tt-test_model_registry exit=$?" >> "$LOGS/device-exits.log"
taskset -c 32-63 "$TT/test_nemochonk_forward" > "$LOGS/dev-tt-test_nemochonk_forward.log" 2>&1
echo "$(date -Is) tt-test_nemochonk_forward exit=$?" >> "$LOGS/device-exits.log"

# 5. The realckpt leg: case 1 (identity+census) + case 2 (the W7 capstone —
#    the deferred load-through, census ledger, refusal-gone both arms, the
#    real-weights CPU-vs-TT token gate).
reset_card realckpt
NEMOCHONK_REALCKPT_DIR="$CKPT" NEMOCHONK_REALCKPT_LOAD=1 \
  taskset -c 32-63 "$TT/test_nemochonk_realckpt" > "$LOGS/dev-realckpt.log" 2>&1
echo "$(date -Is) realckpt exit=$?" >> "$LOGS/device-exits.log"

echo "$(date -Is) sweep complete" >> "$LOGS/device-exits.log"
