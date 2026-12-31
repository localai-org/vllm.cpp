#!/usr/bin/env bash
# suite3d: the correctness-only tail. The B2' interleave perf leg was killed at
# 16:45 under co-tenant load ~40 (VOID-by-contention, logged). QA sanity and
# the temp-1 inversion control are correctness legs: contention moves duration,
# never the argmax.
set -uo pipefail
cd /tmp/nemochonk-cpu-floor-logs
CKPT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview
DRV=./nemochonk_floor_driver
LC=/tmp/llamacpp-nemochonk/build-cpu/bin/llama-completion
CPUS=96-127
export VLLM_CPP_CPU_THREADS=32
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a suite3d.log; }
gate() { log "quiet-gate: loadavg $(cut -d' ' -f1-3 /proc/loadavg) heavy: $(ps -eo pcpu,comm --sort=-pcpu | awk '$1>50 && NR>1' | head -3 | tr '\n' ';')"; }

log "--- B3' ours 1-step greedy argmax on the QA prompt (raw pin)"
gate
taskset -c $CPUS $DRV "$CKPT" qa 1 > drv-qa.log 2>&1
log "B3' exit=$?"; cat drv-qa.log
gate

log "--- A4' llama.cpp temp-1 inversion control (node-0 cpus 0-31)"
gate
taskset -c 0-31 $LC -m /mnt/models-3/NemoChonk-Nano/mudler-APEX-GGUF/NemoChonk-Nano-95B-A7B-Preview-APEX-I-Balanced.gguf -t 8 -p "Question: What is the capital of France? Answer:" -n 48 --temp 1 --seed 7 > qa-llamacpp-temp1.txt 2> qa-llamacpp-temp1.err
log "A4' exit=$? $(tail -4 qa-llamacpp-temp1.txt | head -3 | tr '\n' ' ')"
log "=== suite3d end"
