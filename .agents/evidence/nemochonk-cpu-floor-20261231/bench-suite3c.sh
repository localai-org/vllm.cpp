#!/usr/bin/env bash
# suite3c: follow-on after the orphaned B1' raw driver (pid passed as $1) exits.
set -uo pipefail
cd /tmp/nemochonk-cpu-floor-logs
CKPT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview
DRV=./nemochonk_floor_driver
LC=/tmp/llamacpp-nemochonk/build-cpu/bin/llama-completion
CPUS=96-127
export VLLM_CPP_CPU_THREADS=32
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a suite3c.log; }
gate() { log "quiet-gate: loadavg $(cut -d' ' -f1-3 /proc/loadavg) heavy: $(ps -eo pcpu,comm --sort=-pcpu | awk '$1>50 && NR>1' | head -3 | tr '\n' ';')"; }
sample_numa() {
  local pid=$1 out=$2 i rss
  for i in $(seq 1 120); do
    rss=$(awk '/VmRSS/{print int($2/1048576)}' /proc/$pid/status 2>/dev/null)
    [ -n "${rss:-}" ] && [ "$rss" -ge 40 ] && break
    sleep 5
  done
  sleep 10
  ./numastats.sh "$pid" "$out"
  log "NUMA sample ($out): rss=${rss:-?}GiB $(tr '\n' ' ' < "$out")"
}

log "--- waiting for orphaned raw driver pid $1"
while kill -0 "$1" 2>/dev/null; do sleep 30; done
log "--- B1' raw driver exited; drv-raw.log:"
cat drv-raw.log
gate

log "--- B2' ours INTERLEAVE prefill 512 x1 rep (numactl --cpunodebind=3 --interleave=0-3)"
gate
numactl --cpunodebind=3 --interleave=0-3 $DRV "$CKPT" bench 1 512 > drv-int.log 2>&1 &
P2=$!
sample_numa $P2 numa-vllmcpp-int.txt
wait $P2; log "B2' exit=$?"; cat drv-int.log
gate

log "--- B3' ours 1-step greedy argmax on the QA prompt (raw pin)"
gate
taskset -c $CPUS $DRV "$CKPT" qa 1 > drv-qa.log 2>&1
log "B3' exit=$?"; cat drv-qa.log
gate

log "--- A4' llama.cpp temp-1 inversion control (node-0 cpus 0-31)"
gate
taskset -c 0-31 $LC -m /mnt/models-3/NemoChonk-Nano/mudler-APEX-GGUF/NemoChonk-Nano-95B-A7B-Preview-APEX-I-Balanced.gguf -t 8 -p "Question: What is the capital of France? Answer:" -n 48 --temp 1 --seed 7 > qa-llamacpp-temp1.txt 2> qa-llamacpp-temp1.err
log "A4' exit=$? $(tail -3 qa-llamacpp-temp1.txt | head -2 | tr '\n' ' ')"
log "=== suite3c end"
