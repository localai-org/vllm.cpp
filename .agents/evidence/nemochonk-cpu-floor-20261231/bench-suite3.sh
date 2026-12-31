#!/usr/bin/env bash
# suite2: our-side prefill floor + greedy QA (vllm-bench decode is refused:
# the KV-cache spec is owed, so the W1 host prefill is the measurable arm).
set -uo pipefail
cd /tmp/nemochonk-cpu-floor-logs
CKPT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview
DRV=./nemochonk_floor_driver
CPUS=96-127
export VLLM_CPP_CPU_THREADS=32

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a suite3.log; }
gate() { log "quiet-gate: loadavg $(cut -d' ' -f1-3 /proc/loadavg) heavy: $(ps -eo pcpu,comm --sort=-pcpu | awk '$1>50 && NR>1' | head -3 | tr '\n' ';')"; }
sample_numa() {
  local pid=$1 out=$2 i rss
  for i in $(seq 1 90); do
    rss=$(awk '/VmRSS/{print int($2/1048576)}' /proc/$pid/status 2>/dev/null)
    [ -n "${rss:-}" ] && [ "$rss" -ge 40 ] && break
    sleep 5
  done
  sleep 10
  ./numastats.sh "$pid" "$out"
  log "NUMA sample ($out): rss=${rss:-?}GiB $(tr '\n' ' ' < "$out")"
}

log "--- B1' ours RAW prefill 512 x3 reps, one process, taskset $CPUS, threads 32"
gate
taskset -c $CPUS $DRV "$CKPT" bench 3 512 > drv-raw.log 2>&1 &
P1=$!
sample_numa $P1 numa-vllmcpp-raw.txt
wait $P1; log "B1' exit=$?"; cat drv-raw.log
gate

log "--- B2' ours INTERLEAVE prefill 512 x3 reps (numactl --cpunodebind=3 --interleave=0-3)"
gate
numactl --cpunodebind=3 --interleave=0-3 $DRV "$CKPT" bench 3 512 > drv-int.log 2>&1 &
P2=$!
sample_numa $P2 numa-vllmcpp-int.txt
wait $P2; log "B2' exit=$?"; cat drv-int.log
gate

log "--- B3' ours greedy QA 32 steps (raw pin)"
taskset -c $CPUS $DRV "$CKPT" qa 32 > drv-qa.log 2>&1
log "B3' exit=$?"; cat drv-qa.log

log "--- B4' mutation control: qa 8 steps must prefix-match qa 32 (greedy determinism)"
taskset -c $CPUS $DRV "$CKPT" qa 8 > drv-qa8.log 2>&1
log "B4' exit=$? $(tail -2 drv-qa8.log | head -1)"
log "=== suite2 end"
