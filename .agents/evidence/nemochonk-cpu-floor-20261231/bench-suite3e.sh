#!/usr/bin/env bash
# suite3e: retake of the our-side INTERLEAVE prefill leg on a quiet box
# (the 16:45 attempt was voided by co-tenant load ~40).
set -uo pipefail
cd /tmp/nemochonk-cpu-floor-logs
CKPT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview
DRV=./nemochonk_floor_driver
export VLLM_CPP_CPU_THREADS=32
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a suite3e.log; }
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
log "--- B2'' ours INTERLEAVE prefill 512 x1 rep, quiet-box retake"
gate
numactl --cpunodebind=3 --interleave=0-3 $DRV "$CKPT" bench 1 512 > drv-int.log 2>&1 &
P=$!
sample_numa $P numa-vllmcpp-int-retake.txt
wait $P; log "B2'' exit=$?"; cat drv-int.log
gate
log "=== suite3e end"
