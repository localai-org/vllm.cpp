#!/usr/bin/env bash
# nemochonk CPU floor — llama.cpp GGUF vs vllm.cpp safetensors arm, node-3.
# SCRATCH measurement script for .agents/evidence/nemochonk-cpu-floor-20261231.
set -uo pipefail
cd /tmp/nemochonk-cpu-floor-logs
GGUF=/mnt/models-3/NemoChonk-Nano/mudler-APEX-GGUF/NemoChonk-Nano-95B-A7B-Preview-APEX-I-Balanced.gguf
CKPT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview
LB=/tmp/llamacpp-nemochonk/build-cpu/bin/llama-bench
LC=/tmp/llamacpp-nemochonk/build-cpu/bin/llama-completion
VB=/home/lu_zero/Sources/vllm.cpp-nemochonk-cpu-floor/build-cpu/examples/vllm-bench
CPUS=96-127; N=32
export VLLM_CPP_CPU_THREADS=$N

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a suite.log; }
gate() { log "quiet-gate: loadavg $(cut -d' ' -f1-3 /proc/loadavg) | heavy: $(ps -eo pcpu,comm --sort=-pcpu | awk '$1>50 && $2!~/^cc1plus$/ && NR>1' | head -3 | tr '\n' ';')"; }

sample_numa() { # pid outfile
  local pid=$1 out=$2 i rss
  for i in $(seq 1 90); do
    rss=$(awk '/VmRSS/{print int($2/1048576)}' /proc/$pid/status 2>/dev/null)
    [ -n "${rss:-}" ] && [ "$rss" -ge 40 ] && break
    sleep 5
  done
  sleep 10
  ./numastats.sh "$pid" "$out"
  log "NUMA sample ($out): rss=${rss:-?}GiB $(cat "$out" | tr '\n' ' ')"
}

log "=== suite start: llama.cpp 80ca635e1 / vllm.cpp $(git -C /home/lu_zero/Sources/vllm.cpp-nemochonk-cpu-floor rev-parse --short HEAD)"
$LB --version | head -3 >> suite.log 2>&1

log "--- A1 llama-bench RAW (taskset $CPUS, t32, p512 n128 r3)"
gate
taskset -c $CPUS $LB -m "$GGUF" -t $N -p 512 -n 128 -r 3 -o json > gb-raw.json 2> gb-raw.err &
P1=$!
sample_numa $P1 numa-llamacpp-raw.txt
wait $P1; log "A1 exit=$? gb-raw.json: $(wc -c < gb-raw.json) bytes"
gate

log "--- A2 llama-bench INTERLEAVE (numactl --cpunodebind=3 --interleave=0-3)"
gate
numactl --cpunodebind=3 --interleave=0-3 $LB -m "$GGUF" -t $N -p 512 -n 128 -r 3 -o json > gb-int.json 2> gb-int.err &
P2=$!
sample_numa $P2 numa-llamacpp-int.txt
wait $P2; log "A2 exit=$? gb-int.json: $(wc -c < gb-int.json) bytes"
gate

log "--- A3 llama.cpp greedy QA (raw pin)"
taskset -c $CPUS $LC -m "$GGUF" -t $N -p "Question: What is the capital of France? Answer:" -n 48 --temp 0 > qa-llamacpp.txt 2> qa-llamacpp.err
log "A3 exit=$?"; cat qa-llamacpp.txt | tail -5 | tee -a suite.log

log "--- B1 vllm-bench RAW x3 (taskset $CPUS, threads 32, p~512 n128 c1)"
gate
for r in 1 2 3; do
  taskset -c $CPUS $VB --model "$CKPT" --num-prompts 1 --input-len 512 --output-len 128 \
    --concurrency 1 --temperature 0 --seed 0 --output-json vb-raw-$r.json > vb-raw-$r.log 2>&1 &
  P=$!
  [ $r -eq 1 ] && sample_numa $P numa-vllmcpp-raw.txt
  wait $P; log "B1 rep$r exit=$?"
done
gate

log "--- B2 vllm-bench INTERLEAVE x3 (numactl --cpunodebind=3 --interleave=0-3)"
gate
for r in 1 2 3; do
  numactl --cpunodebind=3 --interleave=0-3 $VB --model "$CKPT" --num-prompts 1 --input-len 512 --output-len 128 \
    --concurrency 1 --temperature 0 --seed 0 --output-json vb-int-$r.json > vb-int-$r.log 2>&1 &
  P=$!
  [ $r -eq 1 ] && sample_numa $P numa-vllmcpp-int.txt
  wait $P; log "B2 rep$r exit=$?"
done
gate

log "--- B3 vllm-bench greedy QA (dataset, temp 0)"
cat > qa.json <<'EOF'
[{"conversations":[{"from":"human","value":"What is the capital of France? Answer with just the city name."}]}]
EOF
taskset -c $CPUS $VB --model "$CKPT" --dataset-path qa.json --num-prompts 1 --input-len 16 \
  --output-len 32 --concurrency 1 --temperature 0 --seed 0 --output-token-ids qa-ours-ids.json > qa-ours.log 2>&1
log "B3 exit=$? ids: $(cat qa-ours-ids.json 2>/dev/null)"
IDS=$(sed 's/[^0-9 ]//g' qa-ours-ids.json 2>/dev/null | head -c 4000)
echo "$IDS" | ./qa_codec decode "$CKPT/tekken.json" > qa-ours-decoded.txt 2>&1
log "B3 decoded: $(cat qa-ours-decoded.txt)"
log "=== suite end"
