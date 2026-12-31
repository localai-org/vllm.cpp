flock -w 1800 -x "$HOME/gpu.lock" bash -c '
  set -x
  ~/Sources/tt/luwen/target/release/reset; echo "reset exit=$?"
  sleep 15
  rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory*
  rm -rf "$HOME/.cache/tt-metal-cache"/* 2>/dev/null
  cd /home/lu_zero/Sources/vllm.cpp-w9
  export TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium
  echo "=== probe2 clean ==="
  taskset -c 32-63 /tmp/nemochonk-tt-w9-build/probe_elementwise_fp8; echo "probe2-clean exit=$?"
  echo "=== probe2 corrupted (IMP-MUTATE) ==="
  taskset -c 32-63 /tmp/nemochonk-tt-w9-build/probe_elementwise_corrupt; echo "probe2-corrupt exit=$?"
  echo "=== probe3 matmul ==="
  taskset -c 32-63 /tmp/nemochonk-tt-w9-build/probe_matmul_bfp8; echo "probe3 exit=$?"
' > /tmp/nemochonk-tt-w9-logs/device-run.log 2>&1
echo "device-run script exit=$?"
