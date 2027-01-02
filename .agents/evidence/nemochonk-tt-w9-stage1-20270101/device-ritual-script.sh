# The stage-1 device window, as run (window 6, the recorded one). The loop
# waits for a holder-free gap because a foreign metalium-rs benchmark suite
# on this host takes the card WITHOUT the flock (the recorded environmental
# contention; see NOTES.md ## Device ritual state).
EV=/home/lu_zero/Sources/vllm.cpp-w9wave/.agents/evidence/nemochonk-tt-w9-stage1-20270101
for attempt in 1 2 3 4 5; do
  waited=0
  while true; do
    holders=$(fuser /dev/tenstorrent/0 2>/dev/null | tr -d ' [:space:]')
    [ -z "$holders" ] && break
    waited=$((waited+15)); [ $waited -ge 1500 ] && { echo BLOCKED; exit 2; }
    sleep 15
  done
  flock -x -w 300 "$HOME/gpu.lock" -c '
    /home/lu_zero/Sources/tt/luwen/target/release/reset; sleep 15
    rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory*
    rm -rf /home/lu_zero/.cache/tt-metal-cache/*
    cd /home/lu_zero/Sources/vllm.cpp-w9wave
    TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium \
      taskset -c 32-63 /tmp/nemochonk-tt-w9-stage1-build/probe_sdpa_exec
  ' && break
done
