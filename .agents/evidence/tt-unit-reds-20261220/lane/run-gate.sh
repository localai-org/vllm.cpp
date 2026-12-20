#!/bin/bash
set -u
BIN="/tmp/tt-g1-build/tests/$1"
LOG="/tmp/tt-g1-logs/gate-$1.log"
flock -x "$HOME/gpu.lock" bash -c "'$HOME/Sources/tt/luwen/target/release/reset' >'$LOG' 2>&1; sleep 15; rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory; cd /tmp/tt-g1 && TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium taskset -c 32-63 '$BIN' >>'$LOG' 2>&1"
echo "rc=$? log=$LOG"
