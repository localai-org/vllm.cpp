#!/bin/bash
# Device ritual runner. Usage: run.sh <logname> <doctest -tc pattern>
# Wraps EVERY device command in the mandated reset + lock sequence.
set -u
LOG="/tmp/tt-g1-logs/$1.log"
TC="$2"
flock -x "$HOME/gpu.lock" bash -c "'$HOME/Sources/tt/luwen/target/release/reset' >'$LOG' 2>&1; sleep 15; rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory; cd /tmp/tt-g1 && TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium taskset -c 32-63 /tmp/tt-g1-build/tests/test_tenstorrent_backend -tc='$TC' >>'$LOG' 2>&1"
rc=$?
echo "rc=$rc log=$LOG"
tail -5 "$LOG"
