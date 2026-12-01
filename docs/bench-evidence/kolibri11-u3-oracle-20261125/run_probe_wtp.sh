#!/bin/bash
set -u
exec 9>/tmp/bigmodel.lock
flock -w 7200 9 || { echo LOCK_FAIL; exit 3; }
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
echo "MemAvailable ${avail} GB"
[ "$avail" -lt 70 ] && { echo ABORT_LOW_MEM; exit 4; }
cd /tmp/kolibri11-u3
rm -f u3dump/our-wtp.tsv
VT_KV_CACHE_F16=1 VT_KOLIBRI11_U3_F32_LAYERS=50 VT_CPU_QUANT_REPACK_KQ=1 \
VT_KOLIBRI1_BATCH_GEMV=0 VT_KOLIBRI11_U3_FLASH_ORDER=1 \
VT_KOLIBRI11_U3_LAYERS=0,1,2 VT_KOLIBRI11_U3_DUMP_CAP=200000 \
VT_KOLIBRI11_U3_DUMP=/tmp/kolibri11-u3/u3dump/our-wtp.tsv \
timeout 3600 /tmp/build-kolibri11-u3/tests/test_kolibri11_raw_probe > /tmp/kolibri11-u3/u3dump/probe-wtp-20261201.log 2>&1
echo rc=$?
tail -8 /tmp/kolibri11-u3/u3dump/probe-wtp-20261201.log
