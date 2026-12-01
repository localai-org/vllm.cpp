#!/bin/bash
set -u
cd /tmp/kolibri11-u3-oracle-tap
exec 9>/tmp/bigmodel.lock
flock -w 7200 9 || { echo LOCK_FAIL; exit 3; }
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
echo "MemAvailable ${avail} GB"
[ "$avail" -lt 70 ] && { echo ABORT_LOW_MEM; exit 4; }
rm -f u3dump/oracle-l2dec.tsv
U3_FLASH_LAYER=2 U3_STEPS=5 U3_DECODE_DUMPS=1,2,3,4 timeout 7200 ./cb_eval_dump6 \
  /mnt/models/Aleph-Alpha/Kolibri-1.1-GGUF/Kolibri-1.1-Q4_K_M.gguf \
  /tmp/kolibri11-u3-oracle-tap/u3dump/oracle-l2dec \
  > oracle-l2dec.log 2>&1
echo rc=$?
grep generated oracle-l2dec.log | head
grep "src " oracle-l2dec.log | head -8
wc -l u3dump/oracle-l2dec.tsv
