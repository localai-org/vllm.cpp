#!/usr/bin/env bash
# numastats.sh <pid> <outfile> — aggregate per-NUMA-node resident page counts
# from /proc/<pid>/numa_maps, split by file-backed (weight mmaps) vs total.
p="$1"; out="$2"
awk '
{
  f=($0 ~ / file=/) ? 1 : 0
  n0=n1=n2=n3=0
  for (i=1;i<=NF;i++) {
    if ($i ~ /^N0=/) n0=substr($i,4)+0
    else if ($i ~ /^N1=/) n1=substr($i,4)+0
    else if ($i ~ /^N2=/) n2=substr($i,4)+0
    else if ($i ~ /^N3=/) n3=substr($i,4)+0
  }
  t0[0]+=n0; t1[0]+=n1; t2[0]+=n2; t3[0]+=n3
  if (f) { t0[1]+=n0; t1[1]+=n1; t2[1]+=n2; t3[1]+=n3 }
}
END {
  for (k=1;k>=0;k--) {
    lbl=(k?"file-backed":"ALL")
    t=t0[k]+t1[k]+t2[k]+t3[k]
    if (t==0) t=1
    printf "%s pages N0=%d(%.1f%%) N1=%d(%.1f%%) N2=%d(%.1f%%) N3=%d(%.1f%%) total=%d\n", lbl, t0[k],100*t0[k]/t, t1[k],100*t1[k]/t, t2[k],100*t2[k]/t, t3[k],100*t3[k]/t, t
  }
}' /proc/$p/numa_maps > "$out" 2>&1
