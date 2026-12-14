ID: ISSUE-LOCAL-01M9SGM83YHNEGXBNZDBEMM9S9
Title: The GDN decode conv pays a full conv-state download on every role transition
Row: BACKEND-TENSTORRENT-QWEN4-EXP
State: CLOSED
Kind: perf
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-14
Updated: 2026-12-14
Closed: 2026-12-14

## Problem

EnsureConvStateTransposed misses on every decode conv call because the preceding prefill serves the same conv-state buffer in the cache role, so the decode downloads the whole cache (120 KB), transposes it on the host, and re-uploads it: 2.15 of the 4.06 ms per conv call measured on the P150 at production geometry. Mirror the prefill scatter's row writes into the host bytes so the download is free.

## Resolution

- 2026-12-14: `TT-GDN-STATE-MIRROR` landed in `GdnStateScatterKernel`
  (`tenstorrent_gdn.cpp:1295`). When the scatter's index set covers every slot
  exactly once, it mirrors the same f32 row copies into the cache's host bytes
  and marks the slot host-current while keeping the device shadow.
- Measured on the P150 (UD-IQ1_S, taskset 32-63, interleaved A-B-B-A, 6 timed
  decode reps per arm): the GDN block 601.0 -> 552.6 ms (-8.1%), `gdn.conv`
  125.4 -> 78.2 ms per decode step (-37.7%), and the conv-state download
  1.58 -> 0.0001 ms per call. The TT decode token stays 33986 (prefill 760) and
  the W6 band stays rel_rms 0.125648 / max 1.32248.
- Limit: a slot subset (batch < slots) still downloads; only the whole-cache
  index set is mirrored.
