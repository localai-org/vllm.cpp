ID: ISSUE-LOCAL-01M9P42PP9B6TF6VM38NS08X9B
Title: The int8-dot row loop serializes NOC weight reads behind each dot
Row: -
State: OPEN
Kind: performance
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-12
Updated: 2026-12-12
Closed: -

## Problem

Measured 2026-12-12 on P150 (Qwen4 decode step, 2479.7 ms): 85.0% token-bound scalar dot, 13.2% fixed weight streaming/NOC latency. The keep-quant int8-dot kernel (src/vt/tenstorrent/tenstorrent_keepquant.cpp, kKeepQuantInt8DotKernelSrc row loop) issues noc_async_read for weight row n and then noc_async_read_barrier() before dotting it, so the NOC latency of row n+1 is never overlapped with the dot of row n. Rate is 1.34 GMAC/s useful vs 59-72 GMAC/s on ttnn bf16 GEMMs, and it falls to 0.61 GMAC/s at K=256 (HC) against 1.4 at K=2048. Proposed: double-buffer CB_W (two pages) and prefetch row n+1 before dotting row n (bit-exact: same bytes, same order, only load timing). Expected -310 to -440 ms on the HC pair (rate 0.61 -> 1.4-3.3 GMAC/s as K grows).

## Resolution

-
