ID: ISSUE-LOCAL-01M9SPMGPPY4SPYRHDGM40JSHM
Title: The MoE block is 96% keep-quant dot: no bit-exact non-dot lever clears 5%, and the N=512 grid runs at 58%
Row: BACKEND-TENSTORRENT-QWEN4-EXP
State: OPEN
Kind: perf
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-14
Updated: 2026-12-14
Closed: -

## Problem

The MoE block is the largest phase of the Qwen4-EXP TT decode step (839.6 ms recorded, 32.8%). A nested sub-attribution finds 95.9% of it in keep-quant GEMM on the device: the routed gate/up/down 761.8 ms and the shared expert's projections 139.4 ms, against 38.0 ms (4.1%) for the router, top-k transfers, hidden and id downloads, gather, combine and allocation together. The dot is device-bound: host enqueue is 61 ms of the 960 expert launches. The N=512 shapes (gate, up, shared gate/up) run 128 column groups on the 110-core grid, so groups_per_core is 2 and every core computes two 4-column groups where 18 must: 58% of the group slots are useful. Pooling the independent expert GEMMs of one tower into one launch would return -37.5% of gate+up (-214 ms, -23% of the block), but it needs a kernel that takes several (weight, output, id) triples, which is a shared-seam change. The measured ceiling without one is 4.1%, below the 5% gate.

## Resolution

-
