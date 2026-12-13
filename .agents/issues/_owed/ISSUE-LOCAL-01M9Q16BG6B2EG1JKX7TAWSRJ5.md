ID: ISSUE-LOCAL-01M9Q16BG6B2EG1JKX7TAWSRJ5
Title: The int8-dot keep-quant kernel runs at 2-3 GMAC/s, 5-20x below the bf16 GEMM rate
Row: -
State: OPEN
Kind: performance
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-13
Updated: 2026-12-13
Closed: -

## Problem

Measured 2026-12-12/13 on the P150: Qwen4 decode (2479.7 ms) attributes 85% to the token-bound scalar quantized dot; the int8-dot keep-quant kernel achieves 1.34 GMAC/s useful in-model and 2.7-3.0 GMAC/s in micro (Q6_K M=1 K=2048 N=4096), against 59-72 GMAC/s on pure ttnn bf16 GEMMs. The weight-row prefetch was falsified (0.8-2.4% wide, slower on HC short dots), so the read is not the wall. The scalar per-element loop spills its eight int32 lane accumulators to the stack and materializes a 256-byte aux8 array before the dot.

## Resolution

Fused the aux8 unpack into the dot pass and kept the eight lane accumulators in registers (unrolled). A/B on the P150 (Q6_K M=1, 3 interleaved reps, 50 calls per rep): K=2048 N=4096 2.8033 -> 1.9293 ms (-31.2%, 3.05 -> 4.35 GMAC/s); K=256 N=256 0.1186 -> 0.1079 ms (-9.0%). Bit-exact: identical output checksums at every shape, and the pre-change header (the mutation) reproduces the baseline with the same checksums.

The multi-core occupancy lever is measured NO-GO (2026-12-13): the P150 exposes 11x10 = 110 compute cores (`compute_with_storage_grid_size`, the device maximum), and the 4-column-group split already reaches the lower bound on the critical path at every in-model shape, so the 7 idle cores at N=4096 (46 at N=256) cannot shorten it. A sub-group split is the only way to use them, and its measured ceiling on the target shape is 3.9% (0.00442 ms per block-dot, 2 of 40 columns saved), below the 5% gate. The next lever is the second RISC core, a kernel restructure, and the K split stays a developer decision. Details in the spec's Outcome 3.

The 2-accumulator ILP lever is measured NO-GO (2026-12-13): an int32 split (bit-exact) runs +4.51% slower on the target shape and an f32 block split (non-bit-exact, 9.8e-8 rel_rms) runs +1.27% slower, so the dependency chain is not the constraint and the extra live accumulators spill (129 lw / 144 sw against 24 / 37). The keep-quant paged token gate stays 53/60, 0 hard, worst 2.48648. Details in the spec's Outcome 4. The issue stays open on the remaining gap.
