ID: ISSUE-LOCAL-01M9B814JAZCDMXD6DRDQ9NKWQ
Title: NEON paged-attention lane produces 2 hard token flips on the Flint keep-quant gate
Row: -
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-08
Updated: 2026-12-08
Closed: -

## Problem

VT_CPU_PAGED_ATTN_NEON=1 changes the K-dot reduction order (4 interleaved f32 lanes summed by vaddvq_f32, each lane FMA-contracted) and the V accumulation (vfmaq fused) relative to the scalar reference (strictly sequential f32 chain, separate mul/add). Measured 2026-12-08 on Flint Q4_K_M keep-quant: OFF 53/60 exact, 7 near-tie, 0 hard, worst 2.48648; ON 55/62 exact, 5 near-tie, 2 HARD, worst 4.53554 (CHECK hard_flips == 0 failed). Deterministic rerun is byte-identical, so it is the reduction order, not the recorded load race. Serving chains ON vs OFF differ at 191/200 positions, first at position 7. The NEON arm must either become numerics-acceptable (0 hard flips) with its measured speedup, or be recorded as a measured NO-GO.

## Resolution

-
