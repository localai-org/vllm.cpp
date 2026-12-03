ID: ISSUE-LOCAL-01M8XY2DFZAB3806JB21644832
Title: raw:Translate j=0 seed: routed experts ride the plain vec_dot class while the oracle's mul_mat_id uses the repacked gemv
Row: MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-03
Updated: 2026-12-03
Closed: 2026-12-03

## Problem

At HEAD a791751a1 the raw:Translate leg diverges at the FIRST generated token. Oracle pf04_t4 taps (the t=4 chunk holding the final prompt position) show the L2/L3 MoE INPUT bitwise exact (engine ffn_x == oracle ffn_inp) and the shared expert bitwise exact, while the routed combine differs at 1-ULP class (engine moe_routed vs oracle ffn_moe_out: 2173/2560 and 2073/2560 elements). Cause: OwnExpertQuant builds no repacked copy, so per-slot M=1 calls run plain vec_dot_q4_K/q6_K; the pinned oracle repacks the 3D towers (ne[1]%8==0, NEON+matmul_int8) and its mul_mat_id computes one ggml_gemv_{q4_K,q6_K}_8x8_q8_K per (weight row, routed slot) with the fused q8_K quantizer (the tiled takeover is quant-src0-only and returns false on aarch64).

## Resolution

Fixed in this lane (same change): OwnExpertQuant builds the second-copy repacked slice for every eligible expert projection (Q4_K gate/up, Q6_K down) behind the existing shared seam (VT_CPU_QUANT_REPACK_KQ; QuantRepackEligible/QuantRepackWeight, default byte-neutral), so MoeBlockF32 per-slot M=1 LinearBT calls dispatch through the same gemv class the oracle mul_mat_id uses per (weight row, routed slot). Evidence 2026-12-03, oracle pf04_t4 taps on raw:Translate (13-token prompt; engine plan (9,4) == oracle plan; pf01/pf02 in the WTP dir are warmup residue): before - ffn_x==ffn_inp EXACT, moe_shared EXACT, moe_routed DIFF 2173/2560 (L2) and 2073/2560 (L3), first residual diff at the L3 input (161/2560), probe j=0 got=14984 want=5438; after - ffn_x/moe_shared/moe_routed EXACT at L2 and L3, residual stream EXACT at the final prompt position through all 50 layers, all five raw probe legs exact for 30 tokens, test_kolibri11_expert_repack 11/11 on-knob and 3/3 byte-neutrality off-knob (mutation: repack_slice skipped, REQUIRE_FALSE(rep.Empty()) red; byte-exact restore green). CHUNKED 24-gate (VT_PROBE_UBATCH=512 chain env): 4/24 -> 12/24 legs exact, 2062/2787 assertions; raw:Translate, raw List, raw France now exact end-to-end; the 12 remaining legs first-diff at j=24..116 (the deep quantized-GEMM tie cascade, a separate seed).
