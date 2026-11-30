ID: ISSUE-LOCAL-01M8MYQZRAX0KV2SV497RT2MRR
Title: vt::PagedAttention ggml-flash-order arm (shared seam, kolibri11-u3 core fp order)
Row: KERNEL-ATTN-PAGED
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-30
Updated: 2026-11-30
Closed: -

## Problem

The kolibri11-u3 lane localized the remaining token divergence INSIDE the attention core arithmetic: with bitwise-exact inputs at (L13,pos1) the kqv core differs at rel 2.1e-5 (max abs 7.7e-6) because the oracle computes attention through ggml CPU flash_attn_ext (GGML_PREC_F32, F16 K/V, llama-graph.cpp:3173-3340 @ PR 5f4d22289) while ours runs the vt::PagedAttention two-pass softmax order (cpu_paged_attn.cpp). The fp-noise-scale difference accumulates through layers and flips greedy tokens at depth (24-golden gate stuck 6/24; raw probe holds 9224,46,14147). This unit adds an ADDITIVE opt-in ggml-flash-order arm in/behind vt::PagedAttention (per-call field, default false = byte-identical), mirroring ggml_compute_forward_flash_attn_ext_f16_one_chunk's accumulation order (Q to vec-dot F16, scale-after-dot, per-key online-softmax M/S/VKQ rescale, F16 V mad, final 1/S scale, ops.cpp:8858-9076). Consumer rewiring (kolibri1) is the follow-up wave, like the quant seam. Evidence: /tmp/kolibri11-u3/docs/bench-evidence/kolibri11-u3-oracle-20261125/sparse-layer-set-20261129.txt; precedent rows QUANT-GGUF-CIQ-GEMM-gemm-q80-fma and QUANT-GGUF-CIQ-GEMM-q4k-q6k-repack (6c510a9eb).

## Resolution

2026-11-30: SEAM ARM LANDED (shared-seam unit, row KERNEL-ATTN-PAGED): the additive PagedAttentionArgs::ggml_flash_order arm is in the CPU kernel (commit a6a533881, branch row/KERNEL-ATTN-PAGED-ggml-flash-order off main ee9c3de77), default-off byte-identical, bit-exact vs the scalar transcription of ggml flash_attn_ext_f16_one_chunk (ops.cpp:8858-9076 @ 5f4d22289) on F16 KV, F32 KV, intersecting window, and the ggml softcap fold; mutation-verified (S-bend reds 4/4, restore byte-identical green). OWED / issue stays OPEN: no model sets the field yet — the kolibri1 consumer rewiring and a live-oracle bit-proof of ggml's SIMD lane grouping (vec.cpp ggml_vec_dot_f16) are the follow-up wave, like the quant seam. Evidence: .agents/evidence/vt-flash-order-20261130/ on that branch.
