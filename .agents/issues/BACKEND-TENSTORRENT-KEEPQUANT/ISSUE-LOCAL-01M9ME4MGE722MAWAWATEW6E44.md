ID: ISSUE-LOCAL-01M9ME4MGE722MAWAWATEW6E44
Title: IQ1_S has no GROUPED keep-quant decode on Tenstorrent
Row: BACKEND-TENSTORRENT-KEEPQUANT
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-12
Updated: 2026-12-12
Closed: -

## Problem

The grouped keep-quant GEMM (MatmulBTQuantGrouped, E=1 arm) refuses kIQ1_S by name: 'tenstorrent kMatmulBTQuantGrouped: kIq1_s has no GROUPED keep-quant decode on TENSTORRENT'. The grouped arm decodes its selected word slices through DecodeKeepQuantWordsF32, whose fused-decode family (kKeepQuantDecodeFusedKernelSrc for Q6_K, kKeepQuantDecodeFusedKernelQ4KSrc for Q4_K) has no IQ1_S member, so UD-IQ1_S falls back to the per-expert dense arm through VT_QWEN35_GROUPED_MOE=0. Add an IQ1_S member of the fused family (decoding one 256-element block to f32 from kIq1sGrid, in the CPU dequant's exact order), dispatch DecodeKeepQuantWordsF32 to it for kIQ1_S, and register kIq1_s in the grouped set, so the grouped path serves IQ1_S without the workaround.

## Resolution

2026-12-12: the fused-decode family's IQ1_S member landed (kKeepQuantDecodeFusedKernelIQ1SSrc), DecodeKeepQuantWordsF32 dispatches to it for kIQ1_S, and kMatmulBTQuantGrouped registers kIQ1_S. The grouped IQ1_S envelope test on the P150 passes (worst bound-ratio 0.22-0.40 vs both the CPU grouped provider and the analytic bf16 reference). Still OPEN: re-running the UD-IQ1_S artifact with VT_QWEN35_GROUPED_MOE on refuses on the encodings the same MoE tower mixes in, kIQ2_XXS (ffn_down_exps everywhere, gate/up on 32-39), kIQ1_M (gate/up on 24-31) and kIQ2_XS (down on 32-39), so the workaround cannot be removed on IQ1_S alone.
