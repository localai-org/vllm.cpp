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

2026-12-12 (grouped IQ extension): the same fused-decode family now serves
kIQ1_M, kIQ2_XXS and kIQ2_XS (kKeepQuantDecodeFusedKernelIQ1MSrc,
kKeepQuantDecodeFusedKernelIQ2XXSSrc, kKeepQuantDecodeFusedKernelIQ2XSSrc),
DecodeKeepQuantWordsF32 dispatches each to its member, and
kMatmulBTQuantGrouped registers all three, so the UD-IQ1_S Qwen4 MoE tower runs
on the grouped path with VT_QWEN35_GROUPED_MOE unset. Evidence on the P150:
each encoding passes the grouped envelope sweep (E=1 dense, E=N tower, P=1 and
the K=5120/N=1024 mirror; worst bound-ratio vs the CPU grouped provider
0.28/0.42/0.54 for IQ1_M/IQ2_XXS/IQ2_XS, IQ1_S 0.36), and removing an
encoding's grouped registration restores its named refusal. The full UD-IQ1_S
forward on the grouped arm (QWEN4_EXP_TT_GROUPED=1) against the non-grouped TT
capture (/tmp/iq1s-nongrouped.tt.bin) is rel_rms 0.0866 / max_abs 1.0157 with
the same argmax; against the CPU arm it is rel_rms 0.1109 / max_abs 1.3272 (the
non-grouped TT arm is 0.1267 / 1.3225 vs CPU), all inside the W6 0.25 band.
State stays OPEN until PR #3627 merges.
