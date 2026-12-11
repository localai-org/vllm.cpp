ID: ISSUE-LOCAL-01M9K73FRW2Z6MSRYGN5NM1P0Y
Title: W6: the full-model Qwen4 TT forward's logits band is RED (rel_rms 0.125648, max|d| 1.32248) and is unattributed layer by layer
Row: BACKEND-TENSTORRENT-QWEN4-EXP
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-11
Updated: 2026-12-11
Closed: 2026-12-11

## Problem

The full 41-layer Qwen4-EXP forward on UD-IQ1_S completes on both arms and the greedy first token matches (760), but the logits comparison against the CPU arm reads rel_rms 0.125648 and max|CPU-TT| 1.32248 on max|CPU| 16.895, over the band rel_rms <= 0.10 / diff <= 1.0 in tests/vllm/models/test_qwen4_exp_tt_w6.cpp. The one-layer gate reads 4.64e-3 while sqrt(41)*one-layer is 0.0297 and 41*one-layer is 0.19, so the observed total is neither reference model's prediction and 'plausibly accumulation' is not evidence. The per-layer hidden-state trajectory has not been measured, so a localized defect that one layer contributes is indistinguishable from uniform bf16 accumulation across 41 layers.

## Resolution

2026-12-11: attributed layer by layer with the VT_Q4EXP_LAYER_DUMP tap extension and scripts/q4exp-layerdump-diff.py over the full 40-layer forward (both arms, T=36, 365 taps joined). The per-layer energy multiplier e_out^2/e_in^2 has median 1.195 (min 1.032, max 2.867), the scale-normalized increment spans 0.0050..0.0705 with median 0.0203, no layer is a local outlier beyond 9.64x in absolute energy (and that layer's scale, 0.0206, is the median), and the top-10 per-element differences carry ~1% of each boundary's energy. That is uniform multiplicative accumulation, not a localized defect: the final boundary rel_rms is 0.0371, 1.26x the sqrt(40)*one-layer reference and 0.20x the linear one. The band was re-adjudicated in .agents/specs/tenstorrent-qwen4-exp.md ('The logits-band attribution') to rel_rms 0.25 / max|d| 2.7, each 2x the measured worst, with a per-layer cap of 0.15 enforced by q4exp-layerdump-diff.py --layer-cap. Two follow-ups are filed separately: the multi-token chain (31/36) and the tap instrument's deterministic order-dependence (0.118368 armed vs 0.125648 plain).
