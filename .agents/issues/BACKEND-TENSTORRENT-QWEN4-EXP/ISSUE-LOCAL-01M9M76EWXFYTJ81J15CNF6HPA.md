ID: ISSUE-LOCAL-01M9M76EWXFYTJ81J15CNF6HPA
Title: Qwen4-EXP TT: attribute the one-token decode step with a per-phase clock
Row: BACKEND-TENSTORRENT-QWEN4-EXP
State: CLOSED
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-12
Updated: 2026-12-12
Closed: 2026-12-12

## Problem

The first serving-speed numbers split only prefill from decode: 3.045 s for one decode token against 1.88 s per prefill token, so fixed per-layer cost dominates, but VT_TT_STEP_PHASES is wired into the Qwen3.5 dense captured step and not Qwen4ExpTextModelForward. Which block owns the fixed cost (QSA, MoE, the shared expert, PLE, the head) is unmeasured. Add an env-gated VT_Q4EXP_PHASE_TIMING phase clock to the forward, the registry head and the shared MoE seam's shared expert, with a sync mode that drains the asynchronous TT queue at each phase boundary, and record the decode and prefill tables in the row spec.

## Resolution

Landed in this change: VT_Q4EXP_PHASE_TIMING brackets the Qwen4-EXP forward, the registry lm_head and the shared MoE seam's shared expert; test_qwen4_exp_layer_loop asserts unset is inert, set emits one table, and the logits are bit-identical, and a mutation that deletes the shared-expert scope turns it red. Measured on the P150 (3 timed reps, sync mode): TT decode wall 2561.6 ms with MoE 839.6 (32.8%), GDN block 754.9 (29.5%), QSA block 210.9 (8.2%), the two HC mixes 581.3 (22.7%) and the shared expert 125.7 inside the MoE; TT prefill wall 68039 ms with MoE 25238 (37.1%) and the attention blocks 23006 (33.8%). The row spec's Outcome (W6) carries the full table.
