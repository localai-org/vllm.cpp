ID: ISSUE-LOCAL-01MB04Y08EQVBBVT7FZJRX3PVY
Title: NemoChonk TT W8: the FP8 indexer and FP8 KV-cache arms lift the narrowed DSA refusal
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-29
Updated: 2026-12-29
Closed: 2026-12-29

## Problem

The pinned checkpoint sets dsa.fp8_indexer=true and dsa.fp8_kv_cache=true (params.json, verified 2026-12-29), so the fork SERVES the FP8 branches (indexer.py:695-704; sparse_mqa.py:14-22; config.py:2121-2128 defaults fp8_ds_mla) while W7's arms mirror the non-FP8 branch and refuse FP8-flagged DSA sublayers by name (nemochonk_tt_forward.cpp:657). The real-weights CPU-vs-TT token gate cannot run on the pinned artifact until both FP8 arms exist. The fork defines FP8 behavior on CPU too (forward_cpu asserts a single FP8 q_quant tensor, sparse_attn_indexer.py:1634-1660; fp8_paged_mqa_logits_cpu reads the E4M3 cache with per-token k_scale, paged_mqa_logits.cpp:108-126), so the arms are mirrorable, not device-only approximations.

## Resolution

- Owning spec: `.agents/specs/nemochonk-nano-tt-w8-fp8-arms.md` (committed in
  the same change as this issue).
- 2026-12-29 (this change, commits c3bdec955 / d4457c74a / d2e48f09d /
  the records commit (this change)): the FP8 arms LANDED on both rows and the narrowed
  refusal is DISCHARGED. The op carries the per-token `k_scale` and the E4M3
  K-input kind (kDsaIndexerLogits); vt/fp8_kv.h carries the UE8M0 group scale,
  the 132-byte indexer K-row and 528-byte fp8_ds_mla row writers + the bf16
  dequant consumer. The CPU arm scores through the registered op on a CPU
  queue (the fork's own CPU reference shape) and consumes the dequantized
  rows; the TT arm stages the quant host-side and feeds the op the
  DECODED f32 values plus both scales (device FP8 compute stays Owed, spec
  ## Owed). The W7 narrowed refusal (`fp8_indexer || fp8_kv_cache`) is REMOVED
  with NemoChonkRefuseDsa itself; what each arm still refuses BY NAME is an
  FP8-flagged sublayer whose head dims have no FP8 row format. Gates:
  test_ops_dsa_indexer 14|14 (four new FP8 cases red-first; seven mutations
  red-each, byte-restored), test_nemochonk_forward 27|60189,
  test_nemochonk 238|238, test_model_registry 1299|1299, test_nemochonk_tt
  5|5|43|43 with the FP8 ** pattern SERVING token-exact on the TT arm
  (max_abs 3.1e-8/2.2e-8 vs the 1e-5 band). THE PARITY MOMENT (2026-12-29,
  the P150 under the file mutex): the registered deferred load-through
  completed (77.5 s, peak RSS 28.26 GB vs the ~200 GB target), the forward
  served the FP8-flagged DSA sublayers on the pinned artifact, and the greedy
  decode is TOKEN-EXACT — 2 steps, 0 mismatches, token ids cpu=[1,2,3,3236,3236]
  tt=[1,2,3,3236,3236], argmax gaps 0.136/1.784 (cpu) vs 0.173/1.834 (tt),
  peak RSS 104.6 GB; the realckpt leg reads 2|2 cases, 5,041,720|5,041,720
  assertions, 0 failed. The composition case caught a real defect the row
  unit case could not (the dequant read the K-half scale slots for the V
  half), fixed and red-pinned.
