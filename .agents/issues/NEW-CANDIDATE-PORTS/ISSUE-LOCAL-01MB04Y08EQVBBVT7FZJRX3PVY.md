ID: ISSUE-LOCAL-01MB04Y08EQVBBVT7FZJRX3PVY
Title: NemoChonk TT W8: the FP8 indexer and FP8 KV-cache arms lift the narrowed DSA refusal
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-29
Updated: 2026-12-29
Closed: -

## Problem

The pinned checkpoint sets dsa.fp8_indexer=true and dsa.fp8_kv_cache=true (params.json, verified 2026-12-29), so the fork SERVES the FP8 branches (indexer.py:695-704; sparse_mqa.py:14-22; config.py:2121-2128 defaults fp8_ds_mla) while W7's arms mirror the non-FP8 branch and refuse FP8-flagged DSA sublayers by name (nemochonk_tt_forward.cpp:657). The real-weights CPU-vs-TT token gate cannot run on the pinned artifact until both FP8 arms exist. The fork defines FP8 behavior on CPU too (forward_cpu asserts a single FP8 q_quant tensor, sparse_attn_indexer.py:1634-1660; fp8_paged_mqa_logits_cpu reads the E4M3 cache with per-token k_scale, paged_mqa_logits.cpp:108-126), so the arms are mirrorable, not device-only approximations.

## Resolution

- Owning spec: `.agents/specs/nemochonk-nano-tt-w8-fp8-arms.md` (committed in
  the same change as this issue).
