ID: ISSUE-LOCAL-01MAV792681SC19NE742PQRC1T
Title: NemoChonk TT W7: the DSA indexer and sparse MQA — CPU-first, then the TT composition
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-27
Updated: 2026-12-27
Closed: -

## Problem

The W1-W6 waves refuse every DSA sublayer by name on both arms (NemoChonkRefuseDsa, nemochonk_forward.cpp:442-447, fired at :597; the reader skip-account a DSA block whole at nemochonk_weights.cpp:214-222), so the real-weights token gate is blocked at sublayer 5 (the first * in the published schedule) and the W6 Owed names DSA as the next wave. The W7 census verification (evidence nemochonk-tt-w7-census-20261227) shows a DSA block carries 16 attention tensors per sublayer (8 indexer + 4 MQA weights + 4 F32 qscale sidecars, 128 total over sublayers 5,12,21,30,39,48,57,64) that the reader declines, so the refusal is about compute AND data. This wave ports the fork's DSA indexer (indexer.py:570-704) and sparse MQA consumer (sparse_mqa.py:718-813) at fork 16916ca8: CPU arm first with gates runnable now, TT composition (kDsaTopkSelect-style host selection + restricted KV reads) second, the by-name refusals narrowed last; device gates are QUEUED for the next card window (vibe holds the P150).

## Resolution

- 2026-12-27 (stage 1, CPU — this change): the reader un-skips the DSA blocks
  (16 attention tensors per sublayer load through the dense arm; the MoE
  inventory rides the W6 branches; the ledger moves loaded 21,360/deferred
  20,480/skipped 19,021 → 29,832/28,672/2,357, zero-unaccounted preserved, the
  MTP draft's own indexer tensors still kMtp-skipped); the CPU arm serves DSA
  (`NemoChonkDsaIndexer` + `NemoChonkDsaForward`, the fork's ReLU score via
  `kDsaIndexerLogits` AS-IS per the amended spec — the prior implementer's
  NEEDS_DECISION on the activation resolved to the fork's `max(dot, 0)`, and
  the planned activation-mode extension is dropped); the CPU refusal lifts and
  `NemoChonkRefuseDsa` narrows to the TT row (message contract kept, now
  naming the TT arm and this issue). Gates: `test_nemochonk_forward` 25 cases
  | 59,963 assertions (cases 1-5 new, red-first verified; five-mutation set
  red→green with byte-for-byte restores — including the call-site mutation
  that exposed case 5's shape-only coverage hole, now pinned to the double
  reference at a measured 5e-3 tolerance), `test_nemochonk` 19|238,
  `test_model_registry` 24|1299, realckpt case 1 1|77, sanitized
  ASan+UBSan run recorded in the spec Evidence. Stage 2 (the TT composition +
  the device gate list) stays QUEUED with the spec's gate list; the issue
  stays OPEN for that half. Full evidence: spec
  nemochonk-nano-tt-w7-dsa.md ## Evidence (stage 1).
