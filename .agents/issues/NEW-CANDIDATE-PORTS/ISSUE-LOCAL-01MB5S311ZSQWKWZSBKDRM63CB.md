ID: ISSUE-LOCAL-01MB5S311ZSQWKWZSBKDRM63CB
Title: W9: the device FP8 compute arm — the TT arm consumes FP8 bytes end to end
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-31
Updated: 2026-12-31
Closed: -

## Problem

The W8 spec ## Owed names the device FP8 compute arm: the TT ops receive DEQUANTIZED values today and the FP8 byte path is exercised only at the row-format level. The W9 stage-0 spike (ISSUE-LOCAL-01MB524PN9BCWQASD2FTVS0G8G, GO) measured the substrate: DataType::FP8_E4M3 exists (ROW_MAJOR Blackhole-only), device encode TRUNCATES toward zero vs the codec RNE (1262/4096) so parity requires HOST-side quant, matmul has no FP8 arm and bfp8_b cannot express per-128 UE8M0 placement, and transformer::sparse_sdpa/sparse_sdpa_msa EXIST at the pin carrying the fork's own per-token FP8 + per-128 pow2-scale scheme under a 656 B row geometry vs the fork 528 B — with sdpa P150 executability owed to this wave's first device run. The wave specs the byte path end to end (row-geometry mapping, host quant placement, the decode-side FP8-direct consumer and the fork-parity FP8 anchor riding the same Owed family) and gates it on the card.

## Resolution

-
- 2027-01-01 (stage 2, CPU half): the byte path LANDS on both arms — the
  cache-write floor lifts to the pin window floor 2^-23 at BOTH arms' write
  sites (the fork's own 2^-23 knob configuration; `test_nemochonk_forward`
  stays 60,772|60,772 so the lift moved no recorded CPU output), block max
  |x| > 57344 refuses by name (the owed clamp-or-refuse decision: refusal),
  the TT cache write composes the stage-1-proved 1040 B packed SCALED_FP8
  row, and the consumer runs `kDsaSparseSdpa` (the probe-executed
  `transformer::sparse_sdpa`) instead of the staging dequant. Red-first
  captured (dequant fallback via census deltas, missing geometry refusal,
  missing byte path); the three-mutation set is red with sha-verified
  restores; bands measured per the W4 policy (worst 5.99e-4, band 1e-3);
  `test_nemochonk_tt` 9 cases / 118 assertions, CPU tiers exact, records
  green. Evidence
  `.agents/evidence/nemochonk-tt-w9-stage2-20270101/`. The issue STAYS
  OPEN: the device windows are QUEUED (the card leg gates the TT-vs-CPU
  token gate at these bands and owns the select_plan observation), stage 3
  (the decode FP8-direct consumer) and stage 4 (the real-weights anchor)
  remain.
