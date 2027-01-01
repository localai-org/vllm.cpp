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
