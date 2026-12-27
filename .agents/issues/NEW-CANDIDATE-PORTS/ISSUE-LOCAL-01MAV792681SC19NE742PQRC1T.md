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

-
