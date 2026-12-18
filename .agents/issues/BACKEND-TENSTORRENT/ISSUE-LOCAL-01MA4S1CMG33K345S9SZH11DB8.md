ID: ISSUE-LOCAL-01MA4S1CMG33K345S9SZH11DB8
Title: qwen35-q4km int8-dot lane pair is absent: the lane gate is red by absence
Row: BACKEND-TENSTORRENT
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-18
Updated: 2026-12-18
Closed: -

## Problem

The qwen35-q4km int8-dot lane e2e battery (tests/parity/test_qwen35_paged_engine.cpp RunLaneGate, issue #3079) is red by absence: `REQUIRE(have_pair == true)` fails because tests/parity/goldens/qwen35_gguf_q4km_lanegate/ carries no our_ids.npy and no neartie_gap_mnats.npy. This is the designed red-first evidence, not a pass and not an anchor drift.

To resolve, the pair must be produced by the recorded tooling: a P150 capture with VT_DUMP_IDS=1 under VT_TT_KEEPQUANT_INT8DOT=1 (the lever is default ON), then scripts/qwen3-neartie-gap-llamacpp-oracle.py with the pinned llama.cpp b10451 as the oracle. Neither the lane capture nor a verified pinned b10451 oracle-reader build exists on this host, so the pair cannot be created here without inventing an update path.

## Resolution

-
