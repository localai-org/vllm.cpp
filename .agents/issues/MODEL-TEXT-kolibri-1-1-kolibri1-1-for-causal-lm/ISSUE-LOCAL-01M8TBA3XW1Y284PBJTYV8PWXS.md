ID: ISSUE-LOCAL-01M8TBA3XW1Y284PBJTYV8PWXS
Title: chunked prefill regresses the sequential kolibri-1.1 battery while every standalone chunked probe is exact
Row: MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-02
Updated: 2026-12-02
Closed: -

## Problem

ENG-CHUNKED-PREFILL seam engaged at the oracle shape (VT_PROBE_UBATCH=512 -> plan (1,4) for the 5-token prompt) on the U3 lane: standalone raw probes runs 0/1/2 are EXACT (9224,46,14147 / 543,1889,1270 / 543,21499,11910) and the engine 4-token chunk matches the oracle node tap bitwise (24576/24576 q_proj_out L0, whole-prompt prefill differs 1-2 ULP from row 6145), but the in-process 24-gate battery regresses to 6/24 (18 failing tags; raw:The capital of France is flips at j=2 got=9255 want=456) from 7/24 without chunking. The chunked-prefill continuation corrupts state across sequential requests on the kolibri-1.1 hybrid (sparse kv-source + recurrent) cache path.

## Resolution

-
