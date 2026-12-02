ID: ISSUE-LOCAL-01M8TBA3XW1Y284PBJTYV8PWXS
Title: chunked prefill regresses the sequential kolibri-1.1 battery while every standalone chunked probe is exact
Row: MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-02
Updated: 2026-12-02
Closed: 2026-12-02

## Problem

ENG-CHUNKED-PREFILL seam engaged at the oracle shape (VT_PROBE_UBATCH=512 -> plan (1,4) for the 5-token prompt) on the U3 lane: standalone raw probes runs 0/1/2 are EXACT (9224,46,14147 / 543,1889,1270 / 543,21499,11910) and the engine 4-token chunk matches the oracle node tap bitwise (24576/24576 q_proj_out L0, whole-prompt prefill differs 1-2 ULP from row 6145), but the in-process 24-gate battery regresses to 6/24 (18 failing tags; raw:The capital of France is flips at j=2 got=9255 want=456) from 7/24 without chunking. The chunked-prefill continuation corrupts state across sequential requests on the kolibri-1.1 hybrid (sparse kv-source + recurrent) cache path.

## Resolution

Falsified by the tree: the seam runner fixture (row/ENG-CHUNKED-PREFILL dca788a16, 66/66 green) proves two sequential chunked prefills reassemble field-for-field on one runner; the 6/24-vs-7/24 battery delta is the MatmulBTQuant GEMM/GEMV-by-M dispatch ULPs between the chunked and unchunked arithmetics, not cross-request state corruption; the chunked oracle denominator (server checkpoint 1/4) makes chunked the converging direction. Full resolution record: docs/bench-evidence/kolibri11-u3-oracle-20261125/issue-01M8TBA3X-falsification-20261202.md
