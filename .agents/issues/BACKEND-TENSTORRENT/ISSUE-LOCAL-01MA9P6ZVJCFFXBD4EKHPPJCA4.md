ID: ISSUE-LOCAL-01MA9P6ZVJCFFXBD4EKHPPJCA4
Title: Class-A campaign: the remaining 8 f32-destination sites commit bf16 device shadows, and the row-strided upload test asserts a never-implemented capability
Row: BACKEND-TENSTORRENT
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-20
Updated: 2026-12-20
Closed: 2026-12-20

## Problem

Eight remaining class-A sites leave a bf16 device result in an f32 destination slot (stale host heap in the upper half; EnsureHostBytes tenstorrent_residency.cpp:1698-1703 writes n*2 of n*4): kEmbedding, kLayerNorm, kL2Norm, kRmsNormGated (two cases), kMoeSiluMul, kGdnPostConv, kMatmulBTQuantGrouped (P==1). All red on both pins, base-identical at a47d5dd1b..c5bad05db (triage record .agents/evidence/tt-unit-reds-20261220/PROCESS.md). Fix pattern: destination-dtype typecast (ClampSquareReluKernel tenstorrent_ops.cpp:610-616, MulScalarKernel :2518-2522); do NOT centralise into CommitDeviceLogical2D (some consumers read device bf16 shadows). Same change also rewrites the EnsureDevice2D row-strided upload case to assert the op's refusal instead of an upload capability no implementation ever had (the test pins a contract the op spec refuses; test-side fix). One implementer, shared pattern; gate = FULL test_tenstorrent_backend + Qwen4-EXP w1/w2/w3 + NemoChonk TT arms (op-dtype fixes have fixture blast radius).

## Resolution

- 2026-12-20: fixed by the class-A campaign on row/BACKEND-TENSTORRENT-classa-g1
  (the widening, refusal-pinning and probe commits of row/BACKEND-TENSTORRENT-classa-g1, rebased onto the kRelu merge). All nine
  named commit sites typecast the device result to FLOAT32 beside the commit when
  the destination is f32, the ClampSquareReluKernel/MulScalarKernel pattern, never
  centralized into CommitDeviceLogical2D. Every site was captured red at the
  campaign base and green at head on the P150: kAdd 2 failed -> 4|4|0;
  kEmbedding 1 -> 3|3|0; kLayerNorm 2 -> 4|4|0; kSiluAndMul 1 -> 2|2|0;
  kMoeSiluMul 1 -> 2|2|0; kL2Norm 8 -> 16|16|0; kRmsNormGated 17 -> 35|35|0;
  kGdnPostConv 60 -> 200|200|0; kMatmulBTQuantGrouped 30 -> 46153|46153|0; the
  case-13 row-strided rewrite 2|2|0 green-by-refusal
  (/tmp/tt-g1-logs/red-*.log, green-*.log). FULL test_tenstorrent_backend at the
  rebased head: test cases 141 | 136 passed | 5 failed | 0 skipped
  (/tmp/tt-g1-logs/full-backend-rebased.log): kRelu and kQkvSplit are GREEN
  (inherited from the kRelu f32 widening), and the 5 failures are exactly the
  dispositioned/intermittent set this record already tracks -- scatter refusal
  :6042, kMatmulBT warm :15830, unsynced staging :16123, RAC capture-safe :2855
  and the SMALL-WINDOW sweep :16148 (both intermittent: they passed in the
  campaign's own pre-rebase gate and the 2026-12-18 pin-advance run). Blast
  radius: test_qwen4_exp_tt_w1 3|3 55|55, w2 4|4 188|188, w3 3|3 48|48,
  test_nemochonk 16|16 223|223, all green on the same tree. The class-A lane's
  two parallel-filed duplicate records (filed against a base that predated this
  issue) are retired in this same change; their resolution text is ported here.
