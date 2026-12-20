ID: ISSUE-LOCAL-01MA9Q8GM9T5H0MDKPAPYWE8GV
Title: Eight class-A TT ops commit a bf16 device shadow into an f32 destination slot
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

Pre-existing on origin/main d6a5a409d. The device arms of AddKernel (ops:565), EmbeddingKernel (ops:735), LayerNormKernel (ops:817), SiluAndMulKernel (ops:1284), MoeSiluMulKernel (ops:1313), L2NormKernel (gdn:1449), RmsNormGatedKernel (gdn:1651), GdnPostConvKernel q/k/v (gdn:94-96) and the kMatmulBTQuantGrouped expert-tower P==1 arm (kq:1889-1890) compute in the bf16 staging dtype and commit the bf16 tile result into an f32 destination slot. EnsureHostBytes (res:1698-1703) then writes n*2 bytes of the n*4 f32 host buffer (the shadow's dtype), and Backend::Copy memcpys the caller's full n*4, so the upper half of the destination is stale aligned_alloc heap. ClampSquareReluKernel (ops:610) and MulScalarKernel (ops:2518-2522) already carry the repair pattern: typecast the shadow to FLOAT32 when out.dtype == kF32, beside the commit, with the destination-dtype reason. The per-case red floors and fingerprints are in the coordinator triage /tmp/tt-triage/TRIAGE.md cases 1-6 and 8-12; the fix is the same one-line widening per site, never centralized into CommitDeviceLogical2D because production consumers intentionally read bf16 shadows of f32 slots.

## Resolution

2026-12-20: fixed on row/BACKEND-TENSTORRENT-classa-g1 (base d6a5a409d, commits bb14819e6 + a74c86a57 + 4a5242069). All nine named commit sites typecast the device result to FLOAT32 beside the commit when the destination is f32, the ClampSquareReluKernel/MulScalarKernel pattern, never centralized into CommitDeviceLogical2D. Every site was captured red at base and green at head on the P150 (red -> green): kAdd 2 failed -> 4|4|0; kEmbedding 1 -> 3|3|0; kLayerNorm 2 -> 4|4|0; kSiluAndMul 1 -> 2|2|0; kMoeSiluMul 1 -> 2|2|0; kL2Norm 8 -> 16|16|0; kRmsNormGated 17 -> 35|35|0; kGdnPostConv 60 -> 200|200|0; kMatmulBTQuantGrouped 30 -> 46153|46153|0; the case-13 row-strided rewrite 2|2|0 green-by-refusal. FULL test_tenstorrent_backend at head: test cases 141 | 136 passed | 5 failed | 0 skipped, assertions 821640 | 821569 passed | 71 failed (/tmp/tt-g1-logs/full-backend-final.log); the 5 remaining failures are the two out-of-scope base reds (kRelu :376, kQkvSplit :1569, both recorded in the issue text and tracked separately) plus three dispositioned non-class-A cases (scatter refusal :6042, kMatmulBT M=9 warm :15830, unsynced staging :16123). Blast-radius canaries all green on the same tree: test_qwen4_exp_tt_w1 55|55, w2 188|188, w3 48|48 (after the one stale-probe dtype repair, commits + logs recorded), test_nemochonk 223|223.
