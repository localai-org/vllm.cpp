ID: ISSUE-LOCAL-01MA9Q8GM9T5H0MDKPAPYWE8GV
Title: Eight class-A TT ops commit a bf16 device shadow into an f32 destination slot
Row: BACKEND-TENSTORRENT
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-20
Updated: 2026-12-20
Closed: -

## Problem

Pre-existing on origin/main d6a5a409d. The device arms of AddKernel (ops:565), EmbeddingKernel (ops:735), LayerNormKernel (ops:817), SiluAndMulKernel (ops:1284), MoeSiluMulKernel (ops:1313), L2NormKernel (gdn:1449), RmsNormGatedKernel (gdn:1651), GdnPostConvKernel q/k/v (gdn:94-96) and the kMatmulBTQuantGrouped expert-tower P==1 arm (kq:1889-1890) compute in the bf16 staging dtype and commit the bf16 tile result into an f32 destination slot. EnsureHostBytes (res:1698-1703) then writes n*2 bytes of the n*4 f32 host buffer (the shadow's dtype), and Backend::Copy memcpys the caller's full n*4, so the upper half of the destination is stale aligned_alloc heap. ClampSquareReluKernel (ops:610) and MulScalarKernel (ops:2518-2522) already carry the repair pattern: typecast the shadow to FLOAT32 when out.dtype == kF32, beside the commit, with the destination-dtype reason. The per-case red floors and fingerprints are in the coordinator triage /tmp/tt-triage/TRIAGE.md cases 1-6 and 8-12; the fix is the same one-line widening per site, never centralized into CommitDeviceLogical2D because production consumers intentionally read bf16 shadows of f32 slots.

## Resolution

-
