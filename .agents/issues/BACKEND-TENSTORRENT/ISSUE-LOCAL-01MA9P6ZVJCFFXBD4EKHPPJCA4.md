ID: ISSUE-LOCAL-01MA9P6ZVJCFFXBD4EKHPPJCA4
Title: Class-A campaign: the remaining 8 f32-destination sites commit bf16 device shadows, and the row-strided upload test asserts a never-implemented capability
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

Eight remaining class-A sites leave a bf16 device result in an f32 destination slot (stale host heap in the upper half; EnsureHostBytes tenstorrent_residency.cpp:1698-1703 writes n*2 of n*4): kEmbedding, kLayerNorm, kL2Norm, kRmsNormGated (two cases), kMoeSiluMul, kGdnPostConv, kMatmulBTQuantGrouped (P==1). All red on both pins, base-identical at a47d5dd1b..c5bad05db (triage record .agents/evidence/tt-unit-reds-20261220/PROCESS.md). Fix pattern: destination-dtype typecast (ClampSquareReluKernel tenstorrent_ops.cpp:610-616, MulScalarKernel :2518-2522); do NOT centralise into CommitDeviceLogical2D (some consumers read device bf16 shadows). Same change also rewrites the EnsureDevice2D row-strided upload case to assert the op's refusal instead of an upload capability no implementation ever had (the test pins a contract the op spec refuses; test-side fix). One implementer, shared pattern; gate = FULL test_tenstorrent_backend + Qwen4-EXP w1/w2/w3 + NemoChonk TT arms (op-dtype fixes have fixture blast radius).

## Resolution

-
