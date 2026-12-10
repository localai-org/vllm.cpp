ID: ISSUE-LOCAL-01M9GJ9HTN0WWRN8X7S07DAGJ2
Title: The kAdd and kQkvSplit TT device cases read a bf16 shadow through an f32 host tensor
Row: BACKEND-TENSTORRENT
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-10
Updated: 2026-12-10
Closed: -

## Problem

Pre-existing on origin/main, byte-identical base-vs-head. The device cases allocate a host tensor at DType::kF32 but the op's committed device shadow is bf16, and EnsureHostBytes writes the SHADOW's dtype, so the test reads 2-byte elements as 4-byte floats. Evidence from tests/vt/test_tenstorrent_backend.cpp on the P150: kAdd :300 and :332 report max_abs_diff 4.58706e+37 and 1.43273e+38, and kQkvSplit :1506 reports max_abs 1.84348 (a later run reads 1.35681e+23). The focused kCast and kSigmoidGate cases pass. Not fixed by BACKEND-TENSTORRENT-QWEN4-EXP; the W2 test reads every shadow back at the shadow's own dtype instead.

## Resolution

-
