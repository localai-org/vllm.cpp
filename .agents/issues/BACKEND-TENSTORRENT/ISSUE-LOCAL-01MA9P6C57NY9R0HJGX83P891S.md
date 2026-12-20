ID: ISSUE-LOCAL-01MA9P6C57NY9R0HJGX83P891S
Title: SiluAndMulKernel commits a bf16 device result into an f32 destination slot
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

SiluAndMulKernel (tenstorrent_ops.cpp:1257-1282) leaves the device result in bf16 and CommitDeviceLogical2D copies it into an f32 host slot, so the upper half of the f32 row is stale host heap. Measured at c5bad05db: kSiluAndMul red, max_abs_diff 0.90 vs tol 0.05 (dev-full-suite-nosn.log). Class A of the 2026-12-20 triage; the fix pattern is the destination-dtype typecast used by ClampSquareReluKernel (:610-616) and MulScalarKernel (:2518-2522). Red on both tt-metal pins; first recorded by the pin-advance matrix leg 7.

## Resolution

-
