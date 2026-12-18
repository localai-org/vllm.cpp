ID: ISSUE-LOCAL-01MA3VX6HBM5DV0ZATE5S6EAD0
Title: The kRelu readback is red on the 6d4d8323dc TT-Metal pin
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-18
Updated: 2026-12-18
Closed: -

## Problem

The existing kTENSTORRENT kRelu test fails on the 6d4d8323dc pin with max_abs_diff 7.68308e+31 (wave1-first-run.log). Class: a bf16 ttnn::relu shadow is committed into an f32 destination with no widening, the same f32-destination/bf16-shadow gap that piece 1 (kClampSquareRelu) repaired: ReluKernel at src/vt/tenstorrent/tenstorrent_ops.cpp:576-590 calls ttnn::relu and CommitDevice2D without a ttnn::typecast to FLOAT32 when out.dtype is f32. Its test copies the result back without Synchronize at tests/vt/test_tenstorrent_backend.cpp:368-376. This is static analysis of the executing chain, not a repair: the W1 lane did not repair it, because kRelu is an existing op outside the wave's scope and belongs to the pin reconciliation. State: OPEN.

## Resolution

-
