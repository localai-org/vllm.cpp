ID: ISSUE-LOCAL-01MA3VX6HBM5DV0ZATE5S6EAD0
Title: The kRelu readback is red on the 6d4d8323dc TT-Metal pin
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-18
Updated: 2026-12-20
Closed: 2026-12-20

## Problem

The existing kTENSTORRENT kRelu test fails on the 6d4d8323dc pin with max_abs_diff 7.68308e+31 (wave1-first-run.log). Class: a bf16 ttnn::relu shadow is committed into an f32 destination with no widening, the same f32-destination/bf16-shadow gap that piece 1 (kClampSquareRelu) repaired: ReluKernel at src/vt/tenstorrent/tenstorrent_ops.cpp:576-590 calls ttnn::relu and CommitDevice2D without a ttnn::typecast to FLOAT32 when out.dtype is f32. Its test copies the result back without Synchronize at tests/vt/test_tenstorrent_backend.cpp:368-376. This is static analysis of the executing chain, not a repair: the W1 lane did not repair it, because kRelu is an existing op outside the wave's scope and belongs to the pin reconciliation. State: OPEN.

## Resolution

2026-12-20: fixed in `row/BACKEND-TENSTORRENT-krelu-f32-dest` on `a47d5dd1b`. The change is 6 lines in `ReluKernel` (`src/vt/tenstorrent/tenstorrent_ops.cpp:581-586`): before `CommitDevice2D`, the kernel runs `ttnn::typecast(dev_y, FLOAT32)` when the destination is `f32`. `MulScalarKernel` (`:2518-2522`) and `ClampSquareReluKernel` (`:613-616`) do the same widening. No assertion, tolerance, or other kernel changed.

Root cause, measured on `thalia` (Blackhole P150, tt-metal `88225937679`) with a sentinel probe. `EnsureDevice2D` stages a fresh `f32` master as bf16 (`tenstorrent_residency.cpp:1096-1105`, `TileSpecOf` at `:301-304`), and `ttnn::relu` keeps that dtype. `ReluKernel` committed the bf16 result into the `f32` slot. `EnsureHostBytes` writes at the width of the shadow (`tenstorrent_residency.cpp:1698-1703`), so the readback filled bytes `[0, 2048)` of the 4096-byte destination with 1024 bf16 values and wrote nothing to bytes `[2048, 4096)`. The test read the first half as 512 floats made of bf16 pairs. The second half kept the stale bytes of `aligned_alloc` (`tenstorrent_backend.cpp:43`). The probe pre-filled all 1024 floats with an index-coded sentinel: 512 survived, the first at index 512, and all 512 written floats equalled the bf16-pair prediction (`pre-D-probe-v2.log`). The run-to-run variation is the content of that untouched half. Zero bytes read 1.5. `MALLOC_PERTURB_=176` filled 0x4F4F4F4F and read 3.47808e+09. Other heap contents read 2.67738e+17 and 1.4411e+35. A missing `Synchronize` in the test is not the cause: `EnsureHostBytes` blocks in `to_vector`, and the written half held the correct device values.

RED before the fix at `a47d5dd1b`, binary `d90061c1`: 4 of 4 device runs of `kTENSTORRENT kRelu matches a host F32 reference` failed with `CHECK( 1.5 < 0.1 )`, `CHECK( 2.67738e+17 < 0.1 )`, `CHECK( 3.47808e+09 < 0.1 )`, and `CHECK( 1.5 < 0.1 )` (`pre-A1` to `pre-A4`).

GREEN after the fix, binary `86b66482`: 4 of 4 device runs report `[doctest] test cases: 1 | 1 passed | 0 failed | 140 skipped` and `assertions: 2 | 2 passed` (`post-F1`, `post-F2`, `post-F3`, `post-J`). The probe then reported 0 surviving sentinels, a FLOAT32 shadow on the slot, and a max_abs_diff of 0.00312495 (`post-E-probe.log`).

Neighbours, before and after. `kClampSquareRelu` passed and passes. `kAdd` failed and fails (5.57651e+35 and 1.4411e+35 before, 2.82303e+34 and 2.80522e+34 after). `kSiluAndMul` failed and fails (6.29356 and 4.50677e+37 before, 3.7202e+34 after). ISSUE-LOCAL-01M9GJ9HTN0WWRN8X7S07DAGJ2 owns `kAdd`. `kSiluAndMul` has the same bf16-result-to-f32-slot gap at `tenstorrent_ops.cpp:1263-1291` and no fix. The in-place relu consumer `kQkvSplit device path` was red (1.55 and 1.75) and is green (`3 | 3 passed` for `*kQkvSplit*`, `post-H`).

Mutation: with the original lines restored, the file equalled the `a47d5dd1b` blob `3e15d74a7` and the rebuilt binary was byte-identical to `d90061c1`. kRelu failed again with `CHECK( 1.50015 < 0.1 )` (`mut-I-original-lines.log`). The fix came back byte-for-byte: the file sha256 equalled the pre-mutation value `5ca04443`, the rebuilt binary equalled `86b66482`, and kRelu passed (`post-J-restored-krelu.log`).

Logs are scratch under `/tmp/tt-krelu-logs/` on `thalia` and are not tracked.
