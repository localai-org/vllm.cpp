ID: ISSUE-LOCAL-01M9GJ9HTN0WWRN8X7S07DAGJ2
Title: The kAdd TT device case reads a bf16 shadow through an f32 host tensor
Row: BACKEND-TENSTORRENT
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-10
Updated: 2026-12-20
Closed: 2026-12-20

## Problem

Pre-existing on origin/main, byte-identical base-vs-head. The device cases allocate a host tensor at DType::kF32 but the op's committed device shadow is bf16, and EnsureHostBytes writes the SHADOW's dtype, so the test reads 2-byte elements as 4-byte floats. Evidence from tests/vt/test_tenstorrent_backend.cpp on the P150: kAdd :300 and :332 report max_abs_diff 4.58706e+37 and 1.43273e+38, and kQkvSplit :1506 reports max_abs 1.84348 (a later run reads 1.35681e+23). The focused kCast and kSigmoidGate cases pass. Not fixed by BACKEND-TENSTORRENT-QWEN4-EXP; the W2 test reads every shadow back at the shadow's own dtype instead. 2026-12-20: the kQkvSplit half is resolved. `kQkvSplit device path` stages `qkv` through an in-place kRelu, and the kRelu f32 widening (ISSUE-LOCAL-01MA3VX6HBM5DV0ZATE5S6EAD0) turns the case green on thalia (`3 | 3 passed` for `*kQkvSplit*`). `QkvSplitKernel` still commits a bf16 shard when its input shadow is bf16 and its outputs are f32, and no test reaches that state now (static reading). `kAdd` stays open: the device case read 2.82303e+34 and 2.80522e+34 on `a47d5dd1b` plus the kRelu fix.

## Resolution

- 2026-12-20: both halves green; the issue closes. The kAdd half: AddKernel
  typecasts to FLOAT32 beside the commit when the destination is f32 (the campaign widening commit),
  focused case red 3.46835e+12 / 7.43978e+28 -> green 4|4|0
  (/tmp/tt-g1-logs/red-01-kadd.log, green-01-kadd.log). The kQkvSplit half: the
  focused case is green at the rebased campaign head because the priming kRelu
  f32 widening (ISSUE-LOCAL-01MA3VX6HBM5DV0ZATE5S6EAD0) gives QkvSplitKernel an
  f32 shadow, so its committed slices are f32; the case is absent from the
  rebased full gate's failing set (/tmp/tt-g1-logs/full-backend-rebased.log).
  Boundary worth keeping: QkvSplitKernel itself still commits without widening,
  so the defect class returns if a future caller feeds it a bf16 shadow; no
  current test reaches that state (static reading), and the remainder file
  01MA9TJT2Q3Z6EYB1GD7V73R9X is closed as falsified on the rebased content. 2026-12-20 (PARTIAL, row/BACKEND-TENSTORRENT-classa-g1): the kAdd half is FIXED — AddKernel now typecasts to
  FLOAT32 beside the commit when the destination is f32 (the campaign widening commit), and the focused case is green
  (red 3.46835e+12 / 7.43978e+28 -> green 4|4|0; /tmp/tt-g1-logs/red-01-kadd.log, green-01-kadd.log).
  The kQkvSplit half is NOT fixed and STAYS OPEN under this issue: the device arm (tenstorrent_ops.cpp:2461-2463)
  still commits bf16 slices into f32 slots and the focused case reads garbage at this base AND at the campaign
  head (1.50599e+09 / 2.95935e+09 < 0.05; red-10-qkvsplit.log, head-qkvsplit.log). The remaining defect is
  re-tracked with its own file at ISSUE-LOCAL-01MA9TJT2Q3Z6EYB1GD7V73R9X; this issue closes only when both
  halves are green.

