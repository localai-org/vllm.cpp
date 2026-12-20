ID: ISSUE-LOCAL-01MA9P6NBXB73QZQHX63WC7NBF
Title: kGdnStateGather/Scatter gapped-ids refusal regressed vs the guard's own intent and production scatters unsorted ids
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

The kGdnStateGather/kGdnStateScatter device case (refusal throw) regressed: guard b7ff37948 (2026-11-18) refuses gapped request ids, but the guard is partial — tenstorrent_residency.cpp:1069 and :4021 bypass it — and production DOES scatter unsorted per-request block ids through GdnStateScatter (qwen3_5.cpp, kimi_linear_device.cpp, nemotron_h_device.cpp). The op spec requires bit-exact untouched rows. Owes: reproduce the engine miswrite on device (B=2, blocks {0,2}, ~40 reps vs CPU oracle, with and without cache bust), then either lift the guard with the exact gapped path or fix the cache bug. Possible link to the kMatmulBT warm-call cache defect.

## Resolution

-


## Diagnosis (2026-12-20, lane /tmp/tt-g1-logs/diag-*)

The 2026-12-20 diagnosis falsifies this issue's two recorded premises. (1) The
program cache is exonerated: the refusal is a host-side VT_CHECK
(tenstorrent_gdn.cpp:1925 in this tree) thrown 40/40 in every cache
configuration -- enabled, disabled, bust-per-rep (diag-A1.log); the case never
reaches the device. (2) The production-reaching concern is cleared: unsorted
per-request block id scatters through the public GdnStateScatter (qwen3_5.cpp
shape {2,0} and {4,0,2}) are bit-exact on untouched rows 40/40 reps x 6 cache
configs, in isolation and interleaved with warm matmuls and paged decode
(diag-A1.log, diag-C3.log). The issue's residency.cpp:1069/:4021 guard-bypass
anchors are stale -- those lines are reservation/staging code today; the only
ScatterRowsExact caller is tenstorrent_gdn.cpp:1297 (registered at
tenstorrent_ops.cpp:4353). What survives is a TEST defect: the untouched-rows
step uses the guarded gapped-ascending form, which cannot run, so the step
proves nothing; the property is already demonstrable via the admitted unsorted
form. The repair is test-side: switch the step to an admitted exact form (the
conv-spec broadcast-mask multiply / exact elementwise scatter). The W21
indexed_fill conviction for the gapped form stands unrefuted but is
device-unmeasurable while the guard stands; lifting the guard is not funded by
this evidence.
