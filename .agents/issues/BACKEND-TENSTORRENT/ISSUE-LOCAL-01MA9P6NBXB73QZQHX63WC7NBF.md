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
