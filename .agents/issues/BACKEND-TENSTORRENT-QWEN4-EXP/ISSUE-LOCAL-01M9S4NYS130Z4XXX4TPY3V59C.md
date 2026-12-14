ID: ISSUE-LOCAL-01M9S4NYS130Z4XXX4TPY3V59C
Title: GDN proj_ba spends 75% of its time in 35 ttnn dispatches for the deferred V-head permutation
Row: BACKEND-TENSTORRENT-QWEN4-EXP
State: OPEN
Kind: perf
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-14
Updated: 2026-12-14
Closed: -

## Problem

At the production decode geometry the two [1,2048]x[2048,32] GDN b/a projections cost 181.5 ms per 30-layer step, and 136.7 ms of it is the deferred V-head permutation: PermuteVHeadsIfDeferred calls vt::VHeadPermute on [1,32] tensors, whose TT device path issues one dim-0 ttnn::slice per head plus a concat, two transposes and a typecast. The int8-dot matmuls beside it are 43.4 ms, of which 39.6 is the eager queue drain, so the overhead is host dispatch around a 32-element re-index. The permutation is a column re-index and can run as one exact dim-0 gather with a cached index.

## Resolution

-
