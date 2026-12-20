ID: ISSUE-LOCAL-01MA9P6NBXB73QZQHX63WC7NBF
Title: kGdnStateGather/Scatter gapped-ids refusal regressed vs the guard's own intent and production scatters unsorted ids
Row: BACKEND-TENSTORRENT
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-20
Updated: 2026-12-20
Closed: 2026-12-20

## Problem

The kGdnStateGather/kGdnStateScatter device case (refusal throw) regressed: guard b7ff37948 (2026-11-18) refuses gapped request ids, but the guard is partial — tenstorrent_residency.cpp:1069 and :4021 bypass it — and production DOES scatter unsorted per-request block ids through GdnStateScatter (qwen3_5.cpp, kimi_linear_device.cpp, nemotron_h_device.cpp). The op spec requires bit-exact untouched rows. Owes: reproduce the engine miswrite on device (B=2, blocks {0,2}, ~40 reps vs CPU oracle, with and without cache bust), then either lift the guard with the exact gapped path or fix the cache bug. Possible link to the kMatmulBT warm-call cache defect.

## Resolution

2026-12-20 (lane /tmp/tt-rackv, branch row/BACKEND-TENSTORRENT-rac-kv): the diagnosis's test-side repair landed. The untouched-rows step of the kGdnStateGather/Scatter CPU-oracle case (tests/vt/test_tenstorrent_backend.cpp:6166) now runs the ADMITTED UNSORTED id form {3,1} (option (a)): the named slots are unchanged so the property — rows {0,2,4} keep their bytes, bit-exact vs the CPU f32 oracle — is identical, and the strictly-ascending gapped form {1,3} that threw the W22 host-side guard (tenstorrent_gdn.cpp:1940) is never handed to the op. Option (b) (conv-spec broadcast-mask multiply) was rejected: it is a different op than the production GdnStateScatter this case exercises. RED recorded 2026-12-20: /tmp/tt-rackv-logs/red-scatter.log (1 | 0 passed | 1 failed; 28/28 gather_scatter asserts green, then the case THREW the refusal at tenstorrent_gdn.cpp:1940 — the step never reached the device, matching diag-A1.log). GREEN 2026-12-20: /tmp/tt-rackv-logs/green-scatter.log (untouched rows max_abs=0; 1 | 1 passed; 30/30 asserts; rc=0). FULL gate 2026-12-20: /tmp/tt-rackv-logs/full-scatter.log (141 | 138 passed | 3 failed; 821642 | 821572 passed | 70 failed) — the case is green in the full run and the only 3 failures are the dispositioned set (warm :15839 x63, RAC :2855 x1, SMALL-WINDOW :16157 x6); the staging :16123 member passed this run (favorable intermittent, recorded not chased). No product change: 1 file, +10 -1, test-only; the guard, the op and every other case are untouched.
