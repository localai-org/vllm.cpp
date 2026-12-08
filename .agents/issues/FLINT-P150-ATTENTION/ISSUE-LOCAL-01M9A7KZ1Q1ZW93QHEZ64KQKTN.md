ID: ISSUE-LOCAL-01M9A7KZ1Q1ZW93QHEZ64KQKTN
Title: Flint TT device-attention first-token band is history-dependent across pool/slot sequences (device-after-device 5.050e-1 vs device-first 2.540e-2)
Row: FLINT-P150-ATTENTION
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-08
Updated: 2026-12-08
Closed: -

## Problem

Identical VT_FLINT_TT_DEVICE_ATTN=1 forwards through ModelRegistry::Forward return different first-token rel_rms vs the CPU dequant reference depending on the in-process predecessor (fresh 2.540e-2 / after host 2.200e-1 / after device 5.050e-1, 1% over the 0.50 fence; docs/bench-evidence/flint-p150-stage2-gate-20261101/README.md FINDING, gate-unpinned-arms-finding.log; today's rerun device-after-host 3.883e-1). Same class as the cured MLP staging hazard (ISSUE-LOCAL-01M6BQY53TJ3PPEVT7DT472HQP) but on the attention path; suspected carrier is the paged-KV shadow surviving a scratch-block re-hand (residency.cpp:1470-1474 vs :1422) served by the PA cached-shadow lane (tenstorrent_paged.cpp:1220-1226). Deliverable: a permutation gate that collapses the spread, then the pool/slot-sequence repair.

## Resolution

-
