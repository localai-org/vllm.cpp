ID: ISSUE-LOCAL-01M9A9H6KK1SESYYTKFVQJKNFH
Title: The FLINT-P150-STAGE2-GATE records credit fd15425a1 as the dense-MLP staging cure; the cure is f4725780b
Row: FLINT-P150-STAGE2-GATE
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-08
Updated: 2026-12-08
Closed: -

## Problem

Four FLINT-P150-STAGE2-GATE records cite fd15425a1 as the cure of the dense-MLP staging blocker. git show --stat fd15425a1 proves it is a pure rename (0 insertions, 0 deletions; the session handoff note moved into docs/bench-evidence/flint-tt-dense-mlp-staging-20261101/) committed 2026-11-03 07:05, after the fix landed. The actual cure is f4725780b (2026-11-02 22:31), the EnsureHostBytes shadow-dtype fix in src/vt/tenstorrent/tenstorrent_residency.cpp, which is on origin/main. Until the citations are corrected the records are internally inconsistent: they attribute a behavior change to a commit that moved a file.

## Resolution

-
