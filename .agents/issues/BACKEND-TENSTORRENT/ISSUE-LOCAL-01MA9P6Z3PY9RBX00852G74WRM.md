ID: ISSUE-LOCAL-01MA9P6Z3PY9RBX00852G74WRM
Title: kMatmulBT M=9 warm calls fail with the program cache enabled: stale run-args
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

'kTENSTORRENT kMatmulBT bf16 BFP8 M=9 repeated warm calls' (63 assertion failures) fails only with the program cache ENABLED; the same workload is clean with the cache disabled, so the cached program replays stale run-args across warm invocations. Red on both pins (pin-advance matrix era); code-identical at a47d5dd1b..c5bad05db. Possibly the same cache bug as the gapped-ids scatter refusal (ISSUE-LOCAL-01MA9P6NBXB73QZQHX63WC7NBF); investigate together.

## Resolution

-
