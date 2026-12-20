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


## Diagnosis (2026-12-20, lane /tmp/tt-g1-logs/diag-*)

This issue's recorded hypothesis -- the program cache replays stale run-args --
is falsified. The case reproduces with the cache DISABLED in-suite (nocache
sweep: seq=2 5.2e36, seq=3 inf; diag-full1.log) and is clean in a fresh process
in all four per-op cache modes (diag-B1.log); fresh buffers plus recompiled
programs still fail, so neither a stale scalar run-arg nor a stale address
survives. Named op: kReshapeAndCache (the RAC write); the PA decode reads bytes
the RAC write left wrong or hidden under deep in-suite state. Discriminators
already in hand: RAC-seeded sweep red 64/64 seqs across 3 runs (values
1.42-2.54, O(1)), Copy-seeded sweep green 3/3 in the SAME process and cache
state, fresh-per-seq red, cache-disabled red. gdb per-op toggles died on a
fatal early-init SIGTRAP (diag-E2*.log). The one missing discriminator is an
in-suite-context K/V shadow readback at rac-sweep seq=2 (existing
ReadPagedKvShadowForTest export): it splits 'RAC wrote wrong bytes' from 'PA
reads hidden bytes'. The intermittent family behaved deterministically-in-
context across 3 full runs while flipping run-to-run: :2855 red/red/green (its
red is exactly 2 K elems inf after the RAC write, V exact -- RAC-write family),
:16148 red/red/green, :16123 red/red/red, :1940 -/-/red; value
nondeterminism tracks process layout (rac-sweep seq=2 = 2.36108 in runs 1/3,
1.96726e+38 in run 2 under VT_STAGING_TRACE=1). This aligns this issue with
ISSUE-LOCAL-01M7JYJ1WDJJ3M7E23VQCYS6KC's family; the cache-off red there is
live today.
