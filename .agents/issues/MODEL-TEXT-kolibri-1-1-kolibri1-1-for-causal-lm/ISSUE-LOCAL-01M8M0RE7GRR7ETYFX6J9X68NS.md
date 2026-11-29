ID: ISSUE-LOCAL-01M8M0RE7GRR7ETYFX6J9X68NS
Title: kolibri1_forward layer-4 U3 dump calls fopen(getenv) unguarded - SIGSEGV without VT_KOLIBRI11_U3_DUMP
Row: MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-29
Updated: 2026-11-29
Closed: 2026-11-29

## Problem

Commit 6332be865's kqv_pos0-4/oproj_pos0-4 U3 adjudication dumps call std::fopen(std::getenv("VT_KOLIBRI11_U3_DUMP"), "a") outside any env guard; with the env unset fopen(NULL) returns nullptr and std::fprintf(nullptr, ...) crashes in __vfprintf_internal. Every layer-4 forward without the env set segfaults, so the raw probe and the 24-golden gate cannot run on a clean environment (raw probe SIGSEGV reproduced on pristine HEAD 6332be865, /tmp/kolibri11-u3-oracle-tap/probe-head.log).

## Resolution

2026-11-29: fixed in the repacked-gemv-twin wave. Both U3 adjudication dumps (kqv_pos0-4 and oproj_pos0-4, kolibri1_forward.cpp) now guard on the env: FILE* is nullptr without VT_KOLIBRI11_U3_DUMP. Red evidence: raw probe SIGSEGV on pristine 6332be865 (docs/bench-evidence/kolibri11-u3-oracle-20261125/raw-probe-head-segv-dumpguard.log; gdb dprintf trace showed the only fprintf executed was the kqv_pos0-4 dump). Green: raw probe completes with 9224/46/543 (raw-probe-with-gemv-twin-20261129.log). The three inline writers also now tag records with the live g_u3_decode counter instead of the hard-coded '1' (the third dump hazard).
