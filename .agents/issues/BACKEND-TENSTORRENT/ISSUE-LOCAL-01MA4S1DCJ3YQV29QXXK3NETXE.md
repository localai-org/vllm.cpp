ID: ISSUE-LOCAL-01MA4S1DCJ3YQV29QXXK3NETXE
Title: qwen38-27B keep-quant TT gate: TT emits 13 where the CPU engine and the committed anchor both say 303
Row: BACKEND-TENSTORRENT
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-18
Updated: 2026-12-18
Closed: -

## Problem

The qwen38-27B Q4_K_M keep-quant TT gate (tests/parity/test_qwen35_paged_engine.cpp RunGate) fails REQUIRE(anchor_ok) on current main. Measured 2026-12-18 on the P150 (flock mutex, taskset 32-63, 9cca6a3e893 install): `anchor drift prompt[6] tok=2 engine=13 committed anchor=303` (1038 s). On the old bfd2468bf19 pin the first drift was `prompt[1] tok=4 engine=2512 committed anchor=2944`.

This is classified B (a real TT bug), not a stale anchor. At (6,2) the triple is: recorded anchor 303, CPU engine 303, TT engine 13. The CPU arm of the same binary reproduces the committed anchor row for prompt 6 at all 16 cells, so the anchor still describes the CPU engine and only the TT arm disagrees. The committed teacher-forced gap at that cell is 0 mnats (the anchor token is the oracle greedy), so the TT token is not an admissible near-tie flip. Per the binding rule: STOP, report, do not re-capture.

Extra pin: this is not caused by the pin advance - the old pin fails too - but the old-pin cell (1,4) IS a 32-mnat near-tie flip (TT 2512 = oracle greedy, anchor 2944), a different failure mode from the new pin's gap-0 divergence.

## Resolution

-
