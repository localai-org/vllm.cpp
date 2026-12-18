ID: ISSUE-LOCAL-01MA4S1BWE0H7WSR7P721EN1BR
Title: qwen35-q4km TT capture pair drifted on both tt-metal pins: band-internal re-roll, re-derived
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

The qwen35-q4km SACRED gate (tests/parity/test_qwen35_paged_engine.cpp RunGate, keep-quant vehicle) fails REQUIRE(anchor_ok) against the committed TT capture pair on current main. Measured 2026-12-18 on the P150 under the local flock mutex, taskset 32-63, against the 9cca6a3e893 install (/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium): `anchor drift prompt[2] tok=2 engine=303 committed anchor=11`. The same gate failed on the previous bfd2468bf19 pin at `prompt[0] tok=0 engine=7172 committed anchor=279`, so this is not caused by the pin advance.

Adjudication on the binding anchor rule (re-capture only when the CPU engine no longer matches the recorded anchor). The CPU arm of the same binary, same tree, same checkpoint emits 303 at (2,2) - equal to the TT arm and to the oracle greedy - while the committed TT anchor holds 11. So the CPU engine does not match the anchor and the anchor is stale, not the TT arm.

The pair was last re-derived 2026-09-12 (commit 2415a6b22) and 138 commits touching src/vllm/model_executor/models/qwen3_5.cpp or src/vt/tenstorrent/ have landed since, several numerical (rmsnorm-composed, keep-quant dot micro, ggml-flash-order, Q8_0 fused accumulation).

## Resolution

-
