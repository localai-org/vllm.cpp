ID: ISSUE-LOCAL-01MA4S1BWE0H7WSR7P721EN1BR
Title: qwen35-q4km TT capture pair drifted on both tt-metal pins: band-internal re-roll, re-derived
Row: BACKEND-TENSTORRENT
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-18
Updated: 2026-12-18
Closed: 2026-12-18

## Problem

The qwen35-q4km SACRED gate (tests/parity/test_qwen35_paged_engine.cpp RunGate, keep-quant vehicle) fails REQUIRE(anchor_ok) against the committed TT capture pair on current main. Measured 2026-12-18 on the P150 under the local flock mutex, taskset 32-63, against the 9cca6a3e893 install (/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium): `anchor drift prompt[2] tok=2 engine=303 committed anchor=11`. The same gate failed on the previous bfd2468bf19 pin at `prompt[0] tok=0 engine=7172 committed anchor=279`, so this is not caused by the pin advance.

Adjudication on the binding anchor rule (re-capture only when the CPU engine no longer matches the recorded anchor). The CPU arm of the same binary, same tree, same checkpoint emits 303 at (2,2) - equal to the TT arm and to the oracle greedy - while the committed TT anchor holds 11. So the CPU engine does not match the anchor and the anchor is stale, not the TT arm.

The pair was last re-derived 2026-09-12 (commit 2415a6b22) and 139 commits touching src/vllm/model_executor/models/qwen3_5.cpp or src/vt/tenstorrent/ have landed since (139 with merges, 137 without, over 2415a6b22..f97a68b5b; the earlier `138` was wrong), several numerical (rmsnorm-composed, keep-quant dot micro, ggml-flash-order, Q8_0 fused accumulation).

## Resolution

- 2026-12-18 (helper, row/BACKEND-TENSTORRENT-anchor-recapture): re-derived
  the TT capture pair on the 9cca6a3e893 install and re-gated GREEN.
  Classification A: at the first drift cell (2,2) the recorded anchor is 11,
  the CPU engine is 303, and the TT engine is 303 (the oracle greedy), so the
  CPU engine no longer matches the anchor.
  Fresh TT capture: 88/256 cells changed from the committed anchor
  (old (2,2)=11 quoted, new (2,2)=303). The old anchor's teacher-forced gap at
  that cell was 250 mnats, and the new token is the oracle greedy, so the
  first divergence is a band-internal near-tie re-roll, not a forward
  divergence. The rest of the changed cells are the cascade after it.
  Gap re-derived with the pinned recipe (scripts/qwen35-q4km-neartie-gap.sh:
  python 3.12.13, torch 2.7.1+cpu, transformers 5.8.1, dequant artifact
  sha256 946f72d34d8ac6e68429c50d88b61c55499c5c6c7fcd3197e842618f9c0f50a5):
  new pair max gap 250 mnats, 0 cells above the 500-mnat band.
  Re-gate (P150, flock mutex, taskset 32-63): SUCCESS, 147/147 assertions,
  16/16 prompts (10 strict + 6 near-tie), max gap 0.25 nats @ (4,12),
  0 forward-divergent, exit 0.
  Caveat recorded: the CPU arm is a different numerical path from the TT arm
  (92/256 cells differ overall), so "CPU != anchor" holds at the drift cell
  but is not specific to it; the band re-derivation is the load-bearing proof.
  Old-pin arm: first drift (0,0) engine=7172 anchor=279 (gap 0), a non-near-tie
  divergence on the retiring pin, not adjudicated here.
