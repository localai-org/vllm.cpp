ID: ISSUE-LOCAL-01M9K9WG2XF91GZ7XKNTYDXV9H
Title: W5 layer gate: the shared-expert gate GEMM at T=36 reads rel_rms 0.174544 against a 0.05 band (T=8 still 0.019917), red at HEAD
Row: BACKEND-TENSTORRENT-QWEN4-EXP
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-11
Updated: 2026-12-11
Closed: -

## Problem

tests/vllm/models/test_qwen4_exp_tt_w5_layer.cpp 'the shared-expert gate GEMM at T < 32 and T >= 32' is red on the P150 for T=36: rel_rms 0.174544, max|CPU-TT| 0.780051 on max|CPU| 4.12963, against the case's band rel_rms <= 0.05 / diff <= 0.5. T=8 reads 0.019917 / 0.0695831, bit-identical to the value the spec recorded. The spec's W6 Outcome and the shared TT matmul section recorded both rows green (0.0199 at T=8, 0.0152 at T=36). Measured 2026-12-11 on this change AND on its parent commit (stash, rebuild, same binary filter): both read 0.174544, so the mismatch predates this change and is not a regression. not([0.0152 -> 0.174544]) is a factor 11.5 on one row while T=8 reproduced exactly, which is the signature of a discrete greedy/expert-routing flip in the one-layer model rather than a smooth kernel regression -- the same class the W5b outcome recorded for T=4 (0.0836 against 0.0040-0.0064 at its neighbours). The row needs either the routed expert set compared between the arms at T=36 or the case's band re-adjudicated with that evidence; it is not re-adjudicated here because no cause is shown.

## Resolution

-
