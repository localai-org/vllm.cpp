ID: ISSUE-LOCAL-01M9K9XMJEEJ9Q0VKHQXWJ469W
Title: W6 multi-token chain: the teacher-forced greedy chain over the 36 prompt positions agrees at 31 of 36, first disagreement at position 1, while the single-token gate passes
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

test_qwen4_exp_tt_w6.cpp 'the greedy chain over every prompt position' requests the logits at all 36 prompt positions from one prefill on both arms and compares the greedy choice at each. 31 of 36 agree; the first disagreement is position 1. The five, CPU vs TT (value, margin): 1: 16 (19.6912, 0.0278) vs 17 (19.8099, 0.0042); 7: 8964 (11.464, 0.1373) vs 6165 (11.078, 0.0231); 25: 2414 (21.3643, 0.0716) vs 777 (21.4786, 0.0694); 30: 21246 (19.4951, 0.1895) vs 73766 (19.2759, 0.0945); 34: 271 (17.6557, 0.1228) vs 1921 (17.4175, 0.1695). Three are near-ties (each arm's winner is the other's runner-up within ~0.1-0.2), two are not (0.39 and 0.22 below the CPU winner). The last position's rel_rms in this run is 0.125648, exactly the single-token gate's value, so the M=36 lm_head arm is not the source. The single-token gate the W6 exit criterion rests on is therefore one bit of agreement: a generated continuation would branch at position 1. The case needs either a generated-chain gate (a decode loop with the KV cache and GDN state fed back) or a recorded decision that the arm claims only single-position agreement.

## Resolution

-
