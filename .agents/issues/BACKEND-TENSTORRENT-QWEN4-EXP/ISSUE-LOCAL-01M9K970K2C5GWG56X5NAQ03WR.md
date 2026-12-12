ID: ISSUE-LOCAL-01M9K970K2C5GWG56X5NAQ03WR
Title: W6: the Qwen4 TT full forward's result depends on the per-tap synchronization of VT_Q4EXP_LAYER_FP (0.125648 plain vs 0.118368 armed), deterministically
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

On the UD-IQ1_S full 40-layer forward (T=36, keep-quant ON, P150), the plain execution reports logits rel_rms 0.125648 / max|CPU-TT| 1.32248 / TT top-1 margin 0.592995, bit-identical over two runs. With the existing VT_Q4EXP_LAYER_FP tap instrument armed (it drains the queue at every tap) the same case reports 0.118368 / 1.4087 / margin 0.677734, bit-identical over three runs. Both executions are deterministic, so this is an order-dependence in the TT path rather than run-to-run noise: the instrument's per-tap Copy+Synchronize changes what the TT arm computes, and it cannot change the CPU arm (host memcpy). The W6 per-layer attribution in .agents/specs/tenstorrent-qwen4-exp.md was therefore gathered from a serialized execution, and any gate whose number moves with a debug instrument's synchronization is not measuring one execution. Not investigated further in this change: the two candidate mechanisms are a host/device write-read ordering on a buffer the device reads asynchronously (the QSA paged K/V cache is host memory on both arms) and a keep-quant shadow whose lifetime depends on the drain. Evidence: /tmp/q4-det-1.log and /tmp/q4-det-2.log (plain), /tmp/q4-fpdet-1.log and /tmp/q4-fpdet-2.log (armed). A SECOND instance of the same class, without any instrument: the greedy-chain case reads 31/36 with the last position's rel_rms exactly 0.125648 and disagreements at 1,7,25,30,34 when it is the only case in its process, and 31/36 with the last position's rel_rms 0.389663 and disagreements at 1,7,11,20,34 when it runs fourth in the same binary after the loader, the full forward and the memory-peak forward. The CPU chain is byte-identical between the two runs, so the TT arm's output depends on what ran before it in the process. Evidence: /tmp/q4-chain2.log (alone) vs /tmp/q4-w6-final.log (in suite).

## Resolution

-
