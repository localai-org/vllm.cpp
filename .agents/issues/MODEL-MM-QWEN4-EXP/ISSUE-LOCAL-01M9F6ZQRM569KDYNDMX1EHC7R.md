ID: ISSUE-LOCAL-01M9F6ZQRM569KDYNDMX1EHC7R
Title: MODEL-MM-QWEN4-EXP: the llama-cpp-qwen4exp oracle pin cannot load the local Qwen4 artifacts; re-pin and run the owed CPU token gate
Row: MODEL-MM-QWEN4-EXP
State: CLOSED
Kind: gap
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-10
Updated: 2026-12-10
Closed: 2026-12-10

## Problem

The oracle record pinned 035e22731a7fd70b9854b3a2d64ec68e9b1a45d3 (llama.cpp PR #27742), which cannot load any complete local Qwen4 artifact: the GGUF declares tokenizer.ggml.pre = qwen4 (that pin knows only qwen35 and throws "unknown pre-tokenizer type: 'qwen4'") and stores the fused blk.0.hc_attn_down_inject.weight (that pin wants the separate hc_attn_down.weight). The Qwen4-EXP CPU token gate was therefore owed with no loadable llama.cpp denominator.

## Resolution

Re-pinned the llama-cpp-qwen4exp oracle to 8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b (2026-12-09, local object DB only; it contains the merged qwen4 support from 74e7f4465). At the new pin the APEX I-Quality GGUF loads and generates coherent greedy tokens on CPU, the three-prompt tokenizer gate matches vllm.cpp EXACTLY, and the 32-token greedy generation gate is NOT token-exact: the first divergence is at generated token 6, 12 and 14 for p1, p2 and p3, and all three are near-ties (0.536, 0.152 and 0.171 nats from the oracle argmax). Evidence: docs/bench-evidence/oracle-llamacpp-qwen4exp-8e821c7-20261209.md and docs/bench-evidence/qwen4exp-cpu-token-gate-20261209.md.
