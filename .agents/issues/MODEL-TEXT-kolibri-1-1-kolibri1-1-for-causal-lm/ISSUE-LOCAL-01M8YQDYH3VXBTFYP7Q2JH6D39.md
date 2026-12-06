ID: ISSUE-LOCAL-01M8YQDYH3VXBTFYP7Q2JH6D39
Title: kolibri11-u3: the oracle's ignore_eos capture bans EOG tokens with -inf logit bias; the engine samples them
Row: MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-03
Updated: 2026-12-06
Closed: 2026-12-06

## Problem

The 24-gate ignore_eos legs diverge at deep j because the pinned llama.cpp goldens were captured with llama-server ignore_eos:true, which in the pinned build adds -INFINITY logit bias for every EOG token (common.cpp:1366-1374; logit_bias_eog merged into logit_bias when ignore_eos). For Kolibri-1.1-Q4_K_M the EOG set is {127901, 127906} (tokenizer.ggml.eos_token_id = 127906). The engine mirrors vLLM ignore_eos semantics (skip the stop check, keep sampling EOG), so at near-ties the engine emits EOG tokens the oracle never can. Bitwise evidence (2026-12-03, chat_ignore_eos France, first diff j=24, campaign MODEL-TEXT-kolibri-1-1-u3-indexed-attention): oracle sampler-input logits at the j24 step rank 127906 (25.143795) over 127908 (9.524272); with the EOG bias applied the chain picked 127908 = the golden; the engine's own logits rank 127906 first and it sampled 127906 (got[24]=127906 vs golden 127908). Fix touches the shared sampling seam (mirror llama.cpp EOG-ban under ignore_eos) versus model-local scope - NEEDS_DECISION.

## Resolution

- 2026-12-06 CLOSED. Resolved tree-wide, not model-local: the developer-approved design shipped as the opt-in `VT_SAMPLING_LLAMACPP_EOG_BAN=1` knob (SAMPLE-CORE, spec sampling-eog-ban-parity on the main lineage, ISSUE-LOCAL-01M969Q1M1GK8RHDVKC6KFTMJY). The injection lands in the request's logit_bias at InputProcessor::UpdateFromGenerationConfig for every EOG id when ignore_eos is set, mirroring llama.cpp's logit_bias_eog mechanism. Upstream attribution CORRECTED: the -inf EOG ban is llama.cpp STOCK master (common/common.cpp:1364-1376), not fork-specific — the PR #32891 oracle build behaves identically to stock.
- Evidence 2026-12-06: test_kolibri11_paged_engine on row/KOLIBRI11-U3-EOG-PARITY-GATE with the knob enabled for the battery: 24/24 legs, 2787/2787 assertions, exit 0 (flock /tmp/bigmodel.lock, MemAvailable 230.8 GB pre-check, timeout-wrapped). The knob is causal: unit-level mutation (reverting the injection) reds the parity case; the binding pre-knob run on the identical chunked config was 18/24 with the misses exactly these six legs (EOG set {127901, 127906}).
-
