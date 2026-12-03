ID: ISSUE-LOCAL-01M8YQDYH3VXBTFYP7Q2JH6D39
Title: kolibri11-u3: the oracle's ignore_eos capture bans EOG tokens with -inf logit bias; the engine samples them
Row: MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-03
Updated: 2026-12-03
Closed: -

## Problem

The 24-gate ignore_eos legs diverge at deep j because the pinned llama.cpp goldens were captured with llama-server ignore_eos:true, which in the pinned build adds -INFINITY logit bias for every EOG token (common.cpp:1366-1374; logit_bias_eog merged into logit_bias when ignore_eos). For Kolibri-1.1-Q4_K_M the EOG set is {127901, 127906} (tokenizer.ggml.eos_token_id = 127906). The engine mirrors vLLM ignore_eos semantics (skip the stop check, keep sampling EOG), so at near-ties the engine emits EOG tokens the oracle never can. Bitwise evidence (2026-12-03, chat_ignore_eos France, first diff j=24, campaign MODEL-TEXT-kolibri-1-1-u3-indexed-attention): oracle sampler-input logits at the j24 step rank 127906 (25.143795) over 127908 (9.524272); with the EOG bias applied the chain picked 127908 = the golden; the engine's own logits rank 127906 first and it sampled 127906 (got[24]=127906 vs golden 127908). Fix touches the shared sampling seam (mirror llama.cpp EOG-ban under ignore_eos) versus model-local scope - NEEDS_DECISION.

## Resolution

-
