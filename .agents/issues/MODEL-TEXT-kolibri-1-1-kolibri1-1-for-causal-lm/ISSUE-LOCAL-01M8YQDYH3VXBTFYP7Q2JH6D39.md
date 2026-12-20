ID: ISSUE-LOCAL-01M8YQDYH3VXBTFYP7Q2JH6D39
Title: kolibri11-u3: the oracle's ignore_eos capture bans EOG tokens with -inf logit bias; the engine samples them
Row: MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-03
Updated: 2026-12-03
Closed: 2026-12-20

## Problem

The 24-gate ignore_eos legs diverge at deep j because the pinned llama.cpp goldens were captured with llama-server ignore_eos:true, which in the pinned build adds -INFINITY logit bias for every EOG token (common.cpp:1366-1374; logit_bias_eog merged into logit_bias when ignore_eos). For Kolibri-1.1-Q4_K_M the EOG set is {127901, 127906} (tokenizer.ggml.eos_token_id = 127906). The engine mirrors vLLM ignore_eos semantics (skip the stop check, keep sampling EOG), so at near-ties the engine emits EOG tokens the oracle never can. Bitwise evidence (2026-12-03, chat_ignore_eos France, first diff j=24, campaign MODEL-TEXT-kolibri-1-1-u3-indexed-attention): oracle sampler-input logits at the j24 step rank 127906 (25.143795) over 127908 (9.524272); with the EOG bias applied the chain picked 127908 = the golden; the engine's own logits rank 127906 first and it sampled 127906 (got[24]=127906 vs golden 127908). Fix touches the shared sampling seam (mirror llama.cpp EOG-ban under ignore_eos) versus model-local scope - NEEDS_DECISION.

## Resolution

- 2026-12-20: the tree falsifies this issue's premise. The EOG parity knob
  and its outcome landed via the KOLIBRI11-U3-EOG-PARITY-GATE work (feat
  c06fd5600, outcome records 489b78417 moving kolibri 18/24 to 24/24 greedy);
  the engine-matrix SPEC-BPE-QUADRATIC-MERGE row is DONE on main
  (.agents/specs/kolibri-1-1-u3-indexed-attention.md:79-102,
  engine-matrix.md:289), and the evidence set is committed under
  .agents/evidence/kolibri11-u3-20261125/ (11 ignore_eos references). The
  2026-12-20 recovery audit found the row/...-EOG-PARITY-GATE branch had ZERO
  branch-unique files against main; the branch is deleted. The issue closes
  as satisfied-by-the-tree.
