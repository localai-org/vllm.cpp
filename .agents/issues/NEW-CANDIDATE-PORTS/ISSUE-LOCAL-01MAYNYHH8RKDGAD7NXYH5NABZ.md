ID: ISSUE-LOCAL-01MAYNYHH8RKDGAD7NXYH5NABZ
Title: NEW-CANDIDATE-PORTS W8 (nemochonk MTP): spec the MTP draft head — Eagle projection, depth-K draft/verify, TT composition
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-28
Updated: 2026-12-28
Closed: -

## Problem

The NemoChonk MTP head is a standing Owed item (.agents/specs/nemochonk-nano-tt-w1.md ## Owed, carried through W5/W6/W7): the reader skip-accounts its 2,081 checkpoint tensors (kMtpExpert 2,048 + kMtpOther 33) and refuses the draft path, so the pinned NemoChonk-Nano-95B-A7B-Preview artifact serves no speculative decoding. This wave delivers the committed spec only: the draft architecture read from the mistral5-vllm-fork oracle at 16916ca8 (Eagle concat projection [3072,6144]->[3072], megatron norm_e/norm_h, one fused-add-residual SparseMQA+latent-MoE decoder layer with its own DSA indexer, shared target embed/lm_head, final norm), the census verification that reconciles the fork against the checkpoint header scan (evidence .agents/evidence/nemochonk-tt-w8-mtp-census-20261228/), the depth-K propose/verify mechanics (n_predict=1 single shared module repeated; acceptance via the in-tree RejectionSampler accept-iff-equal under greedy), the TT composition (kMatmulBT/kLayerNorm/the W7 DSA stack/the W5-W6 MoE stack; new: the draft paged KV group, greedy draft sampling, and the target GDP state copy/rollback at depth, which has no in-tree equivalent), and the token-exact gate shape vs the CPU arm through ModelRegistry::Forward. No product code, no tests, no device work in this change; implementation follows as W8 after W7 stage 1 lands on origin/main.

## Resolution

-
