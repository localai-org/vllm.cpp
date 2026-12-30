ID: ISSUE-LOCAL-01MAYNYHH8RKDGAD7NXYH5NABZ
Title: NEW-CANDIDATE-PORTS W8 (nemochonk MTP): spec the MTP draft head — Eagle projection, depth-K draft/verify, TT composition
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-28
Updated: 2026-12-30
Closed: 2026-12-30

## Problem

The NemoChonk MTP head is a standing Owed item (.agents/specs/nemochonk-nano-tt-w1.md ## Owed, carried through W5/W6/W7): the reader skip-accounts its 2,081 checkpoint tensors (kMtpExpert 2,048 + kMtpOther 33) and refuses the draft path, so the pinned NemoChonk-Nano-95B-A7B-Preview artifact serves no speculative decoding. This wave delivers the committed spec only: the draft architecture read from the mistral5-vllm-fork oracle at 16916ca8 (Eagle concat projection [3072,6144]->[3072], megatron norm_e/norm_h, one fused-add-residual SparseMQA+latent-MoE decoder layer with its own DSA indexer, shared target embed/lm_head, final norm), the census verification that reconciles the fork against the checkpoint header scan (evidence .agents/evidence/nemochonk-tt-w8-mtp-census-20261228/), the depth-K propose/verify mechanics (n_predict=1 single shared module repeated; acceptance via the in-tree RejectionSampler accept-iff-equal under greedy), the TT composition (kMatmulBT/kLayerNorm/the W7 DSA stack/the W5-W6 MoE stack; new: the draft paged KV group, greedy draft sampling, and the target GDP state copy/rollback at depth, which has no in-tree equivalent), and the token-exact gate shape vs the CPU arm through ModelRegistry::Forward. No product code, no tests, no device work in this change; implementation follows as W8 after W7 stage 1 lands on origin/main.

## Resolution

-

- 2026-12-28 (the spec, this issue's own scope): the committed spec
  (.agents/specs/nemochonk-nano-tt-w8-mtp.md, HEAD af6e719ac on the wave
  branch) plus the census verification evidence; no product code.
- 2026-12-30 (IMPLEMENTATION, CPU-only lane — the wave branch
  row/NEW-CANDIDATE-PORTS-nemochonk-mtp-spec): the draft head lands on both
  arms. Config: the mtp group parses norm_strategy/shortcut_moe and refuses
  dspark / index_share_for_mtp_iteration / mtp.dsa.sharing / the dense
  ClampedReLU2 draft arm / n_layers 0 / depth 0 by name (the fork's own
  checks, configs/mistral.py:849-963). Reader: the W8 un-skip — the 33
  kMtpOther tensors load through the dense arms (the F32 qscale sidecars
  through the W7 carrier), the 2,048 kMtpExpert tensors ride the W6
  eager/deferred split with `load_mtp_experts`, and the skip buckets move by
  exactly the un-skipped names (zero-unaccounted holds both polarities).
  Draft model (nemochonk_mtp.h/.cpp): the Eagle per-row concat projection,
  megatron/eagle norm polarity, the ONE fused-add-residual SparseMQA+latent-
  MoE layer over the draft's OWN KV + index-key caches (qkv and indexer on
  the SAME normed stream — the one-stream polarity the fork's
  `self_attn(normed_attn)` gives), the final fused norm, the shared
  target lm_head, the greedy depth-K propose through the contract's own
  prepare_prefill_inputs / prepare_decode_inputs / update_draft_inputs
  (depth a parameter), and the verify through v1::RejectionSampler. The GDP
  state brick (nemochonk_forward.h): NemoChonkGdpStateShape (conv_len =
  kernel-1+num_spec, gdp.py:955-964), NemoChonkGdpStateStep (token-exact vs
  the batch forward, 9-token bit-exact), NemoChonkGdpStateCopy
  (gated_delta_net_state_copy_func), NemoChonkGdpStateRollback (the
  num_spec-capacity bound). Registry: AttachNemoChonkMtpDraft (the qwen3_5
  AttachMtp shape) + NemoChonkMtpDecode (every target forward rides
  ModelRegistry::Forward; the hidden tap rides ModelForwardInput's
  SPEC-MTP I5d-pre carrier, now also filled by the NemoChonk host forward).
  TT: the trunk's MoE block extracted verbatim into MoeTT and the draft
  forward composed of the existing TT ops (ForwardNemoChonkMtpTT), gated
  token-exact on the W7 host rig at 6.0e-8 (after extending the rig with
  the kAdd/kMulScalar/kClampSquareRelu/kSigmoidBiasTopK providers the rig
  lacked — the real TT kernels were answering for kAdd before, bf16-rounding
  under the rig). Gates, all green on this lane: test_nemochonk 330|330,
  test_nemochonk_forward 60,639 (the W8 cases: the double gate at kF32
  6.5e-8 / kBF16 2.05e-3, the ledger movement both polarities, the GDP
  brick token-exact + rollback bound, propose/verify at K=1/K=3 vs an
  independent accept walk, the paged==dense anchor, the registry
  reachability), test_nemochonk_tt 101|101, test_model_registry 1299|1299,
  realckpt case 1 77|77. The MTP token gate: accepted tokens IDENTICAL at
  depth 0/1/3; the acceptance rig (constant-argmax target, zero draft —
  named as a rig in the test) accepts at full depth, so target forwards
  base 12 / k1 7 / k3 4 for 12 tokens and wall-clock base 1.71ms vs k3
  1.10ms (1.56x; k1 1.97ms recorded honestly — the draft prefill is not
  amortized at depth 1 on this tiny fixture). Owed forward: the engine
  serve half (the runner spec loop over paged KV + the GDN state slots),
  the device card-window gates, the dense ClampedReLU2 draft arm, the
  on-device draft-sample argmax, the Eagle TP half-sharding, the
  real-weights acceptance-rate anchor.
