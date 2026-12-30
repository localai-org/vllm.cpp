# NemoChonk on TT W8: the MTP draft head (Eagle projection, depth-K draft/verify, TT composition)

## Scope

The NemoChonk MTP (multi-token prediction) Owed item — named in
[nemochonk-nano-tt-w1.md](nemochonk-nano-tt-w1.md) `## Owed` and carried
unchanged through W5/W6/W7. One wave, later than DSA/W7, scoped here so an
implementer can claim it cleanly:

- The draft head's architecture: what layers and weights exist in the
  checkpoint (the census, below — DONE), how the fork's
  `MistralLarge5MTP` maps onto them, and what vllm.cpp must load.
- The draft-accept/reject mechanics: how many tokens per step (depth K from
  the speculative config; the checkpoint's nominal depth is 3), the propose
  loop (one draft prefill + K-1 decode steps), and the acceptance rule
  (vLLM `method="mtp"` rejection sampling; accept-iff-equal under greedy).
- The TT composition: which existing TT ops serve the draft forward and what
  is genuinely new (the Eagle input projection, the draft's own paged KV
  layer, greedy draft sampling, and the target-side GDP state copy/rollback
  at depth).
- The gate shape: token-exact against the CPU arm through
  `ModelRegistry::Forward`, first on a synthetic config, then the real
  checkpoint's load-through census; the device window is stage 2.

Out of scope, refused by name until their own waves: DSpark
(`mtp.dspark` is null on the pinned artifact; the fork refuses a `dspark`
block for the sequential path, `configs/mistral.py:851-856`), the dense
`ClampedReLU2` draft arm (`mtp.is_moe` is true on this checkpoint; the fork
implements it, `mtp.py:183-190`, and vllm.cpp refuses it with a message that
names it), `index_share_for_mtp_iteration` (refused upstream,
`configs/mistral.py:643`), the FP8-indexer and FP8-KV arms (W7 `## Owed` —
this wave composes whatever state W7 leaves), MXFP4 keep-quant, the vision
tower, and the GGUF/EXL3/NVFP4 arms.

## Upstream chain

The fork is Mistral's own vLLM implementation of the NemoChonk (Mistral Large
5) MTP head, oracle id `mistral5-vllm-fork`, read at head `16916ca8`
("NEMOCHONK!!"). Every cite below was read this session at that head.

- `vllm/models/mistral/mistral_large5/nvidia/mtp.py` — the whole head:
  - `:104-117` `MistralLarge5MTPInputProjection`: concat
    `(inputs_embeds, hidden_states)` -> one `RowParallelLinear` `[H, 2H] ->
    H`, bias-free; `:82-101` `_shard_eagle_inputs` shards the concat HALVES
    across TP.
  - `:120-192` `MistralLarge5MTPDecoderLayer`: fused-add-residual
    `input_layernorm`/`post_attention_layernorm`, then
    `MistralSparseMQAAttention` with `has_indexer=True` and a SHARED
    `topk_indices_buffer`, then `MistralLatentMoE`
    (`uses_wide_residual=False`, optional shortcut) or
    `ClampedReLU2FeedForward`. `:167-192` is the forward; the FIRST call
    passes `residual=None` (a one-layer head starts a fresh residual).
  - `:195-297` `MistralLarge5MTPModel`: target-shared `embed_tokens`
    placeholder; `:226-234` `norm_e`/`norm_h` ONLY when
    `mtp_norm_strategy == "megatron"` (else "eagle": no norms);
    `:235-243` `eagle_linear`; `:245-250` the indexer top-k buffer sized
    from the TARGET's `max_num_batched_tokens`; `:252-266` the layers keyed
    `str(layer_offset + i)` with `layer_offset = target total layers`;
    `:267` final RMSNorm. `:273-297` the forward: norm (megatron) ->
    eagle projection -> the layers -> final norm. Positions are DELETED —
    the head carries no positional state of its own.
  - `:300-438` `MistralLarge5MTP`: asserts a speculative config and a draft
    model config (`:313-317`); sizes the draft's SparseMQA workspaces from
    the TARGET's `max_model_len` (`:323-325`); builds the draft quant
    config and excludes draft latent projections without FP8 scales
    (`:327-336`); an unquantized `lm_head` placeholder plus a
    `LogitsProcessor` with `soft_cap = softmax_tanh_gating`
    (`:365-370`; the pinned params.json value is None -> no cap);
    `:405-417` the packed mapper (`wq/wk/wv -> qkv_proj`,
    `indexer.wk + weights_proj -> wk_weights_proj`); `:419-438`
    `load_weights` filters `^mtp` names, remaps `mtp_layers.N.rest ->
    layers.{offset+N}.rest` (`:52-79`), and returns
    `model.embed_tokens.weight` + `lm_head.weight` as SHARED — the target's
    `load_eagle_model` installs them.
- `vllm/transformers_utils/configs/mistral.py:849-963`
  `get_mistral_large_5_mtp_config`: refuses a missing/non-sequential `mtp`
  block; validates `norm_strategy in {eagle, megatron}` (`:857-861`);
  `:888-893` sets `n_predict = 1` with the load-bearing comment — a single
  shared sequential MTP module REPEATED `num_speculative_tokens` times, not
  one module per depth slot; `:866` `mtp_depth = depth`; inherits
  hidden/vocab/expert config from the target and DELETES the trunk hybrid
  fields (`:870-882`); `:894` `layer_types = ["full_attention"] * n_layers`;
  `:897` `ffn_layer_types` moe|dense from `is_moe`; `:898`
  `num_residual_streams = 1`; `:899` `latent_moe_shortcut` from
  `shortcut_moe`; `:917-943` re-publishes the `dsa` sub-block as the draft's
  indexer fields with `index_kv_dtype = "fp8"` when `fp8_indexer` and
  `index_topk_pattern = ["F"] * n_layers`.
- `:639-645` the params.json loader pops `mtp` into `mtp_config` and refuses
  `index_share_for_mtp_iteration`.
- `vllm/config/speculative.py:106` — `mistral_large5_mtp` is in
  `MTPModelTypes`; `:1553-1557` normalizes the method to plain `"mtp"`, so
  the draft rides vLLM's STANDARD Eagle/rejection-sampling speculative path
  (no ML5-specific proposer).
- `vllm/model_executor/models/registry.py:184-186` registers
  `MistralLarge5MTP`.
- `vllm/models/mistral/mistral_large5/nvidia/model.py:847-860` — the
  TARGET-side cost of depth: the GDP (GDN) state shape factors
  `num_speculative_tokens` in and the state copy funcs are
  `gated_delta_net_state_copy_func()` — speculative decode on this
  architecture must copy/roll back linear-attention state, not only paged KV.

### The census verification (the wave's first work item — DONE, CPU-only, 2026-12-28)

Read-only safetensors header scan of the pinned checkpoint's `^mtp` tensors,
same method as the W7 census; full listing and method in
[`.agents/evidence/nemochonk-tt-w8-mtp-census-20261228/`](../evidence/nemochonk-tt-w8-mtp-census-20261228/NOTES.md).
Facts the spec below is built on:

- 2,081 MTP tensors, reconciling exactly with the W7 ledger's refusal
  buckets: `kMtpExpert` 2,048 (512 experts x 4, the same packed-FP8
  latent-expert shapes a trunk MoE block carries) + `kMtpOther` 33.
- The 33: `mtp_linear.weight` BF16 [3072, 6144] + F32 qscale [3072, 192]
  (the Eagle projection `[H, 2H]`, at TOP level); `mtp_norm_e`/`mtp_norm_h`
  (megatron, matching params.json); `mtp_norm` (final);
  `mtp_layers.0.attention.{wq,wk,wv,wo}` + 4 qscale sidecars (the MQA
  consumer, shape-identical to a trunk DSA sublayer's); the draft's OWN
  indexer, 8 tensors shape-identical to a trunk DSA sublayer's;
  `attention_norm` + `ffn_norm`; the full latent-MoE inventory (gate,
  router_biases, 3 routed-latent, 4 shared-expert, `shortcut_moe_pre_norm`).
- NOT present: `embed_tokens`/`lm_head` (shared with the target, as the fork
  documents), any `*_connection` wide-residual tensor, any GDP mixer tensor.
  The draft layer is a fused-add-residual SparseMQA + latent-MoE block — a
  W7 DSA sublayer shape joined to a W5 MoE inventory, minus the mixer and
  the wide residual.
- params.json `mtp`: `n_layers` 1, `depth` 3, `norm_strategy` "megatron",
  `is_moe` true, `shortcut_moe` true, `dsa` {topk 2048, n_heads 4,
  head_dim 128, fp8_indexer true, norm_eps 1e-06, sharing null,
  fp8_kv_cache false}, `dspark` null — byte-identical to
  `tests/fixtures/nemochonk/params.json`.
- The fork reads exactly what the checkpoint carries. No tensor lacks a
  reader and no fork-read tensor is absent; the reconciliation table lives in
  the evidence NOTES. The STOP CONDITIONS below do not fire.

## Our baseline

At base `6484a6257` (origin/main tip): the NemoChonk CPU forward serves GDP
mixers and dense FFNs (W4), the real-checkpoint reader loads the trunk with
MTP+vision skipped-and-counted (`nemochonk_weights.cpp:219-229`, the
`kMtpExpert`/`kMtpOther` census classes at `nemochonk_census.cpp:152-156`),
and the TT forward carries the GDP + dense composition
(`nemochonk_tt_forward.cpp`). The CPU spec-decode stack EXISTS and is the
shape to reuse, not re-derive: `RejectionSampler`
(`src/capi/spec_acceptance.h` publishes the per-depth counters, ABI v25),
the generic k-depth greedy MTP propose
(`include/vllm/v1/worker/gpu/spec_decode/mtp/speculator.h`, SPEC-MTP-K-GT-1:
one draft prefill reusing the verify step's attention metadata + K-1
single-token decode steps over the draft's OWN paged KV layer), the
model-agnostic standalone proposer (`draft_model_proposer.h`,
SPEC-DRAFT-MODEL W1), and the dflash2/dspark speculators. What does NOT
exist: any NemoChonk draft model, any spec-decode path wired to a TT queue,
and ANY GDN/GDP state-copy machinery (the grep is empty at this base) — the
one genuinely new state surface the fork's `model.py:847-860` tells us depth
requires.

## Port map

1. `nemochonk_config.cpp`: parse the `mtp` group with the fork's rules —
   refuse a missing block on a `mistral_large5` checkpoint, validate
   `norm_strategy in {eagle, megatron}`, refuse `dspark` and
   `index_share_for_mtp_iteration` by name, read `n_layers`/`depth`/
   `is_moe`/`shortcut_moe`/`dsa` (topk, n_heads, head_dim, norm_eps,
   fp8_indexer, fp8_kv_cache). Refuse every field the fork validates that a
   future checkpoint could set to an unsupported value.
2. `nemochonk_weights.cpp` + `nemochonk_census.cpp`: the MTP un-skip. The
   33 `kMtpOther` tensors load through the existing dense arms — BF16
   decode-by-own-dtype for the weights, the F32 qscale sidecars through the
   same carrier W7's DSA un-skip uses; the 2,048 expert tensors join the
   deferred FP8 bucket the W6 mechanism already carries (they are the same
   U8 shapes a trunk MoE block stores). The census invariant
   (`loaded + Deferred() + Skipped() == tensor count`) holds; the skip
   buckets move by exactly the un-skipped names. `embed_tokens`/`lm_head`
   are REFERENCES to the target's loaded weights — nothing to read.
3. `nemochonk_mtp.h/.cpp` (NEW files — mirror the vLLM file structure): the
   draft model — `NemoChonkMtpWeights` (projection, norms, the one decoder
   layer, keyed by `layer_offset`), the Eagle input projection
   (concat -> one `[H, 2H] -> H` matmul; on a single device the concat is a
   plain operand concat, with the fork's TP half-sharding recorded as a
   named not-implemented), megatron vs eagle norm polarity, and a forward
   that composes the CPU arm's existing DSA mixer (`nemochonk_forward.cpp`'s
   W7 composition) and latent-MoE FFN (W5) — the draft layer IS those two
   stages with a fused-add-residual norm pair and no mixer.
4. The propose/verify loop: reuse `spec_decode/mtp/speculator.h`'s contract
   (draft prefill reusing the verify metadata; K-1 decode steps; depth is a
   PARAMETER the caller owns). The NemoChonk-specific pieces: the draft's
   own paged KV layer (MQA, 1 KV head, head_dim 256) as a second cache group
   beside the draft layer; the greedy draft sample (argmax — the fork's
   logits path is a plain argmax under greedy; the soft-cap is None here);
   and the target-side GDP state copy/rollback per acceptance depth
   (upstream `model.py:847-860` — the state shape already factors
   `num_speculative_tokens`; the copy func is
   `gated_delta_net_state_copy_func`). That state machinery is a brick of
   its own, CPU-first, before any TT composition touches it.
5. `nemochonk_tt_forward.cpp`: the TT draft composition. Served by EXISTING
   TT ops: `kMatmulBT` (the Eagle projection, wq/wk/wv/wo, the shared
   experts, the routed-latent projections), `kLayerNorm`/`kRmsNorm`
   (norm_e/norm_h, the two residual norms, final norm, routed_expert_norm,
   shortcut pre-norm), the W7 DSA stack (`kDsaIndexerLogits` and
   `kDsaTopkSelect` at whatever stage W7 leaves them — host-staged by
   default, named as such), the W6 deferred-expert MoE over
   `kMoeRouterTopK`/`kSigmoidBiasTopK` + `MatmulBTQuantGrouped`, and the
   `kPagedAttention` cache path for the MQA consumer. NOT on this path:
   `kGdpDeltaRule` (no mixer in the draft layer) and `kClampSquareRelu`
   (the dense FFN arm — the fork implements it, this checkpoint does not
   use it; refuse by name). New TT-adjacent work, none of it a new OpId:
   the draft cache group's slot mapping at depth, and the draft-sample
   argmax (host first, named; on-device is an Owed tightening).
6. Records: `docs/USAGE.md` + `docs/FEATURES.md` rows change when the
   refusal narrows, in the same change; the census evidence dir ships with
   this spec; the issue chain closes with the landing PR.

## Tests to port

Upstream's own NemoChonk spec-decode test is a Blackwell e2e
(`tests/models/mistral/test_mistral_large5.py`), not runnable here; the
portable surface is the draft model + the propose/verify loop. Oracle: the
naive-double reference pattern (W2) for the new numerics, the fork formulas
for each op, and the CPU arm as the denominator for the TT arm.

| Case | Test | Oracle |
|---|---|---|
| 1 | config: the `mtp` group parses; dspark / eagle-vs-megatron / missing-block / `index_share_for_mtp_iteration` refusals fire by name | the fork's checks (`configs/mistral.py:851-866`) |
| 2 | weights: the 33+2,048 un-skip through the reader on a synthetic config; census buckets move exactly; shared embed/lm_head assert | this spec's committed scan |
| 3 | the Eagle projection: concat(norm_e(e), norm_h(h)) -> `[H,2H]->H`, megatron vs eagle polarity | naive-double, `mtp.py:107-117,226-243` |
| 4 | the draft layer: one decoder step == the CPU DSA mixer + latent-MoE composition with fused-add residual, first-call `residual=None` | the existing CPU arm stages + naive-double |
| 5 | propose/verify at K=1 and K=3: accept-iff-equal prefix, per-depth counters, draft KV slot mapping, GDP state rollback/commit | `RejectionSampler` + the speculator contract (`speculator.h`) |
| 6 | reachability: a synthetic `*`-pattern + MTP config through `ModelRegistry::Forward` drafts and verifies end to end on the CPU queue; the TT queue's refusal state matches its staged contract | the CPU arm (the W4/W7 harness shape) |
| 7 | the real-checkpoint load-through: the 2,081 names load, the census reconciles to zero-unaccounted, the greedy loop emits tokens | the pinned checkpoint (case 1 of the W5/W7 pattern) |

## Gates

- Stage 1 (CPU, no device): cases 1-7. The token-exact gate is the
  synthetic-config draft/verify loop through `ModelRegistry::Forward`
  (case 6) — greedy, so the acceptance rule is deterministic and the
  token-exact standard applies without a waiver.
- Stage 2 (device window, inside a lease): the TT draft forward vs the CPU
  arm on the identical workload — token-exact greedy at K=1 and K=3, the
  real checkpoint, `vllm_spec_acceptance` counters compared against the CPU
  run. Throughput/latency axes are recorded but this wave's floor is the
  correctness gate; a speed claim waits for a dedicated benchmark row.
- Every gate result is one of: satisfied, narrowly waived, pending a named
  external authority, or failing.

## Checkpoint pin

Unchanged from W5/W6/W7: `/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview`
(rev `9cd610c3f4de49ebdaed5ca745acee74757713d6`), 60,861 tensors / 4 shards.
The MTP census scan of THIS pin is committed with this spec. The weights
documentation duty (`AGENTS.md` §Shared seams) is discharged in the landing
change's `docs/USAGE.md` row, grouped by arm, with the quantized artifact's
sha256 and the refused arms named beside it.

## Dependencies

- W6 (deferred expert streaming, PR #3656) merges first, then W7 (DSA) —
  the draft layer IS a DSA sublayer shape plus a W5/W6 MoE inventory. This
  spec's base moves with those merges and the entry-state cites are
  re-verified then. W8 does not start implementation before W7's stage 1 is
  on `origin/main`.
- The in-tree CPU spec-decode bricks (`RejectionSampler`, the MTP
  speculator contract, the acceptance C ABI) — landed, no new dependency.
- The pinned checkpoint for cases 2/7 and the stage-2 gates; the pinned
  TT-Metal install for stage 2 only.
- NO download beyond the pinned artifact, NO new hardware authorization.
  The device window consumes an existing fleet device under the standing
  lease/ritual rules.

## Work breakdown

1. Census evidence (DONE — committed with this spec).
2. Config parse + refusals (case 1).
3. The reader un-skip + census movement (case 2).
4. The draft model on the CPU arm + the Eagle projection + the layer
   composition gates (cases 3-4).
5. The propose/verify loop: the GDP state copy/rollback brick first
   (CPU-first), then the depth loop against `RejectionSampler` (case 5).
6. Reachability + real-checkpoint load-through (cases 6-7); the CPU refusal
   lift.
7. The TT draft composition with its named host-staged stages; stage-2
   device gates in a card window.
8. Records: spec `## Evidence`/`## Now` at each stage; the issue's
   resolution; USAGE/FEATURES rows; index refresh.

## Risks / decisions

- **The GDP state copy/rollback is the largest new surface.** Upstream makes
  depth a first-class parameter of the linear-attention state shape
  (`model.py:847-860`) and copies states per acceptance depth; vllm.cpp has
  no GDN state machinery at all at this base. Work breakdown item 5
  sequences it as its own CPU-first brick so the depth loop and the TT
  composition do not grow around a hole.
- **Draft KV accounting at depth**: the draft's own paged KV layer must be
  written at draft positions and rewound to the accepted prefix; the
  upstream shape (reuse the verify metadata for the prefill step) is the
  contract to port, not a redesign.
- **Depth is the caller's decision, not the checkpoint's.** The pinned
  `depth: 3` is the nominal value; `n_predict = 1` means one shared module
  repeated, and `speculator.h` already takes depth as a parameter. The
  gates pin K=1 and K=3; no scheduler policy is implemented in this wave.
- **Single-device assumption**: the fork TP-shards the Eagle concat halves
  (`_shard_eagle_inputs`); vllm.cpp's TT path is single-device today. The
  sharding is recorded as named not-implemented; a multi-device wave owns
  it.
- **The FP8 arms the draft inherits** (`fp8_indexer` true; qscale sidecars
  on every projection) ride W7's Owed FP8-indexer arm and the existing F32
  qscale carrier. If W7 lands them host-staged, the draft composes the same
  stages and names them; nothing here re-opens W7's numerics decisions.

## Stop conditions

- The fork's MTP implementation is materially different from the checkpoint
  census. VERIFIED NOT FIRING (2026-12-28): every fork-read field is
  present with the expected value; the reconciliation table is in the
  evidence NOTES. A future pin advance that moves the fork's MTP head
  re-opens this section, not the whole spec.
- No MTP block exists in the checkpoint (the Owed item would be wrong).
  VERIFIED NOT FIRING: 2,081 tensors present and class-accounted.
- W7 stage 1 is not on `origin/main` when implementation is claimed: the
  implementer reports back instead of stacking on a branch.

## Substrate pin

TT-Metal: the pinned install the W7 spec records (`## Substrate pin`).
vLLM pin: `.agents/upstream-sync.md` is unaffected by this wave; the fork
oracle stays pinned at `16916ca8` in the oracle registry
(`mistral5-vllm-fork`).

## Git integration

One pull request carrying this spec, the tests and the implementation (the
repository default; no `developer-preferences.md` exists in this clone).

## Owed

- The end-to-end fork-parity anchor for the spec-decode loop on real
  weights (the fork's own serving run as the behavior denominator for
  acceptance statistics, not just the in-tree CPU arm) — the same shape W7
  owes for DSA numerics.
- The dense `ClampedReLU2` draft arm (`is_moe = false` checkpoints): the
  fork implements it (`mtp.py:183-190`); vllm.cpp refuses it by name until
  a checkpoint that needs it is pinned.
- The on-device draft-sample argmax (replacing the named host-staged
  default) and the device DSA indexer arm as W7 already owes it.
- The Eagle projection's TP half-sharding (`_shard_eagle_inputs`) for a
  multi-device future.
- Unchanged from earlier waves: the engine serve half (the loader-wiring
  issue the W1 CPU spec owns), the vision tower, MXFP4 keep-quant, the
  GGUF/EXL3/NVFP4/FP8 weight arms, the Tekken retention remainder.

## Evidence

The census verification (2026-12-28, CPU-only, read-only):
[`.agents/evidence/nemochonk-tt-w8-mtp-census-20261228/`](../evidence/nemochonk-tt-w8-mtp-census-20261228/NOTES.md)
— `scan_mtp_headers.py` (the header-scan script), `scan_mtp_headers.out`
(the full `kMtpOther` listing with dtype/shape, the expert inventory
summarized, the counts), `NOTES.md` (the method, the reconciliation against
the fork @ `16916ca8`, the stop-condition verdicts).

The implementation wave (2026-12-30, CPU-only lane, branch
`row/NEW-CANDIDATE-PORTS-nemochonk-mtp-spec` rebased on `f54dafb74`):

- Work breakdown items 2-7 landed. Config: the mtp group parses
  norm_strategy/shortcut_moe; `dspark`, `index_share_for_mtp_iteration`,
  `mtp.dsa.sharing`, the dense ClampedReLU2 draft arm and zero
  `n_layers`/`depth` refuse by name (cases 1 - `test_nemochonk` 330|330).
  Reader: the un-skip with the ledger moving by exactly the un-skipped
  names in BOTH polarities, the eager/deferred split carrying
  `load_mtp_experts` (case 2). Draft model: `nemochonk_mtp.h/.cpp` with the
  per-row Eagle concat, the one-stream DSA+latent-MoE layer over the
  draft's own KV + index-key caches, and the shared lm_head — the double
  gate measures 6.5e-8 at kF32 and 2.05e-3 at kBF16 against the
  transcription of mtp.py:276-297 (cases 3-4; a per-block concat defect was
  caught by exactly this gate and fixed). GDP brick: `NemoChonkGdpState*
  ` beside the GDP forward — shape (conv_len = kernel-1+num_spec),
  token-exact stepping (9 tokens bit-exact vs the batch forward), the
  copy-with-geometry, and the num_spec-bounded rollback (case 5a).
  Propose/verify: the host loop through prepare_prefill_inputs /
  prepare_decode_inputs / update_draft_inputs and v1::RejectionSampler,
  accept-iff-equal pinned against an independent walk, the KV rewind and
  the paged==dense anchor (case 5b). Reachability: AttachNemoChonkMtpDraft
  + NemoChonkMtpDecode through ModelRegistry::Forward, the hidden tap
  riding ModelForwardInput's I5d-pre carrier (case 6). TT: the trunk MoE
  extracted verbatim into MoeTT and ForwardNemoChonkMtpTT composed of the
  existing ops, token-exact on the W7 host rig at 6.0e-8 after extending
  the rig with the kAdd/kMulScalar/kClampSquareRelu/kSigmoidBiasTopK
  providers it lacked (the real TT kAdd kernel was answering under the rig
  and bf16-rounding — a rig gap, not an arm defect) (case 6/7 of
  test_nemochonk_tt).
- THE MTP TOKEN GATE: accepted tokens identical at depth 0/1/3; the
  acceptance rig (a constant-argmax target + a zero draft, named in the
  test) accepts at full depth — target forwards 12/7/4 per 12 tokens at
  depth 0/1/3, wall-clock 1.71ms baseline vs 1.10ms at depth 3 (1.56x);
  depth 1 is 1.97ms, recorded honestly (the draft prefill is not amortized
  at depth 1 on this tiny fixture). The trained drafter's acceptance rate
  is the real-weights anchor this spec's ## Owed carries.
- Stage-1 gate results (this lane): `test_nemochonk` 330|330;
  `test_nemochonk_forward` 60,639 (grown from 59,963); `test_nemochonk_tt`
  101|101; `test_model_registry` 1299|1299; realckpt case 1 77|77. Stage 2
  (the device card window) is untouched by this lane, per the mission.

## Now

Stage 1 (CPU, no device) LANDED on the wave branch — cases 1-7 green, the
MTP token gate green with the rig's acceptance at full depth. Stage 2 (the
device card window: the TT draft forward vs the CPU arm on the pinned
checkpoint, `vllm_spec_acceptance` counters vs the CPU run) is QUEUED, and
the engine serve half (the runner spec loop over paged KV + the GDN state
slots, the W1 CPU spec's loader-wiring issue) stays Owed. First follow-up
step: the card-window gate list in ## Gates stage 2.
