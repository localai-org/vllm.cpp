# SPEC — `NEW-CANDIDATE-PORTS` W1 (NemoChonk / Mistral 5 Nano): CPU text-only forward

- Owning row: `NEW-CANDIDATE-PORTS` (candidate-model parent row).
- Issue: `ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1`
  (`.agents/issues/NEW-CANDIDATE-PORTS/`).
- Worktree `/tmp/nemochonk-cpu-w1`, branch
  `row/NEW-CANDIDATE-PORTS-nemochonk-w1`, base `62e866150` (`origin/main`, the
  landed W0).
- Kind: model port, CPU reference arm. The GPU / Tenstorrent arms are later
  waves and have no spec yet.

## Trigger / problem

W0 (`.agents/specs/nemochonk-nano-w0-config-and-census.md`, PR #3634) parses the
Mistral-native `params.json`, registers `NemoChonkForCausalLM`, censuses the
60,861-tensor index and refuses the forward at the boundary. Nothing in this
tree computes a NemoChonk token yet. W1 is the first wave that runs the model:
the text-only CPU forward over the W0 config struct, so the mechanisms (wide
residual, clamped squared-ReLU FFN, latent shortcut MoE, GDP mixer) are each
gateable before any GPU or real checkpoint is involved.

The real 95B checkpoint download is IN FLIGHT (coordinated with the
`burn-vllm` peer; the local path is not pinned yet). W1 therefore cannot run the
end-to-end leg on real weights, and its unit gate uses a small synthetic config.
That leg stays PENDING, never claimed.

## Upstream anchors

- **Primary reference:** the Mistral vLLM fork
  `mistral/Mistral5-NemoChonk-Preview` @
  `16916ca8d880553d3fa46e40715654c1b6d2f2c3`
  (`.agents/oracles/mistral5-vllm-fork.md`), `gateable = no` on this hardware.
  Read from the local checkout `/tmp/nemochonk-fork` at that head. Files
  mirrored:
  - `vllm/models/mistral/mistral_large5/nvidia/model.py`: the decoder block
    `MistralLarge5DecoderLayer` (`:306-685`, wide-residual write/read order at
    `:524-685`), the model forward (`:783-831`).
  - `vllm/models/mistral/mistral_large5/nvidia/wide_residual.py`: read
    `:441-444`, write `:473-484`, final readout `:433-447`, fused write formula
    `:176-202`.
  - `vllm/models/mistral/mistral_large5/nvidia/mlp.py`: `_clamped_relu2`
    `:38-56`, `ClampedReLU2FeedForward.forward` `:103-109`.
  - `vllm/models/mistral/mistral_large5/nvidia/moe.py`: routing `:154-192`,
    `sigmoid_bias_topk` `:105-151`, `clamped_relu2` `:195-199`,
    `MistralLatentMoE` `:277-381`, `forward` `:431-453`.
  - `vllm/models/mistral/mistral_large5/nvidia/gdp.py`:
    `_expand_householder_updates` `:122-147`, `gated_delta_net_prefill`
    `:160-203`, `compute_log_decay` `:672-681`, `_gates` `:930-936`,
    `MistralGDPAttention.__init__` `:687-808`, `forward` `:1526-1573`.
  - The vendored FLA the recurrence runs through:
    `vllm/third_party/flash_linear_attention/ops/fused_recurrent.py`
    (`b_q = b_q * scale` `:131`, the q/k L2 norm with `eps=1e-6` `:129-130`,
    the decay `b_h *= exp(b_g)` `:135`, the delta removal / beta scale /
    rank-1 update / read `:140-149`, default `scale = K**-0.5` `:645-646`) and
    `.../ops/l2norm.py:139-141`.
  - `vllm/model_executor/layers/layernorm.py::RMSNormGated` `:294-404` (the
    `o_norm`: `norm_before_gate=False` means `norm(x * silu(z))`).
- **Secondary shape reference:** llama.cpp PR #35028 @ `80ca635e1`
  (`llama-cpp-nemochonk`). NOT READ for this spec: that commit is not present in
  the local llama.cpp checkout, so no claim is made from it. It is text-only and
  carries no shape this wave needs that the fork does not define.

## Artifact (pinned)

- HF `mistralai/NemoChonk-Nano-95B-A7B-Preview`, repo commit
  `9cd610c3f4de49ebdaed5ca745acee74757713d6` (W0's pin). The local shards are
  NOT yet present; the download is in flight and its path is unpinned. W1 gates
  on synthetic weights only.
- `params.json` values the forward reads (from the committed W0 fixture): dim
  3072, 72 sublayers, head_dim 256, hidden_dim 12288, 16 Q heads, 1 KV head,
  vocab 262144, norm_eps 1e-5, clamp scale 16, 24 GDP qk/v heads at qk 128 /
  v 64, conv 4, 3 Householder steps, 512 experts top-10, expert hidden 4096,
  latent 768, 1 shared expert, routed scale 3.16, score-space router bias,
  max_forget 0.1, 3 residual streams.

## Scope

IN:

1. `include/vllm/model_executor/models/nemochonk_forward.h` and
   `src/vllm/model_executor/models/nemochonk_forward.cpp`: the host (CPU)
   reference forward and its independently-callable mechanisms.
2. The wide residual over the W0 `residual.num_residuals` streams: read
   `sigmoid(read_logit)`, write `2*sigmoid(write_logit)`, retention
   `1 - max_forget*sigmoid(-retention_logit)`, and the final readout.
3. The dense FFN: `w1`, `relu(scale*tanh(x/scale))^2`, `w2` (no gate).
4. The latent shortcut MoE: router (sigmoid, bias in score space, top-k,
   renormalize the UNbiased sigmoid scores, times `routed_scale`), routed experts
   `w1 -> clamped relu2 -> w2` over the latent, latent RMSNorm, up-projection, the
   full-dim shared expert, and the shortcut read of the pre-attention residual.
5. The GDP mixer: q/k/v and gate projections, causal depthwise conv (kernel 4)
   with SiLU, decay `-exp(A_log)*softplus(decay + dt_bias)`, beta `sigmoid`,
   L2-normalized q/k, `scale = qk_head_dim**-0.5`, and the gated delta rule with
   `num_householder` steps per token (decay on the first step only, q read on the
   last only). The recurrent state is `[v_heads, v_head_dim, qk_head_dim]`.
6. The output gate/norm: `RMSNormGated` with `group_size = v_head_dim`,
   `norm_before_gate = false`, SiLU, then `wo`.
7. The 8 DSA attention sublayers are REFUSED BY NAME (`VT_CHECK(false, ...)`).
8. The weight name map from the consolidated safetensors names the W0 census
   classes, and the loader for the arms the CPU forward consumes (dense bf16,
   MXFP4 experts dequantized through `DequantMxfp4ToBf16`).
9. The registry CPU path: the W0 forward refusal is replaced by a dispatch to
   `NemoChonkForward`; the DSA refusal remains inside it.
10. `tests/vllm/models/test_nemochonk_forward.cpp`, registered with
    `vllm_cpp_add_test`.

OUT (named, so they are not discovered later):

- **MTP** (the `mtp.*` config group, `mtp_layers.*` / `mtp_*` tensors) is out of
  scope and refused by name if reached.
- **The vision tower and image span** (`vision_encoder.*`,
  `vision_language_adapter.*`, `patch_merger.*`, `pre_mm_projector_norm.*`) are
  out of scope; the text-only architecture has no image input.
- **DSA attention itself** (indexer + sparse MQA consumer) is refused by name.
- GGUF k-quants, NVFP4/FP8 device arms, paged KV/decode, the GPU and
  Tenstorrent legs, the Tekken tokenizer binding, and any performance number.
- The end-to-end leg on the real 95B checkpoint is PENDING the in-flight
  download.

## Design

### Compute contract

The host forward is a reference in `std::vector<float>`, with bf16 weights
rounded on load. Upstream activations are the model dtype (bf16) and every
reduction accumulates in f32 (FLA loads bf16 to f32; RMSNormGated computes in
f32 and casts back). W1 keeps f32 accumulators and rounds activations to bf16 at
op boundaries when the configured activation dtype is bf16; the f32 arm is the
exactness reference for the unit tests. There is no `f32` model-path buffer that
upstream ships in bf16: every f32 here is an accumulator or a router/decay scalar,
which upstream itself keeps in f32 (`GateLinear(out_dtype=float32)`,
`A_log`/`dt_bias` f32, `beta` f32).

### Wide residual (mirrors `wide_residual.py:433-500`)

For streams `x[s]`, `s in [0, S)`:

- read: `mix = sum_s sigmoid(read_logit[s]) * x[s]`, then RMSNorm.
- write: `write[s] = 2*sigmoid(write_logit[s])`,
  `retention[s] = 1 - max_forget*sigmoid(-retention_logit[s])`,
  `x'[s] = x[s]*retention[s] + update*write[s]`.

A block has an attention connection (read before the mixer, write after it), an
optional FFN connection (read after the attention write, write after the FFN),
and, for a MoE block, a read-only shortcut reader of the PRE-attention streams
(fork `model.py:415-445`, `moe.py:298-305`). The final readout mixes the streams
with `sigmoid(read_logit)` and applies the final RMSNorm before the untied
`output` projection.

### Dense FFN (mirrors `mlp.py:38-56,103-109`)

`y = w2 @ relu(clamp*tanh((w1 @ x)/clamp))^2`.

### Latent shortcut MoE (mirrors `moe.py:105-199,277-453`)

Given the FFN input `h` (post-attention normed) and the shortcut `c` (the
pre-attention streams read through `shortcut_moe_reader` and
`shortcut_moe_pre_norm`):

- `logits = gate @ c` in f32;
- `keys = sigmoid(logits) + bias` when `router_bias_space == "score"` (else
  `logits + bias`); top-k by `keys`;
- `weights = sigmoid(logits[ids])`, then `weights /= sum(weights)`,
  `weights *= routed_scale`;
- `latent = down @ c`; for each selected expert
  `out += weight * (w2_e @ relu(clamp*tanh((w1_e @ latent)/clamp))^2)`;
- `out = up @ RMSNorm(out)` when `expert_latent_rms_norm`;
- `shared = shared_w2 @ relu(clamp*tanh((shared_w1 @ h)/clamp))^2`;
- the block writes `out + shared` into the FFN wide residual.

**Correction (2026-12-19, review repair of #3638).** The bullet above is
superseded. It describes a conditional arm that the fork does not have.
`nvidia/moe.py:450-451` applies the latent RMSNorm and then the up projection
unconditionally. `configs/mistral.py:524-529` refuses a config whose
`moe.expert_latent_rms_norm` is not true. The loader mirrors that refusal.
`NemoChonkMoeForward` applies the norm unconditionally. An earlier repair kept
a gate on the flag for a synthetic test arm, and no production path reached
the arm that skipped the norm. A later repair on the same date removed the
gate and the test arm.

**Correction (2026-12-19, review repair of #3638).** The fork also refuses a
config whose `moe.shortcut_moe_pos1` is not true (`configs/mistral.py:523`,
checked by the loop at `:525-529`). The loader mirrors that refusal. The
`NemoChonkMoeConfig` defaults for `expert_latent_rms_norm` and
`shortcut_moe_pos1` are true, because a parsed config can hold no other value.
Only a config built without the parser reads these defaults.
One divergence is deliberate: the parser's `ReqBool` refuses every non-boolean
value for these two keys, including `1` and `1.0`, where the fork's Python
comparison (`1 == True`, `1.0 == True`) accepts them.

**Correction (2026-12-19, review repair of #3638).** The fork also refuses a
config whose `layer_naming_convention` is not `megatron` or whose `ffn_type`
is not `squared_relu` (`configs/mistral.py:520-521`, checked by the same loop
at `:525-529`). The loader mirrors both refusals. The two required values are
the only ones the port reads: `configs/mistral.py:531` sets `hidden_act` to
`clamped_relu2`, and `nvidia/model.py::map_ml5_weight_name` maps the Megatron
tensor names.

**Correction (2026-12-19, review repair of #3638).** The router has a second
mode. `nvidia/moe.py:314-318` creates the `router_biases` parameter only when
the config's `use_load_balancing_bias` is true. When the flag is false the
parameter is `None`, `sigmoid_bias_routing` selects on the plain sigmoid
scores and reads `router_bias_space` for nothing (`moe.py:181-185`), and the
weights need no `router_biases` tensor. The first W1 implementation added the
bias on every path and required the weight on every config, although the
parser accepts false for the flag. The forward now runs the router without a
bias when the flag is false, and the weight validation requires
`router_biases` only when the flag is true. The flag decides even when the
checkpoint keeps the tensors, because the fork's parameter is `None` either
way.

**Correction (2026-12-19, review repair of #3638).** `moe.renorm_strategy` has
one implemented path. `configs/mistral.py:589-596` maps the value onto two
routing switches. `NORMALIZED_SIGMOID`, which is also the default of an absent
key, gives `scoring_func = "sigmoid"` and `norm_topk_prob = True`.
`WEIGHTS` gives `scoring_func = "softmax"` and `norm_topk_prob = True`. Every
other value gives `scoring_func = "softmax"` and `norm_topk_prob = False`.
`MistralLatentMoE.__init__` picks the path at `nvidia/moe.py:335-363`: the
sigmoid branch routes through `sigmoid_bias_routing`, and the other branch
asserts `router_bias_space == "score"`, passes `router_biases` as
`e_score_correction_bias` and passes `renormalize = norm_topk_prob` to
`FusedMoEFactory`. The parser refused only an empty value, and `NemoChonkRouter`
always scores with the sigmoid and renormalizes the selected scores. The parser
now refuses `WEIGHTS` and every other value by value, and each message names
the key, the value, the path the fork maps it to and
`configs/mistral.py:589-596`. The fork makes no such refusal.
`NORMALIZED_SIGMOID` stays the only accepted value. The key stays required
here, where the fork defaults it. That difference belongs to the config-parity
pass listed under `## Owed`.

**Correction (2026-12-19, review repair of #3638).**
`moe.use_load_balancing_bias` is optional and defaults to true.
`configs/mistral.py:587` reads it with
`moe.get("use_load_balancing_bias", True)`, and `nvidia/moe.py:316` defaults the
attribute the same way. The parser required the key, and the struct default was
false. A params.json that omits the key now parses with the flag true, a stated
false stays false, and the `NemoChonkMoeConfig` default is true beside the two
flags above it. A present value that is not a boolean is still refused, as the
parser refuses it for every key.

The 512-expert loop is a host loop in W1; it is the reference the grouped GEMM
arm will be validated against.

### GDP mixer (mirrors `gdp.py`, `fused_recurrent.py`)

Projections are the disk tensors: `wq`, `wk`, `wv` (k and v are `H` Householder
copies wide), `wo_gate`, `wo`; `q_conv1d`, `k_conv1d`, `v_conv1d` (depthwise,
kernel 4, no bias); `w_decay`, `w_beta`; `decay.A_log`, `decay.dt_bias`;
`o_norm.weight`.

1. `q = wq@x`, `k = wk@x`, `v = wv@x`, `gate = wo_gate@x`.
2. Causal depthwise conv + SiLU over the concatenated `[q,k,v]`, per channel,
   fresh state per call (prefill: `y[t] = sum_j w[j] * x[t-j]`).
3. `decay = w_decay@x` `[T,VH]`, `beta_logits = w_beta@x` `[T,VH*H]`.
4. `g = -exp(A_log) * softplus(decay + dt_bias)`, clamped up to
   `gdp.decay.lower_bound` when the config sets one (`gdp.py:679-680`
   `log_decay.clamp_min(lower_bound)`; `mistral.py:572` maps the field). The
   pinned `params.json` carries `"lower_bound": null`, so the parser reads it
   (optional, nullable) and the clamp does not bind on real weights; a
   synthetic config proves the clamped arm. `beta = sigmoid(beta_logits)`.
5. Per value head and sequence, state `S` is `[Dv, Dk]`:
   - for each token: `S *= exp(g[t,h])` (first step only);
   - for step `j` in `[0,H)`: `qk = l2norm(k[t,h,j])`,
     `vv = v[t,h,j]`, `S += beta[t,h,j] * outer(qk, vv - S@qk)`;
   - on the last step only: `o[t,h] = S @ (scale * l2norm(q[t,h]))`.
6. `o = RMSNormGated(o, gate)` (group size `Dv`, gate first), then `wo@o`.

The recurrence is the same rank-1 delta rule the tree's CPU GDN/KDA reference
implements (`src/vt/cpu/cpu_ops.cpp::KdaHeadTokenStep`), extended with the
Householder step expansion and the first-step-only decay / last-step-only read
from `gdp.py:122-147`. It is written as the FLA reference loop, not as a new
kernel.

### Attention sublayers

A `*` sublayer (DSA) is refused by name at the point the forward reaches it:
the message names the sublayer index, the DSA mechanism, the row and the issue.
No partial attention is computed and no zeros are returned.

### Weight name map and loader

Names are the checkpoint's own (W0 census fixture), grouped by sublayer index:

| On-disk prefix | Module |
|---|---|
| `tok_embeddings.weight` | embedding `[vocab, dim]` |
| `output.weight` | untied output projection |
| `norm.weight` | final RMSNorm |
| `wide_residual_readout.read_logit` | final readout logits |
| `layers.N.attention_norm.weight` | pre-mixer norm |
| `layers.N.attention_connection.{reader.read_logit,writer.write_logit,writer.discount.retention_logit}` | attention wide residual |
| `layers.N.attention.{wq,wk,wv,wo,wo_gate}.weight`, `{q,k,v}_conv1d.weight`, `w_decay.weight`, `w_beta.weight`, `decay.{A_log,dt_bias}`, `o_norm.weight` | GDP mixer |
| `layers.N.attention.{wq,wk,wv,wo}.{weight,qscale_weight}` and `attention.indexer.*` | DSA (refused) |
| `layers.N.ffn_norm.weight`, `ffn_connection.*` | FFN norm + wide residual |
| `layers.N.ffn.ffn.{w1,w2}.{weight,qscale_weight}` | dense FFN |
| `layers.N.shortcut_moe_reader.read_logit`, `shortcut_moe_pre_norm.weight` | shortcut MoE read |
| `layers.N.gate.weight`, `router_biases` | router |
| `layers.N.experts.E.{w1,w2}.{weight,weight_scale}` | MXFP4 routed experts |
| `layers.N.routed_expert_{down_proj,up_proj}.weight`, `routed_expert_norm.weight` | latent path |
| `layers.N.shared_experts.{w1,w2}.{weight,qscale_weight}` | shared expert |

`N` is the SUBLAYER index in the 72-character pattern (the W0 census record).
The W0 schedule maps it to a mixer block, exactly as the fork's
`map_ml5_weight_name:276-303` does: the `E` MoE tensors are stored under the
PRECEDING mixer's index and the `-` dense FFN under its own index, so every
tensor of a block lands on one `NemoChonkBlockWeights`. MXFP4 expert weights are
dequantized on the host with the existing `DequantMxfp4ToBf16`. FP8 weights with
a `qscale_weight` are dequantized with the E8M0 block scale (MXFP8: one scale per
32 inputs) using the existing `E8M0ToF32` scalar decode; an arm whose scale
semantics cannot be confirmed is refused by name. A tensor the map does not
know is refused BY NAME, never ignored. A `qscale_weight` is the SIDECAR of its
`<module>.weight` companion, so it is consumed once and skipped, exactly as an
expert's `weight_scale` is; it is never dispatched as a tensor of its own.

**Correction (2026-12-19, review repair of #3638).**
`NemoChonkWeightsRefusal()` is removed with its declaration and its one test
assertion. It said that the consolidated safetensors layout is not readable in
this build. W1 gave the factory `LoadNemoChonkSafetensors`, so the statement
was false, and nothing in production called the function. The deleted assertion
read the removed function and nothing else, so the deletion weakens no kept
assertion.

## Risks / decisions

- **GDP is the top risk.** The Householder expansion is new math in this tree
  (W0 established there is no Householder code anywhere under `src/`,
  `include/`, `tests/`). The recurrence is verified against a naive loop in the
  test, and the convolution/decay/read ordering is the part a token gate cannot
  see, so the test compares elementwise.
- **bf16 rounding.** A bf16 store can absorb a reduction-order defect. The
  mechanism tests run in f32 against a `double` reference and the model-level
  test also runs the bf16 arm.
- **The seek for shortcut MoE ordering.** `shortcut_moe_pos1` is true on the
  pinned file; the shortcut read is the pre-attention streams, which is what
  `model.py:415-445` wires, and W1 follows that.
- **The DSA refusal is inside the forward**, so the real 72-sublayer model
  cannot complete until a later wave implements DSA. That is deliberate: W1 is
  the text forward minus the one mechanism it refuses by name.
- The secondary llama.cpp draft is not readable at its pin locally (the
  commit is absent from the local checkout), so no W1 claim depends on it.
- The FP8 `qscale_weight` on-disk layout is UNVERIFIED against the checkpoint
  (the artifact is in flight). The loader assumes the linear `[out, in/32]`
  MXFP8 block that the tree's `DequantFp8BlockToF32` consumes; confirming it
  is part of the end-to-end leg.

## Tests / gates

`tests/vllm/models/test_nemochonk_forward.cpp`, on a tiny synthetic config
(hidden 64, 4-ish sublayers covering `M`, `E`, `-` and a separate refused `*`,
2 experts, 3 Householder steps, 2 streams):

1. Wide residual: a block read/write against a hand-computed reference,
   including the retention term.
2. Dense FFN: clamped squared-ReLU against the formula, and its clamp.
3. Router: the bias selects in score space (a case where score-space and
   logit-space pick different experts), and the weights are the renormalized
   UNbiased sigmoid scores times `routed_scale`.
4. MoE: the expert combine against a naive per-expert loop; the latent norm and
   up-projection ordering.
5. GDP: the recurrence against a naive per-token loop written independently in
   `double`, with the decay on the first step only and the q read on the last
   step only. A variant with decay on every step or a read on every step must
   differ.
6. DSA: a `*` sublayer refuses by name (message contains the sublayer index and
   the row).
7. The whole tiny model forward runs and its logits match a `double` reference
   assembled from the same upstream formulas, and the bf16 arm runs.
8. Mutation proof: at least two mutations (e.g. drop the retention term; use
   biased scores for the router weights; apply decay on every Householder step)
   each turn the gate RED, then the tree is restored byte-for-byte and the gate
   is GREEN again. One mutation is non-discriminating by construction and is
   not counted: doubling the routed expert weight leaves the MoE output
   unchanged, because the latent RMSNorm is scale-invariant per token and
   cancels a uniform scale on the combine.

Gates: build, `tests/test_nemochonk` (W0 stays green), the new test,
`scripts/agent-preflight.sh` (the dotnet host failure is environmental), and
`check-commit-style.py --range origin/main..HEAD`, `check-commit-trailers.py`,
`check-agent-record.py`.

## Evidence

- The upstream file:line anchors above were read in `/tmp/nemochonk-fork` at
  `16916ca8`; the recurrence semantics were cross-checked against the tree's
  own `KdaHeadTokenStep` (`src/vt/cpu/cpu_ops.cpp`), which is a 1:1 port of the
  same FLA kernel.
- No performance evidence: W1 makes no speed claim.
- No end-to-end evidence on real weights: the artifact is in flight.

## Stop conditions

- A mechanism whose upstream semantics cannot be determined from the fork
  source is left REFUSED BY NAME and the question is recorded here. Never
  invent numerics silently.
- If the synthetic config cannot exercise a mechanism through the production
  forward entry point, that is reported rather than tested through a private
  helper only.
- A mutation that stays GREEN is a coverage hole, not a pass.

## Owed

- The end-to-end leg on the real 95B checkpoint (decode a token, compare to the
  oracle) is PENDING the in-flight download. Row `NEW-CANDIDATE-PORTS`.
- The user entry point is not wired to the CPU text forward.
  `LoadedEngine::FromModelDir` at
  `src/vllm/entrypoints/model_loader.cpp:3589-3600` throws
  `NemoChonkForwardRefusal()` for every NemoChonk model directory, before any
  shard is opened and before `ModelRegistry::Load`. Nothing above
  `ModelRegistry::Forward` therefore reaches `NemoChonkForward`. The refusal
  stays until the end-to-end leg and the DSA consumer land. Row
  `NEW-CANDIDATE-PORTS`, issue `ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424`.
  **Correction (2026-12-20, rebase onto `c68008bfb`).** The phrase "for every
  NemoChonk model directory" omits the step that now runs first. For a
  params.json directory, main's Tekken tokenizer binding runs in the same
  branch before the throw
  (`src/vllm/entrypoints/model_loader.cpp:3596-3598`). A malformed
  `tokenizer.json` or `tekken.json` throws the tokenizer's error. An `[IMG]`,
  `[IMG_BREAK]` or `[IMG_END]` id that disagrees with the id params.json
  declares throws the tokenizer's error too. The forward refusal follows a
  successful tokenizer binding, or a directory that ships neither file. The
  binding reads no shard, so the refusal still precedes every shard open and
  `ModelRegistry::Load`.
- Before the loader refusal is lifted, run a config-parity pass of
  `src/vllm/model_executor/models/nemochonk_config.cpp` against
  `vllm/transformers_utils/configs/mistral.py` in the fork, covering the
  required, default and allowed value of every key. Three parser discrepancies
  were found one at a time by review after W1. Issue
  `ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424`.
- DSA attention (indexer and sparse consumer), MTP, the vision tower, the Tekken
  tokenizer binding, GGUF k-quants, the FP8/NVFP4 device arms, paged KV and
  decode, and the GPU / Tenstorrent legs. Discharged 2026-12-20 for the Tekken
  tokenizer binding only. Main landed that binding as `c68008bfb`, pull
  request #3636. `LoadedEngine::FromModelDir` reaches it at
  `src/vllm/entrypoints/model_loader.cpp:3596-3598`. The engine still discards
  the bound tokenizer at the forward boundary. That remainder stays under
  `## Owed` in `.agents/specs/nemochonk-nano-w0-config-and-census.md`.
- A fresh reviewer must review the immutable head and mutate its claimed
  guarantees before this lands.

## Git integration

One pull request carrying the spec and the implementation (the
`NEW-CANDIDATE-PORTS` row claim answer; no `developer-preferences.md` exists in
this clone, so the repository default of one pull request applies).

## Now

W1 in progress on branch `row/NEW-CANDIDATE-PORTS-nemochonk-w1`, worktree
`/tmp/nemochonk-cpu-w1`, base `c68008bfb`. The branch was rebased onto it on
2026-12-20, after pull request #3636 landed, from base `482a5f8ad`.
