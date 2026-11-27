# SPEC — `NEW-CANDIDATE-PORTS` W1 (inkling2_loop): CPU forward and the exact token gate

- Owning row: `NEW-CANDIDATE-PORTS`. Issue: ISSUE-LOCAL-01M7ZYAY4W7STQCBPSF6NQRF78 (support step 4).
- Worktree `/tmp/inkling2-w1`, branch `row/NEW-CANDIDATE-PORTS-inkling2-w1`, base `c85b908ac`.
- Kind: model port, CPU arm. The Tenstorrent arm is W2 and has its own spec.
- Developer decisions (2026-11-25): W1 is CPU and W2 is Tenstorrent; the weights arm is the mainline-layout GGUF, UD-Q4_K_M first and UD-Q8_K_XL second; llama.cpp at its current `master` is the runnable oracle; one PR carries spec and implementation; a fresh OpenCode peer implements.

## Trigger / problem

W0 (`inkling2-loop-w0-gguf-types-and-parser.md`, PR #3586) landed the Q4_1/Q5_1 reader types and the `inkling2_loop` config builder. The loader still refuses the artifact at the forward boundary with "the FORWARD is not implemented in this build" (`src/vllm/model_executor/models/inkling2_loop_gguf_config.cpp:76-83`). No `inkling2_loop` registry translation unit exists on `main`, so nothing can generate a token. The pinned vLLM cannot serve as a runnable oracle here: `inkling2-vllm-pin-advance.md` records `gateable = no` because the upstream forward is nvidia-only.

## Upstream anchors (oracle)

- **Port reference (read):** vLLM `ab18334a4f60da74db7de89fe95594e5ed0cda36`, PR #69028, `vllm/models/inkling2/`. `configs.py:107-131` (loop_config), `nvidia/loop.py:5-13, 56-63, 298-316` (controller and visit order), `nvidia/model.py:91-99` (f32 unembedding), `nvidia/ops/attn_res.py:264-273`, `nvidia/moe.py:81`.
- **Runnable oracle (gate):** ggml-org/llama.cpp `abca69200` ("model : inkling2 graph with fewer ops in mix() and control()", PR #32948). `src/models/inkling2.cpp` (483 lines, the per-layer graph at `:290-438`), `src/models/inkling2-loop.cpp` (123 lines, the loop at `:78-120`), `src/models/models.h:2531-2610`, `src/llama-arch.cpp:573-612` (tensor names), `conversion/inkling2.py:245-330` (name map and the F32 rule for loop tensors).
- **llama.cpp revision floor:** `690b87d88151…` or later (W0 hazards). `abca69200` is three commits past the earlier reference `33aeb17f8` and keeps the same algebra; whether its tokens match the earlier captures is a measured fact, recorded below under Gates.
- Line anchors come from a read-only survey of the two trees. The implementer re-reads each anchor before porting it and reports any drift as `NEEDS_CONTEXT` with the corrected line.

## Artifacts (pinned)

- `unsloth/Inkling-2-Mini-GGUF/Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file`, 16,610,544,608 B, sha256 `78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae`, symlinked as `/tmp/inkling-ref/Inkling-2-Mini-UD-Q4_K_M.mainline.gguf`. `general.architecture = inkling2_loop`, 24 blocks, 744 tensors, `loop.start 6`, `loop.end 18`, `loop.count 3`, `loop.gate_rank 64`, `loop.varying false`.
- `…/Inkling-2-Mini-UD-Q8_K_XL.gguf_file`, 22,867,452,896 B, sha256 `2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68`.
- The root arms of that release (`arch inkling2`, blocks 0-23 in the fork layout) are a different layout. They stay refused by name and are out of scope.
- Chat template: `/mnt/models/Inkling-2-Mini-hf/chat_template.jinja`, applied by the oracle server through `--chat-template-file`.
- `docs/USAGE.md` gains both checkpoints under the Inkling-2-Mini entry: file name, size, repo and revision, sha256, and the refused arms named beside them.

## Architecture map

Per layer, in graph order (`inkling2.cpp:290-438`):

1. **AttnRes mix.** Layer > 0 mixes the block-state bank with the current state under `attn_res_query`: one query for sliding-window layers, three (Q, K, V) for full layers.
2. **Controller** on looped visits, per stream (`q`, `k`, `v`, `ffn`): `h = down(rms([cur; msg]))`, then `(1 - tanh(forget·h))·cur + tanh(gain·h)·msg`.
3. **Norms.** Sliding-window: `attn_norm`. Full: `attn_{q,k,v}_inp_norm`.
4. **Attention.** L2-clipped Q; K through a causal short conv with input-dependent taps on full layers; V through the same conv, then RMS with no gamma; relative bias gathered by distance from `attn_rel_bias`; sinks from `attn_sink_proj`; `tau = 1 + α·log(max(1,(pos+1)/floor))` on full layers; gated output; `wo`; a post conv.
5. **Residual rule.** The first layer of each `attn_res` block pushes its input to the bank; every other layer adds the residual.
6. **MoE.** Mix under `ffn_res_query`, optional controller, `ffn_norm`, routed experts (128, top-8, `route_scale`, SiTU activation, sigmoid gating, f32 router bias), then a post conv and the residual.
7. **Output.** Mix under `output_res_query`, `output_norm`, f32 lm_head, softcap tanh, drop the padded vocab.

Loop (`inkling2-loop.cpp:26-41, 78-120`): cache slots expand to `n_phys + (n_passes - 1)·(core_end - core_start)` = 48. Core layers 6-17 run three passes. Every pass restarts from the prelude output; the messages are the previous pass's block outputs. Physical weights are shared; each slot has its own KV and conv state.

## Scope

IN:

- A registry translation unit `src/vllm/model_executor/models/inkling2_loop.{h,cpp}` plus `inkling2_loop_ops.{h,cpp}` for the mix, controller, short conv and relative-bias attention, registered with `REGISTER_VLLM_MODEL`, following `olala_registry.cpp:34-193`.
- GGUF weight loading `inkling2_loop_gguf_weights.{h,cpp}`, following `olala_gguf_weights.cpp:160-556`: census, by-name validation, and refusal by tensor name for any type the CPU arm cannot serve.
- The forward `inkling2_loop_paged.{h,cpp}` for one sequence, prefill and decode, through `ModelRegistry::Forward` and the paged engine, as `olala_paged.cpp:89-182` does. Batched decode is refused by name.
- Cache spec per slot: KV (sliding window 1024 on sliding-window layers, full on the rest) and conv state, expressed with `SlidingWindowSpec` and `MambaSpec` as `olala_registry.cpp:113-179` does.
- Removal of the forward refusal at `src/vllm/entrypoints/model_loader.cpp:2923-2929`.
- `docs/USAGE.md` and `docs/FEATURES.md` entries.

OUT (owed): the Tenstorrent arm (W2), batched decode, the `is_varloop` serving overrides (`loop_num_passes`, `loop_share_cache`), the shared-KV variant, DSpark and the MTP head, the vision tower, HF safetensors loading, the root fork-layout arms, the vLLM pin advance, and the vLLM upstream GPU tests.

## Design decisions

- **Pass count is fixed.** Neither reference has a halting gate: `nvidia/loop.py` and `inkling2-loop.cpp` both run `num_passes` passes, and `is_varloop` only admits an override. vllm.cpp runs the fixed count and refuses a request that asks for another.
- **Numerical contract.** The exact gate is against llama.cpp, so the CPU arm follows llama.cpp where the two references differ: loop controller tensors and `*_conv`, `*_clip`, `*_res_query`, `attn_rel_bias` are F32 (`conversion/inkling2.py:309-313`), and the router is F32. Where vLLM is the narrower source (f32 unembedding, F32 controller gain/forget/blend, F32 attention LSE), vllm.cpp matches it. Each F32 buffer gets a one-line reason beside its declaration, as AGENTS.md requires.
- **`attn_res_normalize_values`.** The GGUF has no such KV and both references normalize the bank values, so vllm.cpp normalizes. This extends the W0 deviation.
- **Seams.** MoE projections route through `layers::MlpGateUpMethodBase` and `vt::MergedGemmGroup`. The attention block does not fit `dense_attn::AttnBlock` (relative bias, sinks, short conv, gated output), so it is a model-local block and a tracked exception. Fusion candidates go through `vt::FusedChain`. The exception is named in the `## Owed` list.
- **Forward-local state.** The block bank, the prelude state and the pass messages live in the forward call. The only per-request state is the slot caches.
- **Prompt entry.** The gate feeds token ids, not text: `engine().generate(prompt_ids, …)` with a `std::vector<int32_t>`, as `tests/parity/test_olala_paged_engine.cpp:93` does.

### Amendment 2026-11-27 — nrc>=2 i8mm mmla Q8_0 projection path (developer-approved)

The developer approved option (a) on 2026-11-27: add ggml's aarch64
`nrc == 2` i8mm `mmla` Q8_0 `vec_dot` to the inkling2_loop CPU projection path,
inside this row. The oracle's multi-token graphs dispatch that kernel; our
engine prefills batched (T>=2), so exact token parity requires the same kernel
to be selected for batched projections. The kernel is selected by shape exactly
as ggml selects it: `nrc >= 2` uses the mmla path, `nrc == 1` keeps the
already-proven generic dot so single-token decode stays bit-identical. No
environment switch: ggml selects by shape, so do we. aarch64-only for now;
other architectures select the generic path and are owed. The mmla tier is
also the faster kernel for batched prefill, a performance win beyond parity.

### Amendment 2026-11-25 — runner-constrained packed cache layout

The Architecture map above fixes **48 slot-indexed caches** (24 physical layers
plus one KV/conv state per extra loop pass). The runner cannot allocate that
topology: `src/vllm/v1/worker/gpu/runner.cpp:445-455` (`GroupLayerMask`) requires
every published `.layers.<N>.` name to resolve to a **distinct in-range layer
index**, `config_.num_hidden_layers` is 24, and `:1470-1473` refuses a layer
named by both an attention and a recurrent group. 48 slot names cannot resolve
to 24 in-range indices. W1 therefore publishes ONE attention cache owned by
layer 0, with `layers*passes*kv_heads` head planes, and ONE recurrent short-conv
state owned by layer 1, with `layers*passes` channel blocks. Every loop slot
still has its **own** K/V head planes and its **own** `shortconv-1` input
history: the forward derives `packed = physical_layer*passes + pass` and uses
that as a disjoint head-plane / channel-block offset. No two slots alias. A
focused unit test pins this disjointness; if it cannot be kept, the layout is a
`NEEDS_DECISION`, not a silent approximation of the spec.

### Amendment 2026-11-25 — tokenizer pre `inkling2`

The published GGUF carries `tokenizer.ggml.pre = "inkling2"`. The loader must
construct a tokenizer before it can feed ids, so `src/vllm/tokenizer/tokenizer.cpp`
maps that pre to `SplitPattern::kGpt4o` with `ignore_merges_ = true`, mirroring
`llama.cpp abca69200 src/llama-vocab.cpp:2663-2667` (GPT4O pre-type, no BOS,
`clean_spaces = false`). This mapping is outside the original dispatch scope but
is required to load either arm. A focused test asserts the encoded ids of the
oracle's raw and chat prompt texts equal the oracle's recorded `prompt_tokens`;
a mismatch is a `NEEDS_DECISION` with the first differing index, never a regex
tuned to match.

### Amendment 2026-11-26 — ggml quantized-input dots (developer-approved scope enlargement)

The exact gate is against llama.cpp, whose CPU mul_mat converts the F32
activation to the weight's `vec_dot_type` before the dot: for Q8_0 weights that
is `quantize_row_q8_0` (`ggml-cpu.c:276`, conversion at `:1380-1408`), and the
dot is quant-by-quant. A dequantize-to-f32 path differs by ~1% even with
identical weights and input; that difference flipped a near-tied MoE router
slot at physical layer 2 (expert 68 vs 96 on a ~4e-4 margin). Dot-order,
softmax-order and f32-promotion mirroring cannot close that gap. The developer
approved the enlargement on 2026-11-26 ("It is fine to enlarge it"), recorded
here by the coordinator.

The oracle executes inkling2 attention through `ggml_flash_attn_ext`
(`cparams.flash_attn` is true for this model): its mask is F16, the scale is
applied inside the kernel, and its online softmax keeps a running max and
denominator, rescaling the accumulated V on each new maximum, with the sink as
a zero-logit cell applied after the key loop. The CPU arm mirrors that kernel
for these shapes; the earlier explicit-f32-softmax-with-separate-sink op is
replaced on this path. It is model-local, so no downstream consumer of the old
op is affected.

**Capture hazard.** Q8_0 activation quantization is context-dependent: oracle
taps captured in separate requests with different batch groupings cannot be
combined or compared with single-request runs. Every oracle tap used for a
bit-proof must come from a single-request capture matching the gate's request
shape, and the tapped binary must reproduce the goldens with taps both enabled
and disabled (a cb_eval callback that returns true perturbs the oracle).

**Rule (proven twice in this row).** At every ggml matmul the activation is
quantized to the WEIGHT's `vec_dot_type` before the dot
(`ggml-cpu.c:1380-1408`), not left as f32 and not converted to the weight's
storage type by assumption. The two established entries are Q8_0 weights ->
Q8_0 activations (`quantize_row_q8_0`, aarch64 ties-to-even) and BF16 weights
-> BF16 activations (`ggml_cpu_fp32_to_bf16`); the latter was the first tagged
mismatch and is bit-proven. Every remaining type in the census is checked
against the same rule, with the acceptance bar: bit-proof against the ggml
reference compiled from the pinned oracle tap build, then per-op taps at ULP,
then the exact gate. The rule is shared with the sibling lane, which reaches
it from Q4_K weights -> Q8_K activations.

Scope: enumerate the types actually present in the two mainline arms and
mirror each type's ggml arithmetic, starting with Q8_0 projections; prove each
kernel bit-exact against the reference function compiled from the pinned oracle
tap build before wiring it in. The f32 on-demand footprint follow-up
(`ISSUE-LOCAL-01M89VPD6BYJNCQA3NQNV34F9D`) is SUPERSEDED for the CPU arm: the
exact gate requires stored-quant arithmetic, not f32 masters. The issue stays
open with its reason updated; speed remains owed.

## Tests (TDD)

1. **Red, reach.** `tests/parity/test_inkling2_loop_paged_engine.cpp` loads the pinned Q4_K_M through `LoadedEngine::FromModelDir` and generates from the first golden prompt. Before any forward code it fails with the existing forward refusal. Capture the red under `docs/bench-evidence/new-candidate-inkling2-w1-20261125/red.txt`.
2. **Red, unit.** `tests/vllm/models/test_inkling2_loop_ops.cpp` ports the applicable upstream tests from `tests/models/inkling2/test_model.py`, `test_core_ops.py`, `test_attention.py` and `test_moe.py` at `ab18334a4`, with their parameters and tolerances and the revision anchor. Each fails before its op exists.
3. **Green, minimum.** Weight census, the ops, the forward and the registry row, in that order.
4. **Exact gate.** All prompts in the golden file match token for token, for both modes (raw and chat) and both EOS policies, at 128 greedy tokens.
5. **Second arm.** The same gate on UD-Q8_K_XL against `tests/parity/goldens/inkling2_loop_gguf_q8kxl/llamacpp-abca69200.json`.
6. **Reach mutation.** With the registry row or the `model_loader.cpp` call site deleted in a scratch copy, the gate turns red. The reviewer runs this.
7. Tests skip with `std::exit(77)` when the model or golden is absent, so CI without `/mnt/models` reports Skipped.

## Gates / evidence

- **Oracle captures** live in `/tmp/inkling-ref/master-abca69200/q4km-{raw,raw_ignore_eos,chat,chat_ignore_eos}.json`: six prompts, greedy, 32 threads, 128 tokens, `temperature 0`, context 4096. The token ids are committed as `tests/parity/goldens/inkling2_loop_gguf_q4km/llamacpp-abca69200.json`; the oracle server log is committed beside them.
- **Relation to the earlier captures** (`/tmp/inkling-ref/q4km-*.json`, `33aeb17f8`), measured 2026-11-25: the prompt ids and the generated ids are equal for all six prompts in all four modes, with no divergence index. Both revisions stand as the gate, and `abca69200` is the committed golden.
- **Build:** `cmake -S . -B /tmp/build-inkling2-w1 -G Ninja -DCMAKE_BUILD_TYPE=Release -DVLLM_CPP_CUDA=OFF -DVLLM_CPP_TENSTORRENT=OFF`.
- **Focused:** `test_inkling2_loop_ops`, `test_inkling2_loop_paged_engine`, `test_inkling2_loop_gguf`, `test_gguf`. Log to `docs/bench-evidence/new-candidate-inkling2-w1-20261125/focused.log`.
- **Full gate:** `scripts/agent-preflight.sh --staged`; `python3 scripts/check-agent-record.py --report`.
- **Second arm.** UD-Q8_K_XL was captured in the same run and the same four modes; its token ids are committed as `tests/parity/goldens/inkling2_loop_gguf_q8kxl/llamacpp-abca69200.json`. Against the earlier `33aeb17f8` captures the prompt ids and the generated ids are equal for every prompt and mode. The first chat prompt stops at 79 tokens on EOS in both revisions. The gate is same-file: Q4_K_M and Q8_K_XL diverge from each other early, as the earlier captures showed, so each arm is gated only against its own golden.
- **Reference rates** for the later benchmark rows, same file, `llama-bench` at `33aeb17f8`, d4096, t32: pp512 60.5 t/s, tg128 7.53 t/s. The `abca69200` rates are re-measured before any throughput claim.

## Risks / decisions

- **Exactness across kernels.** An exact token gate against a different kernel library can diverge on near-tie logits. A divergence is investigated at the first differing index with logit dumps from both sides. It is never resolved by widening a tolerance.
- **The chat stop length.** The first chat prompt stops at 71 tokens on EOS here and did so at `33aeb17f8` too; one earlier rerun had reached 128 with the same prefix, which is still unexplained. The gate therefore compares the `ignore_eos` runs for length and the EOS-honouring runs as a prefix up to their stop.
- **A 16 GB mmap in a CPU test.** The paged test reads real weights; it is opt-in through the env var and skips otherwise.
- **Unknown types.** Any tensor type in the mainline arms that the CPU arm cannot dequantize is refused by tensor name and recorded as owed. It is never silently skipped.

## Stop conditions

Stop with `NEEDS_DECISION` if the mainline arms carry a tensor or KV that neither anchor describes, if the exact gate diverges at an index that a logit dump shows is not a near-tie, or if the port needs a change to a shared seam. Stop with `NEEDS_CONTEXT` if an anchor line has drifted. Do not stop at a correctable test failure. Do not touch the Tenstorrent backend, other worktrees, or the vLLM pin. Do not push anywhere but `mine`; no merge.

## Owed

- W2: the Tenstorrent arm on P150, its own spec.
- Batched decode; `is_varloop` overrides; the shared-KV loop variant.
- Routing the attention block through a shared seam, or a permanent tracked exception.
- DSpark and the MTP head; the vision tower; HF safetensors loading.
- The vLLM pin advance and the GPU gateability probe, both recorded in `inkling2-vllm-pin-advance.md` under `## Owed`.
- The root fork-layout arms (`arch inkling2`).
- **Dequantize on demand for the expert weights, gated on the same goldens** —
  tracked as `ISSUE-LOCAL-01M89VPD6BYJNCQA3NQNV34F9D`. W1 keeps the GGUF
  tensors as resident f32 masters: the checkpoint has about 26B parameters,
  its experts are stored at 4-6 bits, and only about 6 percent of experts
  (top-8 of 128) are touched per token, so the masters move far more bytes
  than the compute needs. Measured peak RSS on UD-Q4_K_M is about 106.7 GB
  (anon-rss 106699264 kB at the kernel OOM of a non-interleaved run); the
  UD-Q8_K_XL arm was not loaded in that process. The route is to keep the
  weights memory-mapped and dequantize rows on use from the stored types
  (NVFP4 with per-expert F32 scale, Q8_0, Q5_K, F32, BF16); bf16 masters are
  rejected for this CPU arm. Not implemented in W1 — correctness first, and
  the gate recipe stays `numactl --interleave=all`, one arm per process.

## Now

ACTIVE — spec written before implementation on `/tmp/inkling2-w1`. No forward code exists at this commit.

## Git integration

One PR carrying spec + implementation (developer decision 2026-11-25); push `row/NEW-CANDIDATE-PORTS-inkling2-w1` to `mine`; open the PR against `localai-org/vllm.cpp:main`; the developer merges.
