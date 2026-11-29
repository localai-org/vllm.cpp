# Leaf spec: GGUF dequantize-at-use loaders

**Row:** `LOAD-GGUF` (engine-matrix.md) · **status:** `READY` — spec phase only;
no implementation, no kernel, no push ·
**issue:** `ISSUE-LOCAL-01M8JWT62Z2GY306912XWF3X0S` ·
**upstream pin:** stock llama.cpp `b10451` for the CPU and GGUF floor
([oracles/llama-cpp.md](../oracles/llama-cpp.md)), scoped llama.cpp `b11765`
for Kolibri-1 ([oracles/llama-cpp-kolibri1.md](../oracles/llama-cpp-kolibri1.md)) ·
**base:** `ee9c3de77`

Two GGUF ports build a full-width master copy at load. This leaf specifies the
loader-side change that keeps the weights memory-mapped in their stored types
and dequantizes at use. The exact-token gates stay unchanged. This phase
commits the spec and the local issue only.

## Scope

- **In scope:** loader-side storage for GGUF quantized tensors whose consumer
  reads dequantized values: `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` and `NVFP4` (type 40,
  with its per-tensor or per-expert `F32` scale), plus the stacked expert
  towers of `kolibri1` and the expert slabs of `inkling2_loop`. No loader may
  allocate a full-width resident master for these tensors. Dequantization runs
  at use from the stored bytes, into owned scratch or a leased decode block.
- **Per-arm coverage:** the Qwen3/3.5 path already keeps blocks resident through
  `GgufLoadPolicy`; do not change its numerics. The `kolibri1` GGUF path replaces
  the whole-tower bf16 expansion and the 384 per-expert owned copies. The
  `inkling2_loop` W1 path replaces the resident f32 masters for every tensor,
  starting with the two expert slabs. Each arm keeps its own exact-token gate.
- **Out of scope:** new or changed `vt::` kernels, the compute-in-quant GEMM,
  changes to `GgufLoadPolicy::Route` semantics, tokenizer and config changes,
  the Tenstorrent and CUDA residency paths, safetensors loaders, and any
  throughput claim without a same-binary A/B.
- **Shared surfaces used:** `GgufLoadPolicy` for the residency decision
  (`src/vllm/model_executor/model_loader/gguf_keep_quant.cpp:345-434`),
  `OwnedBytes::Borrow` for mmap-backed bytes
  (`include/vllm/model_executor/models/owned_bytes.h:42-120`), the read-only
  mapping (`src/vllm/model_executor/model_loader/read_only_file_mapping.cpp:42`),
  and `DequantGgufRowToF32`/`DequantGgufRowToBf16` for the span decode
  (`include/vllm/model_executor/model_loader/gguf_dequant.h:55-80`). A new
  model-facing "stored type plus row block at use" seam is **not** added in
  this leaf. If a second arm needs it, record that under `## Owed` with an
  owning row instead of building a parallel path.

## Upstream anchors

llama.cpp keeps the file's dtype at load and dequantizes in the multiplication.
That is the behavior to mirror; the master-copy expand is our deviation.

| Component | Pinned anchor | What it establishes |
|---|---|---|
| File-typed residency | `b10451` `src/llama-model-loader.cpp:1068` (`create_tensor` keeps `tensor->type`), `:1398` (`load_data_for` copies or maps raw bytes) | llama.cpp never dequantizes a weight at load |
| CPU dequant at compute | `b10451` `ggml/src/ggml-cpu/ggml-cpu.c:1254` (`ggml_compute_forward_mul_mat`) with `:214` (`type_traits_cpu`) | the stored weight reaches `ggml_mul_mat`; the type's `vec_dot` decodes it during the dot |
| K-quant rows | `b10451` `ggml/src/ggml-cpu/ggml-cpu.c:300,306,312,322,328` (`q2_K`, `q3_K`, `q4_K`, `q5_K`, `q6_K` rows) | the Q4_K/Q5_K/Q6_K arms dequant per multiplication, not to a resident master |
| NVFP4 row | `b10451` `ggml/src/ggml-cpu/ggml-cpu.c:294` (`ggml_vec_dot_nvfp4_q8_0`) | NVFP4 also decodes at the dot, with its scale consumed in the kernel |
| Expert towers | `b11765` `src/llama-graph.cpp:1669-1679` (`build_lora_mm_id` → `ggml_mul_mat_id`), `:2104` (`build_moe_ffn`), `:2335` (`gate_up_exps`), `:2468` (`down_exps`), `src/models/kolibri1.cpp:144` | selected experts are multiplied straight from the stored tensors; top-k selects rows, not materialized whole towers |

The `inkling2_loop` oracle at `abca69200` and its graph live in the separate
worktree `/tmp/inkling2-w1` (`/tmp/llamacpp-inkling-ref/src/models/inkling2.cpp:393-406`).
That revision is **not** a registered oracle at `ee9c3de77`, so that linkage is
UNVERIFIED here and must be re-pinned before any inkling2 gate is claimed.

## Design

1. **Residency.** A loader asks `Route` once per tensor. Keep-eligible roles
   borrow the `GgufFile` span through `OwnedBytes::Borrow` and carry the block
   dtype and the file's `[N,K]` orientation. The mapping outlives every borrowed
   view through a shared keep-alive. Non-GEMM roles (norms, router bias, 1-D
   vectors) keep today's expand, because their consumers need values and there
   is no per-use block decoder for them.
2. **Per-use decode.** The consumer decodes only the rows it visits. A slice is
   a whole number of ggml blocks; a ragged row is refused by name. The decoder
   is the same entry point the current master path uses, so a block decodes to
   the same f32 or bf16 bit pattern. `NVFP4` uses the per-expert `F32` scale
   sidecar and refuses a missing or non-finite scale.
3. **`kolibri1` expert towers.** Replace `OwnBf16RowSlice`
   (`src/vllm/model_executor/models/kolibri1_gguf_weights.cpp:72-87`) and the
   eager whole-tower decode at `:403-420` with a borrowed block view of
   `ffn_{gate,up,down}_exps.weight`. `ResolveBT`
   (`src/vllm/model_executor/models/kolibri1_forward.cpp:318-359`) is the place
   to decode a selected expert's slab into a `Lease`, reusing the existing LRU
   cache and ownership contract
   (`src/vllm/model_executor/models/kolibri1_dequant_cache.h:305-462`). The
   plain-bf16 arm still bypasses the cache (`:327-335`); only stored-type slabs
   enter it. The GEMV and the batched `MatmulBT` path keep their current call
   order and lease lifetime (`:895-906`).
4. **`inkling2_loop` experts.** Keep the GGUF mapping and decode the eight
   selected expert slabs per token into per-call scratch inside `Inkling2Moe`
   (`/tmp/inkling2-w1/src/vllm/model_executor/models/inkling2_loop_ops.cpp:317-388`).
   This CPU arm has no `layers::MlpGateUpMethodBase` or `vt::MergedGemmGroup`
   call site; do not invent one. The host-f32 graph keeps its `Dot`
   accumulation, which mirrors ggml's double accumulator
   (`inkling2_loop_ops.cpp:100-105`).
5. **Dtype rule.** One model dtype is inherited by every layer. An `f32`
   scratch buffer is an annotated exception with a one-line reason at its
   declaration. The `inkling2_loop` CPU arm keeps f32 values; `kolibri1` keeps
   bf16 values. Neither arm widens a stored block into a resident master.
6. **Caching policy.** The `kolibri1` cache stays bounded by
   `VT_KOLIBRI1_DEQUANT_CACHE_MB`; unset derives a budget from host memory,
   `0` disables, and an entry larger than the budget is never stored
   (`kolibri1_dequant_cache.h:76-87,468-526,569-602`). Reuse that policy for
   GGUF slabs rather than adding a second knob. Eviction is LRU; a `Lease`
   holds the bytes across the GEMM. An allocation failure degrades to the
   uncached path without changing the decoded bits.

## Risks

- **Memory bandwidth.** Per-use decode repeats work the master path pays once
  at load. At H=2304, I=1152, 24 layers, top-8 of 128, `inkling2_loop` runs
  7.96 M weight elements per expert and about 1.53 G element decodes per
  token; `kolibri1` at 384 experts, top-6 and 50 blocks runs about 1.18 G
  element decodes per token. Decode cost can offset the RSS win. Measure both
  axes; do not assume the smaller footprint is faster.
- **Bit-exactness.** The master path decodes once and then accumulates. Decode
  at use must call the same decoder with the same single rounding to bf16, and
  the consumer must keep its current accumulation order. A different rounding
  or a reordered reduction moves near-tie tokens. Reject any tolerance widening.
- **Thread safety.** `kolibri1` entries own their bytes and return leases;
  eviction cannot recycle a live block. `inkling2_loop` runs a bounded row pool.
  A shared scratch buffer without ownership would let one worker clobber
  another's rows. Keep scratch per call or lease-owned.
- **NUMA and first touch.** mmap pages follow first touch. The `inkling2_loop`
  gate needed interleaved allocation to fit on a four-node host; an
  un-interleaved load hit the OOM killer. Prefault at load or apply an explicit
  interleave policy, and keep first-touch faults out of the timed prefill.
- **Large batches.** Top-k touches nearly every expert when batch × top-k
  approaches the expert count. On that arm, on-demand decode pays for most of
  the weights and the residency win shrinks. State the batch size at which the
  arm is measured; do not extrapolate a single-token result.
- **Cache threshold.** A budget below the 16 GiB knee thrashes and performs no
  better than the uncached path. A host that cannot hold the knee must run the
  uncached path, not a sub-knee cache.

## Evidence

- Cross-model research report: `/tmp/weight-residency-research/REPORT.md`
  (read-only; 2026-11-25). It records the inventory, the existing seams, the
  two cost estimates and the four risks above.
- Measured `inkling2_loop` peak: about 106.7 GB anonymous RSS for a 16.6 GB
  Q4_K_M file, from the rowless 2026-11-25 owed issue in
  `/tmp/inkling2-w1/.agents/issues/_owed/` titled "inkling2_loop CPU:
  dequantize expert weights on demand instead of resident f32 masters".
- `kolibri1` eager bf16 master: 384 experts × 50 blocks × 3,932,160 elements ×
  2 B, about 144.96 GB for experts plus about 4.5 GB for the remaining tensors,
  from the rowless 2026-11-25 owed issue in
  `/tmp/kolibri11-u3/.agents/issues/_owed/` titled "dequantize-on-demand for
  the kolibri1 GGUF weight path".
- TT-side findings that motivate avoiding a second full-width copy:
  `ISSUE-LOCAL-01M54CJVSXAW32PB9AVKGJG2RH` (shadow drop re-stages evicted
  expert weights) and `ISSUE-LOCAL-01M4D5W0HSEPNP26AT30CEP874` (empty-environment
  crash witnessed by the kolibri1 dequant-cache probe). These are TT evidence,
  not GGUF residency measurements; the GGUF number is the rowless issue above.

## Tests to port

| Tier | Test | Requirement |
|---|---|---|
| Unit | `tests/vllm/test_gguf_dequant.cpp` | Decode from a borrowed mmap span equals decode from the file span, byte-identical, for Q8_0/Q4_K/Q5_K/Q6_K/NVFP4 |
| Unit | `tests/vllm/test_gguf_keep_quant.cpp` | Routing totality is unchanged; a borrowed block view reports the stored dtype and keeps the bytes alive after the reader closes |
| Unit | extend `tests/vllm/test_gguf_qwen36_loader.cpp` | No full-width master is allocated for a keep-eligible tensor; a ragged K is refused by name |
| Unit | `kolibri1` dequant-cache suite | Lease outlives eviction; the disabled and oversized paths decode the same bits; the budget policy constants hold |
| Parity | `tests/parity/test_qwen36_gguf_engine.cpp` | Exact-token gate unchanged; `VT_CPU_REF=1` still reproduces the historical load |
| Parity | `kolibri1` and `inkling2_loop` gates in their owning worktrees | Same prompts, same artifact, same token count; any divergence is adjudicated at the first index, never by widening a band |
| Memory | same-binary A/B with `/usr/bin/time -v` | Peak RSS drops against the master arm on the same artifact; report the value and ratio |

## Gates

1. **Correctness first.** Every exact-token gate stays byte-identical for its
   own artifact. No throughput or RSS result is accepted while a token gate is
   red.
2. **Losslessness.** Resident stored bytes equal the file bytes, and decoding
   a resident block equals decoding the same block from the file.
3. **Residency.** No loader in scope allocates a full-width f32 or bf16 master
   for a quantized tensor. Norms, router biases and vectors keep today's
   expansion and are listed explicitly.
4. **Oracle stability.** `VT_CPU_REF=1` and the cache-disabled arm reproduce
   the current decoded bytes bit for bit.
5. **Performance.** Report decode, prefill and peak RSS on an idle host with a
   same-binary A/B and at least three repetitions. Never declare a ceiling;
   an apparent limit stays open with the next traceable hypothesis.
6. **No dead code.** Each new load path is reached from `ModelRegistry::Forward`
   through the model loader on its default configuration. A unit test that
   constructs a view by hand does not prove reachability.

## Stop conditions

- Stop with `NEEDS_DECISION` if an exact-token gate diverges at an index that
  a logit dump shows is not a near-tie.
- Stop with `NEEDS_DECISION` if the work needs a change to a shared seam another
  row owns, or if the developer asks for bf16 masters on the CPU arm.
- Stop with `NEEDS_CONTEXT` if an oracle revision or checkpoint cannot be
  verified at the pin used by the gate.
- Do not stop at a correctable test failure. Do not widen a tolerance or
  regenerate a golden to make a gate pass.

## Owed

- The rowless 2026-11-25 issue in `/tmp/inkling2-w1/.agents/issues/_owed/`
  (dequantize expert weights on demand instead of resident f32 masters) is
  listed under `## Owed` in
  `/tmp/inkling2-w1/.agents/specs/inkling2-loop-w1-cpu-forward-and-token-gate.md`.
  It is not canonical at `ee9c3de77`; this leaf does not claim it.
- The rowless 2026-11-25 issue in `/tmp/kolibri11-u3/.agents/issues/_owed/`
  (dequantize-on-demand for the kolibri1 GGUF weight path) is the kolibri1
  loader defect's owed-issue linkage. It is referenced under `## Owed` in
  `/tmp/kolibri11-u3/.agents/specs/kolibri-1-1-u3-indexed-attention.md`, and its
  own record says U3 must not rewrite the loader. This leaf is the owner that
  work waits for; both issue IDs are deliberately not spelled here because
  they do not resolve in this checkout.
- The `inkling2_loop` oracle pin, second architecture arm and throughput axis
  stay owed to the owning candidate-port row.

## Now

SPEC PHASE — spec and issue committed; no implementation. The owning row stays
`PARTIAL` in `engine-matrix.md` until an implementation wave lands. Next step:
a fresh implementer works one arm first, captures the red gate, then makes the
minimum loader change and reruns the focused and full gates.

## Git integration

This phase intentionally lands a base-reachable committed spec before the
implementation helper starts. The repository default of one pull request does
not apply to this split: the spec must be reachable from `main` before that
helper can claim its row. No push occurs in this phase.

## Decision

The first unit is one model and one arm, not a new shared seam. The residency
decision and the span decoder already exist; the consumption loops are
model-local. Adding a model-facing "stored type at use" tensor abstraction now
would add an unproven seam ahead of the first measured result.
