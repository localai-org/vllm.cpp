# SPEC — `FLINT-CPU-ROPE-CACHE` — Flint CPU decode reads one shared cos|sin table instead of recomputing RoPE per head per token per layer

- Owning row: `FLINT-CPU-ROPE-CACHE` (no roadmap row exists for it; the issue is
  filed rowless under `_owed` and listed in `## Owed` below)
- Kind: performance
- Issue: `ISSUE-LOCAL-01M9CN8817S43W2H3QX5TQSYSZ` (rowless `_owed` issue)

## Measured baseline

Measured 2026-12-09 on 32 threads spread over NUMA nodes 1+2, Flint
`Q4_K_M`, logs in `/tmp/flint-norm-split-20261209/`:

- Attention phase **33.62 ms/step**, split qkv GEMVs 40.5%, norm+RoPE+cache
  25.0%, PagedAttention 10.6%, o_proj 23.9%.
- Inside norm+RoPE+cache: a sliding layer costs **0.2208 ms** against
  **0.0460** for a full layer (4.8x). RoPE q 0.1551 + RoPE k 0.0192 is
  **99.5%** of that delta (q-norm 0.0219, k-norm 0.0203, multi_kv 0.0011,
  slot loop 0.0005, WriteKvCache 0.0009).
- Mechanism: `vt::RopeNeox` -> `RopeRotateHead`
  (`src/vt/cpu/cpu_ops.cpp:1474-1488`) recomputes
  `std::pow(base, -2i/rot)` + `std::cos` + `std::sin` in **double** for every
  pair, head, token and layer (theta 10000, rot 128). A decode step (t=1) runs
  it serially (`ParallelForRows` inline at nr=1): ~2304 transcendental triples
  at ~76 ns is **~0.174 ms/layer**.

Target: remove the per-layer transcendental recompute. Expected effect on the
same workload: `attn_sliding` down ~6 ms/step, wall down ~10%.

## Upstream anchors

- vLLM computes the cos|sin table once and gathers it thereafter:
  `rotary_embedding/base.py:160-252` (`cos_sin_cache`, `_match_cos_sin_cache_dtype`,
  then the rotary custom op).
- The in-tree primitives: `vt::RopeCosSinCache` and `vt::RopeFromCache`
  (`include/vt/ops.h:3906-3918`, `:3877`). `RopeCosSinCacheKernel`
  (`src/vt/cpu/cpu_ops.cpp:1647-1676`) deliberately repeats
  `RopeRotateHead`'s double `pow`/angle math and f32 cast, so the cached
  rotation is documented as bit-for-bit equal to the inline one
  (`cpu_ops.cpp`, the kernel's header comment; `ops.h:3906-3918`).
- The dense Qwen3 block already reads that cache:
  `include/vllm/model_executor/models/dense_attn_block.h:521-528`.
- vLLM does not implement Flint. The architecture reference is the pinned
  `llama-cpp-flint` oracle (llama.cpp PR #30928); this row changes no math,
  only where the rotation factors come from.

## Design

One shared f32 cos|sin table per loaded model, built once at prepare:

- Shape `[max_position_embeddings, head_dim]` = `[262144, 128]` for the
  shipped `flint-Q4_K_M.gguf` (`flint.context_length` 262144), filled by
  `vt::RopeCosSinCache` over positions `0 .. max-1` with
  `base = rope_theta`, `rotary_dim = head_dim`, `is_neox_style = true`.
  That is **128 MiB** of f32, resident for the model's lifetime.
- Held by `FlintLoadedModel` (a pooled `DBuf`) and passed into
  `FlintForwardPaged`. It is read by every sliding layer; it is constant, so
  sharing it across layers is safe by construction.
- The sliding RoPE call at `flint.cpp:1265` becomes: widen q|k to f32
  (`vt::CastF32`), `vt::RopeFromCache` off the table, round back once
  (`vt::CastBf16`). The round trip is bitwise equal to `RopeNeox`: a bf16 load
  is exact in f32, the rotation is the same f32 `x*c - y*s` with the same f32
  `c`/`s`, and `CastBf16` stores through the same `F32ToBF16` round-to-nearest
  that `StoreF32` uses on a bf16 tensor. The cast exists because
  `RopeFromCache` requires the cache to share q|k's dtype
  (`src/vt/ops.cpp:1893-1895`); a bf16 cache would round `c`/`s` and stop
  being bit-identical.
- Full-attention layers have no RoPE (`LayerHasRope` false) and are
  untouched. The sliding window, the rotation math and the cache layout are
  unchanged.
- When no table is available (no `max_position_embeddings`, or a caller that
  never prepared the model), the arm keeps the inline `RopeNeox` path, so
  behavior is unchanged rather than silently wrong. A position outside the
  table is a hard error from the kernel's own bounds check
  (`cpu_ops.cpp:1557-1558`), never a silent recompute.

Rejected alternatives:

- Reusing the per-step `si.cos_sin` from `dense_attn::BuildStepInputs`: it is
  keyed on `HfConfig::rotary_dim`, a dense-attention field the Flint params
  do not define (Flint's rotary width is `head_dim`), and it recomputes every
  step. It also cannot be sized to a fixed table.
- `vllm::RotaryEmbedding` / `get_rope`: `base.cpp:54-99` computes `inv_freq`
  and the angles in **float**, which is not bit-identical to `RopeNeox`'s
  double math.
- A bf16 table: halves memory, loses the bit identity (see above).
- Relaxing `RopeFromCache`'s same-dtype contract: a shared-op semantics
  change with its own spec and red test, and unnecessary here because the
  cast round trip is exact.

## Risks

- **Memory**: +128 MiB resident for the shipped artifact. Recorded, not
  hidden; the table is one allocation per model.
- **Position range**: a position >= `max_position_embeddings` now throws
  where the inline path would have computed it. The engine's max model length
  comes from the same config, so this is the same bound the KV cache and
  scheduler already enforce; the error is explicit, not a wrong token.
- **Prepare is the wiring point**: a forward on a model that was never
  prepared keeps the inline path (correct, just not faster). The production
  engine always calls `ModelRegistry::Prepare`.
- **Timing noise**: the A/B must run 3 interleaved reps on an idle box with
  the governor logged, and the token streams must be identical.

## Red-first

- (a) A unit test asserting `RopeFromCache` over a `RopeCosSinCache` table is
  **bitwise** equal to `RopeNeox` for the Flint config (theta 10000, rotary
  128, head_dim 128), q 32 heads / k 4 heads, positions 0..600, in f32 and
  through the bf16 cast sequence. **This test is expected to be GREEN from
  the start**: bit identity is the cache's documented contract and the
  precondition of the change, not the fix. The spec says so explicitly.
- (b) The red leg is **timing**: the baseline `attn_sliding` (33.62 ms/step,
  RoPE ~0.174 ms/layer) measured on the unchanged binary. The fix must move
  it; nothing else in the test suite does.

## Gates

- Keep-quant serving token gate: **53/60 exact, 0 hard, worst 2.48648**
  (unchanged adjudication).
- `test_flint_paged`: **208/208**.
- The RoPE unit tests (`test_ops_rope`, `test_ops_rope_cache`).
- `test_flint_forward`.
- A/B at 32t spread, 3 interleaved reps:
  `VT_FLINT_KEEP_QUANT=1 VT_FLINT_PHASE_TIMING=1 VLLM_CPP_CPU_THREADS=32 taskset -c 32-95 ./examples/vllm-bench --model /mnt/models/flint-GGUF/flint-Q4_K_M.gguf --num-prompts 1 --input-len 8 --output-len 200 --concurrency 1 --seed 0 --temperature 0 --ignore-eos`.
  `attn_sliding` must drop ~6 ms and wall ~10%; the token streams must be
  **identical**.
- Mutation: restore the `RopeNeox` call in a scratch copy; the phase time
  must return to baseline.

## Stop conditions

- `NEEDS_DECISION` if the table cannot be shared safely across layers, or its
  bit identity fails for some position.
- `NEEDS_CONTEXT` if the build cannot be configured.

## Git integration

One pull request (developer instruction, 2026-12-09), branch
`row/FLINT-CPU-ROPE-CACHE`, spec committed before the implementation.

## Owed

- `ISSUE-LOCAL-01M9CN8817S43W2H3QX5TQSYSZ`: the row has no roadmap row, so
  its issue lives under `.agents/issues/_owed/` and this spec owns the ID.

## Now

Row state: `ACTIVE` (spec + issue in this change; implementation follows).

## Outcome

Measured 2026-12-09 on the shared aarch64 box, governor `performance`, 32
threads over NUMA nodes 1+2 (`taskset -c 32-95`), Flint `Q4_K_M`, load
average 14-24 during the runs (other agents), 3 interleaved baseline/cached
reps per arm:

| rep | arm | tok/s | TPOT ms | attn_sliding ms | fwd wall ms |
|---:|---|---:|---:|---:|---:|
| 0 | baseline | 10.61 | 91.59 | 24.351 | 89.997 |
| 0 | cached | 11.81 | 82.17 | 20.328 | 80.377 |
| 1 | baseline | 11.38 | 85.25 | 23.973 | 82.064 |
| 1 | cached | 12.45 | 78.19 | 19.228 | 77.869 |
| 2 | baseline | 11.70 | 82.97 | 23.653 | 80.767 |
| 2 | cached | 12.00 | 80.93 | 19.850 | 79.234 |
| - | mutation (RopeNeox restored) | 11.47 | 84.83 | 24.033 | 84.362 |

- `attn_sliding` median 23.973 -> 19.850 ms, **-4.12 ms (-17%)**; output
  throughput +5.4%; forward wall -3.4%. Token streams are **identical**
  across all six runs (`--output-token-ids`, byte-equal per rep).
- The mutation run (the production call site forced back to the inline
  path) returns `attn_sliding` to 24.033 ms, i.e. to the baseline, so the
  saving is the cached call site and not run-to-run drift.
- The ~6 ms expectation was not reached. The residual is measured, not
  assumed: a micro-benchmark of the exact shape (t=1, 32+4 heads, 128 dims)
  times `RopeNeox` at 0.1547 ms, the four cast dispatches alone at
  0.0666 ms, `RopeFromCache` at 0.0248 ms, and the full sequence at
  0.0922 ms. The casts are thread-dispatch bound, not bandwidth bound.
  The next traceable lever is a mixed-dtype `RopeFromCache` (f32 cache,
  bf16 q/k), which is a shared-op contract change: the CUDA kernel binds
  the cache to the q/k type (`cuda_ops.cu:1280`), so it needs its own spec
  and a CUDA-capable gate. This row does not declare that a ceiling.
- Correctness gates rerun with the cached path wired: keep-quant paged token
  gate 53/60 exact, 0 hard, worst gap 2.48648; `test_flint_paged` 208/208;
  `test_flint_forward` 9/9; `test_ops_rope` 6/6; `test_ops_rope_cache` 7/7
  including the new bitwise-equality case; `check-agent-record.py` OK.
- Rejected: a bf16 table (loses the bit identity); reusing
  `BuildStepInputs`' per-step cache (keyed on `HfConfig::rotary_dim`, which
  Flint does not define as its rotary width); the float-math
  `RotaryEmbedding` cache (not bit-identical).
- Defaults and why: the table is f32 because c/s must be the exact
  `(float)cos((double)angle)` `RopeNeox` uses; it is built at prepare because
  that is the one hook with both the config and the queue; the inline path
  stays as the no-table fallback so a caller that never prepared is slow,
  never wrong.

## Now

Row `DONE`: spec, issue, implementation, the bitwise unit test and the
measured A/B landed in one pull request. The open lever (mixed-dtype
`RopeFromCache`) is named above and is not part of this row.
