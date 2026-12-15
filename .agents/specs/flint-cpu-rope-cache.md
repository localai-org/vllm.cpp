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
  (`src/vt/cpu/cpu_ops.cpp:1647-1673`) deliberately repeats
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
  (`src/vt/ops.cpp:1895-1896`); a bf16 cache would round `c`/`s` and stop
  being bit-identical.
- Full-attention layers have no RoPE (`LayerHasRope` false) and are
  untouched. The sliding window, the rotation math and the cache layout are
  unchanged.
- When no table is available (no `max_position_embeddings`, or a caller that
  never prepared the model), the arm keeps the inline `RopeNeox` path, so
  behavior is unchanged rather than silently wrong. A position outside the
  table is a hard error from the kernel's own bounds check
  (`cpu_ops.cpp:1554-1555`), never a silent recompute.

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
  `test_flint_forward` 9/9; `test_ops_rope` 6/6; recorded at the time as
  "`test_ops_rope_cache` 7/7 including the new bitwise-equality case".
  **2026-12-15, falsified with provenance (fresh review F1): that count
  miscounted this row's own tree.** This row's own perf commit
  (`d01bb72e3`, rebased to `3fdc58e0c`, whose diff shows
  `tests/vt/test_ops_rope_cache.cpp` `+186` lines) added TWO bitwise cases —
  `:376` "rope_from_cache over RopeCosSinCache is bitwise RopeNeox (flint
  shape)" and `:462` "…at far positions" — on top of the six base cases, so
  the tree already had **8** cases before the `4146f9796` rebase. Nothing
  changed in that file between bases `39786ce9b9` and `4146f9796`: the
  base-range log is empty (`git log 39786ce9b9..4146f9796 --
  tests/vt/test_ops_rope_cache.cpp`) and both base blobs are
  `85ddf8106ef3c1e64f717ba04831e62aeff73d8f` (`git rev-parse
  39786ce9b9:… 4146f9796:…`). The count 8 belongs entirely to this row; the
  2026-12-15 re-adjudication re-measured **8/8** cases, 6704 assertions;
  `check-agent-record.py` OK.
- Rejected: a bf16 table (loses the bit identity); reusing
  `BuildStepInputs`' per-step cache (keyed on `HfConfig::rotary_dim`, which
  Flint does not define as its rotary width); the float-math
  `RotaryEmbedding` cache (not bit-identical).
- Defaults and why: the table is f32 because c/s must be the exact
  `(float)cos((double)angle)` `RopeNeox` uses; it is built at prepare because
  that is the one hook with both the config and the queue; the inline path
  stays as the no-table fallback so a caller that never prepared is slow,
  never wrong.

## Re-adjudication at 4146f9796

Rebased from `1521714e5` onto `origin/main` `4146f9796` and re-adjudicated on
2026-12-15, because #3620 (`e7c5944b1`, `FLINT-KQ-ROUTED-GROUPED`, with the
#3619 stage2-gate test) landed in the same files this row touches and moved
the decode step cost every recorded delta was measured against.

- **Rebase resolution**: clean, zero conflicts. #3620's grouped routed-expert
  call site (`g_routed_grouped_calls`, `flint.cpp:1039-1045`) and this row's
  shared table (`rope_cache` staging + `BuildRopeCache`,
  `flint.cpp:1254-1353, 1575-1602`) co-exist, neither side's logic deleted.
  The rebased row hunks are hunk-normalized identical to `1521714e5`'s
  (`git diff 3fdc58e0c^ 3fdc58e0c` against `git diff d01bb72e3^ d01bb72e3`,
  +/− lines byte-equal apart from context drift). The keepquant filter is 2/2
  cases green, which includes #3620's stage2-gate case ("a decode step reaches
  the grouped routed branch and matches the per-expert path bitwise"), so the
  merged tree keeps both levers reachable.
- **The 2026-12-08/09 tables above stay as history and are falsified by
  provenance, not rewritten.** They describe the pre-#3620 step cost:
  `attn_sliding` at 23.97/19.85 ms and 10.6-12.5 tok/s belong to an expert
  loop that scanned all 256 experts per layer. On the rebased tree the decode
  step runs the grouped GEMM (`moe_routed` ~15-16 ms, forward wall ~61-64 ms
  in the same zone), so those absolute numbers no longer describe the step.
- **Correctness re-verified at rebased head `463931d80`** (clean Release
  build, logs in `/tmp/flint-rope-cache-rebase-logs/`, one log per gate):
  keep-quant paged token gate **53/60 exact, 7 near-tie, 0 hard, worst gap
  2.48648** — identical to the recorded adjudication, in production scalar
  mode and under `VT_CPU_PAGED_ATTN_NEON=1` (that lane stays opt-in);
  `test_flint_paged` 4/4 cases, **208/208** assertions; `test_flint_forward`
  **9/9**; `test_ops_rope` **6/6**; `test_ops_rope_cache` **8/8** cases,
  6704 assertions, including the bitwise `RopeFromCache == RopeNeox` cases.
  The six A/B bench token streams are byte-identical (md5
  `0385c3bffc566dccb925f76916a7b70e`). Pitfall recorded: invoking the whole
  `test_flint_gguf` binary under an outer `VT_FLINT_KEEP_QUANT=1` makes the
  non-keepquant CPU reference-arm case throw by design (its error names the
  reload); the token gate runs under the `--test-case='flint keepquant:*'`
  filter, which sets the env in RAII.
- **Perf re-adjudicated per this spec's own methodology** (thalia, governor
  `performance`, 32 threads `taskset -c 32-95` NUMA nodes 1+2, 3 interleaved
  reps per arm, mutation = the production call site forced back to the
  inline `RopeNeox` in the scratch tree `/tmp/flint-rope-cache-mut`; box
  otherwise idle, host load average 5-19 was self-load only, recorded as the
  contention state):

  | rep | arm | tok/s | TPOT ms | attn_sliding ms | decode fwd wall ms |
  |---:|---|---:|---:|---:|---:|
  | 0 | cached | 15.94 | 61.14 | 18.940 | 61.215 |
  | 0 | mutation (RopeNeox restored) | 15.68 | 62.24 | 21.944 | 62.328 |
  | 1 | cached | 15.73 | 62.00 | 19.134 | 62.076 |
  | 1 | mutation | 15.14 | 64.53 | 22.927 | 64.606 |
  | 2 | cached | 16.03 | 60.83 | 19.215 | 60.907 |
  | 2 | mutation | 15.95 | 61.10 | 21.877 | 61.196 |

  Medians (per-rep decode-step means over the 199 batch=1 steps):
  `attn_sliding` 21.944 -> 19.134 ms, **−2.810 ms (−12.8%)**; decode forward
  wall 62.328 -> 61.215 ms (−1.8%); output throughput 15.677 -> 15.943 tok/s
  (+1.7%); TPOT 62.24 -> 61.14 ms. Within-arm spread is ~0.15 ms (cached) and
  ~0.5 ms (mutation), so the phase delta is several times the run-to-run
  noise, and the mutation arm reddens the phase counter back toward the
  inline cost exactly as the spec's mutation gate requires.
- **Keep decision**: the lever still earns its keep on the rebased step. The
  reduced share (−17% -> −12.8% of `attn_sliding`, +5.4% -> +1.7% tok/s) is
  the expected consequence of the cheaper post-#3620 step, not a sign change
  or a noise-level effect: the binding claims — bitwise-identical outputs and
  a phase delta far above noise — both hold at `4146f9796`.

## Now

Row `DONE`: spec, issue, implementation, the bitwise unit test and the
measured A/B landed in one pull request. The open lever (mixed-dtype
`RopeFromCache`) is named above and is not part of this row.
