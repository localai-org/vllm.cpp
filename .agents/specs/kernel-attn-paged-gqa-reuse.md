# SPEC — `KERNEL-ATTN-PAGED-GQA-REUSE` — dequantize each K/V element once per (token, kv-head) in the paged CPU attention kernel

- Owning row: none in the roadmap. The row id is tracked under `## Owed`
  below with a rowless local issue.
- Kind: performance (bit-identical restructure; the correctness contract is
  byte-identity against the pre-change scalar body).
- Status: MEASURED, NOT LANDED. Both candidate designs are bit-identical and
  SLOWER on the target workload; the kernel is unchanged. See `## Outcome`.
- Issue: `ISSUE-LOCAL-01M9BJ58QH2MSCE045FZ9M6KZX` (rowless `_owed` local issue).

## The measured/derived facts

- `src/vt/cpu/cpu_paged_attn.cpp` parallelizes over (token, q-head) units
  (`cpu_paged_attn.cpp:349-350`). For a unit it maps `g = h / qpk`
  (`:387`) and then runs three passes over the window's keys: the K dot
  (pass 1), exp/denominator (pass 2), and the V accumulation (pass 3).
- Every K/V element of a key row is therefore loaded and dequantized
  `qpk` times per token, once per q-head sharing the kv-head.
- Flint is `hq=32, hkv=4` (`qpk=8`), `d=dv=128`, sliding window 513,
  bf16 KV cache. Per token per sliding layer:
  - distinct KV bytes: `4 kv-heads x 513 keys x 128 elem x 2 B x 2 (K+V)`
    = 1,050,624 B ~ 1.05 MB;
  - bytes actually read today: `32 x 513 x 128 x 2 x 2` = 8,404,992 B
    ~ 8.4 MB.
  So 8x the distinct traffic, and 8x the dequantization work.
- The decode step is the serving regime: batch-1 decode is 32 units at
  `hq=32`, so the waste is on the critical path of every step.

## Upstream anchors

The pinned vLLM is the reference. The local vLLM checkout available here is
at `e126687a9a` (the parity pin is `a7c23ac96d`, `.agents/upstream-sync.md`'s
`parity-pin` block; the pinned object is not in the local checkout), so the
line numbers below are the checkout's and are recorded as such.

- `vllm/v1/attention/backends/cpu_attn.py:316` (`num_queries_per_kv =
  num_heads // num_kv_heads`), `:352-355` (the KV cache is
  `[num_tokens, num_kv_heads, head_size]` per side), `:380-384` (the cache
  view keeps `num_kv_heads` as the row axis of a page).
- `vllm/v1/attention/backends/flash_attn.py:870` (same `num_queries_per_kv`),
  `:963-966` (KV cache shape), `:1734` (the FA3 split heuristic sizes work
  by `num_reqs * num_kv_heads * cdiv(num_queries_per_kv, q_tile_size)` — the
  kv-head is the reuse unit upstream too).
- The kernel's own header anchor: `flash_attn.py @ e24d1b24`
  (`cpu_paged_attn.cpp:1-8`).

## Deliverable

A two-phase paged CPU attention kernel, same kick pool, same per-output-row
arithmetic:

1. **DEQUANT phase** over units `(token, kv-head, page)`:
   - the page-table slice is resolved once per token (it does not depend on
     head);
   - for each page of the window, walk its in-window keys and write the K row
     (`d` f32) and the V row (`d_v` f32) into a per-`(token, kv-head)`
     scratch buffer, dequantizing each element exactly once with the same
     `KvElem<kind>` the scalar body uses.
2. **COMPUTE phase** over sub-units `(token, kv-head, q-chunk)`:
   - keys are NOT sub-split: the running max, the denominator and the V
     accumulator are strictly sequential in ascending `j`, so a segmented
     sum would change the bits;
   - the only bit-safe sub-axis is q-heads. `qchunk` q-heads of one kv-head
     share one scratch group; `qchunk=1` restores exactly today's 32 units.
   - each sub-unit runs the unchanged pass 1/2/3 against the read-only
     scratch: same q row, same ascending key order, same f32 values
     (`BF16ToF32(cache byte)` computed once instead of 8x), same probs
     array, same running max seeded at `sink_p[h]` and `exp(sink-m)`
     denominator, same denom/acc order, same `StoreRowF32`.

### Bit-identity argument

For every output row `(t, h)`:

- the q row is the same `WidenRowToF32` result;
- in pass 1 the dot is `sum_e q[e] * KvScratch[(j-jmin)*d + e]` in ascending
  `e`, and `KvScratch[(j-jmin)*d + e]` is *defined* as
  `KvElem<kind>(k_base, kbase+e, k_scale)`, the same expression in the same
  order, evaluated once and reused. Floating-point addition is not
  reassociated: the sequence of `dot += q[e]*x` is the same sequence on the
  same values;
- pass 2 and pass 3 are textually shared between the old and the new walk
  (see design), so the exp/denominator/inverse and the `acc[e] += pw * y`
  order are the same code;
- `m` stays per q-head: it is seeded at `sink_p[h]` inside the q-head loop
  and is never hoisted to the kv-head group;
- `StoreRowF32` is unchanged.

The scratch element is bit-equal to the cache element because it stores the
`float` return of `KvElem` unchanged (no rounding, no arithmetic).

## Non-goals

- No change to the NEON/BFDOT lane. `use_scratch` requires the scalar lane
  (`!neon_active`), so the opt-in vector lane keeps its current per-unit walk
  and stays the third arithmetic mode it already is. Extending the scratch to
  it is a possible follow-up, not this row.
- No change to the block-table bounds check, window math, sink semantics,
  softcap, fp8 scales, varlen handling, or `StoreRowF32`.
- No production env knob. `qchunk` is an internal constant (a temporary
  measurement knob is removed before landing).
- No change to `tests/vllm/models/test_flint_paged.cpp` or any other row's
  records.

## Design

Inside `PagedAttentionKernel`:

- Precompute per token `jmin`, `jmax`, window length, and the page prefix, in
  the same O(total_q) pass that already fills `tok_pos/tok_slen/tok_req`.
- Scratch: `K` `[sum_t hkv*len_t*d]` and `V` `[sum_t hkv*len_t*d_v]` f32,
  offset per `(t, g)` by a per-token prefix. Allocated with
  `new float[n]` (uninitialized) because phase 1 writes every element, so a
  value-initializing vector would touch the whole buffer for nothing.
- Capacity: a fixed cap (128 MiB combined). Beyond it (long full-attention
  contexts, large prefills) the call falls back to the existing per-unit walk
  unchanged. Sliding-window decode fits comfortably (Flint: ~2.1 MB).
- Phase 1 is `ParallelForRows` over the flat `(t, g, page)` units, mapped by
  `std::upper_bound` on the per-token prefix; each page writes a disjoint key
  range of its group's scratch, so there is no write race. The following
  `ParallelForRows` for phase 2 is a full fork-join, i.e. the barrier.
- Phase 2 is `ParallelForRows` over `total_q * (hq/qchunk)` sub-units. It runs
  the shared pass helpers with a linear scratch accessor.
- False sharing: scratch is written only in phase 1 and read-only after the
  barrier; group regions are `len*(d+dv)` floats apart (263 KB each at Flint's
  window), far above a cache line.
- Partial first/last pages: phase 1 clips `j` to `[max(jmin, pb*bs),
  min(jmax, (pb+1)*bs-1)]`, so the scratch is filled exactly for
  `jmin..jmax`.
- Sink: the pass-1 seed and pass-2 seed stay inside the per-q-head loop.

## Gates

Correctness first, then performance.

1. `test_ops_paged_attn_dtype` extended with a GQA decode case:
   `total_q=1, hq=32, hkv=4 (qpk=8), d=dv=128, block_size=32, window {512,0},
   seq_len=600, sink present, bf16 KV`; the windowed leg is exercised
   (`jmin=87`, 17 pages, partial first and last pages). The reference gains the
   sink seed (only when `attn_sink != nullptr`; absent, its arithmetic is
   unchanged), byte-identity via `memcmp`.
2. `test_ops_paged_attn` (all cases).
3. `test_flint_paged` 208/208, including the near-tie band.
4. The keep-quant serving token gate (`test_flint_gguf`, `VT_FLINT_KEEP_QUANT=1`)
   must stay 53/60 exact, 0 hard, worst 2.48648.
5. MiMoV2 sink gates (mandatory for any kernel-region change).
6. The NEON sweep, with the scalar body as oracle.
7. `scripts/agent-preflight.sh`, `scripts/check-agent-record.py`, commit
   style/trailers, `scripts/agent-pr-body.py`.

## Performance evidence

A/B on the same binary and model (`flint-Q4_K_M.gguf`, `VT_FLINT_KEEP_QUANT=1`,
`VT_FLINT_PHASE_TIMING=1`, `VLLM_CPP_CPU_THREADS=32`, `taskset` in the CPU bench
zone, idle-gated, governor logged, 3 interleaved repetitions):

```
vllm-bench --model /mnt/models/flint-GGUF/flint-Q4_K_M.gguf --num-prompts 1 \
  --input-len 8 --output-len 200 --concurrency 1 --seed 0 --temperature 0 --ignore-eos
```

Record `attn_sliding`, `attn_full`, wall and tok/s for the base binary and the
scratch binary, at `qchunk=1` and at a larger `qchunk` when cheap. The `f`
estimate is the attention-phase speedup; classify it as load-bound (ceiling
~1.67x of the step) or dot-chain-bound (~1.1-1.3x).

Mutation: in a scratch copy, make each sub-unit dequantize its own K/V (disable
the shared scratch), rebuild, and show the measured benefit disappears; then
restore.

## Risks/decisions

- **f32 scratch is 2x wider than the bf16 cache.** With `qchunk=1` the total
  bytes read in phase 2 may not drop (16.8 MB vs 8.4 MB); only `qchunk>=2`
  shrinks them. Both are measured; `qchunk` is chosen from the measurement.
- **Scratch is O(seqlen) on full-attention layers.** The 128 MiB cap falls
  back to the old path instead of failing.
- **Parallelism of phase 1.** Page-level units keep decode's 4 kv-head groups
  from serializing the dequant on 4 threads (Flint: 4 groups x 17 pages = 68
  units).
- **`m` hoisting.** The named correctness trap: a per-group max would change
  every head's softmax. The test has per-head sinks and per-head-distinct
  queries so it detects it.
- **Window clip per token.** `jmin/jmax` depend only on `(p, seqlen)` and are
  shared across heads, exactly as today.
- **q-chunk mapping.** `qchunk` must divide `qpk` so a chunk never spans two
  kv-heads; otherwise fall back to `qchunk=1`.

## Stop conditions

- `NEEDS_DECISION` if bit-identity cannot be preserved without changing the
  scalar reference.
- `NEEDS_CONTEXT` if the build cannot be configured.

## Git integration

- One pull request for spec and implementation (developer instruction for
  this task).
- Worktree `/tmp/tt-attn-gqa`, branch `row/KERNEL-ATTN-PAGED-GQA-REUSE`, base
  `origin/main`.
- Push to `mine`, open one PR, never merge.

## Owed

- `ISSUE-LOCAL-01M9BJ58QH2MSCE045FZ9M6KZX` (created in this flow): the rowless local issue for this
  work. The row id `KERNEL-ATTN-PAGED-GQA-REUSE` has no roadmap row; this spec
  and its issue are the record.
- The NEON/BFDOT lane was excluded from the experiment (`use_scratch` required
  the scalar lane). With the reuse rejected (see `## Outcome`) nothing is owed
  there.

## Outcome

Both designs were implemented, proven bit-identical, and measured. Both lose.
The kernel was reverted; only the extended dtype test remains.

### Design A (the prescribed two-phase scratch)

Dequantize `(token, kv-head)` K/V into f32 scratch, then run the passes per
q-head over read-only scratch. Bit-identity: the dtype gate passes 196/196 at
every `qchunk` (1/2/4/8), including the new GQA decode case.

A/B: same binary shape, `flint-Q4_K_M`, `VT_FLINT_KEEP_QUANT=1`,
`VT_FLINT_PHASE_TIMING=1`, `VLLM_CPP_CPU_THREADS=32`, `taskset 32-95`,
input-len 8 / output-len 200, medians of 3 interleaved repetitions, 199
steady-state steps each:

| config | attn_sliding (ms) | attn_full (ms) | total (ms) | tok/s | ratio (total) |
|---|---|---|---|---|---|
| base | 22.429 | 6.341 | 28.770 | 13.09 | 1.000 |
| qchunk=1 | 23.087 | 6.702 | 29.789 | 13.16 | 0.966 |
| qchunk=2 | 23.249 | 6.752 | 30.002 | 12.99 | 0.959 |
| qchunk=4 | 25.724 | 7.729 | 33.453 | 12.53 | 0.860 |
| qchunk=8 | 28.504 | 8.535 | 37.039 | 11.44 | 0.777 |

At depth (input-len 600, output-len 100, one run): base total 37.06 ms,
qchunk=1 39.95, qchunk=2 45.68, qchunk=4 56.13.

Why it loses: the "dequantization" is a bf16->f32 shift (`BF16ToF32`), which is
far cheaper than the load it accompanies, so there is almost no work to
remove. The scratch is f32 and therefore twice as wide: at `qchunk=1` the
compute phase reads 16.8 MB per token where the old kernel read 8.4 MB, and
only `qchunk>=2` shrinks that -- but larger `qchunk` cuts the unit count
(32/qchunk per token times 4 kv-heads) below the 32 threads. The extra
fork-join (a second pool kick per layer) adds to it.

### Design B (q-head chunking with no scratch)

The reuse done in registers: one sub-unit owns `qchunk` q-heads of one
kv-head, and per key it dequantizes K once for all `qchunk` sequential dots
and V once for all `qchunk` accumulations. Each head keeps its own ascending
`e` dot, `m`, probs, denominator and ascending `j` accumulator, so every
output row stays bit-identical (dtype gate 196/196 at qchunk 1/2/4/8). This has
no f32 scratch, no barrier and half the cache traffic at `qchunk=2`:

| config | attn_sliding (ms) | attn_full (ms) | total (ms) | tok/s | ratio (total) |
|---|---|---|---|---|---|
| base | 22.613 | 6.582 | 29.195 | 12.99 | 1.000 |
| qchunk=2 | 24.938 | 7.276 | 32.213 | 12.83 | 0.906 |
| qchunk=4 | 25.289 | 7.566 | 32.855 | 12.34 | 0.889 |
| qchunk=8 | 27.340 | 8.002 | 35.343 | 12.15 | 0.826 |

At depth: base total 37.31 ms, qchunk=2 49.72, qchunk=4 56.82.

### Classification

Neither load-bound nor dot-chain-bound: **parallel-axis-bound**. Halving the
loads at `qchunk=2` (design B) does not offset halving the thread count, so
the K/V load volume is not the binding constraint; and the extra independent
dot chains per thread do not recover the lost threads either, so the dot chain
is not latency-bound enough to hide under ILP. The 32 q-head units already
saturate the 32-thread pool, and every reuse scheme trades that away.

### Mutations

- The dtype gate reaches the scratch path: offsetting the scratch V value by
  1e-6 makes 166 of 196 assertions fail.
- The named sink risk is detected: `sink_p[h]` -> `sink_p[0]` (a sink hoisted
  per group) fails the 24 GQA-case assertions (196 total, 172 passed).
- The "disable the shared scratch" mutation is exactly the base binary in the
  A/B tables above (qchunk=1 restores the old per-unit walk in design B): the
  only difference between the columns is the reuse, and removing it restores
  the base timing. There is no measured benefit for it to disappear -- the
  reuse itself is the regression.

### Next traceable hypothesis

The attention phase is parallel-axis-bound at 32t, so a further restructure
must keep `hq` units. The remaining levers are the per-key cost inside one
unit: the exp pass and the V widen+accumulate. Profile the unit's instruction
mix (`perf stat` on the attention region) before any next change, and treat
any change that reduces the unit count as refuted by these measurements.

### What landed

- `tests/vt/test_ops_paged_attn_dtype.cpp`: a GQA decode case
  (`total_q=1, hq=32, hkv=4, d=dv=128, block 32, window {512,0}, seq 600,
  per-q-head sink`) across the full dtype cross-product, with sink support in
  the verbatim reference (additive; absent sink is the pre-change arithmetic).
- No product code change.
