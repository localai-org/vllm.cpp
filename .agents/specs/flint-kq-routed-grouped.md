# SPEC — `FLINT-KQ-ROUTED-GROUPED` — collapse the routed-expert threadpool fan-outs onto the grouped keep-quant GEMM

- Owning row: `FLINT-KQ-ROUTED-GROUPED` (a logical row; it is deliberately NOT
  added to a roadmap matrix, so its issue is a `_owed` issue owned by this
  spec)
- Kind: performance (compute-class dispatch, byte-identical numerics)
- Issue: created in the same flow (rowless local issue under `_owed`; see
  `## Owed`)

## The measured problem

Fresh serving baseline, 2026-12-08, `origin/main` `39786ce9b`, `thalia`
aarch64, bench zone `taskset -c 32-47` (16t), idle-gated, governor
`performance` (evidence: `/tmp/flint-bench-resume-evidence-20261208/`):

| quantity | value |
|---|---|
| step wall | 131.23 ms (7.62 tok/s) |
| `moe_routed` phase | 54.516 ms (41.5%) |
| `moe_shared` | ~11.9 ms |
| attention (sliding + full) | ~51 ms |

The routed loop is the dominant phase. `flint.cpp` scans all 256 experts
serially, and for each non-empty expert issues three separate
`FlintLinearMatmul` calls (gate, up, down) plus a per-row scatter. Every
`kMatmulBTQuant` call re-quantizes its activation and then fans the threadpool
out over the weight rows (`cpu_quant_gemm.cpp` `QuantChunk` /
`ParallelForRows`). At decode one expert usually has a single row, so the
fan-out is paid for a handful of dot products: 18 serialized fan-outs per
layer, ~792 per step. The barrier cost, not the arithmetic, is the phase.

## Upstream anchor

vLLM defines the MoE reference numerics (gather -> gate/up -> SiLU-mul ->
down -> weighted scatter) and nothing about this CPU threading structure.
The performance anchor for the kernel is the tree's own shared grouped
keep-quant GEMM, `vt::MatmulBTQuantGrouped`
(`src/vt/cpu/cpu_quant_gemm.cpp`), whose header already states that it is
byte-identical to the per-expert `kMatmulBTQuant` path and which
`qwen3_5` uses for its grouped MoE. The token anchor stays the pinned
`llama-cpp-flint` oracle goldens (the 53/60, 0 hard, worst 2.48648 record).

## Design

1. **Weight residency: one tower, borrowed expert views.**
   The keep-quant loader currently copies each expert's `[I,H]` / `[H,I]`
   slice into its own `OwnedTensor`. Instead it copies the whole
   `[E*I,H]` (gate, up) / `[E*H,I]` (down) tower once into one
   `FlintLinear` per projection on `FlintMoeWeights`, and makes every
   `experts[e]` a *borrowed* `OwnedBytes` view into it (`OwnedBytes::Borrow`
   with the tower's keep-alive). Total weight bytes are unchanged; nothing is
   duplicated, and every existing reader of `experts[e]` (reference forward,
   TT staging) keeps working on a proper `[out,in]` slice.

2. **Forward: one grouped GEMM per projection at decode.**
   For `t == 1` the routed work is exactly `P = top_k` rows. Build `act[P,H]`
   (the same gathered bytes, in pair order), `eids[P]`, then
   `vt::MatmulBTQuantGrouped` for gate, for up, `vt::MoeSiluMul`, and the
   grouped down GEMM, bf16 outputs throughout. The down output is already in
   `[t,top_k,H]` slot order, so the per-row scatter collapses to one copy.
   Prefill (`t > 1`) keeps the per-expert loop: the grouped op addresses one
   activation row per group, and a multi-row expert group would take the
   `m > 1` `kMatmulBTQuant` shape (which can select the i8mm 2x2 tier) instead
   of the `m == 1` shape the per-expert decode path runs. Restricting to
   decode is what makes byte-identity a construction rather than a hope, and
   decode is the whole measured phase.

3. **CPU grouped kernel: one fan-out over all rows.**
   `MatmulBTQuantGroupedKernel` currently loops the P groups and calls
   `kMatmulBTQuant` once per group, so it fans out P times. It is rewritten to
   quantize each distinct activation row once and then run ONE
   `ParallelForRows` over the flattened `P*N` output rows, each row running the
   same `vec_dot` + `StoreOutF32` the per-row path ran. Every output element is
   still an independent sequential K reduction, so the result is unchanged and
   thread-count independent; the repacked and no-`vec_dot` fallbacks keep the
   old loop.

### Why not `MlpGateUpMethodBase` / `MergedGemmGroup`

Those seams express a **dense** MLP gate/up pair whose fused SwiGLU keeps the
gate/up product in f32 up to the activation. The routed path is a **grouped**
expert GEMM per pair, and its numeric contract rounds gate and up to bf16
*before* the SiLU-mul (that is what `FlintLinearMatmul(..., kBF16)` does).
The fused keep-quant gate-up op (`kMoeGateUpSwiGLUGrouped`) therefore has a
different contract and cannot express this path without changing numerics.
The shared seam this work does use is `vt::MatmulBTQuantGrouped`, extended
only in its CPU parallel structure (no interface change). This is the one
tracked exception AGENTS.md allows.

## Numeric contract

- The grouped path must be byte-identical to the per-expert path on the same
  weights, activation bytes, and `eids`. Gate/up outputs are bf16, the
  SiLU-mul is the same `vt::MoeSiluMul`, the down output is bf16, and the slot
  order is the pair order.
- The keep-quant token gate stays UNMOVED: 53/60 legs, 0 hard flips, worst
  2.48648.
- `test_flint_paged` 208/208, the Flint suite green.

## Tests

- `tests/vt/test_ops_quant_dot.cpp` grouped-vs-per-expert byte-identity cases
  (every weight case, f32/f16/bf16 activation, f32 and bf16 output) must stay
  green; the flattened fan-out case runs a real multi-thread pool against the
  single-thread result for every accepted activation/output dtype pair, and a
  broadcast case (`act.shape[0] == 1`, `P > 1`) checks that arm against the
  per-expert slices.
- A Flint-side check that the tower slices reconstruct the tower bytes
  (`experts[e]` view equals its `[out,in]` slice) and that the grouped routed
  output equals the per-expert output on a fixed tiny input: in
  `test_flint_gguf`, a decode-shaped step (a short prefill, then ONE token
  through `ModelRegistry::Forward`) asserts the grouped branch ran (a
  test-only counter, no production env knob) and that its logits are
  bit-identical to the same step with the grouped branch forced off.
- The serving gate (`test_flint_gguf`, keep-quant arm) and `test_flint_paged`.

## Gates

- `scripts/agent-preflight.sh` (the host `dotnet` check-windows-portability
  failure is pre-existing; anything else must be green)
- `scripts/check-agent-record.py`
- style / trailers
- Serving legs: bench zone, idle-gated (`1-min load < 16`), governor logged,
  3-rep medians, one heavy lane.
- `test_flint_gguf`, `test_flint_paged`, `test_ops_quant_dot`.

## Red-first and A/B

The red is the reproduced baseline above on the same binary that will be A/B'd:
`VT_FLINT_KEEP_QUANT=1 VT_FLINT_PHASE_TIMING=1 VLLM_CPP_CPU_THREADS=16
taskset -c 32-47 ./examples/vllm-bench --model
/mnt/models/flint-GGUF/flint-Q4_K_M.gguf --num-prompts 1 --input-len 8
--output-len 200 --concurrency 1 --seed 0 --temperature 0 --ignore-eos`.

During the experiment the old path stayed selectable with
`VT_FLINT_ROUTED_GROUPED=0`; the A/B was interleaved in one binary, 3 reps per
arm. The row is falsified if the `moe_routed` median moves less than 10% and
the wall moves less than 2%. The knob was removed before landing (the spec does
not keep it); the mutation (force the grouped branch unreachable) restored the
baseline phase.

## Evidence

- Baseline and A/B logs (per-rep `[FLINT-PHASE]` medians, governor, loadavg).
- Token-gate record.
- Mutation record.

## Stop conditions

- `NEEDS_DECISION` if the grouped kernel cannot express the routed semantics
  without a numeric change, or if the seam needs an interface change beyond
  the documented one.
- `NEEDS_CONTEXT` if the build cannot be configured.

## Git integration

One pull request, `row/FLINT-KQ-ROUTED-GROUPED`, spec committed before
implementation.

## Owed

- `ISSUE-LOCAL-01M9AKJWKH7P7GRZVZTH1574HE` — the local issue for this CPU
  routed-expert grouped-GEMM change (rowless because the row is not in a
  roadmap matrix).

## Outcome

Landed 2026-12-08 on `row/FLINT-KQ-ROUTED-GROUPED`. Issue
`ISSUE-LOCAL-01M9AKJWKH7P7GRZVZTH1574HE`.

### A/B (interleaved, one binary, 3 reps per arm, 16t, bench zone)

| quantity (median) | old per-expert path | grouped path | delta |
|---|---|---|---|
| `moe_routed` | 55.068 ms | 21.460 ms | **-61.0%** |
| step wall (`fwd_wall_ms`) | 131.27 ms | 96.155 ms | **-26.7%** |
| output tok/s | 7.41 | 10.05 | **+35.6%** |

The baseline reproduced the row's context (54.5-55.0 ms routed, ~131 ms
step). Load oscillated between 0.65 and 13 during the series and stayed
under the 16 idle gate; the arms were interleaved so drift hits both.

### Numerics

- Grouped CPU GEMM vs per-expert slice, every weight case and
  f32/f16/bf16 activation, f32 and bf16 out: byte-identical
  (`test_ops_quant_dot`, 36 cases / 272,072 assertions green: the grouped
  cases, the multi-thread flattened `P*N = 2048` case across every accepted
  activation/output dtype pair, and the broadcast `act.shape[0] == 1` case).
- Decode reachability and equality (`test_flint_gguf`, new case): one token
  after a 4-token prefill through `ModelRegistry::Forward` takes the grouped
  branch (the test-only counter moves) and its logits are BIT-IDENTICAL to the
  same step with the grouped branch forced off; every `experts[e]` view equals
  its `[out,in]` tower slice (72,198 assertions).
- Keep-quant serving gate UNMOVED: 53/60 greedy tokens exact, 7 near-tie,
  0 hard, worst 2.48648 (`test_flint_gguf`).
- `test_flint_paged` 208/208; `test_flint_forward` 127/127;
  `test_flint_paged_engine` passed (0/3 chains token-exact, all in-band).
- Generated token IDs over the 200-token serving run: identical sha256 on
  all six A/B runs and the final binary.
- `FLINT_CPU_DUMP` per-layer intermediates (11,040 lines, including every
  MoE block output `ff`): byte-identical between the two arms.

### Mutation

Forcing the grouped branch unreachable (`false && ...`) and rebuilding
restored the baseline regime: routed 57.5 ms, wall 137.8 ms, 7.11 tok/s. The
restored tree re-measured 21.585 ms routed / 97.25 ms wall / 9.84 tok/s with
the same token hash, so the benchmark reads the change rather than noise.

### Review repair (2026-12-08)

The fresh review found the branch was a single commit (no demonstrable
spec-first order), that the `t == 1` grouped branch was never reached by the
cited suites, stale grouped-kernel comments, two test gaps, and an open issue.
The branch is now two commits (spec + issue, then implementation/tests/docs).
The reachability gap is closed by the decode-shaped case above: with
`VT_CHECK(false, ...)` inserted as the first statement of the grouped branch it
fails (`ERROR: test case THREW exception: vt: MUTATION: grouped routed branch
reached at ./src/vllm/model_executor/models/flint.cpp:1045`), and restored it
passes 5 assertions; the grouped-vs-per-expert logits compare bitwise. The
thread-count case now crosses every accepted activation dtype with both output
dtypes, the broadcast arm has its own case, the comments in
`cpu_quant_gemm.cpp` / `ops.h` describe the flattened region, and issue
`ISSUE-LOCAL-01M9AKJWKH7P7GRZVZTH1574HE` records the measured outcome.

### Decisions recorded

- Decode only (`t == 1`): every group is then one activation row, exactly the
  per-expert shape, which makes byte-identity a construction. Prefill keeps
  the per-expert loop.
- The fused keep-quant gate-up op is NOT used: it keeps the gate/up product in
  f32 up to the activation, while this path rounds both to bf16 first.
- The one tracked exception to the `MlpGateUpMethodBase` / `MergedGemmGroup`
  routing rule is recorded in `## Design`; the shared seam used is
  `vt::MatmulBTQuantGrouped`, extended only in its CPU parallel structure.
- The routed towers reuse the existing kept bytes through `OwnedBytes`
  borrowed views: no weight byte is duplicated and every per-expert reader
  still sees a normal `[out,in]` slice.
