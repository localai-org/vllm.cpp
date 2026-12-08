# Spec: composed RmsNorm row-scale multiply reads stale tile padding

Row: `BACKEND-TENSTORRENT-RMSNORM-COMPOSED-STALE` (no roadmap row yet; the
issue is owned through this spec's `## Owed` section)
Issue: `ISSUE-LOCAL-01M9BFFEN1DDDXZ9YRQ5983HA5`
State: ACTIVE (2026-12-08)
Git integration: one PR for spec and implementation (the recorded default).
Base: `origin/main` at `39786ce9b`.

## Scope

`RmsNormKernel` in `src/vt/tenstorrent/tenstorrent_ops.cpp` composes the norm
from f32 primitives. Its default row-scale delivery, `VT_TT_RMSNORM_COMPOSED=2`
(`tenstorrent_ops.cpp:1047-1053`, arm at `:1070-1076`), broadcasts
`reshape(inv, [rows,1,1])` against `reshape(norm_f32, [rows,1,d])`. `inv` is a
TILE tensor of logical shape `[rows,1]` produced by
`rsqrt(add(mean(sq, dim=1, keep_dim=true), eps))`. Its physical buffer is
`ceil(rows/32)` 32x32 tiles; only column 0 of each tile row is logical. The
multiply reads the whole tile, so the non-logical columns reach the product.

In scope: the stale read and its repair. Out of scope: the pinned
`ttnn::rms_norm` arm (`VT_TT_RMSNORM_TTNN=1`), the arm-1 refusal, and any
change to the f32 chain that produces `sq`/`ms`/`inv`.

## Blast radius

`RmsNormKernel` is the registered `kRmsNorm` handler for `kTENSTORRENT`
(`tenstorrent_ops.cpp:2608`) and the device path of
`kFusedChain`'s `kFusedAddRmsNormStd` recipes (`:1134-1160`). Every TT model
that runs a norm reaches it: qwen3.5, qwen3.8, kolibri1, flint, and every
other TT-ported architecture. The defect is not model-specific; the model
only supplies the buffer history that makes the stale bytes non-zero.

## Attribution (measured 2026-12-08, P150, logs `/tmp/flint-l0q-mech-20261208/`)

Instrumentation `instrumentation.diff` dumped `sq`, `ms`, `inv`, `norm_f32`
and `wf32` per forward:

- Those intermediates are BIT-IDENTICAL across forwards. Only the broadcast
  multiply's result differs.
- Arm 1 of the process: broadcast sum 39.166169, non-zero elements 0 (the
  first tenant, so the padding is zero). Later arms: 37.257024 with 32
  non-zero elements, 35.889638 with 48, 15.553510 with 240. The `[rows,1,1]`
  operand is a TILE tensor whose non-logical bytes are recycled from a
  previous tenant, and the multiply consumes them.
- Consequence: the first forward of a process is bit-exact against CPU and
  every later forward is wrong (normed rel_rms 5.3e-2..1.6e-1 against CPU).
  The Flint TT L0 q sum is 161.180835 on the first arm and 160.496021 on
  later arms.
- Variant 3 (`VT_TT_RMSNORM_COMPOSED=3`, `:1078-1081`, the ROW_MAJOR `inv`
  multiply) measured broadcast sum 39.166169 in all four forwards, normed vs
  CPU rel_rms 0 on every forward, and arms 3.353e-2 / 3.453e-2 with the same
  chain (12834) where variant 2 gave 7.84e-2 / 2.29e-1 with a chain flip.

The property the stale read violates: a correct op's output depends only on
its inputs, never on what a previous op left in a recycled buffer.

## Design

Two candidate repairs, both measured before one is chosen:

- (a) Flip the default to variant 3: pass `inv` as a ROW_MAJOR `[rows,1]`
  operand. A ROW_MAJOR tensor has exactly `rows` elements and no tile
  padding, so the broadcast can only read logical values. Correct by
  construction; one extra `to_layout` op.
- (b) Keep variant 2 and make the `[rows,1,1]` operand's padding defined,
  e.g. build `inv` through a ROW_MAJOR round trip whose tilize zero-fills the
  padding, or zero the multiply's operand block before the op. Correct only
  if the padding write is provably complete.

Decision rule: prefer the arm that is correct by construction (no reliance
on a kernel writing padding it does not own). Record the other's exactness
and latency measurement either way. If the chosen arm needs an interface
change, STOP with `NEEDS_DECISION`.

Variant 1's in-model refusal (`:1038-1046`) stays untouched.

## Tests

Red-first, in `tests/vt/test_tenstorrent_backend.cpp` at the op level (the
existing kRmsNorm harness around `:2925`): run several `vt::RmsNorm` calls in
one process with different input magnitudes so the allocator recycles a
non-zero-tenant buffer, and require every call to match the CPU f32 oracle
exactly (bit-exact where the CPU arm is deterministic) rather than tolerantly.
The test must fail on `origin/main` and pass with the fix. If the op level
cannot reproduce the stale tenant, fall back to the smallest model-level case
(the flint stage2 gate order c) and record why.

## Investigation record (2026-12-08, origin/main 39786ce9b, freshen tt-metal)

The op level did NOT reproduce the stale tenant, and the model-level fallback
does not discriminate, so no red-first test is established yet.

- Op level (P150, `/tmp/build-tt-rmsnorm2`): f32 and bf16-in/out
  `[5,2048]`, `[32,1024]`, `[33,512]` and a 16-shape matrix, with interleaved
  poison allocations (a full-tile distinct matmul output, 256 KB multiply
  output shapes, 400 churn calls) all give BIT-IDENTICAL repeats. Variants 2
  and 3 also agree bit-for-bit here, while variant 4 differs and variant 1
  throws as documented, so the env switch is live and the padding content in
  this process is invariant.
- Model level (`test_flint_tt_stage2_gate`, four identical device forwards,
  rel_rms against the CPU reference): variant 2 gives
  4.79e-2 / 4.77e-2 / 7.71e-2 / 6.66e-2, variant 3 gives
  3.64e-2 / 1.94e-1 / 1.86e-1 / 8.62e-2, and the pinned `ttnn::rms_norm` arm
  gives 6.39e-2 / 1.17e-1 / 1.39e-1 / 1.88e-1. The drift is therefore NOT
  specific to the composed multiply: every norm arm drifts, and the greedy
  top token stays 12834 in all arms of all runs. A repeat-forward fence would
  stay red under every candidate fix, so it cannot be the red-first test for
  this row.
- The recorded probe (`/tmp/flint-l0q-mech-20261208`) remains the only direct
  evidence: identical logical `sq/ms/inv/norm`, different broadcast output.
  It is internal instrumentation, not reachable from the public seam.

The tt-metal environment that compiles origin/main is
`/tmp/ttmetal-freshen/install` (tt-metal bfd2468bf adaptation); the durable
pin fails on `tt-metalium/data_formats/bfloat16.hpp`.

## Gates

- `test_flint_tt_stage2_gate`: the stage2 permutation matrix orders a/b/c at
  chain 1 and 8; the recorded history spread must collapse and no chain may
  flip under the default.
- `test_flint_tt_attention_probe`: 64/64, both window modes.
- `test_flint_paged`: 208/208.
- The qwen3.5 and kolibri TT suites that consume the composed norm.
- `test_tenstorrent_backend` unit tests.
- Perf A/B on the P150 serving trace (`examples/vllm-bench`): the norm is on
  the hot path, so the fix's cost must be reported.
- Mutation: restore variant 2 in a scratch copy and show the new test red.
- `scripts/agent-preflight.sh`, `check-agent-record.py`, the commit-style and
  trailer checks, `agent-pr-body.py`.

Device discipline: one lane, `flock -x "$HOME/gpu.lock"`, `luwen reset`,
sleep 15, remove `/dev/shm` locks, source-root CWD, `taskset -c 32-63`, no
timeout guards.

## Owed

- `ISSUE-LOCAL-01M9BFFEN1DDDXZ9YRQ5983HA5`: this rowless bug issue (no
  roadmap row exists for it; the spec owns the ID).
