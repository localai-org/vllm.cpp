# Spec: composed RmsNorm row-scale multiply reads stale tile padding

Row: `BACKEND-TENSTORRENT-RMSNORM-COMPOSED-STALE` (no roadmap row yet; the
issue is owned through this spec's `## Owed` section)
Issue: `ISSUE-LOCAL-01M9BFFEN1DDDXZ9YRQ5983HA5`
State: ACTIVE (2026-12-08; rebased onto `origin/main` `362df8624` on
2026-12-14 without changing scope)
Git integration: one PR for spec and implementation (the recorded default).
Base: `origin/main` at `39786ce9b` (original record; the 2026-12-14 rebase
moves the row to `362df8624` — see the re-verification section).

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

### The test-only accessor (added 2026-12-08, developer decision option (i))

`vt::tenstorrent::SetRmsNormComposedDebugHookForTest` in
`tenstorrent_ops.cpp` installs a callback

    void(uint32_t rows, uint32_t d, const float* inv,
         const float* norm, const float* product)

that `RmsNormKernel` calls after the composed row-scale delivery and before the
gamma multiply: the logical `inv` (`[rows]`), the logical `norm` (`[rows*d]`)
and the pre-gamma product (`[rows*d]`). The slot is a null function pointer in
production, so the cost is one predictable null check per norm call; there is
no environment knob and no readback unless a test installs the hook. It is the
public-seam observation the model-level band could not provide, and it changes
no production behaviour.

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

## Investigation record (2026-12-08, accessor, origin/main kernel default 2)

The accessor made the stale read visible from the public seam, so a red-first
test now exists. `test_flint_tt_stage2_gate`'s "flint TT composed RmsNorm: the
row-scale product depends only on its logical operands" runs the SAME flint
forward twice in one process through `ModelRegistry::Forward` and compares the
captured calls: (a) the first site's logical operands are bit-identical across
the two calls, (b) every product is bit-exactly `inv[r] * norm[r,j]`, and (c) a
site whose logical operands agree across the calls has an identical product.

- Default variant 2 (the origin/main kernel): 95 oracle failures and 1 repeat
  mismatch over 3 compared sites. The first failure reads
  `site=1 row=0 col=0 expect=-1.41177 got=0.585938`, and site 1's logical
  `inv`/`norm` are bit-identical in both calls.
- Variant 3: 0 oracle failures, 0 repeat mismatches over 4 compared sites.
- Variant 2 rebuilt through a ROW_MAJOR -> TILE round trip (tilize writes the
  padding): 0 oracle failures, 0 repeat mismatches over 4 compared sites.
- The exact f32 oracle holds under a correct arm, so the mismatch is the stale
  bytes and not multiply rounding.

## Outcome

The default is now variant 3. It is correct by construction: a ROW_MAJOR
`[rows,1]` operand has no tile padding to recycle, and it costs one
`to_layout`. The other candidate, keeping variant 2 and rebuilding the operand
through a ROW_MAJOR -> TILE round trip so tilize writes the padding, also
measured exact, but it was rejected because it relies on a kernel writing
padding the multiply does not own (the failure mode this row exists to remove)
and costs two layout conversions. Variant 2 stays selectable as the A/B arm
that reproduces the defect, and variant 1's refused form is untouched.

## Gate results (2026-12-08)

| Gate | Result |
|---|---|
| accessor test, default 3 | PASS, 406/406 assertions |
| accessor test, default mutated to 2 | FAIL, 95 oracle failures + 1 repeat mismatch |
| `test_flint_paged` | PASS, 208/208 |
| `test_flint_tt_attention_probe` | PASS, 4/4 (this tree has 4 assertions, not 64) |
| kolibri1 TT B2b-ii rmsnorm micro | PASS, 4/4 |
| `test_tenstorrent_backend` plain `kRmsNorm` cases | PASS, 4 cases / 20 assertions |
| `test_tenstorrent_backend` `kRmsNormGated` cases | 17 assertions FAIL — pre-existing, in `RmsNormGatedKernel` (`tenstorrent_gdn.cpp`), which this change does not touch |
| `test_qwen35_paged_engine`, 0.8B GDN TT gate | PASS, 16/16 prompts, 147 assertions, 0 forward-divergent, max gap 0.25 nats |
| `test_flint_tt_stage2_gate` drift band | PASS, 11/11; host rel_rms 2.159e-1 / max_abs 31.71, device 2.265e-2 / max_abs 2.592 |
| stage2 permutation matrix a/b/c | RECORDED PRESENT SINCE 2026-12-08 on main: added by `d9ec559eb` (#3619, `FLINT_TT_PERM_ORDERS`) after this row's own record was written; the contemporaneous claim read "NOT PRESENT in this tree (no `FLINT_TT_PERM_ORDERS`); the row's record predates its removal" — FALSIFIED by main, see the 2026-12-14 rebase re-verification below |
| serving trace A/B, variant 2 vs 3 | recorded below |

Serving trace (`examples/vllm-bench`, flint Q4_K_M, 1 prompt x 8 in / 200 out,
concurrency 1, `VT_FLINT_PHASE_TIMING=1`, `taskset -c 32-63`, one lane, three
interleaved reps per arm). The `norms` phase is the only stable axis; the
end-to-end duration moved 35-62 s across reps on the same arm, so it prices the
host's noise, not the fix.

| arm | `norms` median (ms/step) | `norms` mean (ms/step) | bench duration (s), 3 reps | output tok/s, 3 reps |
|---|---|---|---|---|
| variant 2 | 0.7907 (mean of reps) | 0.8644 / 0.9943 / 0.8526 | 38.90 / 35.16 / 47.90 | 5.14 / 5.69 / 4.18 |
| variant 3 | 0.7943 (mean of reps) | 0.8962 / 0.8919 / 0.8733 | 40.98 / 59.69 / 61.54 | 4.88 / 3.35 / 3.25 |

The norm phase moves +0.45% on the median (about 3.6 microseconds per step),
which is a tie at this resolution. The end-to-end legs are not a usable
denominator: the same arm spans 1.6x across reps. The repair is therefore
priced as neutral on the axis it changes, and no end-to-end claim is made.

## Rebase re-verification (2026-12-14, P150/thalia, rebased onto `362df8624`)

The permutation-matrix row above is reconciled: `origin/main` carries the
gate since `d9ec559eb`, one day after this row's 2026-12-08 record was
written. The rebase resolves the two rows' overlap in
`tests/vllm/models/test_flint_tt_stage2_gate.cpp` by keeping BOTH
populations functional with a deliberate order: the permutation case
(`FLINT_TT_PERM_ORDERS`, #3619) keeps its position immediately after the
drift-band case, so its in-process history is the one the #3619 record
describes; the composed-RmsNorm accessor case (this row) sits after it,
because its exact-f32 oracle and repeat-consistency check observe only
their own captures and are history-free. The variant-3 default and its
accessor evidence were re-verified against the permutation gate on the
rebased tree, one lane, `taskset -c 32-63`, logs
`/tmp/tt-rmsnorm-stale-rebase-logs/`:

- Accessor case, default 3 (`test_flint_tt_stage2_gate -tc='*composed
  RmsNorm*'`): PASS 406/406; `captured norm calls: first=197 second=197`,
  oracle failures 0, repeat mismatches 0 over 4 compared sites.
- Drift-band case in the same binary: PASS 11/11; host rel_rms 2.159e-1 /
  max_abs 3.171e+1, device 2.265e-2 / max_abs 2.592 — the 2026-12-08
  numbers unchanged on the rebased tree.
- Permutation case, default orders `a,b,c,d` in one process (cumulative,
  FLINT_TT_PERM_CHAIN_STEPS at its 1 default): PASS 38/38; eight
  `[flint-tt-perm]` lines recorded, every value finite, every requested
  chain token recorded, and NO chain flip — every device arm chains
  12834.
- Permutation case, one order per process (`FLINT_TT_PERM_ORDERS=<o>`),
  re-running the #3619 record's shape: a PASS 10/10 — D rel_rms 3.643e-2 /
  max_abs 6.078e+00, chain [12834]; b PASS 14/14 — H 2.159e-1 / 3.171e+1
  [269] then D 1.117e-1 / 1.232e+1 [12834]; c PASS 14/14 — D 3.643e-2 /
  6.078e+00 [12834] then D 1.855e-1 / 3.516e+1 [12834]. The `d9ec559eb`
  record (a 6.374e-2 fresh, c 6.374e-2 / 1.309e-1, b's second arm chain
  38142) was measured with variant 2 as the composed default; under the
  variant-3 default the device arms sit in the 3.6e-2..1.9e-1 class and
  the 38142 chain flip does not recur — the post-fix lineage the
  attribution section predicted (variant 3: arms 3.353e-2 / 3.453e-2, the
  same chain 12834 against variant 2's chain flip).
- `test_flint_tt_attention_probe`: PASS 4/4 assertions carrying the
  64/64 per-head slices over both window modes (t=600 worst head 6
  rel_rms 5.348e-3, t=96 worst head 17 rel_rms 3.309e-3, band 7.92e-2).
- `test_flint_paged`: PASS 208/208.
- Mutation re-proof on the rebased tree: the composed default restored
  to variant 2, rebuilt, the accessor case FAILS for the intended reason
  — 95 oracle failures + 1 repeat mismatch over 3 compared sites, first
  failure `site=1 row=0 col=0 expect=-1.41177 got=0.585938` (log
  `09-mutation-red.log`); restored byte-for-byte (sha256
  `04276f396a991d945277d485564fcff66b5cbb828d1851f0a2c7bf0a0177fcf5`
  verified equal to HEAD), rebuilt, PASS 406/406 again (`10-mutation-
  restored-green.log`).

The issue record `ISSUE-LOCAL-01M9BFFEN1DDDXZ9YRQ5983HA5` needs no change:
its variant-2/variant-3 claims are the ones re-verified above and remain
accurate on the rebased tree.

### Addendum (2026-12-15 rebase onto `4146f9796`)

The branch moved onto `362df8624` with zero conflicts; the delta
`362df8624..4146f9796` is the #3630 keep-quant dot-micro series (fused Q6_K
unpack, scale hoist, multi-core occupancy records), whose only product-code
file is the keep-quant kernel header, `#include`d by `tenstorrent_keepquant.cpp:1881`
(the file whose `kMatmulBTQuant` op registers from `tenstorrent_ops.cpp:2630`).
Because the accessor gates exercise that int8-dot path, the six gate legs
were re-run, not assumed: `~/.cache/tt-metal-cache/*` wiped first (the
#3630 header edit does not invalidate it reliably), the kernel header
recompiled and the three binaries relinked, zone 32-63, one lane, logs
`/tmp/tt-rmsnorm-stale-rebase2-logs/`. Every leg reproduced the
2026-12-14 record byte-for-byte: band 11/11 (host 2.159e-1/3.171e+1,
device 2.265e-2/2.592 — the recorded spread intact, no out-slice
collapse), accessor 406/406 (first=197 second=197, 0 oracle failures, 0
repeat mismatches), permutation default 38/38 with eight `[flint-tt-perm]`
lines and every device arm chaining 12834, per-order a/b/c 10/10 (D
3.643e-2), 14/14 (H 2.159e-1 then D 1.117e-1), 14/14 (D 3.643e-2 then D
1.855e-1), probe 64/64 per-head slices both window modes (t=600 worst
head 6 5.348e-3, t=96 worst head 17 3.309e-3, band 0.0792), and
`test_flint_paged` 208/208. #3630's dot-micro is bit-exact against this
row's recorded numbers, so no band, gate, or issue record changed.


## Gates

-     `test_flint_tt_stage2_gate`: the stage2 permutation matrix orders a/b/c at chain 1 and 8; the recorded history spread must collapse and no chain may flip under the default. No chain flip held on the 2026-12-14 rebase run (38/38 default, a/b/c 10/10, 14/14, 14/14, zero flips); the history-spread collapse was NOT produced by this row's composed fix — its own rebase recorded the spread intact — and is owned by the stacked row BACKEND-TENSTORRENT-KEEPQUANT-OUT-SLICE (the out-slice bound), measured 2026-12-15 on the stacked branch (all device arms 3.271e-2, single-delta proof: the only production delta between this branch and the stacked one is tenstorrent_keepquant.cpp's bound). Until that row lands, this branch's tree keeps the spread; the expectation transfers to the stacked row's own gates.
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
