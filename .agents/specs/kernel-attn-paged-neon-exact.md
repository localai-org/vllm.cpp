# KERNEL-ATTN-PAGED-NEON-EXACT: the NEON paged-attention lane against the scalar reference

Row: `KERNEL-ATTN-PAGED-NEON-EXACT` (not in the roadmap matrix; owned through
this spec and the `_owed` issue below).

## Now

`ACTIVE`, 2026-12-14. Re-adjudicated on main `3924575ed` after a clean
rebase (see `## Re-adjudication at 3924575ed`): every gate re-run is green
or byte-identical between the arms, and the scalar reference premise is
intact. The lane is bit-identical to the scalar reference and the
Flint keep-quant gate is green; the arm is a measured performance NO-GO and
stays opt-in and off. PR #3621 is open and a fresh review is owed before merge.
See `## Outcome`.

## Problem

`VT_CPU_PAGED_ATTN_NEON=1` selects an aarch64 lane of
`PagedAttentionKernel` (`src/vt/cpu/cpu_paged_attn.cpp:154-164`,
`docs/ENVIRONMENT.md:326`). The lane is opt-in and documented off. It runs the
same softmax and masking as the scalar reference but changes two arithmetic
orders:

- the K dot-product accumulates four interleaved f32 lanes with `vfmaq_f32`
  and reduces them with `vaddvq_f32`, while the scalar reference uses a
  strictly sequential f32 chain of separate multiply and add;
- the V accumulation uses fused `vfmaq_f32`, while the scalar reference uses a
  separate multiply and add per element.

Neither difference is bit-identical to the scalar reference by construction.
The lane is adjudicated by the model gates, not by a memory comparison, and the
Flint keep-quant paged token gate rejects it.

## Measured red evidence (2026-12-08, no code change)

Host thalia, aarch64, 4 NUMA nodes. Flint `Q4_K_M`, `VT_FLINT_KEEP_QUANT=1`.
Evidence: `/tmp/flint-neon-attn-ab-20261208/` (`RESULTS.md`, gate and bench
logs, token streams).

| Gate | OFF (scalar) | ON (NEON) |
|---|---|---|
| keep-quant paged token gate | 53/60 exact, 7 near-tie, 0 hard, worst gap 2.48648 | 55/62 exact, 5 near-tie, **2 HARD**, worst gap 4.53554; `CHECK(hard_flips == 0)` failed |
| `test_flint_paged` | 208/208 | 208/208 |
| `test_ops_paged_attn_neon` | 15,200,901 assertions | same |

Hard flips: `'The capital of France is'` step 2 (got 260, want 269, gap
4.53554) and `'The first three prime numbers are'` step 7 (got 198, want 16343,
gap 2.59879). The band is 2.5 nats. A rerun of the ON gate is byte-identical,
so the cause is the reduction order, not the recorded load-dependent dispatch
race. Serving chains differ at 191/200 positions, first at position 7
(269 -> 489).

Perf at `taskset 32-95` (single pair): attention sliding -5.33%, attention
full -8.17%, forward wall -4.09%, tokens/s 15.48 -> 16.28. At `32-63` the gain
is smaller and the tokens/s delta is inside the spread.

## Scope

In: the NEON K-dot and V-accumulation arithmetic in `cpu_paged_attn.cpp`, its
unit sweep, the Flint keep-quant token gate, and every other model gate that
consumes the same kernel (kolibri1 in particular).

Out: the scalar reference numerics (never changed), the P150/TT backend, other
rows' records, the roadmap matrix (this row is not added to it), and any change
to the knob's default. The knob stays opt-in.

## Upstream anchors

- Kernel semantics: `vllm/v1/attention/backends/flash_attn.py` at the pinned
  revision recorded in the file header (`e24d1b24`): causal/non-causal GQA
  softmax over paged K/V, the window, and `softmax_scale`.
- The NEON lane is a local CPU optimization with no upstream mirror; the
  scalar body is its reference (as in `tests/vt/test_ops_paged_attn_neon.cpp`).

## Design hypotheses

Each is measured on a fixed small case (K = 128, known values) against the
scalar reference before any fix is accepted:

1. **K-dot lane order**: four interleaved partial sums versus one sequential
   chain. Expected to dominate.
2. **K-dot contraction**: `vfmaq_f32` fuses each product into its lane, while
   the scalar body is built with `-ffp-contract=off` (separate multiply and
   add).
3. **Horizontal reduction**: `vaddvq_f32`'s pairwise combine versus the
   sequential tail.
4. **V accumulation**: fused `vfmaq_f32` versus separate multiply and add.
   The per-`e`, per-`j` order is identical in both bodies, so removing the
   fusion makes this part bit-identical.

Candidate fixes, tried in this order:

- A. Make the V accumulation non-fused (`vmulq` + `vaddq`): bit-identical to
  the scalar V pass at no vector-width cost.
- B. Keep the K-dot vectorized but accumulate in wider precision (f64 lanes)
  and round once, documenting the bound against the scalar chain.
- C. Only if A + B still leave hard flips: a sequential-order K reduction, and
  a measurement of whether the perf gain survives it.

## Diagnosis (measured before any fix)

Scratch harness `/tmp/neon-diag2.cpp`, K = 128, 200,000 full-mantissa random f32
cases, and a V pass of width 128 over 200 normalized weights. The harness is
not part of the tree.

| Source | Measurement |
|---|---|
| K-dot lane order (scalar chain vs 4-lane accumulator + `vaddvq`) | differs on 174,845/200,000 dots |
| K-dot contraction (`vfma` vs `vmul`+`vadd`) | differs on 139,828/200,000 |
| Horizontal combine (`vaddvq` vs sequential lanes) | differs on 59,714/200,000 |
| f64 lanes, single final rounding | still differs on 171,367/200,000 from the scalar chain, because the scalar chain is not correctly rounded |
| V accumulation (`vfma` vs `vmul`+`vadd`) | fused differs on 100/128 elements, max relative 6.3e-5; non-fused 0/128 |

The model gate is the amplifier. With only the V pass fixed, the Flint gate
still read 42/50 exact, 2 hard, and the per-step logits already differed from
the scalar arm by O(0.1) after the first forward. No residual drift is
therefore safe: only bit-identity passes.

## Gates

- Flint keep-quant token gate with `VT_CPU_PAGED_ATTN_NEON=1`:
  53/60 exact, 7 near-tie, 0 hard, worst <= 2.48648.
- `test_flint_paged`: 208/208.
- `test_ops_paged_attn_neon`: green, same assertion count.
- The kolibri1 token/argmax gates that consume the same kernel: no regression.
- Perf A/B at `taskset 32-95`, 3 reps, interleaved, same binary.
- Red-first mutation: reverting the fix in a scratch copy turns the gate red
  again.
- `scripts/agent-preflight.sh` (only the host dotnet failure allowed),
  `check-agent-record.py`, commit style and trailers, `agent-pr-body.py`.

## Stop conditions

- `NEEDS_DECISION` if reaching 0 hard flips would require changing the scalar
  reference.
- Otherwise record a measured `NO-GO` for the arm with the bound actually
  measured, and keep the knob opt-in and off.

## Change

Both changes are in the NEON branch of `PagedAttentionKernel`; the scalar body
is untouched.

- V accumulation: `vmul` + `vadd` instead of `vfmaq`. The loop already visits
  `e` and `j` in the scalar order, so this is bit-identical by construction.
- K dot-product: the product is still computed four-wide, but the four lanes
  join the running sum one at a time in element order. This is the same order
  the compiler gives the scalar chain, so it is bit-identical.
- `test_ops_paged_attn_neon` now adjudicates the DEFAULT scalar body instead of
  the `VT_CPU_PAGED_ATTN_SCALAR_FMA=1` opt-in arm, and its per-case assertion is
  unchanged (`memcmp` equality).
- `docs/ENVIRONMENT.md` updates the now-stale knob rows: the NEON lane is
  bit-identical, the sweep no longer pins the FMA arm, and the V accumulation is
  no longer described as fused.

## Gate results

| Gate | arm OFF | arm ON |
|---|---|---|
| Flint keep-quant paged token gate | 53/60 exact, 7 near-tie, 0 hard, worst 2.48648 | **53/60 exact, 7 near-tie, 0 hard, worst 2.48648** |
| `test_flint_paged` | 208/208 | 208/208 |
| `test_ops_paged_attn_neon` | 15,200,901 assertions, 0 failed | same (single binary) |
| kolibri1 GGUF token gate (Q2_K) | FAIL, 6 assertions (pre-existing at base) | FAIL, byte-identical output to OFF |
| kolibri1 W3 ARGMAX chain | 1028/1028 | 1028/1028, byte-identical output |

The kolibri1 GGUF failure is at base and not a regression: both arms produce the
same log (`ARGMAX CHAIN: 5/13`, 3 hard flips, `CHECK(hard_flips == 0)` failed),
and ON equals OFF byte for byte. The benchmark's 6 legs also emitted
byte-identical token streams across both arms.

## Performance (taskset 32-95, 3 interleaved reps, same binary)

Medians of the decode steps, first step excluded:

| axis | OFF | ON | delta |
|---|---|---|---|
| attn_sliding ms | 23.0285 | 22.8245 | -0.89% |
| attn_full ms | 6.6060 | 6.4440 | -2.45% |
| moe_routed ms | 29.2175 | 30.6040 | +4.75% (untouched by the knob) |
| fwd_wall ms | 79.5315 | 79.8665 | +0.42% |
| tokens/s | 12.42 | 12.51 | +0.72% |

The earlier -5.3%/-8.2% attention gain at this placement came from the 4-lane
FMA K-dot. With exact arithmetic the attention gain is 1-2% and the end-to-end
wall and tokens/s deltas sit inside the spread. Evidence:
`/tmp/flint-neon-exact-ab-20261208/`.

## Mutation

`/tmp/flint-neon-mut` is a scratch copy of the final tree with
`src/vt/cpu/cpu_paged_attn.cpp` restored to `origin/main`. Its rebuilt
`test_flint_gguf` with `VT_CPU_PAGED_ATTN_NEON=1` reproduces the original red:
55/62 exact, 5 near-tie, **2 hard**, worst 4.53554, `EXIT=1`
(`/tmp/gate-mutation.log`).

## Re-adjudication at 3924575ed (2026-12-14)

Origin/main moved under the row (`39786ce9b9` -> `3924575ed`) and five of
its commits touched the row's reviewed surface: four touched
`src/vt/cpu/cpu_paged_attn.cpp` — 268b29dbb (the `sparse_keep_mask`
plumbing), b9e82a85f (the widened F16 flash dot), 7e97667d5 (the S
recurrence as an explicit `std::fma`) and 572c4aded (the `k_is_f16`
fp16-NEON guard) — and ebc27b530 touched only the test, removing the
flash-order test's dead `#else` arm in
`tests/vt/test_ops_paged_attn_ggml_flash_order.cpp`. Only the `keep` mask
reaches the row's adjudicated lanes, and it is arithmetically inert when
`sparse_keep_mask == nullptr` — only the kolibri11-U3 path sets it — and applied
identically in the NEON lane (`cpu_paged_attn.cpp:597`) and the scalar body
(`:663`), after the softcap and before the `m` update. Every other change sits
in the `args.ggml_flash_order` arm (line 430+), which the row does not touch.
The scalar reference lane's arithmetic is unchanged and the NEON lane's
construction still follows it element for element; main never touched
`tests/vt/test_ops_paged_attn_neon.cpp`.

Rebase: zero conflicts (the hunks are disjoint). Every gate re-run on thalia
at the rebased head is logged in
`docs/bench-evidence/kernel-attn-paged-neon-exact-rebase-20261214/` (one log
per gate plus its README; the `neon-rebase-gate-*` pairs there are the
original off/on captures):

| gate | OFF | ON | log |
|---|---|---|---|
| `test_ops_paged_attn_neon` | 15,200,901, 0 failed | same (manages the knob itself) | `unit-neon.log` |
| Flint keep-quant token gate | 53/60 exact, 7 near-tie, 0 hard, worst 2.48648 | byte-identical PASS | `neon-rebase-gate-flint-{off,on}.log` |
| `test_flint_paged` | 208/208 | 208/208, logs identical below the per-arm annotation header (`diff` from line 2: empty; the full files differ only in the annotation) | `flint-paged-{off,on}.log`, `flint-paged-arms.diff.txt` |
| `test_ops_paged_attn_ggml_flash_order` (main-touched) | 5 cases, 18 assertions | green | `flash-order.log` |
| `tests/test_ops_paged_attn` | 1840, 0 failed | (shared scalar sweep) | `ops-paged-attn.log` |
| kolibri1 W3 ARGMAX chain | 1024/1024 | 1024/1024, log byte-identical | `neon-rebase-gate-kolibri-w3-{off,on}.log` |
| kolibri1 GGUF Q2_K token gate | FAIL (pre-existing) | FAIL, log byte-identical | `neon-rebase-gate-kolibri-gguf-{off,on}.log` |

The W3 and GGUF counts moved off the 2026-12-08 record (1028 -> 1024
assertions; the GGUF chain from 5/13 -> 37/44 compared) because main's
kolibri-1 forward-numerics commits changed the model outputs on those
untouched-by-the-row test files; the row's property, OFF == ON byte-identity,
holds on both gates. Red-first re-verified at the rebased head (logs
`mutation-red.log` and `mutation-restore-green.log` in the same evidence
directory): restoring `cpu_paged_attn.cpp` to `origin/main` and rebuilding
makes `test_ops_paged_attn_neon` red immediately (exit 1, 1 failed assertion,
aborted on the first memcmp case); the file was restored byte-for-byte and the
clean binary re-rebuilt green (15,200,901/15,200,901). The NO-GO speed
verdict carries: the rebased lane's arithmetic is source-identical to the
adjudicated head, and the arm stays off by default.

## Outcome

The NEON lane is correct: it is bit-identical to the scalar reference on every
served shape, and the Flint keep-quant gate matches the OFF arm exactly.

The performance verdict is **NO-GO for the arm as a speed lever**. The measured
end-to-end gain does not survive exactness, and the knob stays opt-in and off.
The exactness fix lands anyway: an opt-in arm that silently changes greedy
tokens is a trap, and this one is now safe to enable for anyone who wants it.
The local issue stays open until the pull request lands.
The remaining alternative, an approximate K-dot (f64 lanes), is rejected: it
still differs from the scalar chain on 86% of dots, and the model amplifies any
difference into flips.

## Owed

- `ISSUE-LOCAL-01M9B814JAZCDMXD6DRDQ9NKWQ`: the NEON lane's hard token
  flips on the Flint keep-quant gate (filed with this spec).
