# KERNEL-ATTN-PAGED-NEON-EXACT: the NEON paged-attention lane against the scalar reference

Row: `KERNEL-ATTN-PAGED-NEON-EXACT` (not in the roadmap matrix; owned through
this spec and the `_owed` issue below).

## Now

`ACTIVE`, 2026-12-08. Red evidence measured; diagnosis, fix attempt, and the
adopt-or-NO-GO verdict are open.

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

## Owed

- `ISSUE-LOCAL-01M9B814JAZCDMXD6DRDQ9NKWQ`: the NEON lane's hard token
  flips on the Flint keep-quant gate (filed with this spec).
