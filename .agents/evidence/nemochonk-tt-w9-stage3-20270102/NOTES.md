# W9 stage 3 — NOTES (2027-01-02)

Worktree `/home/lu_zero/Sources/vllm.cpp-w9wave`, branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w9-device-fp8`, HEAD `3972602f2` +
this stage. Spec `.agents/specs/nemochonk-nano-tt-w9-device-fp8.md`
## Work breakdown item 4 (stage 3, the decode-side FP8-direct consumer).
Issue `ISSUE-LOCAL-01MB5S311ZSQWKWZSBKDRM63CB` stays OPEN (stage 4 and the
device windows remain). The design record is `DESIGN.md` in this directory;
NOTES carries the results. CPU-FIRST throughout — the local card was never
taken (no `gpu.lock`, no lease, no device kernel; the host-rig binaries'
UMD enumeration probe is the same behavior the stage-2 CPU-tier logs
record).

## The design, one paragraph

The fork splits its consumer BY STEP KIND on engine metadata
(`sparse_mqa.py:14-16`, `:585-592`): decode queries consume the FP8 rows
directly (`triton_sparse_mqa_fp8_fwd`, S decode queries against T cached
rows, S ≠ T), prefill chunks dequantize once into a bf16 workspace. Our
stage-2 byte path serves every query through ONE batched S == T call — the
prefill shape — and no decode call site exists. Stage 3 lands the decode
arm through the ONE proven seam (design decision (b) of `DESIGN.md` §2,
parity-first: a second gather-and-decode-inside consumer would need a paged
FP8 cache carrier the registry refuses by name and would land dead): the
decode queries of a step — the tokens after the step's `num_computed` mark,
read from `attn_meta.num_computed_tokens_cpu`, the classification field the
registry input already carries — are served by a NEW op id
(`kDsaSparseSdpaDecode`, the fork's decode arm's identity) at the decode
shape against the FULL staged row set, while the prefill queries keep the
stage-2 batched consumer. Both calls read THE SAME composed row buffer: the
decode read inherits the written bytes, no requant, and the scale-window
validation stays armed at the decode wrapper. The CPU arm is untouched (one
consumer serves every query — the parity definition; there is no separate
CPU decode path to change, verified at `nemochonk_forward.cpp:716-769`).
The non-FP8 TT branch ignores the classification by design (the fork's bf16
cache has no consumer split).

Op refusals at the decode wrapper are self-descriptive under the decode op's
own prefix `dsa_sparse_sdpa_decode:` (`src/vt/ops.cpp:5099`), distinct from
the stage-2 `dsa_sparse_sdpa:` prefix.

## Red-first capture (`red-capture.log`, HEAD `3972602f2` + case 6 only)

The case references only symbols that exist at stage-2 HEAD
(`ModelForwardInput`, `num_computed_tokens_cpu`, the string census tag), so
it compiled and ran on the pre-change tree:

| assertion | result |
|---|---|
| decode step 0/1 tokens | cpu 10 = tt 10, `max_abs=0` — parity GREEN (the batched prefill consumer is numerically equivalent) |
| `CensusDelta(census0, "DsaSparseSdpaDecode") >= 2 * kDecodeSteps` | FAIL: `0 >= 4` — the decode FP8-direct consumer is ABSENT; the census is the detector |

This is stage-2 case 5c's red shape: the FP8-direct decode consumer absent =
the prefill consumer served the decode step, detected via census deltas,
because the fallback is numerically fine.

## The landed change (10 files + the case)

- `include/vt/ops.h`: `kDsaSparseSdpaDecode` appended before `kCount` (no id
  shifts); `DsaSparseSdpaDecode` declared, same `DsaSparseSdpaFn`.
- `src/vt/ops.cpp`: the stage-2 wrapper's validation lifted verbatim into
  `DsaSparseSdpaValidateAndDispatch(op, ..., decode_shape)`; `DsaSparseSdpa`
  dispatches with `false`, the new `DsaSparseSdpaDecode` with `true` plus the
  decode-shape contract `seq <= tokens` (the decode arm's queries attend a
  staged context at least as large — the fork's decode kernel reads the
  cache its steps wrote). Every existing check message is unchanged.
- `src/vt/cpu/cpu_dsa_sparse_sdpa.cpp`: the SAME kernel body registered
  under both ids — one numeric model; the decode identity is the op id, not
  a second kernel.
- `src/vt/tenstorrent/tenstorrent_sparse_sdpa.cpp` +
  `tenstorrent_internal.h` + `tenstorrent_ops.cpp`: the decode entry
  (`DsaSparseSdpaDecodeKernelEntry`) forwards to the same shape-generic
  staging body; registered on kTENSTORRENT.
- `src/vt/op_provider.cpp`: the op name case.
- `src/vllm/model_executor/models/nemochonk_tt_forward.cpp` (+ `.h`):
  `ForwardNemoChonkTT` gains `decode_query_count = 0` (default — every
  existing direct caller unchanged); `DsaTT` threads it; the FP8 branch
  splits: the batched consumer serves `[0, P)`, the decode consumer serves
  `[P, tokens)` against the SAME `pin_rows` buffer, outputs assembled in
  token order. D = 0 takes the stage-2 call shape (slices of the full
  range). The MTP draft call passes 0 explicitly (the draft is a dense
  prefill). The non-FP8 branch ignores the count, commented.
- `src/vllm/model_executor/models/nemochonk_registry.cpp`: the TT dispatch
  derives the count from `input.attn_meta.num_computed_tokens_cpu` (the
  single-sequence W1 forward: a batched metadata is refused by name; the
  entry is range-checked; absent metadata = 0 = bit-identical). The CPU
  dispatch stays untouched.
- `tests/vllm/models/test_nemochonk_tt.cpp`: case 6 (the decode case, the
  realckpt pattern through the PRODUCTION registry entry on the host rig) +
  `ProvDsaSparseSdpaDecode` (the decode census tag) + its registration.

## Mutation table (focused gate, sha-verified byte-for-byte restores)

Pre-mutation hashes: fp8_kv.h `4b87b37d…2f4b17`, nemochonk_tt_forward.cpp
`0d989f18…e8982a`.

| mutation | where | focused gate result |
|---|---|---|
| MUT1: corrupt the composed row's V scale slots (`scales[i] *= 2.0F`, in-window so it flows through) | fp8_kv.h `ComposePackedScaledFp8Row` | decode case RED: last-row max_abs 1.86465e-2 / 1.96992e-2 vs band 1e-3, both steps FAIL (tokens survived; the band caught it); `mut1-scale-corrupt.log` |
| MUT2: skip the decode FP8-direct call site (the decode call routed to the batched op) | nemochonk_tt_forward.cpp `stage_call` | decode case RED on the census ALONE: `CensusDelta("DsaSparseSdpaDecode") 0 >= 4` FAIL, parity green (`max_abs=0` — the prefill consumer is numerically equivalent, which is why the census is the detector); `mut2-call-site-skip.log` |

Restores: sha256 matched the pre-mutation snapshots exactly (both files);
the clean rebuild then re-ran the focused gate green.

## Bands (the W4 policy: measured loose-first, then tightened)

The rig runs the registered CPU reference on both sides, so the band
measures the composition's own rounding points (the bf16 q staging and the
op's bf16 output store). The first green run (loose 1e-2) measured worst
**0** — bit-identical: the checkpoint fixture's model dtype is bf16, so
every staged value is already model-dtype-rounded and both rounding points
are exact on it. The band stands at **1e-3** (case 5's class value, NOT the
measured 0): the class covers a future fixture whose weights carry sub-bf16
precision, and the MUT1 detector sits ~19x above it (1.86e-2). Tokens exact
at every step (the prefill step and both decode steps: cpu 10 = tt 10).
NOT the probe's strict 1%-element bar.

## Gates (this host, TT-enabled build `/tmp/w9stage3-tt`,
`VLLM_CPP_TENSTORRENT=ON` against the pin+3 install — the touched TT TUs
compile and are in scope)

- Focused host-rig sweep (`--test-case='*W7*,*W8*,*W9*'`): **8 cases |
  96 assertions, 0 failed** (`focused-green.log` is the W8/W9 7|79 run;
  `focused-green-final.log` the W7/W8/W9 8|96 run). The FULL
  `test_nemochonk_tt` (with the card cases 1-3) stays a device-window item —
  those cases need the card, and this stage is CPU-first.
- CPU tiers EXACT at the stage-2 baselines: `test_nemochonk` **330|330**,
  `test_nemochonk_forward` **60,772|60,772**, `test_model_registry`
  **1299|1299** — the change grew only the new case. `test_ops_dsa_indexer`
  **2474|2474** (the stage-2 record's count, unchanged).
- Pre-edit preflight: 845/845 host TUs compiled; the only failure is the
  RECORDED environmental `check-windows-portability` pwsh failure, 6
  environment skips (no arm/cuda/triton toolchains) — the stage-2 shape.

## On-card shapes owed to the queued window owner

The decode TT kernel executes the same vendor op at NEW plan shapes. Every
shape this stage's CPU-first work demands on card (TinyConfig `**`, n_heads
8, topk 8, v_dim 512, K_DIM 768, 1040 B rows, bf16 q):

| shape | S (queries) | T (staged rows) | provenance |
|---|---|---|---|
| recorded stage-2 | 12 | 12 | executed green twice under ritual |
| recorded stage-1 probe | 64 | 64 | fp8 q family |
| **NEW decode** | 1 | 13 | case 6's first decode step (prompt 12 + 1) |
| **NEW decode** | 1 | 14 | case 6's second decode step (13 + 1) |

S=1 with T>S is unproven at the pin (`select_plan` keyed once on an
uncovered shape; the stage-2 datum resolved that crash to a ritual artifact
and the shape itself served green twice). The window owner gates these
shapes; nothing here assumes them.

## Reachability

The decode consumer's production call site is `DsaTT`'s FP8-branch decode
call, reached from `ModelRegistry::Forward` through the TT dispatch's
metadata-derived classification; case 6 drives exactly that path and is the
stage's reachability case (the stage-2 precedent: the FP8 `**` fixture is
the tiny-checkpoint reachability case). What remains unreached: the
ENGINE-side cache-driven decode step — a real single-token call against a
carried cache — refused by name at `nemochonk_registry.cpp` and Owed to
`ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1`; the commit body names it.

## Environment gates

PENDING (`.env` absent, first use; no gate this stage must pass needs a
value — reported per policy, not assumed).
