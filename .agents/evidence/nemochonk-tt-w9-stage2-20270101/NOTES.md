# W9 stage 2 — NOTES (2027-01-01)

Worktree `/home/lu_zero/Sources/vllm.cpp-w9wave`, branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w9-device-fp8`, base `4f3ed96e1` +
`ded9963b2` (stage-1 record). Spec
`.agents/specs/nemochonk-nano-tt-w9-device-fp8.md` ## Work breakdown item 3.
Issue `ISSUE-LOCAL-01MB5S311ZSQWKWZSBKDRM63CB` stays OPEN (the device windows
are QUEUED; stage 3 and stage 4 remain).

## The three design decisions the stage owed

1. **The scale-floor lift, applied at BOTH arms' cache-write call sites.**
   The TT cache write cannot consume sub-floor scales (the pin kernel flushes
   them to silent zeros — stage-1's 225/512 swept groups), and the token gate
   holds only while both arms dequantize identically, so the floor is lifted
   at the CPU arm's write site too (`vt::Fp8DsMlaEffectiveScaleFloor`,
   include/vt/fp8_kv.h): the config knob `dsa_fp8_kv_cache_scale_floor`
   lifted to 2^-23 from below, a larger knob value wins. This is a CPU-arm
   behavior change on the FP8-flagged path, gated red-first by the
   deep-underflow fixture (case 5c) and pinned at the helper by the unit gate.
   **Its CPU-arm consequence, measured:** `test_nemochonk_forward` stays
   60,772|60,772 and `test_nemochonk` 330|330 — the lift moves no recorded
   CPU output (the recorded fixtures have no sub-floor groups; the lifted
   floor is exactly the fork's own `dsa_fp8_kv_cache_scale_floor = 2^-23`
   configuration, sparse_mqa.py:483, which stage-1 measured window-safe:
   0 below-floor groups). A fixture whose groups sit below 448·2^-24 would
   change: its bytes flush to zero through BOTH arms identically — that is
   the parity the gate holds on, and the value the pin kernel would have
   produced silently, produced exactly.
2. **Block max |x| > 57344: REFUSED, not clamped.** The stage-1 record left
   clamp-or-refuse owed to stage 2. Refusal wins: a clamp is a silent lossy
   rewrite of the model's activations that the fork does not perform, while
   the refusal names the bound and the reason (the fork's ±448 byte clamp
   does NOT bound the scale). Both arms refuse with the same message, so the
   pair stays total over the configs it serves. Real weights that cross
   57344 in a DSA sublayer are a measured gap for the device windows, not a
   silent divergence.
3. **The geometry guard is the TT composition's; the CPU arm's shape surface
   is unchanged.** The mapping is PROVEN at head_dim 256 only (v_dim 512 /
   K_DIM 768 = 1040 B). The TT arm refuses any other head dim BY NAME (case
   5b, hd 384: passes the fork row-format check, refused by the mapping
   check); the CPU arm — whose consumer dequantizes the fork rows and needs
   no pin geometry — keeps serving hd ≡ 0 (mod 128), and case 5b pins that
   the CPU arm still serves. The arms agree on every config BOTH serve; the
   W8 dims-refusal case (no row format at all) is untouched and still
   symmetric.

## The consumer seam

`vt::DsaSparseSdpa` (OpId `kDsaSparseSdpa`, appended before `kCount`):

- **Contract** (include/vt/ops.h DsaSparseSdpaArgs): q [H, S, K_DIM] bf16
  with the latent half ZERO (the probe's phase-B fork-mapped framing); kv
  [T, row_bytes] kI8 — the packed SCALED_FP8 rows `ComposePackedScaledFp8Row`
  builds; indices [S, topk] i32 with `-1` the masked sentinel as a contiguous
  tail (the pin's 0xFFFFFFFF is the same bits); out [H, S, v_dim] bf16 — the
  pin's declared output dtype, the composition's rounding point.
- **The wrapper validates what the pin does not** (src/vt/ops.cpp): the row
  geometry identity (`packed_kv_payload_bytes`, kernels/
  sparse_sdpa_common.hpp:84-87 @ pin), the v_dim ≡ 0 (mod 512) rule
  (sparse_sdpa_device_operation.cpp:134-142 @ pin), the producer
  preconditions (sentinel tail contiguous, ≥ 1 valid key per row, valid <
  T), and the SCALE WINDOW {0} ∪ [2^-23, 2^7] per cached row
  (sparse_sdpa.hpp:57-62 @ pin — the pin validates nothing and a violating
  scale gives silent wrong output). The window check is the
  skip-the-floor mutation's detector: with the lift skipped, the composed
  rows carry sub-floor scales and the op refuses by name.
- **CPU reference** (src/vt/cpu/cpu_dsa_sparse_sdpa.cpp): decodes the packed
  rows with the in-tree codec and runs the fork consumer's own math
  (nemochonk_forward.cpp:716-764 — per-query selected-row decode, the f32
  dot in visit order, the max-subtracted softmax, the weighted V sum), then
  the ONE bf16 store the pin's output dtype makes. The full-width dot walks
  q's exact zeros over the latent half, so it equals q_k · K with the fork's
  accumulation order — f32 addition with exact zeros preserves every partial
  sum.
- **TT kernel** (src/vt/tenstorrent/tenstorrent_sparse_sdpa.cpp, its own TU
  in `vllm_tenstorrent_ops` — `sparse_sdpa.hpp` joins the object library
  without widening the matmul.hpp/nlohmann ABI hazard the library split
  exists for): stages q as ROW_MAJOR BFLOAT16 [1, H, S, K_DIM] (bits
  verbatim), kv VERBATIM through the FP8_E4M3 HostBuffer route (the probe's
  byte-exact staging), indices as UINT32 (the bit-identical reinterpret),
  calls `ttnn::transformer::sparse_sdpa(v_dim 512, SCALED_FP8, scale,
  k_chunk 128)`, and commits the bf16 output through
  `CommitDeviceLogical2D`.
- **DsaTT** (nemochonk_tt_forward.cpp): the FP8 branch writes the fork rows
  at the SAME call site as before (floor lift + block-max guard added
  beside it), composes the 1040 B rows, stages q bf16 + the packed rows +
  the selection, and consumes through the op; the paged-cache write and the
  gather-attention read remain ONLY on the non-FP8 branch (case 5's census
  deltas assert zero of them on the FP8 path). The bf16 q staging and the
  op's bf16 output store are the composition's rounding points — both
  fork-native (the fork's model dtype is bf16 throughout); the CPU arm's
  f32 consumer is the parity definition the bands measure against.

## Red-first capture (`.red-capture.log`, current tree BEFORE the change)

| case | intended reason | red evidence |
|---|---|---|
| case 5 (W9 composition) | the composition absent = the dequant fallback detected | `CensusDelta ReshapeAndCache 4 == 0` FAIL, `QsaGatherAttention == 0` FAIL, `DsaSparseSdpa >= 4` FAIL (tokens/band still passed — the dequant path is numerically fine, which is why the census is the detector) |
| case 5b (geometry guard) | the refusal absent | `REQUIRE(!tt_message.empty())` FAIL — the TT arm SERVED hd 384 |
| case 5c (floor lift) | the sdpa census absent | `CensusDelta DsaSparseSdpa >= 4` FAIL (parity green — the floor's teeth are the op's window validation, exercised under MUT2) |

## Mutation table (each applied, run, restored byte-for-byte — sha-verified)

| mutation | where | focused gate result |
|---|---|---|
| MUT1: corrupt the composed row's V scale slots (`scales[i] *= 2.0F`, in-window so it flows through) | fp8_kv.h `ComposePackedScaledFp8Row` | case 5 RED: last-row max_abs 4.74e-2 / 4.81e-2 vs band 1e-3, both steps FAIL (tokens survived; the band caught it) |
| MUT2: skip the floor lift at both call sites (raw config knob) | nemochonk_forward.cpp:681 + nemochonk_tt_forward.cpp:709 | case 5c RED: refused by name — `token 0 quantized to a scale outside the pin window {0} ∪ [2^-23, 2^7] — the cache-write floor did not lift (the pin kernel would flush it to a silent zero)` (nemochonk_forward.cpp:699, the arm's own tripwire; the op's wrapper validation is the second tooth) |
| MUT3: delete the production consumer call site (compile-alive stub) | nemochonk_tt_forward.cpp DsaTT | case 5 RED: both steps' tokens DIVERGE, bands FAIL, and `CensusDelta DsaSparseSdpa >= 4` FAIL — the reachability property. Note the registry greedy-decode case (case 1) cannot be this stage's reachability case: its `MEM-` fixture has no DSA blocks; case 5's FP8 `**` fixture IS the tiny-checkpoint reachability case for the byte path |

Restores: sha256 `4b87b37d…` (fp8_kv.h), `6d21b548…` (nemochonk_forward.cpp),
`b6dd689c…` (nemochonk_tt_forward.cpp) matched the pre-mutation snapshots
exactly; the clean rebuild then re-ran the whole suite green.

## Bands (the W4 policy: measured loose-first, then tightened)

The rig runs the registered CPU reference on both sides, so what the band
measures is the composition's OWN rounding points: the bf16 q staging
(~2^-9 relative on the scored q) and the op's bf16 output store (~2^-9 on
the attention output). NOT the probe's strict 1%-element bar (stage-1
record documents why the W4 policy replaces it).

| case | step 0 | step 1 | band | margin |
|---|---|---|---|---|
| case 5 (composition, vs CPU arm last-row) | 5.9855e-4 | 3.50989e-4 | 1e-3 | 1.67x over the measured worst, ~30x under the bf16 class's theoretical worst |
| case 5c (deep-underflow K group) | 3.41147e-4 | 3.47499e-4 | 1e-3 | same class |

Token-exactness held at every step of every case (ids asserted per step).

## Gates

- `test_nemochonk_tt` (the host rig; cases 1-2 additionally ran on the card
  because this box holds the P150): **9 cases / 118 assertions, 0 failed** —
  grew by the stage-2 cases; every non-FP8 case unchanged (case 4's
  assertions byte-identical, band 1e-5 held).
- `test_ops_dsa_indexer`: **15 / 15, 2474|2474** — grew by the pin-row unit
  gate (656 assertions: compose byte-exactness, the window constants, the
  floor-lift semantics, the sub-floor group, the corruption detectors).
- CPU tiers, EXACT baselines: `test_nemochonk` **330|330**,
  `test_nemochonk_forward` **60,772|60,772** (the floor lift moved nothing),
  `test_model_registry` **1299|1299** (1 skipped, pre-existing env-gated
  case).
- Records: `agent-issue-index --refresh` OK (generated-UNTRACKED),
  `check-agent-record` OK after repairing ONE anchor my op_provider.cpp
  edit shifted (`backend-matrix.md` DFLASH2-STAGE-A
  `src/vt/op_provider.cpp:759` → `:761` — the record edit rides this
  change per AGENTS.md).

## The device observation (NOT a measurement — recorded for the queued window)

The first TT-kernel execution attempt happened accidentally during bring-up,
BEFORE the rig provider existed and WITHOUT the device ritual (no flock, no
`luwen reset`, no cache wipe; `TT_METAL_RUNTIME_ROOT` set, CWD not the
source root): `test_nemochonk_tt` resolved `kDsaSparseSdpa` to the REAL
kTENSTORRENT kernel, which crashed in
`SparseSDPAProgramFactory::select_plan` at program-cache lookup —
`ShapeBase[] index out of range. 2 not in [-4, 2)` — before any kernel ran.
The probe proved 768/512/1040 B EXECUTES (phase B) with an fp8 q and S=64;
this call differed in q dtype (bf16), S=12, and topk=8. That is one raw
data point, not a valid run: the queued window re-runs under the ritual and
owns the question (bf16-q plan coverage at the pin vs the probe's fp8-q
arm). Recorded so the window owner starts from the trace, not from
surprise.

## Environment note

`.env` is absent in this worktree (untracked, first use). No gate this
stage must pass needs an environment value (CPU-first; no push, no PR, no
device window), so every environment gate stays PENDING per policy —
reported, not assumed.

## What did NOT change

- The FP8 INDEXER arm (host-staged quant/score chain, q_scale/k_scale):
  untouched; its census lines still assert.
- The non-FP8 DSA branch: byte-identical (case 4's assertions and band
  unchanged; the paged-cache write and the gather-attention read still own
  it).
- The MTP draft: still refuses `fp8_kv_cache` by name (case 7 unchanged).
- The fork-row format, the codec, `WriteFp8DsMlaRow`/`DequantFp8DsMlaRow`
  semantics: unchanged (the unit gate pins the compose as a pure function
  of the fork row).
