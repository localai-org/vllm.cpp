# NemoChonk TT W8: the FP8 indexer and FP8 KV-cache arms — the refusal lifts

Row `NEW-CANDIDATE-PORTS`. This wave's issue is
`ISSUE-LOCAL-01MB04Y08EQVBBVT7FZJRX3PVY`. The W7 issue
`ISSUE-LOCAL-01MAV792681SC19NE742PQRC1T` is the DSA wave whose `## Owed` this
spec claims; the W6 issue `ISSUE-LOCAL-01MASV05W0Y4ZMSQPRD3NG4ZNZ` keeps the
mxfp8-requant weight arm this wave does NOT absorb. Base `8c2940b2a`
(`origin/main`, which carries the landed W7 stages: the reader un-skip, the CPU
DSA arm, the TT `DsaTT` composition, and the narrowed FP8 refusal — commit
subjects `fbdc5cbe3`, `8c2940b2a`). Branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w8-fp8-arms`, worktree `/tmp/nk-w8`.

**Device constraint governing this spec: CPU-FIRST, exactly as W7.** The FP8
arms land on the CPU arm and on the TT arm's host-staged composition; the
device gates ride the same QUEUED card-window list W7 recorded. No device run
is an immediate step of this wave.

## Scope

W7 mirrored the non-FP8 DSA branch and narrowed the TT refusal to
FP8-flagged DSA sublayers: `nemochonk_tt_forward.cpp:657` refuses when
`config.dsa.fp8_indexer || config.dsa.fp8_kv_cache`, by name, before any DSA
weight is read. The pinned checkpoint sets BOTH flags true
(`/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview/params.json`,
`dsa` block: `fp8_indexer: true, fp8_kv_cache: true` — verified 2026-12-29), so
the real-weights token gate (the W5 `## Owed` capstone) still cannot run on the
pinned artifact. The fork SERVES the FP8 branches, and it defines them on CPU
too — the arms are mirrorable references, not device-only approximations.

IN (each gated separately):

1. The FP8-indexer arm on the CPU forward: per-(token, head) E4M3 Q with the
   UE8M0 scale folded into the weights (the op seam's existing `q_scale`
   member), the 132-byte FP8 indexer K-cache row, and the per-token `k_scale`
   term in the score. The mechanism is below, verified at the fork head.
2. The FP8-KV-cache arm (`fp8_ds_mla`) on the CPU forward: the 528-byte
   `[K e4m3 | V e4m3 | 4 F32 scales]` cache row, written per-128-group with
   power-of-two scales, and the consumer reading the rows through exact
   dequantization into the existing bf16 sparse-MQA path — the fork's own
   prefill design.
3. The same two arms on the TT composition (`DsaTT`): the quant + score +
   selection chain HOST-STAGED (the W7 pattern — the rapidtt FP32 mandate
   stands; see Risks), the cache rows in the FP8 format, and the consumer
   dequantizing before the existing gather-attention bf16 read.
4. The refusal lift: `nemochonk_tt_forward.cpp:657` narrows again — a trunk
   DSA sublayer under either FP8 flag is SERVED once its arm gates green. MTP
   keeps refusing (`kMtp`); the draft's own indexer tensors stay
   `kMtp`-skipped exactly as W7 left them. The refusal message keeps its
   "DSA" and "sublayer <i>" tokens (the W4-era case-3 contract).

OUT (named, so they are not discovered later): the MXFP8 weight requant (the
`qscale_weight` sidecars stay loaded-but-forward-unused — that is the W6 Owed
item, see the weights note below), the fork's decode-side FP8-direct sparse-MQA
kernel (our arms mirror the fork's PREFILL surface, which dequantizes; our
forward is step-wise, so the prefill path is the matching upstream surface),
MTP, the vision tower, GGUF k-quants, the engine serve half, the device FP8
compute arm (Owed), any throughput claim, and any pin advance.

## The FP8 mechanism, verified at the fork head

Primary reference: the Mistral vLLM fork @ `16916ca8d880553d3fa46e40715654c1b6d2f2c3`
(`.agents/oracles/mistral5-vllm-fork.md`), re-verified this session at
`/tmp/nemochonk-fork` (head prints `16916ca8`). Every cite below was read in
full this session. Path prefix `vllm/` omitted.

### What `fp8_indexer=true` changes

- Config: `transformers_utils/configs/mistral.py:915` reads `dsa.fp8_indexer`
  into `dsa_fp8_indexer`; `:923` derives `index_kv_dtype = "fp8" if
  fp8_indexer else "bf16"` — the INDEXER K-cache dtype follows this flag, not
  the KV flag; `:735` ASSERTS the flag true in the params-json path ("Only the
  FP8 indexer cache is supported"). The flag is read and asserted, never
  cosmetic. `:916-921` reads per-path amax floors (`fp8_indexer_q_amax_floor`,
  `fp8_indexer_k_amax_floor`, default 0.0 → the code defaults 1e-10,
  `models/mistral/mistral_large5/nvidia/indexer.py:55-56,592-606`).
- `models/mistral/mistral_large5/nvidia/indexer.py:588` `is_fp8` defaults
  TRUE; `:573` `quant_block_size = 128`; `:590` pads the indexer head count to
  DeepGEMM's supported MQA-logits counts when fp8 (4 -> 32 on CUDA+DeepGEMM;
  `_padded_indexer_num_heads` `:82-88` returns the count unchanged when
  DeepGEMM is unsupported — the CPU path keeps 4 heads).
- Q: the non-fused FP8 branch `indexer.py:695-704` runs
  `per_token_group_quant_fp8(q.reshape(-1, head_dim), 128,
  column_major_scales=False, use_ue8m0=True)` — E4M3 values with ONE
  power-of-two scale per (token, head) group (the group IS the 128-wide head),
  then FOLDS the scale into the weights: `weights = weights * q_scale *
  self.weights_scale` (`:702-704`; `weights_scale = head_dim**-0.5 *
  n_heads**-0.5`, `:625`). The CUDA-fused path
  (`use_fused_fp8 = is_fp8 && cuda && head_dim==128 && pcp==1`, `:632-636`)
  does the same quant + fold + head-pad in the registered op
  `_ml5_indexer_q_quant_scale` (`:169-240`), via the Triton kernel
  `_ue8m0_scale_from_amax` (`:96-107`): amax floored, `scale = amax / 448`,
  rounded UP to a power of two by the exponent-bit trick
  (`(bits + 0x007FFFFF) & 0x7F800000`), zero-safe reciprocal.
- K: LayerNormed then E4M3 into the indexer K-cache. The cache row is
  `head_dim + head_dim//128*4` = **132 uint8 bytes per token** — 128 E4M3 K
  values + one F32 scale — vs 128 BF16 when not fp8 (`indexer.py:459-464`
  `indexer_cache_row`). The fused path writes it through
  `mistral_large5_indexer_k_norm_cache_write` (`:364-422`, LayerNorm + quant +
  paged write, amax floor, FNUZ platform note); the non-fused path inserts
  through `ops.indexer_k_quant_and_cache(k, kv_cache, slot_mapping,
  quant_block_size=128, scale_fmt="ue8m0")`
  (`model_executor/layers/sparse_attn_indexer.py:809-818`). EVERY fp8 path
  stores FP8 K in the cache; only the PYTHON-side `k` tensor stays bf16 before
  the insert.
- Score: `csrc/cpu/sgl-kernels/paged_mqa_logits.cpp` — `dot_fp8_128`
  (`:55-63`) decodes both E4M3 operands to BF16 (`CVT_FP8_TO_BF16`) and
  accumulates F32 (`_mm512_dpbf16_ps` + `_mm512_reduce_add_ps`); the per-head
  dot is clamped to zero (`:121-123`, the W7-amended ReLU), head-summed ×
  weight, and the row is finally multiplied by the per-token `k_scale` read
  from the cache row's F32 slot (`:108-110, :126`:
  `out_row[token] = score_sum * k_scale`). The E4M3→BF16 decode is EXACT (3
  mantissa bits fit BF16's 7; E4M3 min subnormal 2^-9 is far above BF16's min
  normal), so the dot's only departure from a naive-double reference is F32
  accumulation order.
- The fork's CPU reference IS the FP8 path:
  `sparse_attn_indexer.py:1634-1660` `forward_cpu` asserts `q_quant` is "a
  single FP8 q_quant tensor" and runs `fp8_paged_mqa_logits_cpu` /
  `topk_transform_512_cpu` over the paged FP8 K-cache. The k=512 assert
  (`:1701-1703`) stays a harness limit (W7 risk, unchanged). **A CPU reference
  exists; the FP8 is not a device-only approximation** — this falsifies the
  wave's first stop-condition candidate before it could fire.

### What `fp8_kv_cache=true` changes

- Config: `configs/mistral.py:928` reads `dsa.fp8_kv_cache` into
  `dsa_fp8_kv_cache`; `:929-930` the scale floor (default 0.0;
  `sparse_mqa.py:483-502` resolves `dsa_fp8_kv_cache_scale_floor`). The
  dtype selection is the fork's DEFAULT, not an opt-in:
  `model_executor/models/config.py:2121-2128` — for any config with
  `index_topk`, `cache_dtype == "auto"` becomes `"fp8_ds_mla"` ("to halve
  KV-cache footprint with matching accuracy"), `--kv-cache-dtype` overrides,
  and block_size defaults 64.
- Row: `models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py:1-8` —
  each token is a **528-byte row `[K e4m3 (256) | V e4m3 (256) | 4 fp32
  scales]`**, one power-of-two scale per 128 values (`FP8_ROW_BYTES = 528`,
  `:11`; `_HEAD_SIZE = 256`, `_GROUP = 128`, `:12-13`). Writer
  `write_fp8_rows` (`:96-117`, called from
  `sparse_mqa.py:538-547` `do_kv_cache_update` when `is_fp8`; the non-fp8 arm
  is `reshape_and_cache_flash`, `:549-554`): per 128-group, amax floored at
  `448.0 * scale_floor`, `scale = amax / 448` rounded UP to a power of two
  (`:37-41`, same exponent-bit trick), `quant = clamp(x * (1/scale), ±448)`
  cast to `float8e4nv` (E4M3, max 448, `:44-45`), the F32 scale stored in the
  row's tail (`:52-53`).
- Consumer: `sparse_mqa.py:14-22` — DECODE runs `triton_sparse_mqa_fp8_fwd`
  on the FP8 rows directly ("whose power-of-two scales keep its bf16 matmuls
  exact" — the SCALES are exact in bf16; the E4M3 products still round in the
  bf16 matmul), while PREFILL with enough queries dequantizes the selected
  rows ONCE into a bf16 workspace (`triton_sparse_mqa_fp8_gather_bf16`,
  `:505-511` `dequantize_rows`) and runs the bf16 kernel — because a prefill's
  queries share most rows and per-query dequantization would redo the work.
  SM100 carries its own kernel triple (`:480-486`). Power-of-two scales make
  the DEQUANTIZATION itself exact: dequant(E4M3 byte) reproduces the exact
  value the quant stored, so the prefill surface loses nothing to the cache
  format except the E4M3 encoding step.

### The weights are NOT FP8 — and the flags do not imply they are

The W5 census wording ("the WEIGHTS are not FP8; the COMPUTE and KV CACHE are
FP8") is confirmed and needs one refinement. The stored artifact carries the
DSA attention weights as BF16 with F32 `qscale_weight` sidecars
(`.agents/evidence/nemochonk-tt-w7-census-20261227/NOTES.md:23-33`: `wq_b`
BF16 [512, 3072] + F32 [512, 96]; `wq`/`wk`/`wv`/`wo` BF16 + F32
group-of-32 scales). But the checkpoint DECLARES an FP8 weight intent —
`params.json` `quantization`: `qformat_weight: fp8_e4m3`, `qscheme_weight:
BLOCK` (32 in, 1 out), `use_ue8m0_for_qscales: true`,
`quantize_attn_projections: true`, `quantize_indexer_q_projection: true` — and
the fork realizes it as an ON-THE-FLY conversion: "Consolidated Mistral
sublayer weight loading with on-the-fly BF16 + `qscale_weight` -> MXFP8 +
UE8M0 conversion" (`models/mistral/mistral_large5/nvidia/model.py:14`;
`fp8_scales.py:4-9` records the BF16-unscaled exceptions it excludes). So:

- `fp8_indexer` / `fp8_kv_cache` are ACTIVATION- and CACHE-side quantization.
  They are independent of the weight arm; neither flag quantizes a stored
  weight.
- The weight-side MXFP8 requant (BF16 + qscale -> MXFP8 + UE8M0 GEMM operands)
  remains the W6 Owed item, untouched by this wave. Our arms keep running
  BF16 GEMMs over the stored weights; the real-weights fork-parity anchor
  still waits on BOTH the requant and these arms (W7 `## Owed`).

## Upstream chain (the W7 anchors that stand unchanged)

`model.py:526-529` the mixer dispatch; `indexer.py:570-632` the init; the
score formula and the ReLU clamp (`paged_mqa_logits.cpp:118-126`); the top-k
tie rule (`topk.cpp:671-690`, `ops.h:673`); the consumer contract
(`sparse_mqa.py:1-19`); the config remap (`mistral.py:911-916`) — all read,
verified, and cited in `.agents/specs/nemochonk-nano-tt-w7-dsa.md`; this spec
does not repeat them.

## Our baseline

In-tree assets this wave builds on (all read at base `8c2940b2a`):

- `src/vt/cpu/cpu_ops.cpp:950-1020`: an E4M3 codec bit-matching vllm's —
  `kFp8Max = 448.0F`, `F8E4M3ToF32`, `F32ToF8E4M3` round-to-nearest-even
  saturating. The quant kernels this wave needs for E4M3 encode/decode
  EXIST; only the UE8M0 ceil-power-of-two scale encoding is new.
- `src/vt/cpu/cpu_cache.cpp:151-184`: `reshape_and_cache_fp8`, the CPU FP8
  KV-cache kernel with `k_scale`/`v_scale` (`StoreKvFp8E4M3`) — the
  scale-carrying FP8 cache-write precedent (an E4M3-kernel with a scalar
  scale; W8 adds the per-128-group UE8M0 row format).
- `include/vt/ops.h:2247-2253`: `DsaIndexerLogitsArgs.q_scale` — the OPTIONAL
  per-token-per-head F32 quantization scale, consumed in the per-(t, h) fold
  at `src/vt/cpu/cpu_dsa_indexer.cpp:76-100+`
  (`weights * q_scale * softmax_scale * n_head_scale`). The Q-side FP8 fold
  is ALREADY supported by the seam; the W7 stage-2a composition passes null
  (the unquantized arm).
- The op's missing half: `cpu_dsa_indexer.cpp:67-72` `LoadFloat` reads
  F32/BF16/F16 only, and the logits product has no `k_scale` term — the
  E4M3 K input and the per-token K-scale multiplier are the W8 op extension.
  Extend the EXISTING op's args/kinds (the `q_scale` member is the precedent
  and the pattern); a parallel NemoChonk-private scorer is the forbidden path.
- `nemochonk_forward.cpp:476-507` `NemoChonkDsaIndexer`, `:509`+
  `NemoChonkDsaForward`, dispatched at `:766`; `nemochonk_tt_forward.cpp:468`
  `DsaTT`, the refusal at `:657` and `:673`. The config already parses both
  flags (the refusal reads them).
- `src/vt/tenstorrent/tenstorrent_device.h:795-815`: FP8_E4M3 staging exists
  — resident operands staged verbatim, native ROW_MAJOR ("Blackhole only,
  ROW-MAJOR only for now" at the pin,
  `tt_metal/api/tt-metalium/tensor/tensor_types.hpp:35-37`), implemented in
  `tenstorrent_staging.cpp:100,142,149`. The readback caveat stands:
  tt-metal's host FP8→F32 decode flushes subnormals
  (`tenstorrent_device.h:844-847`), so byte-level FP8 verification goes
  through raw host bytes, not the f32 pivot.

## Port map

1. `include/vt/ops.h` + `src/vt/cpu/cpu_dsa_indexer.cpp`: the FP8-indexer
   extension — an E4M3 K-input kind (or a decoded-equivalent contract recorded
   beside `LoadFloat`) and the per-token `k_scale` member multiplying the
   summed row (`paged_mqa_logits.cpp:126`), NO new OpId, NO behavior change
   when the new members are unset (every existing call site byte-identical).
2. `src/vt/cpu/` the quant helpers: UE8M0 ceil-pow2 scale
   (`indexer.py:96-107` bit-exact), per-(token, head) E4M3 Q quant, and the
   132-byte indexer K-cache row writer + the 528-byte `fp8_ds_mla` row
   writer (`sparse_mqa_fp8_cache.py:31-57` bit-exact), reusing
   `cpu_ops.cpp`'s codec.
3. `nemochonk_forward.cpp`: the CPU arms — the indexer quant + fold through
   the existing `q_scale` seam, the FP8 caches, the consumer dequantizing the
   selected rows (exact, power-of-two) into the existing bf16 sparse-MQA
   path. Both flags are independent: each arm gates on its own flag.
4. `nemochonk_tt_forward.cpp`: the TT arms — quant + score + selection
   HOST-STAGED (the W7 rig), the FP8 cache rows through the composition's
   cache-write stage, the consumer dequantizing before the gather-attention
   read.
5. Records: `docs/USAGE.md` / `docs/FEATURES.md` rows move in the same change
   the refusal lifts; the W8 issue's resolution; the index refresh.

## Tests to port

Upstream defines no NemoChonk FP8 unit test; the W7 pattern (a naive-double
reference written independently in the test, cross-checked against the fork's
formulas) carries over, plus byte-exact encoding gates:

| Case | Test | Oracle |
|---|---|---|
| 1 | the UE8M0 scale: amax floor, ceil-power-of-two rounding, zero-group → scale 0 / quant 0 | the fork's bit-trick formula (`indexer.py:96-107`), computed independently in the test |
| 2 | the E4M3 encode/decode: RNE-saturating, ±448 clamp, subnormal values round-trip | the in-tree codec's recorded contract (`cpu_ops.cpp:950-1020`) |
| 3 | the FP8 indexer score: dot over decoded E4M3, ReLU, weight fold × q_scale × k_scale | naive-double loop, fork formula `paged_mqa_logits.cpp:55-63,118-126` |
| 4 | the `fp8_ds_mla` row: 528-byte layout, per-128 scale placement, EXACT dequant round trip | `sparse_mqa_fp8_cache.py:31-57`; dequant(quant(x)) == quant(x) decoded |
| 5 | the consumer: selected FP8 rows dequantized → the existing bf16 sparse-MQA == the direct path on a fixture | the W7 case-3 oracle at the dequantized values |
| 6 | reachability: an FP8-flagged `*`-pattern config decodes through BOTH arms via `ModelRegistry::Forward`; the refusal is gone on the trunk; the non-FP8 path is byte-identical to W7 | the W4/W7 harness shape + the W7 green gates re-run unchanged |

## Gates

Correctness first. **The tolerance decision — the wave's framing question:**
FP8 quantization is NOT an approximation the arms cannot share. The E4M3
encode (round-to-nearest-even, saturating) and the UE8M0 ceil-power-of-two
scale are exactly specified and deterministic; the score's `dot_fp8_128`
decodes E4M3 EXACTLY and accumulates in F32, so a naive-double oracle differs
only by F32 accumulation order — the same class of band the W7 gates already
carry (6.1e-4 realckpt / 1e-5 fixture policy). The real-weights token gate
compares CPU-vs-TT with BOTH arms mirroring the fork's FP8 semantics — FP8
vs FP8, not FP8 vs BF16 — and stays token-exact/banded WITHOUT a ratified
distributional gate, provided the score/selection chain stays host-staged and
deterministic. A distributional gate becomes REQUIRED only if the score moves
onto device FP8 compute (accumulation order stops being fixed) — that arm is
Owed (below), and the rapidtt evidence (TT FPU truncation flips top-k
selections, `docs/engine.md:245` per the W7 spec) independently forbids it on
this substrate. Near-tie divergence against the fork's CUDA kernels is a
different gate — fork-parity numerics stay Owed with the real-weights
fork-parity anchor (W7 `## Owed`), and this wave claims no fork-CUDA parity.

**Stage 1 (CPU-first, runnable NOW):** cases 1-6 green; red-first for the new
unit gates; the mutation set per W7 discipline — at minimum: drop the
ceil-pow2 rounding (case 1 RED), flip the E4M3 rounding mode (case 2 RED),
drop the `k_scale` term (case 3 RED), write a scale into the wrong row slot
(case 4 RED), skip the consumer dequant (case 5 RED), delete the production
FP8 call site (case 6 RED) — each byte-for-byte restored. FULL CPU tier:
`test_nemochonk`, `test_nemochonk_forward`, `test_model_registry`,
`test_nemochonk_tt` at their W7-landed baselines; every DSA-free config and
every non-FP8 DSA config byte-identical.

**Stage 2 (QUEUED — the next card window; NOT an immediate step).** W7's
queued device gate list (`.agents/specs/nemochonk-nano-tt-w7-dsa.md`,
`## Gates`) extends with the FP8 arms: the `*`-pattern FP8 cases token-exact
vs the CPU arm through the host-staged chain, the realckpt load-through with
the FP8 refusal gone on both arms, and the real-weights CPU-vs-TT token gate
on the pinned artifact — the capstone this wave exists to unblock. If the
window does not open, stage 1 stands as the measured result and stage 2
remains queued — a report, not a pass.

Records gates: `scripts/agent-issue-index.py --refresh`,
`scripts/check-agent-record.py`, `scripts/check-commit-style.py --range
origin/main..HEAD`, `scripts/check-commit-trailers.py --range
origin/main..HEAD`, `scripts/check-pr-size.py --base origin/main --head HEAD`,
`scripts/agent-preflight.sh --staged` (`taskset -c 32-63`; the pwsh quirk is
known and recorded).

## Checkpoint pin

Unchanged from W5/W7: `mistralai/NemoChonk-Nano-95B-A7B-Preview` @
`9cd610c3f4de49ebdaed5ca745acee74757713d6`, staged at
`/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview`, sha256-pinned;
step 0 of every real-checkpoint run re-verifies. The params.json `dsa` block
carries no floor keys — the fork's defaults apply (`q`/`k` amax floors 1e-10,
`indexer.py:55-56`; KV scale floor 0.0, `sparse_mqa.py:483`).

## Dependencies

- The W7 stages are LANDED on `origin/main` at base `8c2940b2a` (verified this
  session) — this wave stacks directly on main and does NOT wait on W7's
  queued stage-2 device window.
- The pinned checkpoint for the stage-2 real gates.
- NO new download, NO new hardware authorization; the device window consumes
  an existing fleet device under the standing lease/ritual rules.

## Work breakdown

1. The op extension + quant helpers (port map 1-2), red-first.
2. The CPU arms + the unit gates + the reachability case (port map 3, cases
   1-6) + the CPU refusal contract (the CPU arm already serves DSA; W8 adds
   the FP8 arms behind the flags).
3. The TT arms behind the same flags (port map 4) + the refusal lift (IN 4).
4. Stage-2 device window: the queued list above, when the card frees.
5. Records: spec `## Evidence`/`## Now` updates at each stage; the W8 issue's
   resolution; USAGE/FEATURES rows; index refresh.

## Risks / decisions

- **The flags are served defaults, and the config path ASSERTS the indexer
  flag.** `mistral.py:735` refuses a `fp8_indexer=false` params-json load.
  Our parser accepts both (the refusal keys off the flags) and mirrors the
  flag semantics per-arm; we do NOT adopt the fork's hard assert — our
  non-FP8 arms are the W7-verified mirror and stay servable.
- **The indexer K-cache dtype follows `fp8_indexer`, not `fp8_kv_cache`**
  (`mistral.py:923` + `indexer.py:459-464`). Two flags, two independent
  surfaces: the indexer arm keys on `fp8_indexer` alone; the MQA cache row
  keys on the resolved `fp8_ds_mla` dtype, which the fork derives from
  `dsa.fp8_kv_cache` through the model default (`config.py:2121-2128` reads
  the DSA config, not the flag directly — our composition keys the MQA arm
  on `fp8_kv_cache` as the checkpoint declares it, and records the divergence
  surface here).
- **Head padding 4 -> 32 is a CUDA+DeepGEMM harness shape, not a model
  constant.** `_padded_indexer_num_heads` returns the count unchanged without
  DeepGEMM (`indexer.py:82-88`); the CPU mirror keeps 4 heads, exactly as the
  k=512 assert stayed a harness limit (W7).
- **The device FP8 readback caveat is a verification hazard, not a numerics
  one.** tt-metal's host FP8→F32 pivot flushes subnormals
  (`tenstorrent_device.h:844-847`); any FP8-vs-reference gate on device reads
  RAW BYTES (the staged-operand path), never the f32 pivot. The consumer's
  own dequantization is implemented by our kernel (the in-tree codec), not by
  tt-metal's decode, so the device consumer's numerics are ours to gate.
- **The MXFP8 weight requant is NOT absorbed.** The `qscale_weight` sidecars
  stay forward-unused; the fork's on-the-fly conversion (`model.py:14`) is
  the W6 Owed item, and a real-weights fork-parity claim needs it beside
  these arms (W7 `## Owed` last bullet).
- **bf16 rounding points stay part of the oracle** for the dequantized
  consumer path, exactly as W7 required.
- The pin is not this wave's; a pin-caused red is reported, never repaired
  silently here.

## Stop conditions

- A semantic difference the naive-double oracle cannot explain is a named
  defect of the first run, not a scope change. Numerics are never faked.
- A mutation that stays GREEN is a coverage hole, not a pass — including the
  production-call-site mutation on the reachability case.
- The FP8-vs-non-FP8 selection differs on a fixture (the quantized score
  flips a top-k pick the bf16 score would not): that is EXPECTED near-tie
  behavior, recorded — not a defect of either arm. The defect bar is a
  difference the oracle cannot explain.
- This wave does not grow into the MXFP8 weight requant, the decode FP8-direct
  kernel, MTP, the vision tower, GGUF, the engine serve, or a pin advance; a
  discovery that forces one is a NEEDS_DECISION report, not a silent scope
  change.
- If a device-window gate needs FP8 DEVICE compute to proceed, STOP and
  report: the distributional-gate question reopens and the Owed device arm
  owns it.

## Substrate pin

The W1/W7 statement stands unchanged: advance target
`9cca6a3e893c625085ba2b51efc9691eda72841e` (2026-12-18), tree pin
`src/vt/tenstorrent/tenstorrent_internal.h:138`. This wave's stage 1 does not
touch the substrate. FP8_E4M3 storage is marked "Blackhole only, ROW-MAJOR
only for now" AT that pin (`tensor_types.hpp:35-37` — the staging cite
above); FP8 matmul compute on it is unproven in this tree and is not claimed.

## Git integration

ONE pull request carrying this spec, the issue, the implementation and the
records — the recorded default in `.agents/developer-preferences.md`. The
coordinator may override before the PR opens; do not ask again for this row.

## Owed

- The device FP8 compute arm (TT): an E4M3 matmul/elementwise surface at the
  substrate pin — unproven at `9cca6a3e`; landing it reopens the
  distributional-gate question (AGENTS.md `## Gates`) and must clear the
  rapidtt FP32-mandate bar.
- The decode-side FP8-direct sparse-MQA consumer (`triton_sparse_mqa_fp8_fwd`'s
  surface, `sparse_mqa.py:14-16`): our arms mirror the fork's prefill
  dequant design; the FP8-direct decode is a separate fork surface with its
  own rounding placement.
- The real-weights fork-parity anchor for FP8 numerics vs the fork's CUDA
  kernels (rides the W6 mxfp8-requant item and this wave's arms).
- Unchanged from W7 and earlier: the engine serve half, MTP, MXFP4
  keep-quant, the vision tower, GGUF k-quants, EXL3/NVFP4/FP8 WEIGHT arms
  (the MXFP8 requant), the device o_norm/decay-beta carriers, the pinned-scale
  MoE carrier, the Tekken retention remainder.

## Evidence

STAGE 1+2 LANDED 2026-12-29 on this branch (worktree /tmp/nk-w8, commits
c3bdec955 the op brick, d4457c74a the CPU arms, d2e48f09d the TT arms + the
refusal lift, and the records commit (this change)): the port map 1-4 complete, the refusal
lifted. Gates at HEAD, all green:

- `test_ops_dsa_indexer` 14|14, 1818|1818 — the four new FP8 cases red-first
  (the score case failed for the intended reason BEFORE the op extension: no
  `k_scale` member in `DsaIndexerLogitsArgs` and no row writer, captured as a
  compile red), and the mutation set red-each with byte-for-byte restores:
  drop the `k_scale` term, corrupt the E4M3 decode table (subnormal scale
  1/512 -> 1/1024), skip the UE8M0 ceil-pow2 rounding (the raw scale through),
  flip the E4M3 rounding mode (nearbyint -> round), write the scale into the
  wrong row slot, skip the consumer dequant scale, delete the production FP8
  call sites (the composition case trips its logit band, its output band AND
  its FP8-is-live check).
- `test_nemochonk_forward` 27|60,189 (was 25|59,963: the two new cases are the
  FP8 composition oracle — indexer score vs the double fork formula at 5.7e-8
  relative, the fp8_ds_mla consumer vs the dequantized double walk at 3.3e-6
  absolute — and the FP8-flagged registry decode). `test_nemochonk` 238|238;
  `test_model_registry` 1299|1299 — the non-FP8 baselines held byte-identical.
- `test_nemochonk_tt` 5|5, 43|43 (was 5|63; the delta is the two rewritten
  W7-interim contracts): the FP8 ** pattern SERVES on the TT arm token-exact
  vs the CPU arm — 2 steps, max_abs 3.07e-8 / 2.24e-8 against the 1e-5 band,
  the DSA composition census firing on the FP8-flagged path — and the
  surviving refusal surface (FP8-flagged dims without an FP8 row format)
  refuses BY NAME on BOTH arms.
- realckpt case 1: 1|77.

THE PARITY MOMENT, 2026-12-29, this host, the P150 under the file mutex
(ritual: `luwen reset` 1 chip, `/dev/shm/TT_UMD_LOCK.*` cleared,
`TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium`,
`taskset -c 32-63`): the registered deferred load-through completed (77.5 s,
peak RSS 28.26 GB against the ~200 GB target), the forward SERVED the
FP8-flagged DSA sublayers on the pinned artifact — the refusal is gone on the
trunk — and the greedy decode is TOKEN-EXACT between the arms: 2 steps, 0
mismatches, token ids cpu=[1, 2, 3, 3236, 3236] tt=[1, 2, 3, 3236, 3236],
argmax gaps 0.136/1.784 (cpu) vs 0.173/1.834 (tt), per-TT-forward 1607.6 s /
1594.5 s, cpu first forward 1513.6 s, peak RSS 104.6 GB; the realckpt leg
reads 2|2 cases, 5,041,720|5,041,720 assertions, 0 failed. FP8-vs-FP8,
token-exact, no distributional waiver — exactly the gate decision's shape.

The remaining tier at HEAD: the sanitized ASan+UBSan
`test_nemochonk_forward` (`VLLM_CPP_SANITIZE='address,undefined'`,
`VT_POOL_BYPASS=1`) reads 27|60,189 with ZERO findings; the canaries read
`test_kolibri1_w2` 7|1608 green and `test_kolibri1_w3` 2|1024 green
(uncapped — a first w3 leg died on a 3600 s wrapper SIGTERM mid golden-run
case, which is the wrapper's, not the suite's; `test_kolibri1_w1` is not
built in this TT-only config); FULL `test_tenstorrent_backend` reads
146|26,028 with 38 cases red — and an A/B at base `8c2940b2a` on this box
reads byte-identical (same case lists, the sorted ERROR-set md5
b14977bf25e59766ea18396061bb160e on both), so the reds are pre-existing on
this box/pin — tt-metal `TT_THROW` at `kernel.cpp:112` across the device
tier, unhealed by a card reset — and are NOT this wave's delta. The
"#3655-era" 146|146|0 baseline was a different-era box; this wave claims
the zero-delta A/B as its FULL result, never the environmental reds as
passing and never waived.

The composition case caught a real defect the row-format unit case could not:
`DequantFp8DsMlaRow` read the K-half scale slots for the V half, which
identical per-group amaxes masked on four of the fixture's five rows (token 4
diverged by 0.56 in the mixer output). Fixed (`part_scales = scales +
part * groups`) and red-pinned by the mixer case; the unit case pins the
writer's layout, the composition case pins the reader.

Everything in `## The FP8 mechanism` was read at the fork head `16916ca8`
this session (2026-12-29): `indexer.py` (flags, quant, cache rows, fused and
non-fused branches), `sparse_mqa.py` + `sparse_mqa_fp8_cache.py` +
`sparse_mqa_triton.py` (the row format, the writer, the decode/prefill
split), `paged_mqa_logits.cpp` (the FP8 score), `sparse_attn_indexer.py`
(the CPU FP8 forward), `mistral.py` (the config remap and the assert),
`config.py` (the fp8_ds_mla default). The checkpoint reads are
`params.json` (the `dsa` and `quantization` blocks). The in-tree reads are at
base `8c2940b2a`: the refusal, the E4M3 codec, the FP8 cache kernel, the
`q_scale` seam, and the TT FP8 staging. The W7 census evidence
(`.agents/evidence/nemochonk-tt-w7-census-20261227/`) carries the stored
tensor inventory this spec's weights note reads against.

## Now

LANDED 2026-12-29 on branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w8-fp8-arms` (worktree `/tmp/nk-w8`,
based on `origin/main` `8c2940b2a`): the FP8 indexer and FP8 KV-cache arms
serve on BOTH rows, the narrowed refusal is lifted, and the real-weights
token gate ran GREEN on the pinned artifact (the values in `## Evidence`).
Stage 1 gates green; the parity moment measured and recorded; the sanitized
FULL re-run and the FULL backend + canary numbers land in the same change's
final evidence note. Owed unchanged from `## Owed`: the device FP8 compute
arm (the TT ops here receive DEQUANTIZED values; the byte path is exercised
at the row-format level on both arms), the decode-side FP8-direct consumer,
the real-weights fork-parity anchor for FP8 numerics vs the fork's CUDA
kernels, and the W7-earlier items. The W7-queued stage-2 device gate list is
SUPERSEDED for its FP8 entries by this wave's measured parity leg; the W7
non-FP8 synthetic device entries remain queued with W7.
