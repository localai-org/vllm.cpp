# NemoChonk on TT W6: per-layer deferred expert streaming (the W5 capacity unblock)

## Scope

IN: the MoE routed experts of the real NemoChonk checkpoint load
**per-layer** from the safetensors shards — dequantize layer l's experts
to f32, serve layer l's forward on TT, free, advance — mirroring the
Qwen3.5 deferred-expert mechanism. This replaces W5's all-at-once f32
materialization, which needs ~381 GB resident (90.2 G expert params x
4 B) against this host's ~225 GB and is the wave's recorded blocker.

OUT (stays Owed, unchanged from W5 and earlier waves): DSA layer support
(the forward refusal at the first DSA sublayer stays — this wave does
NOT bundle DSA), the real-weights token gate (blocked behind DSA, not
behind memory once this lands), MTP, FP8 KV, MXFP4 keep-quant, vision,
the device o_norm/decay-beta carriers, the loader engine-serve half
(paged GDP state, prefill runner, DSA consumer).

## Upstream chain

- Fork `16916ca8`: `gdp.py:122-147` `_expand_householder_updates`,
  `:160-203` `gated_delta_net_prefill` (the 3-step semantics W2/W3
  ported); `configs/mistral.py` the parity source W5 audited.
- In-tree precedent: `src/vllm/model_executor/models/qwen3_5.cpp:9476-9482`
  `MaterializeAllDeferredExperts` (the fallback that materializes ALL
  deferred layers at once — what our current load does implicitly),
  `:9506-9518` the per-layer interleave (`load_layer_experts` set means
  the loader deferred per-layer expert materialization; the forward
  builds layer li's experts, runs, frees). Mirror THIS mechanism, not
  the fallback.
- Prior art outside the tree: rapidtt (`~/Sources/rapidtt`) serves
  Mistral 5 Nano on a single P150A with experts resident in host RAM at
  chosen precision levels (standard: 52.5 GB experts, 5.6 GB must be on
  cards) read by the cards over PCIe, decay-based 0.93/step replacement
  and aside-core prefetch (their docs; see the vb-8 study notes
  2026-12-26). We adopt the residency CONTRACT (packed experts in host
  RAM, per-use materialization window), NOT their KL-tradeoff precision
  levels — our dequant math stays vLLM-mirrored and token-exact
  (standard-level 0.0058 KL would fail our parity gates).
- In-tree prior art: `Bfp8TypecastInstall` staging scratch
  (`tenstorrent_residency.cpp`, W35 recovery) — host-DRAM staging for
  packed weights already exists on the TT leg.

## Our baseline

W4/W5 gates at `7350b821a`: `test_nemochonk_tt` 3 cases 50|50 (the W4
reachability gate, token-exact 10,2,3 synthetic vs CPU through
`ModelRegistry::Load/Prepare/Forward` on a TENSTORRENT queue); realckpt
header gate 77|77 (+1 skipped opt-in leg — THE leg this wave unblocks);
FULL `test_tenstorrent_backend` 146|143+3 dispositioned (the
SMALL-WINDOW / M=9 staging / RAC capture-safe intermittents flip
run-to-run); canaries w1 55|55, w2 188|188, w3 48|48, `test_nemochonk`
238|238, `test_model_registry` 1299|1299, `test_nemochonk_forward`
59096|59096. Sanitized FULL 146|146|0 (clean end-to-end since the
capture-safe geometry fix). W5 census counts: per-shard 19,285 /
22,578 / 16,962 / 2,036, zero unaccounted.

## Port map

1. `nemochonk_weights.cpp`: the reader gains the deferred
   per-layer-expert mode — `load_layer_experts(layer_idx)` builds layer
   idx's routed experts to f32 from the packed shard bytes on call;
   packed bytes stay in the shard mmap region (no eager copy); the
   census accounting from W5 is preserved exactly (zero unaccounted;
   the counted classes keep their counts; experts move from
   eager-materialized to deferred-materialized in the census ledger).
2. `nemochonk_tt_forward.cpp`: the MoE stage calls
   `load_layer_experts(l)` before layer l's expert GEMMs and frees after
   (the qwen3_5 interleave pattern); shared experts and dense-layer
   weights materialize eagerly as today (small).
3. `nemochonk_registry.cpp`: the load path sets the deferred mode for
   TT queues; CPU arm keeps its current behavior (byte-identical
   forward; the CPU arm's own materialization policy is unchanged).
4. The realckpt gate's opt-in leg: env-gated as today, now runnable —
   the gate asserts load-through completes on this host with peak RSS
   recorded, census identical, and the DSA refusal at sublayer 5 fires
   byte-identically on both arms AT the real checkpoint (the token gate
   beyond that refusal stays Owed — DSA is the next wave).

## Tests to port

- The load-through leg itself (the W5 spec's opt-in case, un-skipped):
  peak RSS instrumented, census identical, DSA-refusal identity on real
  weights, Tekken binding exercised from the real checkpoint.
- A focused deferred-mode unit case: load_layer_experts(l) for l = 0,
  mid, last; free between; repeat l — determinism of repeated
  materialization (same bytes twice).
- CPU-arm regression: `test_nemochonk` 238|238, `test_nemochonk_forward`
  59096|59096 unchanged (the CPU arm does not enter the deferred mode).

## Gates

- Step 0: sha256 re-run over the pinned checkpoint (all six OK).
- The real-ckpt load-through: peak RSS recorded and under ~200 GB
  (target well under; instrument), duration recorded, census identical.
- DSA-refusal identity on real weights, both arms, byte-identical.
- FULL + canaries at the baselines above; `test_nemochonk_tt` 3|50
  unchanged; sanitized FULL re-run once at HEAD (146|146|0 expected —
  the fix pattern is test-side and this wave touches loader/forward
  code, so re-verify).
- Device ritual: flock -x "$HOME/gpu.lock" + luwen reset + sleep 15 +
  /dev/shm cleanup + TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium
  + taskset -c 32-63.

## Dependencies

- The pinned checkpoint on disk (verified, sha256-pinned).
- Disk headroom for the build + any staging (verified: 362 GB free).
- None external: no downloads, no fleet lease — streaming removes the
  capacity dependency by design.

## Work breakdown

1. Reader deferred mode + census preservation.
2. Forward interleave + free.
3. Registry wiring (TT queues deferred; CPU unchanged).
4. Gate updates + the un-skipped load-through leg.
5. Records: spec Evidence/Now, W5+NEW-CANDIDATE-PORTS issue updates,
   USAGE/FEATURES rows (the capacity blocker line is discharged),
   index refresh.

## Risks / decisions

- Residency contract only: the dequant math is byte-identical to W5's
  eager path (same packed bytes, same f32 output); the token-exactness
  of the synthetic gate must not move. If it moves, the bug is in the
  deferred plumbing, not the math — STOP and report.
- Repeated materialization must be deterministic (same layer, same
  bytes) — the unit gate asserts it.
- Peak-RSS instrumentation must not itself count toward the gate (it
  observes, not allocates).
- rapidtt's placement levels and KL tradeoffs are prior art for
  residency ONLY; we do not adopt precision levels.

## Stop conditions

- The deferred load-through still exceeds the RSS target after the
  per-layer window (report the measured peak — the arithmetic says
  ~13 GB/layer + ~63 GB packed + overhead, so this should not happen).
- Census drifts vs W5's recorded counts.
- The CPU arm's forward or canaries move.

## Substrate pin

9cca6a3e893 (unchanged; the W35 recovery's host-DRAM staging scratch
remains in-tree and orthogonal).

## Git integration

ONE pull request: spec (this commit) + implementation + records, per
the recorded default in `.agents/developer-preferences.md`.

## Owed

- NEW this wave: the mxfp8-requant arm — the fork's `prepare_ml5_weights`
  (`mistral_large5/nvidia/model.py:915`) quantizes the published BF16 +
  F32-qscale linear pairs to MXFP8 on the fly and SERVES those fp8
  weights; the host reader (this wave) reads the bf16 values as they
  stand and consumes the sidecar. Mirroring the fork's served numerics
  means porting `quantize_weight_to_mxfp8` + `mxfp8_scale_exponents`
  with a byte-exact gate against the fork's own function on real bytes.
  It is the numerics surface the real-weights token gate will measure
  against, so it lands before or with that gate, not silently.
- Unchanged from W5 and earlier: DSA support (next wave — the refusal
  blocks the token gate beyond sublayer 5), the real-weights token
  gate (this wave unblocks its memory prerequisite), MTP, FP8 KV,
  MXFP4 keep-quant, vision, device o_norm/decay-beta carriers, the
  loader engine-serve half.

## Evidence

Landed 2026-12-26 on this branch (8 implementation commits, red-first).
Gate lines, this host:

- The deferred-mode unit gate: RED first (`4947f69b8`,
  `REQUIRE(load_layer_experts != nullptr)` failing in both cases for the
  one intended reason — no deferred mode), GREEN after the reader
  (`7839f609c`): 2 cases 270|270. The full reader binary
  `test_nemochonk_forward` 20 cases 59434|59434 (base 59096 + exactly
  the wave's 338 new assertions).
- THE REAL-CHECKPOINT LOAD-THROUGH (the W5 capacity blocker, discharged):
  `test_nemochonk_realckpt` case 1 (identity + census) 77|77 unchanged;
  the opt-in leg (`NEMOCHONK_REALCKPT_LOAD=1`) RUNS — duration 59.8 s,
  peak RSS 26.57 GB (VmHWM, asserted < 200 GB; the packed bytes never
  copy — the mmap is the storage), census ledger 60,861 total with
  deferred = 20,480 packed expert names (20 GDP-MoE sublayers x 512
  experts x w1+w2; the 8 DSA-MoE sublayers skip-accounted whole, the
  counted classes byte-equal to W5's), zero unaccounted; the streaming
  window materialized block 8 (512 experts, 3,145,728 f32 values for
  expert 0) BYTE-IDENTICAL to the eager primitive
  `DequantMxfp4ToF32` on the same packed mmap bytes, freed, re-materialized,
  byte-identical again; the both-arms DSA refusal at sublayer 5 through
  `ModelRegistry::Forward` on the same registered deferred model is
  byte-identical (271 bytes). sha256 step 0 re-run: all six match the
  W0/W5 pin.
- `test_nemochonk_tt` 3 cases 50|50 under the device ritual — the
  synthetic token gate with the TT model loading DEFERRED (OWNED shards
  + TT load queue): greedy tokens 10, 2, 3 token-exact vs the eager CPU
  arm, so the deferred plumbing is the only thing the gate can see and
  it did not move.
- `test_nemochonk` 238|238, `test_model_registry` 1299|1299,
  `test_nemochonk_forward` 59434|59434 — the CPU arm unchanged.
- FULL `test_tenstorrent_backend` (ritual): 146 cases, 143 passed, 3
  failed — the DISPOSITIONED family and nothing else: `kMatmulBT M=9
  bfp8 with unsynced staging temporary` (the M=9 staging intermittent),
  `TT-PA-SMALL-WINDOW W1: RAC-seeded sweep with the program cache` and
  `batched decode RAC is capture-safe (num_slots=2)` (the two
  SMALL-WINDOW / RAC capture-safe intermittents). No deviation outside
  that family. Canaries and the sanitized FULL: measured in this wave's
  device window and recorded with the row's final gate lines (the PR
  body carries them; see the row records for the values).

Three real-bytes discoveries the leg surfaced (each fixed in this wave,
each gated):

1. The real dense/shared/GDP linears are BF16 + F32 `qscale_weight`
   sidecars ([out, in/32]); there is no F8_E4M3 linear in the artifact.
   The reader decoded by the stub's F8 assumption and refused. Now it
   verifies the pairing and decodes by the weight's own dtype; the fork's
   on-the-fly MXFP8 requant of such pairs (model.py:915) is the NEW Owed
   item above, not silent behavior. (`c37eac0ed`)
2. A DSA block is skip-accounted whole, so its host store is legitimately
   empty — and both forwards read it BEFORE refusing. The refusal now
   fires first on both arms (identical message; every previously runnable
   config is DSA-free, where the moved check is a no-op), and
   `NemoChonkValidateWeights` skips a DSA block whole for the same
   reason. (`5fbd24a20`)
3. `NemoChonkLoadCensus::loaded` existed without a writer (the W5 leg
   that asserts it had never run); the reader now records its consumed
   count, and the deferred ledger completes the invariant
   `loaded + Deferred() + Skipped() == tensor count`. (`7839f609c`)

## Now

LANDED 2026-12-26 on this branch (the implementation is on
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w6-stream`, one pull request per
the recorded default; do not open it from this lane). The W5 capacity
blocker is discharged: the real-checkpoint load leg runs deferred on this
host at 26.57 GB peak, census identical to W5, both arms refusing
byte-identically at sublayer 5. The token gate beyond that refusal stays
Owed with DSA (next wave), now with the mxfp8-requant Owed item beside it.
The CPU arm is untouched: its materialization policy is eager, its
forward is byte-identical, and its gate lines did not move.
