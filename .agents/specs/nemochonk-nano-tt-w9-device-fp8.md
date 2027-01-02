# NemoChonk TT W9: the device FP8 compute arm, FP8 bytes end to end

Row `NEW-CANDIDATE-PORTS`. This wave's issue is
`ISSUE-LOCAL-01MB5S311ZSQWKWZSBKDRM63CB` (State OPEN). The stage-0 spike
issue `ISSUE-LOCAL-01MB524PN9BCWQASD2FTVS0G8G` answered GO on 31 December
2026, and this spec authors against that evidence. The W6 issue
`ISSUE-LOCAL-01MASV05W0Y4ZMSQPRD3NG4ZNZ` keeps the mxfp8-requant weight arm
this wave does NOT absorb. Base `4f3ed96e1`
(`origin/main`, which carries the landed W8 FP8 arms, the spike records, and
the W2StripeK32 wave that landed while this spec was authored). Branch `row/NEW-CANDIDATE-PORTS-nemochonk-tt-w9-device-fp8`, worktree
`/home/lu_zero/Sources/vllm.cpp-w9wave`.

**Device constraint governing this spec: CPU-FIRST, exactly as W7 and W8.**
The mapping design, the quant placement, and every unit gate land on CPU.
The device gates, including the stage-1 sdpa probe, ride QUEUED card
windows. No device run is an immediate step of this wave.

## Scope

The TT arm consumes FP8 bytes end to end for the DSA path. Today the TT ops
receive DEQUANTIZED values (`nemochonk_tt_forward.cpp:617-625`), and the FP8
byte path is exercised only at the row-format level (W8 `## Now`). The spike
measured the substrate and forced four design decisions that this spec
adopts:

1. **Quant placement is HOST-side.** Device E4M3 encode truncates toward
   zero where the in-tree codec rounds to nearest even: 1262 of 4096 bytes
   differ on the probe fixture, overflow encodes to the NaN code, and
   subnormals flush (`NOTES.md` edge 1). A device-quantized arm cannot
   byte-match the W8 oracle bytes. Every quant call stays at
   `vt::QuantE4m3Ue8m0Groups` (`include/vt/fp8_kv.h:126`) on host, and the
   resulting BYTES stage verbatim (`tenstorrent_staging.cpp:55-67`).
   Re-baselining the gate to admit device quant is out of scope.
2. **`transformer::sparse_sdpa` / `sparse_sdpa_msa` with
   `SparseKVFormat::SCALED_FP8` is the anchor surface.** It is the only op
   at the pin that carries the fork's own scheme, per-token packed FP8 rows
   with per-128-group power-of-two FP32 scales, as a first-class input
   (`sparse_sdpa.hpp:57-62`). Generic `matmul` has NO FP8 arm, and `bfp8_b`
   cannot express per-128 UE8M0 placement: its exponents are data-derived
   per 16 elements, and the spike measured the two error profiles apart
   (roundtrip max_abs 7.08e-06 vs the codec quant 2.34e-05 on the contrast
   row, `enumeration.md`).
3. **The row-geometry mapping is the core design question.** The fork stores
   528-byte rows `[K e4m3 (256) | V e4m3 (256) | 4 fp32 scales]`
   (`sparse_mqa_fp8_cache.py:5-18`). The pin's `SCALED_FP8` row packs 656
   logical bytes for the DSA 512+64 geometry as `[v_dim FP8 latent bytes |
   v_dim/128 FP32 scales | K_DIM-v_dim BF16 RoPE values]`
   (`sparse_sdpa.hpp:57-62`). The formats differ in field order, in head
   width, and in the K treatment: the fork keeps K quantized in its row,
   while the pin wants the RoPE tail in BF16. Stage 1 resolves the mapping
   to one recorded decision. A host repack is an acceptable outcome because
   the power-of-two scales make both dequant and requant exact, and writing
   the pin geometry at cache-update time is the preferred alternative
   because it costs nothing per read.
4. **sdpa executability is unmeasured, and the probe is the wave's first
   device run.** The op exists at the pin as "Sparse MLA prefill (DeepSeek
   DSA), Blackhole single-chip" (`sparse_sdpa.hpp:20-22`), but no sdpa or
   sparse op appears in any shipped run log (`NOTES.md`). Stage 1 probes it
   before any composition lands on it.

Stage 3, the decode-side FP8-direct consumer, and stage 4, the real-weights
fork-parity anchor, are IN scope. The argument sits in `## Work breakdown`.

Out of scope, each recorded under `## Owed`: the device FP8 matmul and
eltwise surface beyond sdpa, the device quant arm, the MXFP8 weight requant,
the fork-CUDA numerics comparison, the quasar DeepSeek prefill combine and
dispatch producers, the engine serve half, MTP, MXFP4 keep-quant, the vision
tower, GGUF k-quants, the EXL3/NVFP4/FP8 weight arms, the device
o_norm/decay-beta carriers, the pinned-scale MoE carrier, and the Tekken
retention remainder.

## Upstream chain

Fork head `16916ca8d880553d3fa46e40715654c1b6d2f2c3` at `/tmp/nemochonk-fork`,
re-read this session. The W7/W8 anchors for the mixer dispatch, the indexer
score formula and its ReLU clamp, the top-k tie rule, and the config remap
stand unchanged, and `.agents/specs/nemochonk-nano-tt-w8-fp8-arms.md`
## Upstream chain cites them. The FP8 surfaces this wave serves:

- `models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py:5-18`: the
  528-byte row (`FP8_ROW_BYTES = 528`, `_HEAD_SIZE = 256`, `_GROUP = 128`).
  `:47-66`: the per-128-group scale encode, amax floored at
  `448.0 * scale_floor`, the scale ceiled to a power of two by the
  exponent-bit trick, the quant clamped to plus or minus 448 and cast to
  E4M3, the F32 scale stored in the row tail. `:69-77`: `write_fp8_rows`.
  `:108`: the floor argument.
- `models/mistral/mistral_large5/nvidia/sparse_mqa.py:14-16`: the decode and
  prefill split. Decode runs `triton_sparse_mqa_fp8_fwd` ON the FP8 rows,
  and a prefill with enough queries dequantizes the selected rows ONCE into
  a bf16 workspace. `:482-492`: the kernel selection (`self.kernel`,
  `self.dequantize_rows`). `:538-547`: `do_kv_cache_update` calling
  `write_fp8_rows`.
- `csrc/cpu/sgl-kernels/paged_mqa_logits.cpp:49-63`: `dot_fp8_128`, the E4M3
  operands decoded to BF16 exactly and accumulated in F32. `:116`: the
  per-token `k_scale` read from the cache row. `:126`:
  `out_row[token] = score_sum * k_scale`. This is the INDEXER score path. It
  stays host-side in this wave, because the pin has no FP8 arm for it and
  W8 already gates it.
- `models/mistral/mistral_large5/nvidia/indexer.py:573`:
  `quant_block_size = 128`. `:588`: `is_fp8` defaults true. `:695-704`: the
  non-fused FP8 Q quant, `per_token_group_quant_fp8` with `use_ue8m0=True`,
  the scale folded into the weights. The Q-side quant is host work in the
  fork's own construction.
- The pin, tt-metal `9cca6a3e893`, install
  `/tmp/ttmetal-freshen-20261218/install`:
  `include/ttnn/operations/transformer/sdpa/sparse_sdpa.hpp:14-18`:
  `enum class SparseKVFormat { BF16, FP8_E4M3, SCALED_FP8 }`. `:20-22`: the
  "Sparse MLA prefill (DeepSeek DSA), Blackhole single-chip" contract, q and
  kv ROW_MAJOR. `:57-62`: the `SCALED_FP8` row contract, every scale a power
  of two from 2^-23 to 2^7 with block max at most 57344, and "The op does
  not check this; other scales give incorrect output."

## Our baseline

In-tree assets at base `893714d00`, all read this session:

- `include/vt/fp8_kv.h:126` `vt::QuantE4m3Ue8m0Groups`, `:165`
  `vt::WriteFp8DsMlaRow`, `:180` `vt::DequantFp8DsMlaRow`. The codec is
  byte-pinned by the FP8 cases in `tests/vt/test_ops_dsa_indexer.cpp:1021`
  and `:1050` (the W8 oracle set).
- `src/vllm/model_executor/models/nemochonk_forward.cpp:602`: the host Q
  quant. `:673`: the `WriteFp8DsMlaRow` cache write. `:727`: the consumer
  dequantizing the selected rows. The CPU arms are complete and served the
  W8 parity moment token-exact against the TT arm (W8 `## Evidence`).
- `src/vllm/model_executor/models/nemochonk_tt_forward.cpp:473`: `DsaTT`.
  `:617-625`: the staging comment that names the gap this wave closes, the
  TT staging dequantizes every row before the gather-attention read.
- `src/vt/tenstorrent/tenstorrent_staging.cpp:55-67`: FP8_E4M3 ROW_MAJOR
  staging of verbatim operand bytes.
  `src/vt/tenstorrent/tenstorrent_device.h:795-796`: the same note.
  `:834-847`: the readback caveat, the host FP8-to-F32 pivot is not
  byte-exact, so a byte-level gate reads RAW BYTES through `cpu()` then
  `buffer().apply(...)`. `to_vector<uint8_t>` aborts on FP8_E4M3, and
  `buffer().get_shard(...)` after `cpu()` SEGFAULTS at this pin
  (`enumeration.md`, `device-run3-getshard-segv.log`).

## Port map

1. **Stage 1, the sdpa executability probe plus the geometry mapping.** A
   scratch standalone-CMake probe in the spike's pattern, registered
   nowhere, calls `transformer::sparse_sdpa` or `sparse_sdpa_msa` on the
   P150 with a small `SCALED_FP8` row set and a `FP8_E4M3` q, under the
   device ritual. It records the op executes or the exact refusal, the
   resolved row layout and page stride, the accumulate dtype, and whether
   the q-side FP8 arm engages (`q_is_fp8`, `sparse_sdpa_msa.cpp:63` at the
   pin).    In the same stage the geometry mapping resolves to ONE recorded
   decision: how a 528-byte fork row becomes a pin-row byte image, either
   by a repack at read time or by writing the pin geometry in the stage-2
   cache-write stage. The candidate mappings and the rejection reasons land
   in `## Evidence`.
2. **Stage 2, host quant plus the byte-path composition.** The TT
   composition stages FP8 ROW BYTES. The Q quant, the K/V row quant, and
   the indexer score stay at their existing host call sites
   (`nemochonk_forward.cpp:602`, `include/vt/fp8_kv.h:126`), unchanged. The
   cache-write stage carries the quantized rows to the device verbatim.
   The consumer stops pre-dequantizing (`nemochonk_tt_forward.cpp:617-625`)
   and feeds the staged rows to the mapped `SCALED_FP8` surface. The
   dequantized composition stays in the tree as the fallback and as the
   reference the equivalence gates compare against.
3. **Stage 3, the decode-side FP8-direct consumer.** The decode path
   mirrors the fork's decode arm (`sparse_mqa.py:14-16`): rows are consumed
   in FP8 with no per-query host dequant, the way `triton_sparse_mqa_fp8_fwd`
   consumes them. The prefill arm keeps the fork's gather-once dequant
   design where the stage-1 measurement or the mapped surface prefers it,
   mirroring `triton_sparse_mqa_fp8_gather_bf16`.
4. **Stage 4, the real-weights fork-parity anchor.** The real-weights
   CPU-vs-TT token gate runs FP8-vs-FP8 through the byte path on the pinned
   artifact, the W8 parity-moment shape at this wave's state. The
   fork-CUDA numerics comparison stays Owed: it rides the W6 MXFP8 weight
   requant (`ISSUE-LOCAL-01MASV05W0Y4ZMSQPRD3NG4ZNZ`), which this wave does
   not absorb.
5. **Records.** `docs/USAGE.md` and `docs/FEATURES.md` rows move only when
   a surface changes disposition. The wave issue's resolution, the index
   refresh, and the `## Evidence` updates land at each stage.

## Tests to port

Upstream defines no NemoChonk FP8 device test, and the fork carries no unit
test for `sparse_mqa_fp8_cache.py` or the sparse MQA kernels, verified by a
tree listing this session. The W7/W8 naive-double oracle pattern carries
over, plus byte-exact gates on the pin's contract:

| Case | Test | Oracle |
|---|---|---|
| 1 | the geometry mapping: a 528-byte fork row maps to the pin-row byte image and back, byte-exact on the FP8 payload and bit-exact on the power-of-two scales | `vt::WriteFp8DsMlaRow` bytes in, the recorded stage-1 mapping, dequant equality on both sides |
| 2 | the byte-path staging: staged device operand bytes equal the host row bytes through the raw-byte readback route | the verbatim-byte contract at `tenstorrent_staging.cpp:55-67` |
| 3 | the SCALED_FP8 consumer equivalence: the mapped consumer output equals the dequantized composition output on a fixture, inside the W4 band policy | the W8 composition oracle in `test_nemochonk_tt` |
| 4 | the decode FP8-direct case: the stage-3 decode output equals the stage-2 consumer output on a decode-shaped fixture | the fork's decode arm semantics, `sparse_mqa.py:14-16` |
| 5 | reachability: an FP8-flagged `*`-pattern config reaches the byte path through `ModelRegistry::Forward`, and the non-FP8 path stays byte-identical to W8 | the W4/W7 harness shape |

## Gates

Correctness first. **Stage 1, CPU-first.** The mapping decision, the probe
design, and the unit gates that need no card are CPU work and land
red-first: the case-1 mapping gate fails before the mapping exists, and
each later gate names its production call site. The mutation set per the
W7 discipline, at minimum: corrupt a mapped scale slot, case 1 RED. Swap
the staging byte order, case 2 RED. Delete the production consumer call
site, case 3 RED. Skip the decode FP8-direct branch, case 4 RED. Delete the
production reachability call site, case 5 RED. Each mutation restores the
tree byte-for-byte. FULL CPU tier: `test_nemochonk`, `test_nemochonk_forward`,
`test_model_registry`, `test_nemochonk_tt` at their W8-landed baselines,
every non-FP8 config byte-identical.

**Stage device windows, QUEUED, patterned on the W7 spec `## Gates` stage-2
block (`.agents/specs/nemochonk-nano-tt-w7-dsa.md`); NOT an immediate step.**
At window open:

- Run `rc devices` and the standing lease-and-ritual check.
- Take `flock -x "$HOME/gpu.lock"`.
- Run `luwen reset` and settle 15 s.
- Clear `/dev/shm/TT_UMD_LOCK.*` and the `tt_device_*_memory` residue.
- Wipe `~/.cache/tt-metal-cache/*`.
- Start from the source-root CWD.
- Set `TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium`.
- Pin the cores with `taskset -c 32-63`.

Logs land under the wave's logs directory. Queued gates in order: the
stage-1 sdpa probe, executes or records the refusal. `test_nemochonk_tt` at
the byte-path state, token-exact vs the CPU arm with bands per the W4
policy. FULL `test_tenstorrent_backend`, the dispositioned set is the only
allowed failures. Canaries w1, w2, w3. `test_nemochonk`,
`test_model_registry`, `test_nemochonk_forward`. One sanitized FULL re-run
at HEAD. The stage-4 realckpt leg: sha256 step 0, the load-through with peak
RSS and census recorded, and the real-weights CPU-vs-TT token gate
FP8-vs-FP8. If the window does not open, the CPU stages stand as the
measured result and the device list remains queued. That is a report, not a
pass.

**The distributional-gate question, flagged and DEFERRED.** The W8 gates
held token-exactness because the score and selection chain stayed
host-staged and deterministic. Stage 2 moves the CONSUMER onto the device
op, so the output's accumulation order stops being host-fixed. Whether the
CPU-vs-TT token gate survives that move at the stage-4 realckpt leg is a
measurement question, and the wave decides it by measurement, not by
default. The spike did not open the question (`NOTES.md`), and this spec
does not pre-ratify a distributional gate. If the token gate diverges on
near-ties that the oracle cannot explain, the wave reports the divergence,
and the `## Gates` section of AGENTS.md comes to the row for an explicit
decision.

Records gates: `scripts/agent-issue-index.py --refresh`,
`scripts/check-agent-record.py`, `scripts/check-commit-style.py --range
origin/main..HEAD`, `scripts/check-commit-trailers.py --range
origin/main..HEAD`, `scripts/check-pr-size.py --base origin/main --head
HEAD`, `scripts/agent-preflight.sh --staged` (`taskset -c 32-63`; the pwsh
quirk is known and recorded).

## Checkpoint pin

Unchanged from W5
(`.agents/specs/nemochonk-nano-tt-w5-realckpt.md:333-383`). Step 0 of every
real-checkpoint run re-runs the sha256 verification.

## Dependencies

- The W8 stages are LANDED on `origin/main`, and the base `4f3ed96e1`
  carries them. This wave stacks directly on main.
- The spike evidence directory
  `.agents/evidence/nemochonk-tt-w9-spike-20261231/` carries the probe
  sources, the ritual script, and the run logs, and is stage 1's starting
  point.
- The pinned checkpoint serves the stage-4 real gates.
- NO new download and NO new hardware authorization. The device windows
  consume an existing fleet device under the standing lease and ritual
  rules.

## Work breakdown

1. Stage 1 CPU half: the mapping decision, the probe sources, the unit
   gates red-first.
2. Stage 1 device half: the QUEUED probe window, the wave's first device
   run.
3. Stage 2: the byte-path composition behind the existing flags, the unit
   gates, the reachability case.
4. Stage 3: the decode FP8-direct consumer.
5. Stage 4: the real-weights anchor leg in a QUEUED device window.
6. Records at each stage.

Stage 3 and stage 4 are IN scope, argued. Stage 3 is the wave's namesake
deliverable: the fork's decode arm already consumes FP8 rows directly
(`sparse_mqa.py:14-16`), so a wave that ends at stage 2 leaves our TT
decode arm behind the fork's decode arm on the very surface the issue
names. Stage 4 is IN because its our-arms half, CPU-vs-TT and FP8-vs-FP8 on
real weights, needs only the device windows and the pinned artifact this
wave already uses. The fork-CUDA numerics comparison stays Owed behind the
W6 weight requant, because absorbing it would breach the stop conditions
below.

## Risks / decisions

- **Device encode truncates.** The spike measured 1262 of 4096 encode-byte
  mismatches, overflow to the NaN code 0x7F, sign loss at -0.0, and
  subnormal flush (`NOTES.md` edge 1). Every quant stays host-side at
  `vt::QuantE4m3Ue8m0Groups`. If a stage needs device encode anyway, STOP
  and report: that is a gate re-baseline and a NEEDS_DECISION, never a
  silent choice.
- **The NaN codes decode wrong at this pin.** Device decode yields plus or
  minus 511.75 finite at 0x7F and 0xFF (`NOTES.md` edge 2). No fixture and
  no gate rely on NaN semantics through the pin's typecast, and the
  codec's NaN domain stays host-side.
- **Readback segfaults.** `to_vector<uint8_t>` aborts on FP8_E4M3 and
  `buffer().get_shard(...)` after `cpu()` SEGFAULTS at this pin
  (`enumeration.md`). Every FP8 byte readback goes through `cpu()` then
  `host_tensor().buffer().apply(...)` (`probe_elementwise_fp8.cpp:132-145`).
  The staging f32 pivot is not byte-exact
  (`tenstorrent_device.h:834-847`), so byte gates never use it.
- **The row-geometry mismatch can force a repack.** The fork row keeps K
  quantized, and the pin row wants its RoPE tail in BF16, so a byte copy
  cannot be the mapping. If stage 1 finds the op cannot consume a mapped
  fork row without a per-read repack, the repack is acceptable, because the
  power-of-two scales make the dequant and the requant exact, and its cost
  is recorded. Writing the pin geometry at cache-update time is the
  preferred alternative because it costs nothing per read.
- **The sdpa op can refuse at runtime.** It never executed at this pin
  (`NOTES.md`). Stage 1 treats a refusal as a measured substrate answer
  that re-anchors stages 2 and 3 onto the dequantized composition and
  reports it. A refusal does not force a pin advance from inside this wave.
- **The pin+3 provenance duty.** The probes executed against an install
  that embeds pin plus 3 commits, byte-identical on every cited file
  (`enumeration.md`). Stage 1 re-runs the same identity check at window
  open, `git diff 9cca6a3e893 6d4d8323dc -- <file>` empty per cited file,
  because an install refresh can move the runtime off the enumerated bytes.
- **Scale bounds are unchecked at the op.** The pin requires every scale in
  the range 2^-23 to 2^7 with block max at most 57344 and validates
  nothing (`sparse_sdpa.hpp:57-62`), and a violating scale gives silent
  wrong output. The case-1 mapping gate asserts the bound on fixture bytes,
  and the composition records the bound beside the cache-write call site.
- **The FP32 mandate is a staging decision on TT, and it stays one.** The
  rapidtt measurement says the FPU's 11-bit truncation flips top-k
  selections, and the TT arm therefore stages the score and selection
  chain on host (`nemochonk-nano-tt-w7-dsa.md:389-393`). Stage 2 moves only
  the consumer onto a vendor op, and the wave claims no device-SFPU
  execution of its own. The vendor op's internal arithmetic is measured by
  the stage-1 probe and the case-3 equivalence gate.
- The pin is not this wave's. A pin-caused red is reported, never repaired
  silently here.

## Stop conditions

- The stage-1 probe refuses and no alternative mapped surface exists:
  stages 2 and 3 re-anchor onto the dequantized composition, the wave
  records the substrate refusal, and the device-FP8 Owed item moves behind
  a pin-advance precondition. That is a valid wave outcome.
- A semantic difference the oracle cannot explain is a named defect of the
  first run, not a scope change. Numerics are never faked.
- A mutation that stays GREEN is a coverage hole, not a pass, including the
  production-call-site mutations on the reachability case.
- This wave does not grow into the MXFP8 weight requant, the fork-CUDA
  numerics comparison, a device FP8 matmul arm, a device quant arm, MTP,
  the vision tower, GGUF, the engine serve, or a pin advance. A discovery
  that forces one is a NEEDS_DECISION report, not a silent scope change.
- If a device-window gate needs a distributional gate to proceed, STOP and
  report: the AGENTS.md `## Gates` decision belongs to the row, not to
  this spec's defaults.

## Substrate pin

The W1/W7/W8 statement stands unchanged: advance target
`9cca6a3e893c625085ba2b51efc9691eda72841e` (18 December 2026), tree pin
`src/vt/tenstorrent/tenstorrent_internal.h:138`. This wave does not advance
the pin. The spike's GO is measured AT that pin, with the pin plus 3
install provenance caveat above. A pin advance re-opens the enumeration,
because the FP8 surface table, the readback routes, and the sdpa contract
are all pin-dated, and stage 1's identity check is the tripwire.

## Git integration

ONE pull request carries this spec, the issue, the implementation, and the
records: the recorded row answer for `NEW-CANDIDATE-PORTS`
(`.agents/developer-preferences.md:53`, resolved from the shared checkout).
Branch `row/NEW-CANDIDATE-PORTS-nemochonk-tt-w9-device-fp8`, base
`origin/main` `4f3ed96e1`, worktree `/home/lu_zero/Sources/vllm.cpp-w9wave`.
The spec commits FIRST inside that pull request, so spec-before-code stays
provable in Git.

## Owed

What stays out of this wave, each with its owner:

- The fork-CUDA numerics comparison for FP8: it rides the W6 MXFP8 weight
  requant wave (its row-owned issue is cited in the introduction),
  unchanged from W8 `## Owed`.
- The device FP8 matmul and binary eltwise surface beyond sdpa: absent at
  the pin (`enumeration.md`), owed behind a pin advance.
- The device quant arm and any re-baselined device-quant gate: refused by
  the spike's truncation measurement, revisit only with a pin whose encode
  rounds like the codec.
- The quasar `deepseek_prefill` combine and dispatch producers, the enum's
  named producers at the pin: not our path.
- The MXFP4 keep-quant, the vision tower, the engine serve half, MTP, GGUF
  k-quants, the EXL3/NVFP4/FP8 weight arms, the device o_norm/decay-beta
  carriers, the pinned-scale MoE carrier, and the Tekken retention
  remainder: unchanged from W7 and W8 `## Owed`.
- The stage-1 sdpa executability probe, the wave's FIRST device run: it
  stays QUEUED with the device-window gate list until a window opens. No
  device run is an immediate step.
- The stage-4 anchor's DEVICE half: the TT kernel's FP8 numerics compared on
  the card (the spec's "CPU-vs-TT and FP8-vs-FP8 on real weights" leg). The
  OUR-ARMS half landed CPU-first (the stage-4 evidence below); the TT-kernel
  leg stays QUEUED with the device window, against the same captured fixture
  bytes the anchor fixture carries — the card cases need the device ritual
  and this wave's device windows are all QUEUED. Owner: this row's
  device-window gate list; no card was taken CPU-first.
- The ENGINE-side cache-driven decode step for NemoChonk (a real
  single-token call against a carried cache): stage 3 lands the decode
  CONSUMER and its classification (the registry metadata the engine already
  carries), but the carried-cache forward itself is refused by name at the
  registry — the refusal names its owner, the row's W1 issue (cited in
  ## Evidence — stage 3 and in the refusal message itself,
  nemochonk_registry.cpp). The decode consumer's reachability case is the
  rig's case 6 until that wave lands.

## Evidence

Spec-authoring reads, this session, 1 January 2027, worktree
`/home/lu_zero/Sources/vllm.cpp-w9wave`, base `4f3ed96e1`:

- The spike report: `.agents/specs/nemochonk-nano-tt-w9-device-fp8-spike.md`
  ## Evidence, the GO verdict of 31 December 2026, and
  `.agents/evidence/nemochonk-tt-w9-spike-20261231/` with `NOTES.md` for
  the verdict and numbers, `enumeration.md` for the surface table with
  file:line citations at the pin, the probe sources, and the
  `device-run*.log` set. The truncation count 1262 of 4096, the readback
  routes, and the bfp8_b granularity numbers are quoted from that report,
  not re-measured.
- The fork at `/tmp/nemochonk-fork`, head prints `16916ca8`:
  `sparse_mqa_fp8_cache.py:5-18,47-66,69-77,108`,
  `sparse_mqa.py:14-16,482-492,538-547`,
  `paged_mqa_logits.cpp:49-63,116,121,126`, `indexer.py:573,588,695-704`.
  No fork test file covers these surfaces, verified by a tree listing this
  session.
- The pin headers at `/tmp/ttmetal-freshen-20261218/install`:
  `sparse_sdpa.hpp:14-18,20-22,57-62`.
- The in-tree anchors at base `4f3ed96e1`:
  `include/vt/fp8_kv.h:126,165,180`,
  `src/vllm/model_executor/models/nemochonk_forward.cpp:602,673,727`,
  `src/vllm/model_executor/models/nemochonk_tt_forward.cpp:473,617-625`,
  `src/vt/tenstorrent/tenstorrent_staging.cpp:55-67`,
  `src/vt/tenstorrent/tenstorrent_device.h:795-796,834-847`,
  `tests/vt/test_ops_dsa_indexer.cpp:1021,1050`.

Stage evidence lands in this section per stage, in the W8 format: dated,
with gate counts, mutation results, and the device ritual state for each
window.

## Evidence — stage 1 (2027-01-01)

Directory `.agents/evidence/nemochonk-tt-w9-stage1-20270101/` (NOTES.md is
the report; probe sources and CMakeLists are scratch, registered nowhere;
`host-run1-geometry.log`, `device-run2..6` logs; `device-ritual-script.sh`).

- **sdpa executability: EXECUTES.** The wave's first device run called
  `ttnn::transformer::sparse_sdpa` with an `FP8_E4M3` q and a
  `SCALED_FP8` kv on the P150 at the pin+3 install (identity check re-run
  at window open, 8 cited files byte-identical, headers sha-matched to the
  pin blobs). No refusal in any window. Output vs a CPU double reference on
  decoded operands: PCC 1.000000 on the DSA-native phase (512/16384
  elements over the probe's own strict 1%-element bar — the device
  softmax's numeric profile), PCC 0.999998 on the fork-mapped phase, and
  the q=0 uniform-average discriminator EXACT (0/16384 out of band), which
  pins the sentinel masking and the per-128 scale application as exact.
  Bar note: the strict bar flags an element only when its absolute
  difference is >1%·|want| AND >1e-4 (`probe_sdpa_exec.cpp:184`), so
  flagged elements are >1% relative by construction; the ~0.9% figure
  elsewhere in these records is the boundary-column ratio 512/57344,
  dominated by max_abs and itself below the bar; and the clean run's own
  strict-bar verdict line was `probe-sdpa FAIL: failures=18808`
  (`device-run6-clean-mutate-restore.log:128`), the FAIL word being the
  probe's bar, not a correctness verdict.
- **The mapping decision (one, recorded):** candidate 3 of NOTES.md — the
  fork row maps into the pin's packed row only as **[V fp8 latent + zero
  pad | 4 scales | K bf16 tail] at v_dim 512, K_DIM 768 (1040 B), with q
  zero-padded on the latent half**, because the op reads V as the leading
  v_dim columns of the same row, which NemoChonk's independent K/V (NoPE,
  hd 256) cannot satisfy any other way; the v_dim-multiple-of-512 gate
  (`sparse_sdpa_device_operation.cpp:134-142` @ pin) forces the geometry.
  The identity reinterpretation (528 B at K_DIM=v_dim=512) and the DSA
  512+64 write-at-update candidate are rejected in NOTES.md with reasons.
  The roundtrip fork→pin→fork is byte/bit-exact on 64/64 fixture rows
  (host probe PASS), and the mapping is lossless exactly while every group
  scale ∈ {0} ∪ [2^-23, 2^7]: the fork's default floor 0 produces scales
  below 2^-23 in 225/512 swept groups (the pin kernel flushes them to
  silent zeros), `dsa_fp8_kv_cache_scale_floor = 2^-23` produces none, and
  scales above 2^7 are reachable whenever |x| > 57344 (37/512 huge
  fixtures; the pin kernel saturates them) — the case-1 gate carries the
  floor and a clamp-or-refuse on |x| > 57344.
- **Costs recorded for the operator:** the mapped row is 1040 B vs the
  fork's 528 B (+97%), K rides bf16 (it loses the fork's fp8 compression
  and the stage-4 FP8-vs-FP8 anchor would compare a bf16-exact TT K against
  a fp8-quantized CPU K), so the wave's stages 2-3 weigh this composition
  against the standing dequantized fallback with these numbers in hand.
  Both remain reachable; the probe gates neither silently.
- **Mutation (probe 3):** one seeded +0.25 shift on the probe's expected
  decode value moved out-of-band counts from 0-23% to 75-95% across every
  phase (the exact q0 case flags 12288/16384); restore sha256-verified
  byte-identical (`d5dd968eb57f7363…0962ada1`), clean binary rebuilt.
- **Device ritual state:** six windows; the flock was never contended, but
  a foreign metalium-rs benchmark suite holds `/dev/tenstorrent/0` without
  the flock and killed windows 1 and 4 at `Cluster::start_device` (UMD
  sysmem-NOC abort, exit 134); windows 2/3/5/6 ran in holder-free gaps via
  a 15 s poll loop (script in the evidence dir). `luwen reset` exit 0 each
  time; KMD 2.11.1, firmware 19.15.0, 1 chip, blackhole. No foreign process
  touched. The recorded run is window 6 (clean + mutate + restore in one
  window).
- **Records gates at the two commits:** check-agent-record OK,
  issue-index refresh OK (generated view removed after each),
  check-commit-style OK, check-commit-trailers OK, check-pr-size OK; the
  full pre-edit preflight ran to completion with only the recorded
  environmental `check-windows-portability` pwsh failure and 6
  environment skips (no arm/cuda/triton toolchains).

## Evidence — stage 2 (2027-01-01)

Directory `.agents/evidence/nemochonk-tt-w9-stage2-20270101/` (NOTES.md is
the report: the three design decisions, the consumer seam, the red capture
table, the mutation table with sha-verified restores, the band table, the
device observation; `red-capture.log`, `mut1-scale-corrupt.log`,
`mut2-floor-skip.log`, `mut3-call-site-delete.log`, the CPU-tier and
full-suite logs, `preflight-pre-edit.log`).

- **The byte path LANDS on both arms.** Both cache-write call sites
  (`nemochonk_forward.cpp:666-699`, `nemochonk_tt_forward.cpp`) lift the
  scale floor to the pin window floor 2^-23 (`vt::Fp8DsMlaEffectiveScaleFloor`,
  fp8_kv.h — the fork's own `dsa_fp8_kv_cache_scale_floor = 2^-23`
  configuration, stage-1-measured window-safe) and refuse block max
  |x| > 57344 BY NAME (the stage-1 clamp-or-refuse decision owed to stage 2:
  refusal, because a clamp is a silent lossy rewrite the fork does not
  perform). The TT cache write composes the pin's packed SCALED_FP8 row
  (`vt::ComposePackedScaledFp8Row`, fp8_kv.h — 1040 B at the mapped head_dim
  256: V latent verbatim + zero pad, V scales verbatim + 1.0 pad slots, K
  decoded exactly into the bf16 tail) and the consumer runs
  `kDsaSparseSdpa` — the op the stage-1 probe EXECUTED — instead of the
  staging dequant; the paged-cache write and the gather-attention read stay
  only on the non-FP8 branch (case 5's census deltas assert zero of them on
  the FP8 path).
- **The op** (`kDsaSparseSdpa`, appended before `kCount`): the dispatch
  wrapper validates the pin's unchecked producer preconditions and the scale
  window per cached row (the skip-the-floor mutation's detector); the CPU
  reference (cpu_dsa_sparse_sdpa.cpp) runs the fork consumer's own math on
  the decoded bytes with the ONE bf16 store the pin's output dtype makes;
  the TT kernel (tenstorrent_sparse_sdpa.cpp, its own TU in the object
  library) stages q bf16 / kv bytes verbatim / indices u32 and calls
  `transformer::sparse_sdpa(v_dim 512, SCALED_FP8)`.
- **The geometry guard refuses BY NAME** at head_dim != 256 on the TT arm
  (case 5b: hd 384 passes the fork row-format check and is refused; the CPU
  arm still serves it — its shape surface is unchanged, pinned by the same
  case).
- **Red-first**: the three cases were captured red on the pre-change tree
  for the intended reasons — the dequant fallback detected by the census
  deltas (case 5), the missing geometry refusal (case 5b), the missing byte
  path (case 5c) — `red-capture.log`.
- **Mutation set (focused gate, sha-verified restores)**: corrupt the
  composed V scales → case 5 RED at 4.74e-2/4.81e-2 vs the 1e-3 band; skip
  the floor at both call sites → case 5c RED on the named window refusal
  (`the cache-write floor did not lift (the pin kernel would flush it to a
  silent zero)`); delete the production consumer call site → case 5 RED on
  tokens AND the census (the reachability case; the registry case-1 fixture
  has no DSA blocks, so the FP8 `**` fixture is this stage's
  tiny-checkpoint reachability case).
- **Gates**: `test_nemochonk_tt` 9 cases / 118 assertions (grew by the
  stage-2 cases; every non-FP8 case's assertions unchanged); the pin-row
  unit gate grew `test_ops_dsa_indexer` to 15/2474; CPU tiers EXACT:
  `test_nemochonk` 330|330, `test_nemochonk_forward` 60,772|60,772 (the
  floor lift moved no recorded CPU output), `test_model_registry` 1299|1299;
  records gates green after repairing ONE anchor this change's
  op_provider.cpp edit shifted (backend-matrix DFLASH2-STAGE-A
  `:759` → `:761` — the record edit rides this change).
- **Bands (W4 policy, measured loose-first then tightened)**: the rig runs
  the registered CPU reference on both sides, so the band measures the
  composition's own rounding points — the bf16 q staging and the op's bf16
  output store, both fork-native. Measured worst 5.9855e-4 (case 5, step 0)
  and 3.47e-4 (case 5c); band 1e-3 (1.67x). NOT the probe's strict bar.
  Tokens exact at every step of every case.
- **Device windows stay QUEUED**; the stage-2 card leg (the token-exact
  TT-vs-CPU gate at these bands, tightened by its owner) runs in a later
  window. One raw data point recorded for the window owner, NOT a
  measurement: an un-ritualed accidental resolution to the real TT kernel
  crashed in `SparseSDPAProgramFactory::select_plan` at program-cache lookup
  before any kernel ran (`ShapeBase[] index out of range. 2 not in [-4, 2)`)
  on a call the probe's phases did not cover (bf16 q, S=12, topk 8 vs the
  probe's fp8 q, S=64).
- **The environment gates stay PENDING** (`.env` absent, first use; no gate
  this stage must pass needs a value — reported per policy, not assumed).

## Evidence — stage 2 device window (2027-01-01/02, PARTIAL: two legs hung or unrun)

Directory `.agents/evidence/nemochonk-tt-w9-stage2-device-20270101/`
(NOTES.md is the report: the verdict table, the ritual log, the band
table, the hang forensics; `run0-*` the tree TT build, `pin-identity.log`,
`run1-*` leg 1, `run2-*` the sweep, `run4-*` the mutation, `window*.sh`
the ritual scripts).

- **The review's F-LOW is discharged**: the TREE TT configure
  (`VLLM_CPP_TENSTORRENT=ON`) built 676 targets exit 0, and the touched
  TUs are in its scope and compiled
  (`run0-touched-tus-in-scope.log`: `tenstorrent_sparse_sdpa.cpp.o`
  [628], `cpu_dsa_sparse_sdpa.cpp.o` [533],
  `nemochonk_tt_forward.cpp.o` [153], `ops.cpp.o` [667]); the preflight
  at HEAD ran 845/845 host TUs green with only the recorded pwsh
  environmental failure.
- **The recorded-crash shape IS SERVED.** The bf16 q / S=12 / topk 8
  call — the shape behind stage 2's accidental `select_plan` crash —
  executed through the REAL kernel on a cold, ritualed start: the
  focused W9 rig run went 3 cases | 34 assertions, 0 failed, zero
  refusals (`run1-rig-w9.log`), and the mutated full-rig run consumed
  the same shape again (leg 4). Stage 3's decode consumer carries NO
  shape-workaround requirement from this window, and this datum
  requests no pin-side fix. The probe's fp8-q/S=64 family re-proved
  bit-identical to the stage-1 record (PCC 1.000000/0.999998, kv
  roundtrip byte-exact, `failures=18808`, the probe's own bar).
- **Bands, measured on the card, digit-for-digit the stage-2 host
  table**: case 5 5.9855e-4/3.50989e-4, case 5c 3.41147e-4/3.47499e-4;
  tokens exact every step (6|6). The tightened band stands at 1e-3
  (W4 policy; 1.67x margin; the mutation detector sits 47x above it).
- **FULL `test_nemochonk_tt` on the card: 9|118, 0 failed, 0 skipped**
  (19:05, `nemochonk_tt_exit=0`; its log file was lost to the leg-4
  retry's truncation before preservation — the doctest summary is the
  session's verbatim capture, corroborated by leg 1's intact focused
  log).
- **The card mutation (leg 4): RED through the REAL kernel.** Doubling
  the composed row's V scale slots (`ComposePackedScaledFp8Row`,
  MUT1) moved case 5 to 4.7387e-2/4.8141e-2 and case 5c to
  4.6650e-2/4.8519e-2 — band REDs, tokens exact, the other 7 cases
  green; case 5 matches the stage-2 host MUT1 numbers digit-for-digit.
  Restore sha256-verified byte-for-byte (`4b87b37d…`), clean rebuild
  exit 0. This is the proof the byte path is live through the real
  kernel: corrupting only the composed scale slots moved the real
  kernel's consumer output ~80x past the band.
- **`test_tenstorrent_backend`: HUNG, operator-killed — the window's
  one genuine unexplained finding.** 44/146 cases reached, output-silent
  5h47m from 19:29:42, killed 6h10m in (W7 baseline: 45 min). The
  sweep's `full_backend_exit=0` (01:16:44) is the SIGTERM-graceful
  shape, not a pass: no doctest summary exists
  (`run2-full-backend-hung-partial.log` preserved). The stall is in
  `kMatmulBTQuant` cases — not a stage-2-touched op family. A re-run
  green-or-dispositioned is Owed to the wave's next device window,
  with the canaries, the TT-build CPU tier, and the sanitized run
  (its build stands; the run was stopped with the card legs).
- **NEEDS_DECISION material, recorded with both readings**: the
  wrap-up disposition named the select_plan shape as hanging the
  kernel; the window's evidence contradicts that attribution — the
  one hung rig process (PID 11357) sat in the UMD
  `CHIP_IN_USE_0_PCIe` wait (un-ritualed concurrent access, the
  implementer's own procedural error) and never reached the kernel,
  while the shape served green twice under the ritual. The operator
  owns the call; the NOTES carry both readings and the forensics.
- **The environment gates stay PENDING** (`.env` absent, first use; no
  gate this window must pass needs a value — reported per policy, not
  assumed).

## Evidence — stage 3 (2027-01-02, CPU-first)

Directory `.agents/evidence/nemochonk-tt-w9-stage3-20270102/` (DESIGN.md is
the design record: the fork decode/prefill split quoted from the fork
kernel, the (a)-vs-(b) argument, the classification mapping, the on-card
shape table; NOTES.md is the report: the red capture, the mutation table
with sha-verified restores, the band table, the gate counts;
`red-capture.log`, `mut1-scale-corrupt.log`, `mut2-call-site-skip.log`, the
CPU-tier and focused-suite logs).

- **The decode arm of the byte path LANDS.** The TT FP8 branch splits its
  consumer the way the fork's forward does (`sparse_mqa.py:14-16`,
  `:585-592`): the step's DECODE queries — the tokens after the step's
  `num_computed` mark, derived at the TT dispatch from
  `attn_meta.num_computed_tokens_cpu` (the classification field the
  registry input already carries; a batched metadata is refused by name;
  absent metadata = 0 = bit-identical) — are served by
  `kDsaSparseSdpaDecode`, a new op id appended before `kCount` whose CPU
  reference and TT kernel are the stage-2 ones (the same vendor entry at
  the fork's decode shape, S decode queries against T staged rows, S <= T
  enforced at the wrapper), while the prefill queries keep the stage-2
  batched consumer. Both calls read THE SAME composed row buffer — the
  decode read inherits the written bytes, no requant — and the scale-window
  validation stays armed at the decode wrapper. The CPU arm is untouched
  (one consumer serves every query; there is no separate CPU decode path),
  and the non-FP8 TT branch ignores the classification by design (the
  fork's bf16 cache has no consumer split). The paged-cache gather design
  (decision (a)) is rejected in DESIGN.md §2: it needs the cache carrier
  the registry refuses and lands dead by construction.
- **Red-first**: the decode case (case 6, the realckpt two-step pattern
  through the PRODUCTION registry entry on the host rig: prefill forward,
  then grow-by-one decode forwards classified by
  `num_computed_tokens_cpu`) compiled and ran on the pre-change tree and
  was RED for the intended reason — parity green at `max_abs=0` (the
  batched prefill consumer is numerically equivalent) while
  `CensusDelta("DsaSparseSdpaDecode") 0 >= 4` FAILed — `red-capture.log`.
- **Mutation set (focused gate, sha-verified restores)**: corrupt the
  composed V scale slots (`scales[i] *= 2.0F`, `ComposePackedScaledFp8Row`)
  → decode case RED at 1.86e-2/1.97e-2 vs the 1e-3 band (tokens survived;
  the band caught it); skip the decode FP8-direct call site (the decode
  call routed to the batched op) → decode case RED on the census ALONE
  (`DsaSparseSdpaDecode 0 >= 4`, parity green — the prefill consumer is
  numerically equivalent, which is why the census is the detector).
- **Gates**: the focused host-rig sweep (`*W7*,*W8*,*W9*`) 8 cases |
  96 assertions, 0 failed — grew only by case 6; CPU tiers EXACT:
  `test_nemochonk` 330|330, `test_nemochonk_forward` 60,772|60,772,
  `test_model_registry` 1299|1299; `test_ops_dsa_indexer` 2474|2474
  unchanged. The FULL `test_nemochonk_tt` (the card cases) stays a
  device-window item. The touched TT TUs compile in the tree TT configure
  (`VLLM_CPP_TENSTORRENT=ON`, the pin+3 install).
- **Bands (W4 policy, measured loose-first then tightened)**: the first
  green run measured worst **0** (bit-identical — the checkpoint fixture's
  model dtype is bf16, so the composition's two rounding points are exact
  on already-rounded values); the band stands at **1e-3** (case 5's class
  value, not the measured 0; the MUT1 detector sits ~19x above it). Tokens
  exact at every step. NOT the probe's strict bar.
- **On-card shapes for the queued window owner** (every shape this stage's
  CPU-first work demands on card): the decode consumer's (S=1, T=13) and
  (S=1, T=14) — TinyConfig `**`, n_heads 8, topk 8, v_dim 512, K_DIM 768,
  1040 B rows, bf16 q — beside the recorded (S=12, T=12) and (S=64, T=64).
  S=1 with T>S is unproven at the pin; the window owner gates them.
- **Reachability**: case 6 drives the decode consumer through
  `ModelRegistry::Forward` (the production entry) — the stage's
  reachability case. Unreached: the ENGINE-side cache-driven decode step
  (refused by name at the registry), Owed to
  `ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1`; named in the commit body.
- **The environment gates stay PENDING** (`.env` absent, first use; no
  gate this stage must pass needs a value — reported per policy, not
  assumed).

## Evidence — stage 4 (2027-01-02, CPU-first: the our-arms half)

Directory `.agents/evidence/nemochonk-tt-w9-stage4-20270102/` (NOTES.md is
the report: the anchor design, the three recorded interpreter shims with
their CUDA-semantics justification, the capture recipe, the divergence
table, the mutation table with sha-verified restores, the recipes;
`fork_runner.py` is the fork-runner script; `kv-dump.bin`,
`anchor-green.log`, the MUT/restore logs, the smoke artifacts, and
`shas.txt` are the raw outputs). The DEVICE half of the stage-4 leg (the TT
kernel's numerics on the card, against these same fixture bytes) stays
QUEUED and is now named in `## Owed` — the W9 brief's CPU-first constraint,
not a silent drop.

- **The our-arms half of the real-weights anchor LANDS GREEN.** The fixture
  bytes are REAL activations: the f32 K/V latent rows of 32 tokens (records 0
  and 7 of the 8 DSA sublayers the real schedule has) from one 16-token
  prefill of the PINNED checkpoint (`mistralai/NemoChonk-Nano-95B-A7B-Preview`
  @ `9cd610c3f4de49ebdaed5ca745acee74757713d6`, the W5 pin) captured at the
  CPU arm's own FP8 cache-write site. The goldens are the FORK's own
  reference on the identical bytes — `write_fp8_rows`
  (sparse_mqa_fp8_cache.py, the engine's do_kv_cache_update entry) and
  `triton_sparse_mqa_fp8_gather_bf16` (the prefill dequant) — executed on CPU
  through the Triton interpreter at the fork pin `16916ca8d880`. The gate is
  the new suite `test_fp8_kv_fork_anchor` (its own binary, so the four named
  CPU tiers keep their exact counts): the 528-byte rows AND the 512-slot bf16
  dequant held BYTE-FOR-BYTE for every fixture token (all 32 of the fixture:
  records 0 and 7 whole). Red-first: the case ran
  GREEN first (the W8 codec already mirrors the fork formula), discharged by
  the two mutations below.
- **The divergence profile is CLEAN: zero divergence.** 128 real tokens
  across all 8 DSA sublayers: our quant is byte-identical to the fork
  reference (0 of 67,584 row bytes), the dequants are byte-identical, and
  every scale slot is a power of two in [2^-10, 2^-1] — inside the pin
  window. The 2^-23 floor lift is INERT on real bytes (fork rows at the
  engine default 0.0 and at the arm floor are byte-identical): the lift
  stays a live pin-window obligation (the pin kernel validates nothing,
  stage-1's swept 225/512 below-floor groups were extreme-input artifacts),
  but no real group of this checkpoint approaches the floor today.
- **Red-first mutations (focused gate, sha-verified restores)**: MUT1 removes
  the UE8M0 scale round-up (`Ue8m0ScaleFromAmax` rounds DOWN) → RED 32/39,
  rows diverge (first at payload byte 0), scale slots included; MUT2
  re-introduces the
  W8 historical dequant bug (the V half reads the K-half scale slots) → RED
  on the dequant ALONE while the rows stay byte-identical — the two claimed
  guarantees are each independently detected. Restores sha-verified
  (`4b87b37d…2f4b17`), both restore runs re-green.
- **The interpreter is NOT fork-faithful unshimmed — three runner-level
  shims, recorded**: the fork's own `vllm.triton_utils` disables Triton on a
  CPU host (placeholder stubs), and the interpreter executes f32→e4m3 as a
  TRUNCATING numpy `astype` (and f32→bf16 with rounding None) where the CUDA
  kernels are RNE (`cvt.rn.satfinite.e4m3x2.f32` / `cvt.rn`). The runner
  binds the real triton under the dotted name and routes both casts through
  torch's RNE conversions (fork files byte-unmodified; fidelity sweep:
  torch == ml_dtypes == our codec on all 20,015 swept values inside the
  clamp-bounded domain). Before the shims the fork bytes sat one E4M3 step
  LOW on tie-adjacent values — an interpreter artifact, not a divergence.
- **Gates**: the CPU tiers stay EXACT at the stage-3 baselines —
  `test_nemochonk` 330|330, `test_nemochonk_forward` 60,772|60,772,
  `test_model_registry` 1299|1299, `test_ops_dsa_indexer` 2474|2474 — and
  the new anchor suite reads 39|39 (CPU-only build, `VLLM_CPP_TENSTORRENT=OFF`:
  no TT-linked binary run, no card, no lease, no flock). The capture used a
  scratch hook + scratch driver restored byte-for-byte after the run
  (sha `6d21b548…2a316` verified); the landed tree carries no capture code.
  Records gates green in the same change. The environment gates stay PENDING
  (`.env` absent, first use; no gate this stage must pass needs a value).
- The stage-4 scope note (W6 dependency boundary): the anchor carries only
  the captured ACTIVATION bytes — no MXFP8/MXFP4 expert byte is read by the
  gate, and no mxfp8 requant work started; the real forward that produced
  the fixture reads the artifact's stored weights through the ALREADY-LANDED
  W5/W6/W8 readers, unchanged.
