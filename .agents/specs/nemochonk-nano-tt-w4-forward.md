# NemoChonk TT W4: the forward entry — the registered factory serves the staged GDP ladder

Row `NEW-CANDIDATE-PORTS`. This wave's issue is
`ISSUE-LOCAL-01MAK08TZ29YB9WWFA6PJFCCQP` (W4-scoped). The W3 issue
`ISSUE-LOCAL-01MAJ36YPB4VZNKFK93HQRDJ1M` stays OPEN (its device o_norm and
decay/beta carriers move to this spec's `## Owed`) and carries the dated
W4-scoped pointer; the W2 issue `ISSUE-LOCAL-01MAGQS10W0RD8F36ED8ZJJ1NE`, the
W1 issue `ISSUE-LOCAL-01MA3VXE262WRVDMNGY4CWK974` and the W0 census issue
`ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN` are the earlier evidence. Base
`ba9d8dbf3` (`origin/main`, which carries the landed W1, W2 and W3 waves).
Branch `row/NEW-CANDIDATE-PORTS-nemochonk-tt-w4-forward`, worktree
`/tmp/nk-w4`.

## Scope

W1 registered and gated four TT pieces, W2 landed `kGdpDeltaRule` and the H=1
arm, W3 composed the 3-step GDP mixer at the pinned shapes. None of it is
reachable from a production entry point: every piece lives behind
`tests/vt/test_tenstorrent_backend.cpp`, and W3's `## Owed` names "the TT
NemoChonk forward is the entry wave's". This wave is that entry.

### Entry state on main (verified at base `ba9d8dbf3`)

- `NemoChonkForCausalLM` IS registered
  (`src/vllm/model_executor/models/nemochonk_registry.cpp:145`,
  `REGISTER_VLLM_MODEL`), but its forward is CPU-unconditional:
  `ForwardNemoChonkForCausalLM` (`nemochonk_registry.cpp:86`) calls the host
  `NemoChonkForward` at `:96` with no queue-device branch, and `Prepare`
  (`:80`) ignores the queue. There is no TT arm to dispatch to.
- The TT GDP ladder is test-reachable only: `kGdpDeltaRule` registered
  (`src/vt/tenstorrent/tenstorrent_ops.cpp:4520`), the pinned-shape unit arm
  and composition arm at `tests/vt/test_tenstorrent_backend.cpp:5647` and
  `:5813`. W3's composition arm drives the registrations from a TEST driver,
  not from model code.
- `kClampSquareRelu` is registered (`tenstorrent_ops.cpp:4384`) and tested
  (`test_tenstorrent_backend.cpp:386`, the W1 arm) with NO production caller —
  W1's `## Owed` records the op as unreached and the wiring owned by the
  NemoChonk forward row.
- The production loader refusal stands:
  `LoadedEngine::FromModelDir` throws `NemoChonkForwardRefusal()` at
  `src/vllm/entrypoints/model_loader.cpp:3599` after the Tekken binding, so
  nothing above `ModelRegistry::Forward` reaches the registered factory at all
  (the `_owed` issue `ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424` tracks lifting
  it, and stays OPEN).
- The precedent this wave copies is landed and production:
  `ForwardKolibri1ForCausalLM` switches on `input.queue.device.type`
  (`src/vllm/model_executor/models/kolibri1_registry.cpp:464`), with the CPU
  row unchanged, a TT arm in its own TU, and every other device refused by
  name.

IN (each gated separately):

1. The TT forward arm for NemoChonk, in new files
   `src/vllm/model_executor/models/nemochonk_tt_forward.cpp` +
   `include/vllm/model_executor/models/nemochonk_tt_forward.h` (new hardware
   capability → new files; the `kolibri1_tt_forward.cpp` placement), composed
   from the landed registrations per the staging policy below. It mirrors the
   CPU row's compute contract (`src/vllm/model_executor/models/
   nemochonk_forward.cpp:534`    `NemoChonkForward` through `:638`) stage for
   stage, including the CPU arm's dtype rounding points (`RoundVec`,
   `nemochonk_forward.cpp:40`, applied in the block loop at `:561`, `:575`,
   `:583`, `:615`, `:636`, and in `Linear` at `:101`).
2. The registry device dispatch: `ForwardNemoChonkForCausalLM` switches on
   `input.queue.device.type` — `kCPU` keeps the CPU row byte-for-byte,
   `kTENSTORRENT` calls the new arm, every other device refused by name (the
   `kolibri1_registry.cpp:464-498` shape). The W1 cache-guard
   (`nemochonk_registry.cpp:91`, host prefill of one sequence) applies to both
   arms.
3. The FIRST production `kClampSquareRelu` callers: the dense FFN
   (`w1 -> kClampSquareRelu -> w2`, mirroring `NemoChonkDenseFfn`,
   `nemochonk_forward.cpp:107`) and the MoE routed and shared experts
   (`NemoChonkMoeForward` `:132`, `NemoChonkSharedExpert` `:118`). W1's
   `## Owed` "production wiring of `kClampSquareRelu`" lands here.
4. The 8 DSA sublayers refused BY NAME in the TT arm, mirroring the CPU arm's
   `NemoChonkRefuseDsa` (`nemochonk_forward.cpp:442-447`): a `*` symbol
   refuses identically on both arms, before any device work in its block.
5. `test_nemochonk_tt`: the production-reachability gate (below) — a tiny
   synthetic NemoChonk config driven through `ModelRegistry::Load`,
   `ModelRegistry::Prepare` and `ModelRegistry::Forward` on a TENSTORRENT
   queue, greedy-decoded against the same path on a CPU queue.

OUT (named, so they are not discovered later):

- The loader wiring: the `FromModelDir` refusal is NOT lifted. Lifting it
  needs the real-weights end-to-end leg and the DSA consumer, and stays
  tracked by `ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424`. This wave's reachability
  claim is `ModelRegistry::Forward`, which AGENTS.md names as a production
  entry point.
- DSA on TT (the indexer `indexer.py:522` `MistralIndexerCache` and the sparse
  consumer `sparse_mqa.py:718` `MistralSparseMQAAttention`): refused, not
  implemented. The W1 MQA decode arm stays a mechanism arm; it does not serve
  DSA.
- MTP (`mtp.py`), FP8 KV (`params.json:34`, the trunk `dsa.fp8_kv_cache`),
  MXFP4 keep-quant (the dense bf16 dequant arm stays the only MXFP4 path), the
  vision tower, GGUF k-quants, and paged KV/decode — unchanged from the W1,
  W2 and W3 `## Owed` lists.
- A device o_norm carrier and a device decay/beta arm — the W3 `## Owed`
  carriers move to this spec's `## Owed` (the arm keeps staging them per the
  W3 recipe).
- Any throughput or performance claim. The gate is correctness and
  reachability; no axis number is claimed.

## Upstream chain

Primary reference: the Mistral vLLM fork
`mistral/Mistral5-NemoChonk-Preview` @
`16916ca8d880553d3fa46e40715654c1b6d2f2c3`
(`.agents/oracles/mistral5-vllm-fork.md`), read from the local checkout
`/tmp/nemochonk-fork` at that head (verified this session). Every line below
was re-read at that head for this spec.

- `vllm/models/mistral/mistral_large5/nvidia/model.py:1153-1158`
  `MistralLarge5ForCausalLM.forward`: the entry the tree's registry forward
  mirrors — it delegates to the decoder model.
- `model.py:783-823` the decoder trunk forward: embed (`:788-793`), the
  f32 residual promotion (`:793-794`), the per-layer loop (`:815-817`), the
  wide-residual readout (`:822-823`).
- `model.py:447-684` the per-block forward: the wide reads (`:463-480`), the
  mixer dispatch (`:526-529` — `MistralGDPAttention` takes the GDP branch,
  everything else is `MistralSparseMQAAttention`, the DSA consumer), the FFN
  dispatch (`:585-670`), the wide writes (`:676-684`).
- `gdp.py:684` `MistralGDPAttention`, with the mixer composition at
  `gdp.py:1526-1573` (already cited by W2/W3; unchanged at this head).
- `mlp.py:38-56` `_clamped_relu2` (the Triton kernel), `mlp.py:103-109`
  `ClampedReLU2FeedForward.forward` — the dense FFN whose activation
  `kClampSquareRelu` carries.
- `moe.py:277` `MistralLatentMoE`, `moe.py:431-452` its routed/shared
  forward, `moe.py:254` `ClampedReLU2RoutedExperts` — the latent shortcut MoE
  the TT arm mirrors.

Local chain (verified at base `ba9d8dbf3`):

- `src/vllm/model_executor/models/nemochonk_forward.cpp:534` `NemoChonkForward`
  (declared `include/vllm/model_executor/models/nemochonk_forward.h:199`): the
  CPU oracle and this wave's compute contract — the block loop `:563-627`
  (mixer wide read `:569-571`, the DSA refusal `:597`, the mixer `:599`, the
  mixer wide write `:604`, the FFN dispatch `:618-624`, the FFN wide write
  `:625-627`), the final readout and lm_head `:629-637`.
- The mixer stages this wave composes, proven by W3 at the pinned shapes:
  projections `nemochonk_forward.cpp:204-207`, the conv+SiLU drives
  `:210-212`, the decay/beta derivation `:214-234`, the recurrence call
  `:238`, the o_norm `:241-245`, `wo` `:246`. The W3 test driver that mirrors
  them stage-for-stage: `tests/vt/test_tenstorrent_backend.cpp:5813` — S1
  `kMatmulBT` x4 (`tenstorrent_ops.cpp:4378`), S2 `kCausalConv1dFwd` x3
  (`:4497`), S3 decay/beta HOST (f32, the GDN op-input convention,
  `include/vt/ops.h:4189`), S4 `kGdpDeltaRule` fed RAW conv outputs
  (`tenstorrent_ops.cpp:4520`; the op host-normalizes q/k per the recorded W2
  pin adaptation), S5 o_norm HOST (`gated = core * silu(gate)`, the v_dim-wide
  group RMS with the per-head weight, mirroring `RmsNormGroups`
  `nemochonk_forward.cpp:47`), S6 `wo` through `kMatmulBT`.
- The registrations the rest of the arm composes: `kEmbedding`
  `tenstorrent_ops.cpp:4387`, `kRmsNorm` `:4406` (whole-row reduction — serves
  the trunk norms, the final norm and the MoE latent norm; it does NOT serve
  the mixer's 64-wide o_norm groups), `kAdd` `:4380`, `kMatmul` `:4376` (the
  f32 lm_head), `kSigmoidBiasTopK` `:4418` (the k=10 padded-bucket router
  arm), `kClampSquareRelu` `:4384`, `kMulScalar` (the routed_scale 3.16 arm).
- The registry seam and the loader refusal: `nemochonk_registry.cpp:86-141`
  (the factory at `:133-141`, `REGISTER_VLLM_MODEL` `:145`),
  `src/vllm/entrypoints/model_loader.cpp:3581-3599`,
  `include/vllm/model_executor/models/nemochonk.h:180`
  `NemoChonkForwardRefusal`.
- The tiny-config harness the gate reuses:
  `tests/vllm/models/test_nemochonk_forward.cpp:63-100` `TinyConfig` (the
  pattern is an argument, so a DSA-free pattern exercises every implemented
  block class), the synthetic weight builder `:169-190`, and the W1 forward
  cases that call `vllm::NemoChonkForward` (`:1176`, `:1271`).
- The pinned released values the fixture carries:
  `tests/fixtures/nemochonk/params.json` — 72 sublayers `:3`, hidden 3072
  `:2`, vocab 262144 `:10`, the `M-M-M*EMEMEM*...` schedule `:100`, clamp
  scale 16.0 `:103`, the `gdp` block `:105-117` (24 qk/v heads `:106-107`,
  qk 128 `:108`, v 64 `:109`, conv kernel 4 `:110`, `num_householder` 3
  `:116`), the trunk `dsa.fp8_kv_cache: true` `:34`, MoE 512 experts top-10
  `:43-44`.

## Our baseline

The W3 spec `## Evidence` is the starting point, measured 2026-12-23 on the
P150: the pinned-shape unit arm GREEN at 0.005 (out 2.45e-4 / state 2.66e-3),
the placement variants 1.74e-2..3.10e-2 above the band, the composition arm
GREEN at final 0.01 (T=1 2.09e-3, T=9 4.08e-3) with the conv stage bit-exact
and the recurrence stage at 5.4e-4, the three-mutation set RED with
byte-for-byte restores, FULL `test_tenstorrent_backend` 146 cases / 144
passed / 2 failed — both named in the disposition record — and canaries w1
`55|55`, w2 `188|188`, w3 `48|48`, `test_nemochonk` `223|223`. Standing items
this wave inherits:

- The full-suite gate stays "no case regressed vs base, all new cases green,
  every remaining failure named and dispositioned to its owning campaign"
  (`.agents/evidence/tt-unit-reds-20261220/lane/NOTES.md` is the disposition
  record). The count moves with the head, so the gate is the rule, not a
  number.
- The W2 pin adaptation stands: `kGdpDeltaRule` host-normalizes q/k; a pin
  advance that enables `use_qk_l2norm_in_kernel` is the pin-advance lane's
  reconciliation.
- The staged carriers (host decay/beta, host o_norm) are the recorded default,
  not a defect: the arm claims the composition, not device execution of those
  two stages.

## Port map

1. `include/vllm/model_executor/models/nemochonk_tt_forward.h` +
   `src/vllm/model_executor/models/nemochonk_tt_forward.cpp`: the TT arm.
   `ForwardNemoChonkTT(config, weights, token_ids, queue)` mirrors
   `NemoChonkForward`'s stage order. Staging policy (the W3 recipe, extended
   to the whole model):
   - DEVICE where a registration exists and W1-W3 proved it: embed
     (`kEmbedding`), projections and `wo`/`w1`/`w2`/up/down/lm_head
     (`kMatmulBT`, `kMatmul`), q/k/v convs (`kCausalConv1dFwd`), the
     recurrence (`kGdpDeltaRule`), FFN activations (`kClampSquareRelu`), the
     router selection (`kSigmoidBiasTopK`), whole-row norms (`kRmsNorm`),
     residual adds (`kAdd`), the routed-scale multiply (`kMulScalar`).
   - HOST where no registration exists, each named: the wide-residual
     read/write scalars (sigmoid of the read/write/retention logits — no TT
     sigmoid registration), the decay/beta derivation (f32, `ops.h:4189`), the
     o_norm group RMS (64-wide groups; `kRmsNormGatedGroup` has no TT
     registration and `kRmsNormGated` reduces the whole row — the W3
     `## Owed` carrier), and the router post-processing the W1 arm defines
     (renormalize the unbiased sigmoid scores, scale by `routed_scale` 3.16).
   - The dtype contract mirrors the CPU arm: model dtype at the boundaries and
     the CPU arm's rounding points (`RoundVec`), f32 recurrence state and f32
     host-staged stages, with a one-line reason beside any f32 model-path
     buffer.
2. `src/vllm/model_executor/models/nemochonk_registry.cpp`: the device
   dispatch in `ForwardNemoChonkForCausalLM` (`:86`) — the
   `kolibri1_registry.cpp:464` switch. The CPU branch calls the existing
   `NemoChonkForward` unchanged; the TT branch calls the new arm; the default
   branch refuses by name. `PrepareNemoChonkForCausalLM` stays a no-op unless
   the implementer's staging needs eager materialization (then the
   `kolibri1_registry.cpp:437-447` prepare pattern, recorded in `## Now`).
3. `tests/vllm/models/test_nemochonk_tt.cpp` + `tests/CMakeLists.txt`: the
   `test_nemochonk_tt` target (the `vllm_cpp_add_test` +
   `NEMOCHONK_FIXTURE_DIR` shape of `test_nemochonk`, `tests/CMakeLists.txt:
   126-128`), TT-gated like the `test_qwen4_exp_tt_w*` targets
   (`tests/CMakeLists.txt:3437-3450`).
4. NO new OpId, NO new registration, NO change to `src/vt/` — unless the
   composition at model level finds a defect, and then the smallest repair
   with the mutation proof. NO change to `src/vllm/entrypoints/` (the loader
   refusal stays) and to any pin file.

## Tests to port

Upstream defines no TT NemoChonk and no unit test that reaches the fork's own
forward math (the W2 finding), so the oracle is the tree's CPU forward — the
same synthetic checkpoint through BOTH arms of the registered factory, which
is a stronger statement than any copied unit test. The new cases in
`tests/vllm/models/test_nemochonk_tt.cpp`, each gated separately:

| Case | Test | Oracle |
|---|---|---|
| 1 | `ModelRegistry::Forward on a TENSTORRENT queue greedy-decodes a tiny synthetic NemoChonk config to the same tokens as the CPU queue` (a DSA-free pattern exercising M mixer + `-` dense FFN + `E` MoE blocks; N-step greedy decode, both arms fed the identical prefix each step) | the CPU arm of the same registration on the same synthetic weights (`nemochonk_forward.cpp:534`) |
| 2 | the same comparison on the logits rows (per-step last-row band comparison, loose first band, tightened to the smallest a semantic error cannot cross — W3's measured envelopes start it at final 0.01 / recurrence state 0.005) | the CPU logits rows, same harness |
| 3 | a `*` pattern refuses BY NAME on both arms identically (the TT refusal text names DSA and the sublayer index, mirroring `NemoChonkRefuseDsa`) | the CPU arm's refusal |
| 4 | the W3 composition arm (`test_tenstorrent_backend.cpp:5813`) and the pinned-shape unit arm (`:5647`) re-run green at the W4 head | unchanged |

Band policy: mirror W1-W3 — a loose first band, then tighten to the smallest
band a semantic error cannot cross, with the mutation set below proving the
band detects each defect class. Record the final bands and the mutation RED
values in this spec's `## Evidence` when the wave lands.

## Gates

Correctness first. This wave's gate is DIFFERENT from W1-W3: it must prove
PRODUCTION REACHABILITY, not op-level numerics.

1. Focused (REACHABILITY, the wave's own gate): `test_nemochonk_tt` cases 1-3
   green — the model served through `ModelRegistry::Load`/`Prepare`/`Forward`
   on its registered path, NOT a hand-constructed op test. Primary result:
   token-exact greedy decode vs the CPU arm. If a token flip occurs, the
   distributional substitute is admissible ONLY with ratification evidence in
   `## Evidence`: which positions flipped, the logits gap at each flip
   (the repository's ratified near-tie form), a demonstration that the flip
   sits inside the device envelope the stage table measures, and a mutation
   proving the gate still detects a semantic defect. A flip the evidence
   cannot isolate is a defect of the arm, not a gate relaxation.
2. Mutation of the reachability claim: delete the TT branch from
   `ForwardNemoChonkForCausalLM` in a scratch copy — `test_nemochonk_tt` case
   1 must go RED (a gate that stays green without the production call site
   measures a class, not a capability). Also mutate the FFN wiring: swap
   `kClampSquareRelu` for plain `relu` in the TT arm — case 1 or 2 must go
   RED (proves the W1 op's production wiring is what the gate exercises).
   Byte-for-byte restores (`cmp` against HEAD) after each.
3. Full: `test_tenstorrent_backend` — no case regressed vs base `ba9d8dbf3`;
   the dispositioned set (`.agents/evidence/tt-unit-reds-20261220/lane/
   NOTES.md`) is the only allowed failures, each named. The landing baseline
   this spec inherits is 146 cases / 144 passed / 2 failed.
4. Blast-radius canaries (assertion counts, exact): `test_qwen4_exp_tt` w1
   `55|55`, w2 `188|188`, w3 `48|48`; `test_nemochonk` `223|223`. Plus the
   CPU-tier `test_nemochonk_forward` and `test_model_registry` unchanged (the
   dispatch edit touches the registered factory).
5. Records: `scripts/agent-issue-index.py --refresh`,
   `scripts/check-agent-record.py`, `scripts/check-commit-style.py --range
   origin/main..HEAD`, `scripts/check-commit-trailers.py --range
   origin/main..HEAD`, `scripts/check-pr-size.py --base origin/main --head
   HEAD`, `scripts/agent-preflight.sh --staged`.

Device protocol for every run: `flock -x "$HOME/gpu.lock"`; `luwen reset` plus
a 15 s settle; `rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory`;
wipe `~/.cache/tt-metal-cache/*`; source-root CWD;
`TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/
tt-metalium`; `taskset -c 32-63`. Logs under `/tmp/nemochonk-tt-w4-logs/`.

Build (the W1 recipe, carried while the pin-advance lane owns the deprecation
repair): `cmake -S . -B /tmp/nemochonk-tt-w4-build -DVLLM_CPP_TENSTORRENT=ON
-DCMAKE_PREFIX_PATH="/tmp/ttmetal-freshen-20261218/install/lib64/cmake;/
tmp/ttmetal-freshen-20261218/install/share/cmake"
-DVLLM_CPP_WITH_DIARIZATION=OFF -DCMAKE_BUILD_TYPE=Release
-DCMAKE_CXX_FLAGS=-Wno-error=deprecated-declarations`, then build the
`test_nemochonk_tt`, `test_tenstorrent_backend`, `test_nemochonk`,
`test_nemochonk_forward` and `test_model_registry` targets. Verify at build
time that the `-Wno-error` flag is still needed; drop it in the record if the
pin lane has repaired the three files W1 named.

## Checkpoint pin

The pinned artifact is the config and weights-format reference
(docs/USAGE.md:420): `mistralai/NemoChonk-Nano-95B-A7B-Preview` @
`9cd610c3f4de49ebdaed5ca745acee74757713d6`, `params.json` plus the
60,861-tensor consolidated safetensors (no full weights staged). The gate
runs on the SYNTHETIC tiny checkpoint: the real 95B cannot decode end-to-end
on EITHER arm — both refuse the 8 DSA sublayers by name, the real-weights
end-to-end leg is PENDING (the CPU W1 spec's `## Owed`), and no CPU-vs-TT
token gate on the real artifact is claimable until DSA lands. The pinned
SHAPES are still exercised: case 4 re-runs W3's pinned-shape arms, and the
tiny config exercises every block class the pinned schedule contains except
`*`.

## Dependencies

- The W1, W2 and W3 waves are landed on `origin/main` (verified at base
  `ba9d8dbf3`: the `kClampSquareRelu` registration `tenstorrent_ops.cpp:4384`,
  the `kGdpDeltaRule` registration `:4520`, and the W2/W3 arms at
  `test_tenstorrent_backend.cpp:5297`, `:5471`, `:5647`, `:5813`); no rebase
  debt.
- The pinned TT-Metal install at `/tmp/ttmetal-freshen-20261218/install`
  (Substrate pin below). The advance lane owns pin reconciliation; a failure
  in the pin's own deprecations is a build issue, not a kernel issue.
- The class-A widening campaign's dispositioned reds are NOT this wave's to
  repair; its disposition record is the full-suite gate's allowlist.
- The 95B checkpoint is NOT a dependency (see Checkpoint pin). The loader
  wiring (`ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424`) and the DSA consumer are
  NOT dependencies of this wave; they are its successors.

## Work breakdown

1. The tiny-config gate harness in `test_nemochonk_tt.cpp`: config
   construction through the W0 parser (`TinyConfig`), the synthetic weights,
   and the registry-driven CPU-vs-TT greedy-decode driver with its per-step
   logit comparison (the oracle half lands first and is mutated against, not
   around).
2. The TT forward TU: trunk, wide residual, mixer per the W3 recipe, dense
   FFN, MoE, readout — the staging table above, with every host-staged stage
   named.
3. The registry device dispatch (the smallest possible diff to
   `nemochonk_registry.cpp`).
4. Mutations (reachability, FFN wiring, model-level conv swap), band
   tightening, full suite + canaries.
5. Records: this spec's `## Evidence` + `## Now`, the issue's `## Resolution`,
   `docs/USAGE.md:420` and `docs/FEATURES.md:233` (both rows say the
   Tenstorrent arm is owed; this wave makes the arm reachable and the rows
   change in the same change), and the coordination/matrix cells.

## Risks / decisions

- **Reachability is the claim, and it is narrower than it looks.** The wave
  makes the ladder reachable from `ModelRegistry::Forward` — a production
  entry point — while the loader refusal keeps it from the USER entry. The
  spec, commit body and PR body must state that remainder explicitly (AGENTS.md
  "Nothing lands dead"): unreached-from-loader is owed to
  `ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424`, and the host-staged o_norm and
  decay/beta stages are owed as device carriers in `## Owed`.
- **The CPU arm's rounding points are part of the oracle.**
  `NemoChonkForward` rounds inter-stage buffers to the model dtype
  (`RoundVec`, `nemochonk_forward.cpp:40`, applied in the block loop at
  `:561`, `:575`, `:583`, `:615`, `:636`, and in `Linear` at `:101`). A TT arm
  that skips a rounding point diverges for a reason
  that is not a device defect. The arm mirrors the rounding points; any
  deviation is a recorded adaptation, not a silent simplification.
- **The tiny config must not under-cover the composition.** A pattern with
  only GDP mixers would leave `kClampSquareRelu` and the MoE router unwired in
  the gated model. Case 1's pattern exercises `M`, `-` and `E` blocks in one
  model; the DSA refusal gets its own case (3), so the refusal is asserted,
  not incidental.
- **The MoE routed loop is host-orchestrated.** At the tiny config (2 experts,
  1 per tok) the arm composes per-expert `kMatmulBT` pairs; the pinned
  512-expert scale needs a grouped carrier (the `kMatmulBTQuantGrouped`
  family) that no NemoChonk arm claims. Gating the tiny MoE is honest about
  what the composition proves; the pinned-scale MoE stays Owed.
- **The f32-GEMM reduction-order envelope moves with the shapes.** W3's S1
  stage measured 9.3e-3 worst at the pinned widths (band 0.02, the recorded
  2.3e-2 rel_rms/GEMM class). The tiny config's envelope is smaller; the
  first loose band must still clear it, and the tightened bands come from the
  measured table, not from the W3 numbers copied.
- **bf16 rounding at the boundaries can absorb a reduction-order defect.**
  Mechanism comparisons run in f32/`double` before the model-dtype gate;
  mirror the tree's dtype polarity — model dtype at the boundaries, f32 state
  and accumulators.
- **The pin is not this wave's.** A pin-caused red is reported against the
  pin-advance lane, never repaired silently here.

## Stop conditions

- A semantic difference the CPU oracle cannot explain is a named defect of the
  arm's first run, not a scope change. Numerics are never faked.
- A mutation that stays GREEN is a coverage hole, not a pass — including the
  reachability mutation: if deleting the TT branch leaves case 1 green, the
  gate does not measure the entry and the wave is not done.
- A token flip that the near-tie evidence cannot isolate blocks the
  distributional substitute; escalate as NEEDS_DECISION rather than relaxing
  the gate silently.
- The wave does not grow into DSA, the loader wiring, MTP, FP8 KV, MXFP4
  keep-quant, the vision tower, or a device o_norm/decay-beta carrier; a
  discovery that forces one belongs in a NEEDS_DECISION report, not a silent
  scope change.

## Substrate pin

The W1 spec is the authority; restated here so this file stands alone:

| Field | Value |
|---|---|
| Advance target | `9cca6a3e893c625085ba2b51efc9691eda72841e` (`origin/main`, 2026-12-18, `v0.85.0-dev20261207-739-g9cca6a3e893`; `.agents/evidence/tt-metal-pin-advance-20261218/PROCESS.md:20`) |
| Portability commits on top | 3; source head actually built `6d4d8323dc5` |
| Version string | `0.85.0-dev20261207+742.6d4d8323dc` |
| Install prefix | `/tmp/ttmetal-freshen-20261218/install` |
| Runtime root | `TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium` |
| Tree pin | `src/vt/tenstorrent/tenstorrent_internal.h:138` still names `bfd2468bf19`; the advance lane owns the reconciliation |

## Git integration

One pull request carrying this spec, the issue, the tests and the
implementation — the recorded default in
`.agents/developer-preferences.md` (`## Git integration`, "one PR for spec and
implementation"). The coordinator may override before the PR opens; do not ask
again for this row.

## Owed

- The loader wiring: lift `LoadedEngine::FromModelDir`'s refusal so a USER
  entry reaches the forward — needs the real-weights end-to-end leg and the
  DSA consumer; the loader-wiring issue is owned by the CPU W1 spec's
  `## Owed` (`.agents/specs/nemochonk-nano-w1-cpu-text-forward.md`) and stays
  OPEN through this wave.
- The device o_norm carrier (a `kRmsNormGatedGroup` TT registration or an
  equivalent composition) and the device decay/beta arm (the
  `-exp(A_log) * softplus(...)` and beta sigmoid chain) — moved here from the
  W3 `## Owed`; the arm keeps staging both per the W3 recipe until they land.
- DSA on TT (indexer + sparse MQA consumer, `sparse_mqa.py:718`,
  `indexer.py:522`), the real-weights end-to-end token gate on the pinned
  checkpoint, MTP, FP8 KV (`params.json:34`), MXFP4 keep-quant, the vision
  tower, GGUF k-quants, and paged KV/decode — unchanged from the W1, W2 and
  W3 `## Owed` lists.
- The pinned-scale MoE carrier (512 routed experts through a grouped GEMM) —
  the tiny-config MoE this wave gates is a 2-expert host-orchestrated
  composition and claims nothing at the pinned scale.

## Now

Spec authored 2026-12-24 on branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w4-forward` (base `ba9d8dbf3`, worktree
`/tmp/nk-w4`), issue `ISSUE-LOCAL-01MAK08TZ29YB9WWFA6PJFCCQP` filed, W3's
issue carries the dated W4-scoped pointer. No product code in this commit:
the next step is the fresh implementer working from this spec — the
registry-driven gate harness first (red against the missing TT dispatch),
then the arm, then the dispatch, then the mutation set and the full gate.
