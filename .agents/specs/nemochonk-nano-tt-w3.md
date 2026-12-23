# NemoChonk TT W3: the 3-step GDP mixer arm at the pinned shapes

Row `NEW-CANDIDATE-PORTS`. This wave's issue is
`ISSUE-LOCAL-01MAJ36YPB4VZNKFK93HQRDJ1M` (W3-scoped). The W2 issue
`ISSUE-LOCAL-01MAGQS10W0RD8F36ED8ZJJ1NE` stays OPEN (it closes when its own
owed wiring lands) and is the evidence base; the W1 wave issue
`ISSUE-LOCAL-01MA3VXE262WRVDMNGY4CWK974` is the earlier evidence. Base
`4a1ad711e` (`origin/main`, which carries the landed W1 and W2 waves). Branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w3`, worktree `/tmp/nk-w3`.

## Scope

The W1 ladder stages the GDP rungs and this wave takes the one the records
leave it: W1 `## Scope` item 5 sets the ladder as "a CPU-reference Householder
unit test plus a TT delta-rule step at `num_householder=1` on the existing GDN
path; 3-step GDP on TT is the row after that", and W2 `## Owed` names the arm
as "the 3-step GDP arm at the pinned shapes (24 heads, qk 128 / v 64, conv +
decay + beta + o_norm + `wo` composition)". W2 landed the op (`kGdpDeltaRule`)
and the H=1 arm; W3 is the composition the op serves, at the shapes the pinned
checkpoint runs.

**What "3-step" names upstream** (read from the fork, not from the phrase):
the pinned config's `num_householder=3`
(`tests/fixtures/nemochonk/params.json:116`, in the `gdp` block `:105-117`
with 24 qk/v heads `:106-107`, qk head dim 128 `:108`, v head dim 64 `:109`,
conv kernel 4 `:110`, mamba2 output gate `:111`). Upstream lays each token's
three Householder rank-1 updates out as three consecutive steps of the gated
delta rule kernel (`gdp.py:122-147` `_expand_householder_updates`, the
`[1, steps, heads, dim]` layout and the two placement rules in its docstring
`:129-135`) and drives them through `chunk_gated_delta_rule`
(`gdp.py:160-203`, the expansion call `:190`, the kernel call `:191-201`). It
is NOT a three-token chunk and NOT a named conv+gdp+mixer pipeline stage
count: the ladder sentence contrasts the H=1 rung with this one, and the H
value the published artifact carries is 3. This is a scope decision taken
from the records and the fork source, in the W2 lane's precedent.

IN (each gated separately):

1. The `kGdpDeltaRule` arm at the pinned shapes: H=3, Hk=Hv=24, qk 128,
   v 64, varlen multi-sequence, fresh and seeded state — the existing W2
   registration (`include/vt/ops.h:949`,
   `src/vt/tenstorrent/tenstorrent_gdn.cpp:466` `GdpDeltaRuleKernel`,
   registered `src/vt/tenstorrent/tenstorrent_ops.cpp:4360`) against the
   naive `double` oracle extended to these shapes. NO kernel change unless
   the pinned shapes find one.
2. The full mixer composition arm: the GDP mixer of an M layer at the pinned
   shapes, composed through the tree's registrations — projections through
   `kMatmulBT` (`tenstorrent_ops.cpp:4218`), the causal depthwise conv+SiLU
   through `kCausalConv1dFwd` (`:4337`), the recurrence through
   `kGdpDeltaRule`, the o_norm and the decay/beta derivation staged per the
   decisions below, `wo` through `kMatmulBT` — against the tree's own CPU
   mixer `NemoChonkGdpForward`
   (`src/vllm/model_executor/models/nemochonk_forward.cpp:187`, declared
   `include/vllm/model_executor/models/nemochonk_forward.h:165`).
3. Placement-variant datasets at the pinned shapes (decay on every step; read
   on every step), each of which must differ from the correct output — the
   W2 gate shape, because placement is the defect class a loose band cannot
   see.

OUT (named, so they are not discovered later):

- The TT model entry (`test_nemochonk_tt`), the 8 DSA layers' TT refusal, MTP,
  FP8 KV, MXFP4 keep-quant, and the vision tower — unchanged from the W1 and
  W2 `## Owed` lists. W3 writes no model forward.
- Production wiring of `kClampSquareRelu` into the NemoChonk FFN — the
  NemoChonk forward row's lane.
- A device o_norm carrier: `kRmsNormGatedGroup`
  (`include/vt/ops.h:461`, args `:1301`, the `Mixer2RMSNormGated.
  forward_native` anchor at `src/vt/cpu/cpu_ops.cpp:2536`) has NO TT
  registration (its only backend registration is CUDA,
  `src/vt/cuda/cuda_gdn.cu:6743`), and `kRmsNormGated` reduces the WHOLE row
  (`ops.h:632`, `:733`), not the mixer's 64-wide groups. The arm stages
  o_norm on host (decision below); registering the group norm on TT is owed.
- A device decay/beta arm: no TT registration carries
  `-exp(A_log) * softplus(decay + dt_bias)` (`gdp.py:672-681`) or the beta
  sigmoid; the GDN family already takes g/beta as f32 op inputs derived
  upstream (`include/vt/ops.h:4189`). W3 follows that convention.
- Any throughput or end-to-end token claim. The token-exact model gate is not
  reachable on TT until the entry lands and DSA is implemented.

## Upstream chain

Primary reference: the Mistral vLLM fork `mistral/Mistral5-NemoChonk-Preview`
@ `16916ca8d880553d3fa46e40715654c1b6d2f2c3`
(`.agents/oracles/mistral5-vllm-fork.md`), read from the local checkout
`/tmp/nemochonk-fork` at that head (verified this session). Every line below
was re-read at that head for this spec.

- `vllm/models/mistral/mistral_large5/nvidia/gdp.py:122-147`
  `_expand_householder_updates`: the H-step layout and the two placement
  rules — only the first step applies the token's decay, only the last step
  reads the state with q.
- `gdp.py:160-203` `gated_delta_net_prefill`: the packed-token contract
  (docstring `:169-182`: q `[tokens, heads, key_dim]`, k
  `[tokens, heads, num_householder, key_dim]`, v
  `[tokens, value_heads, num_householder, value_dim]`, g
  `[tokens, value_heads]` f32 log-decays, beta
  `[tokens, value_heads, num_householder]`, initial state
  `[sequences, value_heads, value_dim, key_dim]` f32), the expansion `:190`,
  the chunked kernel call `:191-201` with `use_qk_l2norm_in_kernel=True` at
  `:200`, and the last-step output slice `:203`.
- `gdp.py:672-681` `compute_log_decay`: `-a_log.exp() * softplus(decay +
  dt_bias)` at `:678`, `clamp_min(lower_bound)` at `:679-680` when the config
  sets one (null on the pinned file, `params.json:114`).
- `gdp.py:1526-1573` `MistralGDPAttention.forward`: the caller that composes
  the mixer — `wqkv_gate` `:1535`, the qkv/gate split `:1536-1542`, the
  decay/beta logits `:1544-1555`, the attention core `:1562-1569`, the
  o_norm + gate and `o_proj` `:1572`.
- `vllm/third_party/flash_linear_attention/ops/fused_recurrent.py:129-135`
  (the q/k L2 norm with eps 1e-6 `:129-130`, `b_q = b_q * scale` `:131`, the
  decay `b_h *= exp(b_g)` `:135` in the plain GDN form; the KDA per-channel
  form sits at `:137-138`) and `:140-149` (the delta removal `:140`, the beta
  scale `:145`, the rank-1 update `:147`, the read `:149`); `:645-646` the
  default `scale = k.shape[-1] ** -0.5`. This is the sequential statement of
  the recurrence the expansion feeds.

Local chain already in the tree (verified at base `4a1ad711e`):

- `src/vllm/model_executor/models/nemochonk_forward.cpp:187`
  `NemoChonkGdpForward`: the FULL CPU mixer composition and this wave's
  composition oracle — projections `:204-207`, the conv+SiLU drives
  `:210-212` (helper `CausalConvSilu` `:69`), the decay/beta derivation
  `:214-234` (its inline cites name `gdp.py:678` at `:224` and `:679-680` at
  `:225-226`), the recurrence call `:238`, the o_norm `:241-245` (`RmsNormGroups` at `:245`;
  helper `:47`; the comment at `:241` names `layernorm.py:374-389` and
  `norm_before_gate = false`), `wo` `:246`.
- `src/vllm/model_executor/models/nemochonk_forward.cpp:385`
  `NemoChonkGdpRecurrence` (declared
  `include/vllm/model_executor/models/nemochonk_forward.h:182`): the
  recurrence the W2 unit gate and the composition arm both reduce to.
- The W2 op: `include/vt/ops.h:944-949` (the contract comment and
  `kGdpDeltaRule`), `src/vt/tenstorrent/tenstorrent_gdn.cpp:466` the kernel,
  `src/vt/tenstorrent/tenstorrent_ops.cpp:4360` the TT registration. Its
  shape contract is the varlen PREFILL form (`qsl [N+1]`, state
  `[N,Hv,Dv,Dk]` f32) and it takes RAW q/k — the f32 L2 norm (eps 1e-6)
  executes on host inside the op, because the pin's `chunk_gated_delta_rule`
  refuses `use_qk_l2norm_in_kernel` (the W2 `## Evidence` pin finding). The
  composition arm therefore feeds conv outputs unchanged, exactly as
  `gated_delta_net_prefill` feeds raw q/k.
- The other registrations the arm composes: `kMatmulBT`
  `tenstorrent_ops.cpp:4218`, `kCausalConv1dFwd` `:4337` (its varlen window
  build is host-staged per the GDN-chain note `:4207`), `kRmsNormGated`
  `:4335` (cited as the wrong-reduction sibling, not the carrier), the GDN
  op-set section `:4200-4208`.
- The W2 tests this wave extends: `tests/vt/test_tenstorrent_backend.cpp:5297`
  (the `kGdpDeltaRule` unit gate, H=1 and H=3 synthetic) and `:5471` (the
  H=1 arm through `kGdnDecode`).

## Our baseline

The W2 spec `## Evidence` is the starting point, measured 2026-12-23 on the
P150: the `kGdpDeltaRule` unit gate GREEN at the 0.005 band (worst out
`max_abs` 7.7e-4, worst state 3.7e-3, across H=1 and H=3 synthetic shapes,
both state forms); the H=1 arm through `kGdnDecode` GREEN with no defect
found (out 9.31e-9, state 3.0e-8, band 1e-4); FULL suite 143 cases with 141
passed and both failures the dispositioned TT-PA-SMALL-WINDOW sweep
intermittents; canaries `test_qwen4_exp_tt` w1 `55|55`, w2 `188|188`, w3
`48|48`, `test_nemochonk` `223|223`; the three-mutation set RED with
byte-for-byte restores. Standing items this wave inherits:

- The full-suite gate stays "no case regressed vs base, all new cases green,
  every remaining failure named and dispositioned to its owning campaign"
  (`.agents/evidence/tt-unit-reds-20261220/lane/NOTES.md` is the disposition
  record). The count moves with the head, so the gate is the rule, not a
  number.
- The W1-era `kRelu` red is repaired on this base (`44f1d98be`, 2026-12-20;
  the W1 spec's paragraph was corrected in this lane's records commit), so it
  is not part of the allowed set.
- The pin adaptation W2 recorded stands: the op host-normalizes q/k; a pin
  advance that enables `use_qk_l2norm_in_kernel` is the pin-advance lane's
  reconciliation, not this wave's repair.

## Port map

1. `tests/vt/test_tenstorrent_backend.cpp`: the pinned-shape arm beside the
   W2 unit gate (`:5297`), the composition arm beside the W2 H=1 arm
   (`:5471`), and the placement-variant datasets at the pinned shapes. The
   composition helper in the test mirrors the mixer's stage order
   (`NemoChonkGdpForward` is the oracle, so the helper is a driver, not a
   second oracle).
2. NO new OpId, NO new registration, NO change to
   `src/vt/tenstorrent/` — unless a pinned-shape or composition defect names
   one, and then the smallest repair with the mutation proof.
3. NO change to `src/vllm/` (the CPU forward and its oracle stay untouched)
   and to any pin file.
4. Where a staged piece can move onto the device — an o_norm composed from
   existing primitives, or a `kRmsNormGatedGroup` TT registration — is an
   implementer decision to record in this spec's `## Now` update and the
   commit body, with the CPU oracle unchanged either way. The default is the
   staged form.

## Tests to port

Upstream defines no unit test for the GDP recurrence — the fork's own test
surface does not reach `gdp.py`'s math (the W2 spec recorded the same
finding) — so the oracle remains the fork source plus the tree's CPU forward.
The new `TEST_CASE`s in `tests/vt/test_tenstorrent_backend.cpp`, each gated
separately:

| Arm | Test | Oracle |
|---|---|---|
| 1 | `kTENSTORRENT kGdpDeltaRule matches the CPU reference at the pinned shapes (H=3, 24 heads, qk 128 / v 64, varlen, both state forms)` | the W2 naive `double` loop extended to the pinned shapes |
| 2 | `kTENSTORRENT the 3-step GDP mixer composition at the pinned shapes matches NemoChonkGdpForward` | `src/vllm/model_executor/models/nemochonk_forward.cpp:187` at the pinned config |
| 2b | placement variants at the pinned shapes (decay on every step; read on every step) must each differ from the correct output | data-level, so the placement defect cannot pass |

Band policy: mirror W1 and W2 — a loose first band, then tighten to the
smallest band a semantic error cannot cross (W2's unit arm went 0.05 -> 0.005
after its oracle repairs; the H=1 arm went 0.02 -> 1e-4). Record the final
bands and the mutation RED values in this spec's `## Evidence` when the wave
lands.

## Gates

Correctness first, in this order; a throughput claim is out of scope for this
wave (see Scope).

1. Focused: the new `TEST_CASE`s, plus the W2 pieces' focused cases
   (`test_tenstorrent_backend.cpp:5297`, `:5471`) re-run green at the W3 head.
2. Full: `test_tenstorrent_backend` — no case regressed vs base `4a1ad711e`;
   the dispositioned set (`.agents/evidence/tt-unit-reds-20261220/lane/
   NOTES.md`) is the only allowed failures, each named.
3. Blast-radius canaries (assertion counts, from the disposition record):
   `test_qwen4_exp_tt` w1 `55|55`, w2 `188|188`, w3 `48|48`; `test_nemochonk`
   `223|223`.
4. Mutation proof: each claimed guarantee mutated in a scratch copy, focused
   gate RED, tree restored byte-for-byte (`cmp` against HEAD), rerun GREEN.
   Minimum set: drop the first-step-only decay at the pinned shapes; move the
   q read to every step at the pinned shapes; swap the conv output for the
   raw projection in the composition arm (proves the composition gate sees
   the stage it claims).
5. Records: `scripts/agent-issue-index.py --refresh`,
   `scripts/check-agent-record.py`, `scripts/check-commit-style.py --range
   origin/main..HEAD`, `scripts/check-commit-trailers.py --range
   origin/main..HEAD`, `scripts/check-pr-size.py --base origin/main --head
   HEAD`, `scripts/agent-preflight.sh --staged`.

Device protocol for every run: `flock -x "$HOME/gpu.lock"`; `luwen reset` plus
a 15 s settle; `rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory`;
wipe `~/.cache/tt-metal-cache/*`; source-root CWD;
`TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/
tt-metalium`; `taskset -c 32-63`. Logs under `/tmp/nemochonk-tt-w3-logs/`.

Build (W1's recipe, carried because the pin-advance lane still owns the
deprecation repair): `cmake -S . -B /tmp/nemochonk-tt-w3-build
-DVLLM_CPP_TENSTORRENT=ON
-DCMAKE_PREFIX_PATH="/tmp/ttmetal-freshen-20261218/install/lib64/cmake;/
tmp/ttmetal-freshen-20261218/install/share/cmake"
-DVLLM_CPP_WITH_DIARIZATION=OFF -DCMAKE_BUILD_TYPE=Release
-DCMAKE_CXX_FLAGS=-Wno-error=deprecated-declarations`, then
`cmake --build /tmp/nemochonk-tt-w3-build --target test_tenstorrent_backend
-j 32`. Verify at build time that the `-Wno-error` flag is still needed; drop
it in the record if the pin lane has repaired the three files W1 named.

## Dependencies

- The W1 and W2 waves are landed on `origin/main` (verified at base
  `4a1ad711e`: the `kGdpDeltaRule` registration, its kernel, and both W2
  tests are on the base); no rebase debt.
- The pinned TT-Metal install at `/tmp/ttmetal-freshen-20261218/install`
  (Substrate pin below). The advance lane owns pin reconciliation; a failure
  in the pin's own deprecations is a build issue, not a kernel issue.
- The class-A widening campaign's dispositioned reds are NOT this wave's to
  repair; its disposition record is the full-suite gate's allowlist.
- The 95B checkpoint is NOT a dependency: W3 gates on the pinned SHAPES with
  synthetic weights, like W1 and W2. The end-to-end leg stays PENDING
  upstream of this row.

## Work breakdown

1. The naive `double` oracle extended to the pinned shapes, and the
   placement-variant datasets (the test's oracle half lands first and is
   mutated against, not around).
2. The pinned-shape unit arm; the composition driver through the existing
   registrations.
3. The composition arm against `NemoChonkGdpForward` at the pinned config.
4. Mutations, band tightening, full suite + canaries.
5. Records: this spec's `## Evidence` + `## Now`, the issue's `## Resolution`,
   roadmap/model-matrix cells in the same change.

## Risks / decisions

- **The "3-step" mapping is a recorded decision.** It maps to the pinned
  `num_householder=3` (`params.json:116`) laid out as three kernel steps per
  token (`gdp.py:122-147`), not to a chunk size or a stage count; the scope
  section carries the evidence. A reviewer who reads the phrase differently
  compares against THIS record, not against the phrase.
- **o_norm and decay/beta are staged, not device.** The group gated norm has
  no TT registration (`kRmsNormGatedGroup` is CUDA-only; `kRmsNormGated`
  reduces the whole row) and no TT registration carries the decay formula,
  so the composition arm stages them per the GDN family's host-input
  convention (`ops.h:4189`). The gate still exercises every stage's numerics
  at the pinned shapes; what it does not claim is device execution of those
  two stages. Moving either onto the device is an implementer decision
  recorded per the port map, and grows no oracle.
- **The composition arm may find no defect** (the stages are individually
  proven: W1's conv chain, W2's op and H=1 arm, the `kMatmulBT` family).
  Then the arm lands as a composition proof plus its mutation record, and
  this spec says so instead of claiming a repair — the W2 H=1 precedent.
- **bf16 rounding at pinned dims can absorb a reduction-order defect.**
  Mechanism tests compare in f32/`double` before any bf16 arm; mirror the
  tree's dtype polarity — model dtype at the boundaries, f32 state and
  accumulators, a one-line reason beside any f32 model-path buffer.
- **The pinned projection widths are new to these ops** (q 3072, k 9216,
  v 4608, gate 1536 at hidden 3072). A `kMatmulBT` or `kCausalConv1dFwd`
  refusal at these widths is a named defect of the arm's first run, not a
  scope change.
- **The pin is not this wave's.** A pin-caused red is reported against the
  pin-advance lane, never repaired silently here.

## Stop conditions

- A device op whose semantics cannot be determined from the fork source is
  left refused and recorded. Numerics are never faked.
- A mutation that stays GREEN is a coverage hole, not a pass.
- The wave does not grow into the TT model entry, the DSA refusal, or the
  FFN wiring; those stay in the W1 `## Owed`. A discovery that forces one
  belongs in a NEEDS_DECISION report, not a silent scope change.

## Evidence

Measured 2026-12-23 on the P150, `flock -x $HOME/gpu.lock`, `luwen reset` +
15 s, `taskset -c 32-63`, runtime root
`/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium`, build
`/tmp/nk-w3-build`. Logs under `/tmp/nk-w3-logs/`.

Red-first: the composition gate ran with the TT chain unwired — a zero-fill
stub at the top of the composition driver (the stub never landed). It failed
for the intended reason: the unwired buffer diverged from
`NemoChonkGdpForward` at both T (out `max_abs` 0.309 / 0.734,
`red/composition-red.log`) while arms 1 and 2b passed in the same run. The
landed file was restored byte-for-byte and rebuilt.

| Piece | Test | Result |
|---|---|---|
| 1 | `kGdpDeltaRule` at the pinned shapes (H=3, 24 heads, qk 128 / v 64; T sweep 1/3/64/65 x fresh/seeded, ragged N=3 with an empty middle, empty last) vs `GdpOracleDouble` | GREEN at the final 0.005 band on out AND final state: worst out `max_abs` 2.45e-4, worst state 2.66e-3 (`green/focused-green-final.log`). |
| 2 | 2b placement variants at the pinned shapes (decay on every step; read after the first step), data-level | GREEN: 3 datasets (T=9, T=65, ragged), deltas 1.74e-2..3.10e-2, all above the 0.005 band. |
| 2 | the 3-step GDP mixer composition at the pinned shapes vs `NemoChonkGdpForward` — `kMatmulBT` x5, `kCausalConv1dFwd` x3, `kGdpDeltaRule`; decay/beta and o_norm host-staged per the Risks decisions | GREEN at the final 0.01 band: final out `max_abs` 2.09e-3 (T=1), 4.08e-3 (T=9). Stage table: S1 projections worst 9.3e-3 (band 0.02 — this pin's f32-GEMM reduction-order envelope, under the recorded 2.3e-2 rel_rms/GEMM class; the f32 staging keeps the operands f32 via `from_vector<float>`, so the envelope is the matmul's, not a staging downcast); S2 convs BIT-EXACT (`max_abs` 0 — same bytes into both backends); S4 recurrence core 2.1e-5 / state 5.4e-4 (band 0.005). |
| 3 mutation | drop the first-step-only decay (the expanded-g fill `if (h == 0)` -> always) | RED: focused 1 / 0 failed, worst out 2.83e-2 / state 3.41e-1 (`mutation/mutation1-decay-every-step.log`). Restored byte-for-byte (`cmp` against the landed stash), rebuilt, rerun GREEN 40/40 (`mutation1-restore-green.log`). |
| 3 mutation | move the q read to the first step (the out-row index `t*hh + hh-1` -> `t*hh`; the observable form of "read on every step", the W2 precedent) | RED: out `max_abs` 5.25e-2 with state UNCHANGED 2.66e-3 — the read placement moves no state (`mutation2-q-read-first-step.log`). Restored byte-for-byte, rerun GREEN 40/40 (`mutation2-restore-green.log`). |
| 3 mutation | swap the conv output for the raw projection in the composition arm (S4 fed the S1 matmul outputs instead of the conv outputs) | RED: final out `max_abs` 2.53 (T=1) / 3.56 (T=9) (`mutation3-conv-swap.log`). Restored byte-for-byte; the restored tree's green is the FULL row below. |
| FULL | `test_tenstorrent_backend` whole suite, P150, this head | 146 cases, 144 passed, 2 failed (`full/full-suite.log`). Both failures are named in the disposition record (`.agents/evidence/tt-unit-reds-20261220/lane/NOTES.md`): `TT-PA-SMALL-WINDOW W1 fresh cache per seq` (the W1 sweep intermittent family — it flips between the sweep legs run to run) and `kMatmulBT M=9 bfp8 with unsynced staging temporary` (NOTES `:152`, dispositioned NOT mine — its seq=2 garbage, out `max_abs` 1080 with a 512 bf16-reread, is the W20-class M=9 output corruption the class-A campaign owns; it passed in W2's run, this run's flip). All three W3 cases and both W2 pieces green in the same run; no case regressed vs base. |
| Canary | `test_qwen4_exp_tt` w1 / w2 / w3; `test_nemochonk` | w1 `55\|55`, w2 `188\|188`, w3 `48\|48`, `test_nemochonk` `223\|223` — all exact (`full/*.log`). |

Band provenance: the loose first bands were 0.05 (unit and composition). The
measured envelopes tighten them: unit worst 2.45e-4 / 2.66e-3 -> 0.005 (the W2
synthetic arm's landed band; the placement datasets move >=1.74e-2 at these
dims, 3.5x above); composition final worst 4.1e-3 -> 0.01 and the S1 stage
envelope 9.3e-3 -> 0.02, each with a semantic defect two-plus orders above.

The first green attempt failed at T>1 with the final buffer at 1e34+ while
every stage check stayed sane — a gate-scaffold bug, not a device defect: the
o_norm weight is per head (`[heads*v_dim]`) and the driver indexed it with the
ABSOLUTE group index, correct only at T=1 and out of bounds at T>1. The stage
table isolated it (ref/core/gate/gated all sane, `normed` exploded — only the
host arithmetic between them could be wrong), the index became `(r % heads)`
(mirroring the oracle's `RmsNormGroups` weight indexing), and the repaired run
is green end to end. Recorded because it is exactly the coverage the stage
table bought: no per-stage table, no localization.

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

- A production caller for the composition: this wave gates the pinned-shape
  arm and the composition arm from `tests/vt/test_tenstorrent_backend.cpp`;
  the TT NemoChonk forward is the entry wave's. Until that lands, the
  composition is reachable only from its gates, which this staged slice names
  here as its tracked unreached state.
- The device o_norm carrier: a `kRmsNormGatedGroup` TT registration or an
  equivalent composition from existing primitives, with the staged form as
  this wave's default.
- The device decay/beta arm: the `-exp(A_log) * softplus(...)` and beta
  sigmoid chain, which no TT registration carries today.
- The TT model entry (`test_nemochonk_tt`), the 8 DSA layers' TT refusal,
  MTP, FP8 KV, MXFP4 keep-quant, and the vision tower — unchanged from the
  W1 and W2 `## Owed` lists.
- Production wiring of `kClampSquareRelu` into the NemoChonk FFN — the
  NemoChonk forward row's lane; W3 adds no caller.

## Now

W3 implemented 2026-12-23 on branch `row/NEW-CANDIDATE-PORTS-nemochonk-tt-w3`
(base `4a1ad711e`). The three gated arms landed in
`tests/vt/test_tenstorrent_backend.cpp` (548 lines, test-only — no OpId, no
registration, no `src/vt/tenstorrent/` change, no `src/vllm/` change): the
pinned-shape unit arm, the data-level placement-variant arm, and the
composition arm at T=1 and T=9 against `NemoChonkGdpForward`. The composition
stages the decay/beta derivation and o_norm on host per this spec's Risks
decisions — f32, the GDN op-input convention (`ops.h:4189`); the five
matmuls, the three convs and the recurrence run on the device (the conv stage
bit-exact). Focused 5 cases / 180 assertions green at the tightened bands
(unit 0.005, composition final 0.01), the three-mutation set RED with
byte-for-byte restores, FULL 144/146 with both failures named in the
disposition record, canaries w1 55/55, w2 188/188, w3 48/48,
`test_nemochonk` 223/223. Implementation-landed-awaiting-review; the next
step is the fresh scoped review of this branch, then the coordinator merge.
The forward row consumes this composition; the host-staged carriers stay
Owed below, and the TT model entry, the DSA refusal, MTP, FP8 KV, MXFP4
keep-quant and the vision tower remain the W1 `## Owed` list's.
