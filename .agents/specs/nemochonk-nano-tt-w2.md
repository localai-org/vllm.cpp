# NemoChonk TT W2: the GDP/Householder delta-rule op, the num_householder=1 arm, the Householder unit gate

Row `NEW-CANDIDATE-PORTS`. This wave's issue is
`ISSUE-LOCAL-01MAGQS10W0RD8F36ED8ZJJ1NE` (W2-scoped). The W1 wave issue
`ISSUE-LOCAL-01MA3VXE262WRVDMNGY4CWK974` is the evidence base; the W0 census
issue `ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN` stays OPEN. Base `5f1e4477e29`
(`origin/main`, which carries the landed W1 wave). Branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w2`, worktree `/tmp/nk-w2`.

## Scope

The W1 spec stages the GDP ladder and this wave takes the rung it names:
GDP/Householder on TT is the plan's new op, and W1's `## Scope` records the
next wave's ceiling as "a CPU-reference Householder unit test plus a TT
delta-rule step at `num_householder=1` on the existing GDN path", with 3-step
GDP on TT as the row after that. The W1 `## Owed` list accordingly splits
"GDP/Householder on TT (the plan's new op)" from "the 3-step GDP arm". W2 is
therefore the new op plus its unit gate plus the `num_householder=1` arm — NOT
the 3-step pinned-shape layer arm, which stays owed to W3. The coordinator's
tentative bundling of the 3-step arm into this wave is overridden by the W1
spec's recorded ladder; that is a scope decision taken from the records, not a
contradiction.

IN:

1. ONE new TT registration for the Householder-expanded gated delta rule (the
   plan's "new op" verdict for the GDP mixer row). It mirrors upstream's own
   design: `_expand_householder_updates` lays each token's H updates out as
   consecutive steps of the existing gated delta rule kernel — decay on the
   first step only, the q read on the last step only — and the TT op carries
   that same step-expanded contract in one registration instead of a caller
   loop.
2. The CPU-reference Householder unit gate: the new op against a naive
   `double` loop written independently in the test, at `num_householder=1` and
   `num_householder=3` synthetic shapes (small dims, both state forms), with
   placement-sensitive variants (decay on every step; read on every step) that
   must differ.
3. The `num_householder=1` arm on the existing GDN path: GDP-shaped q/k/v/g/
   beta at H=1 through the registered `kGdnDecode` path, against the tree's own
   CPU reference `NemoChonkGdpRecurrence` at `householder=1`.

OUT (named, so they are not discovered later):

- The 3-step GDP arm at the pinned shapes (the full mixer composition: conv,
  decay, beta, o_norm, `wo` over the 24 heads at qk 128 / v 64) — W3, the row
  after this one per the W1 ladder.
- The model entry, the 8 DSA layers' TT refusal, MTP, FP8 KV, MXFP4
  keep-quant, and the vision tower — all stay in the W1 spec's `## Owed`. The
  DSA refusal and the entry are composition-level: they land with the wave
  that wires a TT NemoChonk forward, and W2 writes no model forward.
- Production wiring of `kClampSquareRelu` into the NemoChonk FFN — owned by
  the NemoChonk forward row (W1 `## Owed`), untouched here.
- Any throughput or end-to-end token claim. The token-exact model gate is not
  reachable on TT until the entry lands and DSA is implemented; this wave's
  correctness gate is the CPU-oracle band gate at the device.

## Upstream chain

Primary reference: the Mistral vLLM fork `mistral/Mistral5-NemoChonk-Preview`
@ `16916ca8d880553d3fa46e40715654c1b6d2f2c3`
(`.agents/oracles/mistral5-vllm-fork.md`), read from the local checkout
`/tmp/nemochonk-fork` at that head. Every line below was re-read at that head
for this spec.

- `vllm/models/mistral/mistral_large5/nvidia/gdp.py:122-147`
  `_expand_householder_updates`: the H-step layout, `[1, steps, heads, dim]`;
  the docstring states the two placement rules this wave must reproduce — only
  the first step applies the token's decay (the others get zero log-decay) and
  only the last step reads the state with q (q zero-filled elsewhere).
- `gdp.py:160` `gated_delta_net_prefill` (docstring through `:205`): the
  contract shapes — q `[tokens, heads, key_dim]`, k
  `[tokens, heads, num_householder, key_dim]`, v
  `[tokens, value_heads, num_householder, value_dim]`, g
  `[tokens, value_heads]` f32 log-decays, beta
  `[tokens, value_heads, num_householder]`, initial state
  `[sequences, value_heads, value_dim, key_dim]` f32; "each token applies its
  decay, then its num_householder delta-rule updates, then reads the state
  with q".
- `gdp.py:672-681` `compute_log_decay`: `-a_log.exp() * softplus(decay +
  dt_bias)`, clamped `clamp_min(lower_bound)` at `:680` when the config sets
  one.
- `gdp.py:930` `_gates` and `gdp.py:1526` `MistralGDPAttention.forward`: the
  callers that produce g/beta and drive the prefill (context for the W3 arm;
  W2 consumes g/beta as op inputs).
- `vllm/third_party/flash_linear_attention/ops/fused_recurrent.py:129-131`:
  the q/k L2 norm with `eps=1e-6` and `b_q = b_q * scale`; `:135` the decay
  `b_h *= exp(b_g)` (plain GDN form, not the KDA per-channel form at
  `:138`); `:140` the delta removal `b_v -= sum(b_h * b_k)`; `:145` the beta
  scale; `:147` the rank-1 update; `:149` the read `b_o = sum(b_h * b_q)`;
  `:645-646` the default `scale = k.shape[-1] ** -0.5`.

Local chain already in the tree (verified at base `5f1e4477e29`):

- `src/vllm/model_executor/models/nemochonk_forward.cpp:385`
  `NemoChonkGdpRecurrence` (declared
  `include/vllm/model_executor/models/nemochonk_forward.h:182`, driven from
  `nemochonk_forward.cpp:238`, `householder` read at `:194`): the CPU
  reference the H=1 arm gates against.
- `src/vt/cpu/cpu_ops.cpp:2420` `KdaHeadTokenStep`: the tree's proven rank-1
  delta step. NOTE the contract difference the new op must not paper over:
  KDA decays per K channel (`g` `[T,Hv,Dk]`); GDP decays per value head (`g`
  `[T,Hv]`). `kKdaGatedDeltaRule` (`include/vt/ops.h:105`, CPU-registered at
  `src/vt/cpu/cpu_ops.cpp:4701`) has NO TT registration and the wrong decay
  shape for GDP — it is cited as the nearest sibling, not as the seam.
- The existing GDN path: `include/vt/ops.h:101,102,189,232` the `kGdn*`
  OpIds; `src/vt/tenstorrent/tenstorrent_ops.cpp:4339-4356` their TT
  registrations (`kGdnPrefill` `:4339`, `kGdnDecode` `:4346`, `kGdnSpecDecode`
  `:4348`, `kGdnStateGather` `:4351`, `kGdnStateScatter` `:4353`,
  `kGdnPostConv` `:4356`); `src/vt/tenstorrent/tenstorrent_gdn.cpp:745`
  `GdnDecodeKernel` (state layout and `GdnArgs`, `include/vt/ops.h:1518`).
- The f32-destination widening pattern the op's read path follows, now
  standard on this base: `ReluKernel` `tenstorrent_ops.cpp:590`,
  `ClampSquareReluKernel` `:620`, `MulScalarKernel` `:2544` — before
  `CommitDevice2D`, a `ttnn::typecast(dev_y, FLOAT32)` when the destination is
  f32 (the readback writes the shadow's dtype; `EnsureHostBytes`). The kRelu
  instance landed as `44f1d98be` and its issue closed 2026-12-20.

## Our baseline

The W1 spec `## Evidence` is the starting point, measured 2026-12-18 on
thalia's P150: pieces 1-4 GREEN with mutation proofs (`kClampSquareRelu`
including the f32-destination widening repair; the k=10 padded-bucket arm;
NoPE MQA decode 16/1 x 256 bf16 KV at the 2e-3 band, device path traced; MXFP4
host-dequant through `kMatmulBT`), and GDP recorded NOT IN THIS WAVE. Standing
items this wave inherits:

- The W1 Evidence's known `kRelu` red is REPAIRED on this base: the widening
  landed as `44f1d98be` and `ISSUE-LOCAL-01MA3VX6HBM5DV0ZATE5S6EAD0` closed
  2026-12-20 (`ReluKernel` now widens at `tenstorrent_ops.cpp:590`). The W1
  spec's standing-red paragraph is stale and this file supersedes it for the
  W2 base.
- The full-suite baseline carries a small dispositioned red set owned by the
  class-A widening campaign; the disposition record is
  `.agents/evidence/tt-unit-reds-20261220/lane/NOTES.md` (per-site red values,
  focused case names, and the FINAL numbers table). Some of its repairs are
  already on this base, so the surviving set is whatever a base run shows.
  W2's full-suite gate is "no case regressed vs base, all new cases green,
  every remaining failure named and dispositioned to its owning campaign",
  not a zero-fail count.

## Port map

1. `include/vt/ops.h`: one new OpId beside the `kGdn*` block (final name the
   implementer's; `kGdpDeltaRule` follows the family convention). The OpId is
   the plan's "new op" — the GDP mixer's gap-table row names no existing
   registration that can carry it, and `kGdnDecode`'s signature has no
   Householder dimension.
2. `src/vt/tenstorrent/tenstorrent_gdn.cpp` + one registrar entry in
   `tenstorrent_ops.cpp` (the GDN section that starts near `:4203`, "GDN
   prefill op set (BACKEND-TENSTORRENT-GDN W1)"). The kernel mirrors
   `gated_delta_net_prefill`'s step-expanded contract: per token, decay on
   step 0 only, H rank-1 updates with per-step-normalized k, q read on the
   last step only. Mirror the GDN family's conventions: state `[N, Hv, Dv,
   Dk]`, `GdnArgs` for the geometry, f32 state arithmetic with bf16 boundaries
   (FLA loads bf16 to f32; the W1 widening repair is the readback precedent).
   Where the L2 norm and `scale` live — inside the new op (upstream,
   `fused_recurrent.py:129-131,646`) or upstream of it through the existing
   normalized-input convention the GDN family uses — is an implementer
   decision to record in the spec's `## Now` update and the commit body, with
   the CPU oracle unchanged either way.
3. `tests/vt/test_tenstorrent_backend.cpp`: the two new arms (below), in the
   GDN section beside the existing oracles (`:3658`, `:4719`, `:6583`).
4. NO change to `src/vllm/` (the model forward stays the forward row's), to
   `src/vt/cpu/` (the oracle stays untouched), and to any pin file.

## Tests to port

Upstream defines no unit test for the GDP recurrence — the fork's own test
surface does not reach `gdp.py`'s math — so the oracle is the fork source plus
the tree's CPU forward, per the CPU W1 spec's precedent (its tests section
item 5 wrote the same recurrence against a naive `double` loop). The new
`TEST_CASE`s in `tests/vt/test_tenstorrent_backend.cpp`, each gated
separately:

| Arm | Test | Oracle |
|---|---|---|
| 1 | `kTENSTORRENT kGdpDeltaRule matches the CPU reference (H=1 and H=3 synthetic shapes, both state forms)` | an independent naive `double` loop in the test, decay on step 0 only, q read on the last step only |
| 2 | `kTENSTORRENT num_householder=1 GDP step through the kGdnDecode path matches NemoChonkGdpRecurrence` | `src/vllm/model_executor/models/nemochonk_forward.cpp:385` at `householder=1` |
| 2b | placement variants: the H=3 oracle data recomputed with decay on every step, and with a read on every step, must each differ from the correct output | data-level, so the placement defect cannot pass |

Band policy: mirror W1's — a loose first band, then tighten to the smallest
band a semantic error cannot cross (W1's MQA arm went 0.05 -> 2e-3 after its
mutation stayed green at the loose band). Record the final band and the
mutation RED values in this spec's `## Evidence` when the wave lands.

## Gates

Correctness first, in this order; a throughput claim is out of scope for this
wave (see Scope).

1. Focused: the new `TEST_CASE`s, plus the W1 pieces' focused cases
   (`test_tenstorrent_backend.cpp:385`, `:2028`, `:14776`, `:17544`) re-run
   green at the W2 head.
2. Full: `test_tenstorrent_backend` — no case regressed vs base `5f1e4477e29`;
   the dispositioned set (`.agents/evidence/tt-unit-reds-20261220/lane/
   NOTES.md`) plus the known `kRelu` red are the only allowed failures, each
   named. At the class-A base the suite read `141 cases / 136 passed / 5
   failed`; the count moves with the head, so the gate is the rule, not a
   number. On this base the W1-era `kRelu` red is repaired (see Our baseline).
3. Blast-radius canaries (assertion counts, from the disposition record):
   `test_qwen4_exp_tt` w1 `55|55`, w2 `188|188`, w3 `48|48`; `test_nemochonk`
   `223|223`.
4. Mutation proof: each claimed guarantee mutated in a scratch copy, focused
   gate RED, tree restored byte-for-byte (`cmp` against HEAD), rerun GREEN.
   Minimum set: drop the first-step-only decay (decay on every step); move the
   q read to every step; drop the beta multiply.
5. Records: `scripts/agent-issue-index.py --refresh`,
   `scripts/check-agent-record.py`, `scripts/check-commit-style.py --range
   origin/main..HEAD`, `scripts/check-commit-trailers.py --range
   origin/main..HEAD`, `scripts/check-pr-size.py --base origin/main --head
   HEAD`, `scripts/agent-preflight.sh --staged`.

Device protocol for every run: `flock -x "$HOME/gpu.lock"`; `luwen reset` plus
a 15 s settle; `rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory`;
wipe `~/.cache/tt-metal-cache/*`; source-root CWD;
`TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/
tt-metalium`; `taskset -c 32-63`. Logs under `/tmp/nemochonk-tt-w2-logs/`.

Build (W1's recipe, carried because the pin-advance lane still owns the
deprecation repair): `cmake -S . -B /tmp/nemochonk-tt-w2-build
-DVLLM_CPP_TENSTORRENT=ON
-DCMAKE_PREFIX_PATH="/tmp/ttmetal-freshen-20261218/install/lib64/cmake;/
tmp/ttmetal-freshen-20261218/install/share/cmake"
-DVLLM_CPP_WITH_DIARIZATION=OFF -DCMAKE_BUILD_TYPE=Release
-DCMAKE_CXX_FLAGS=-Wno-error=deprecated-declarations`, then
`cmake --build /tmp/nemochonk-tt-w2-build --target test_tenstorrent_backend
-j 32`. Verify at build time that the `-Wno-error` flag is still needed (the
three files W1 named still mention `mesh_command_queue` at this base); drop it
in the record if the pin lane has repaired them.

## Dependencies

- The W1 wave is landed on `origin/main` (the four registrations and tests
  verified at base `5f1e4477e29`); no rebase debt.
- The pinned TT-Metal install at `/tmp/ttmetal-freshen-20261218/install`
  (Substrate pin below). The advance lane owns pin reconciliation; a failure
  in the pin's own deprecations is a build issue, not a kernel issue.
- The class-A widening campaign's dispositioned reds are NOT this wave's to
  repair; its disposition record is the full-suite gate's allowlist.
- The 95B checkpoint is NOT a dependency: W2 gates on synthetic shapes, like
  W1. The end-to-end leg stays PENDING upstream of this row.

## Work breakdown

1. Test data + oracle: the naive `double` loop and the placement-variant
   datasets (the test's oracle half lands first and is mutated against, not
   around).
2. The OpId, the TT kernel, the registrar entry.
3. The H=1 arm through `kGdnDecode` (composition only: existing
   registrations, no kernel change, unless it finds one).
4. Mutations, band tightening, full suite + canaries.
5. Records: this spec's `## Evidence` + `## Now`, the issue's `## Resolution`,
   roadmap/model-matrix cells in the same change.

## Risks / decisions

- **Decay/read placement is the part a loose band cannot see.** The
  placement-variant data (2b) and the mutation set exist because W1's own
  mutation lesson was that a green loose band hid a swapped-operand defect.
- **The expansion shape may not fit `GdnDecodeKernel`'s compact forms.** The
  new op is allowed its own kernel; what it may NOT do is widen `kGdnDecode`'s
  contract, because MiMoV2/Qwen3.5 arms share it.
- **bf16 rounding can absorb a reduction-order defect.** Mechanism tests
  compare in f32/`double` at synthetic shapes before any bf16 arm; mirror the
  tree's dtype polarity — model dtype at the boundaries, f32 state and
  accumulators, a one-line reason beside any f32 model-path buffer.
- **The pin is not this wave's.** A pin-caused red is reported against the
  pin-advance lane, never repaired silently here.
- The H=1 arm may find no defect (the path is shared with proven GDN arms).
  Then the arm lands as a composition proof plus its mutation record, and the
  spec says so instead of claiming a repair. It found none; see `## Evidence`.
- ADAPTATION (2026-12-23, recorded per the mirroring rules): the L2 norm and
  scale live INSIDE the op per upstream (`use_qk_l2norm_in_kernel=True`,
  `gdp.py:194`), but this pin's `chunk_gated_delta_rule` refuses the flag
  (`TT_FATAL !use_qk_l2norm`), so the op executes the same f32 norm
  (eps 1e-6, `fused_recurrent.py:129`) on host while building the expanded
  arrays, before the bf16 upload. Caller-visible semantics unchanged (the op
  still takes RAW q/k); only the norm's execution site moved. The double
  oracle is unchanged either way, as the port map required.
- The op's shape contract is the varlen PREFILL form (GdnPrefill/
  KdaGatedDeltaRule family signature: `qsl [N+1]`, state `[N,Hv,Dv,Dk]`
  f32), mirroring `gated_delta_net_prefill`'s packed-token contract under
  the tree's state-pool conventions. The spec's "both state forms" for arm 1
  reads as fresh-zeros AND seeded persistent initial state, each gated,
  out AND final state compared — the kGdnPrefill precedent. The decode-cache
  `state_idx` row indirection is kGdnStateGather/kGdnDecode territory and is
  not part of this op's contract.

## Stop conditions

- A device op whose semantics cannot be determined from the fork source is
  left refused and recorded. Numerics are never faked.
- A mutation that stays GREEN is a coverage hole, not a pass.
- The wave does not grow into the 3-step pinned-shape arm or the model entry;
  those are W3's and the entry wave's. A discovery that forces one belongs in
  a NEEDS_DECISION report, not a silent scope change.

## Evidence

Measured 2026-12-23 on the P150 (thalia), `flock -x $HOME/gpu.lock`, `luwen
reset` + 15 s, `taskset -c 32-63`, runtime root
`/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium`, build
`/tmp/nk-w2-build`. Logs under `/tmp/nk-w2-logs/`.

Red-first. The unit gate landed before the op: the focused run refused by
name — `no kernel for op GdpDeltaRule (id 162) on device tenstorrent`
(`red-gdp-unit.log`, commit `8d910b74d`). The first red attempt instead threw
on a scaffold bug (`dv` read `v.shape[2]` on the rank-4 `v`); the gate caught
the scaffold itself, the wrapper index was repaired in the same commit, and
the captured red is the intended refusal.

| Piece | Test | Result |
|---|---|---|
| 1 | `kGdpDeltaRule` vs the naive `double` oracle (H=1 and H=3, fresh + seeded state, GQA 2:1, ragged varlen with empty middle and empty last sequences, T sweep 1/3/64/65) | GREEN at the final 0.005 band on out AND final state: worst out `max_abs` 7.7e-4, worst state 3.7e-3 (`green-gdp-unit.log`, `focused-w1-w2.log`). Focused W1+W2 set 5 / 5 passed. |
| 2 | 2b placement variants (H=3: decay on every step; read after the first step) | GREEN. Data-level: each variant recomputes the oracle and must exceed the band against the correct output; measured deltas 9.2e-3 .. 1.3e-1, all above the 0.005 band. The gate's first form compared a read-placement variant that wrote BOTH reads (last write won, variant identical to correct, `max_abs` exactly 0) — repaired in `f71880d7d` together with the state-comparison and per-sequence-state oracle defects the green attempt surfaced. |
| 3 | H=1 GDP step through `kGdnDecode` vs `NemoChonkGdpRecurrence` at `householder=1` (32/32 and the mixer's qk 128 / v 64; 1-token and 4-token chained) | GREEN, no defect found — the composition proof the spec's Risks anticipated for a path shared with proven GDN arms. Worst out `max_abs` 9.31e-9, state 3.0e-8; band tightened 0.02 -> 1e-4 (`green-h1.log`, `green-h1c.log`, commit `bc5f429bb`). |
| 3 mutation | drop the first-step-only decay (`if (h == 0)` -> always; decay on every step) | RED: focused gate 1 / 0 failed, worst out `max_abs` 7.9e-2 / state 5.087e-1 (`mutation1-decay-every-step.log`). Restored byte-for-byte (`cmp` against `HEAD`), rebuilt, rerun GREEN 1 / 1 (`mutation1-restore-green.log`). |
| 3 mutation | move the q read to the first step (the out-row index `t*hh + hh-1` -> `t*hh`; the observable form of "read on every step" for a kernel that emits one row per token — the Hh=1 arms cannot see it, which is why the gate sweeps Hh=3) | RED: focused gate 1 / 0 failed, worst out `max_abs` 1.6e-1 with state unchanged (the read placement moves no state — `mutation2-q-read-first-step.log`). Restored byte-for-byte. |
| 3 mutation | drop the beta multiply (expanded `beta` forced to 1) | RED: focused gate 1 / 0 failed, worst out `max_abs` 7.9e-2 / state 3.5e-1 (`mutation3-beta-dropped.log`). Restored byte-for-byte; the restored tree rebuilt and reran GREEN 2 / 2 on both W2 cases (`mutation-restore-green.log`). |
| FULL | `test_tenstorrent_backend` whole suite, P150, this head | 143 cases, 141 passed, 2 failed (`full-suite.log`). Both failures are the dispositioned TT-PA-SMALL-WINDOW W1 sweep intermittents (`rac-sweep` seq 2..64 `max_abs` ~2.3-2.5 at `:16259`, one `fresh-per-seq` at `:16552`) — the class-A widening campaign's set; `kGdnStateGather`/`kGdnStateScatter`, the `kMatmulBT` M=9 warm, staging and RAC capture-safe cases all passed this run. No case regressed vs base; both new W2 cases green. |

Band provenance: the loose first band was 0.05. Getting green surfaced three
defects in the gate's own oracle — the state comparison read the input state
vector instead of the oracle's final state; the read-placement variant wrote
both reads; the oracle carried one state across sequence boundaries (every
multi-sequence case disagreed by O(1) while every single-sequence case agreed
to 8e-4). With the oracle honest, the measured worst is 7.7e-4 / 3.7e-3, so
the band tightens to 0.005 — below every placement delta the 2b datasets
produce (minimum 9.2e-3) and three orders below any operand or placement
defect class.

A pin finding, recorded not repaired: upstream normalizes q/k INSIDE the
chunked kernel (`use_qk_l2norm_in_kernel=True`, `gdp.py:194`), but this pin's
`chunk_gated_delta_rule` refuses the flag (`TT_FATAL !use_qk_l2norm` at its
`chunk_gated_delta_rule.cpp:141`). The op performs the same f32 l2 norm with
eps 1e-6 (`fused_recurrent.py:129`) on host while building the expanded
arrays, before the bf16 tile upload, and passes `use_qk_l2norm=false`. The
op's raw-q/k contract is unchanged; the norm's execution site is the only
difference. Owed to the pin-advance lane if a later pin enables the flag.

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

- A production caller for `kGdpDeltaRule`: this wave registers and gates the
  op; the W3 GDP mixer arm composes it. Until that lands, the op is reachable
  only from its gates (`tests/vt/test_tenstorrent_backend.cpp`), which this
  staged slice names here as its tracked unreached state.
- The 3-step GDP arm at the pinned shapes (24 heads, qk 128 / v 64, conv +
  decay + beta + o_norm + `wo` composition) — W3, the row after this one per
  the W1 ladder.
- The TT model entry (`test_nemochonk_tt`: a tiny synthetic NemoChonk config
  decoding on TT against the CPU backend), the 8 DSA layers' TT refusal, MTP,
  FP8 KV, MXFP4 keep-quant, the vision tower — unchanged from the W1 spec's
  `## Owed`.
- Production wiring of `kClampSquareRelu` into the NemoChonk FFN — the
  NemoChonk forward row's lane; W2 adds no caller.

## Now

W2 implementation landed 2026-12-23 on branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w2` (base `5f1e4477e29`, worktree
`/tmp/nk-w2`): the `kGdpDeltaRule` TT registration with its step-expanded
kernel (commit `278ca0538`), the naive-double unit gate with its
placement-variant datasets (red at `8d910b74d`, oracle repairs at
`f71880d7d`), and the `num_householder=1` arm through `kGdnDecode`
(`bc5f429bb`). Gates 1-4 of this spec ran on the P150: focused 5 / 5, FULL
143 cases with 141 passed and both failures the dispositioned SMALL-WINDOW
sweep intermittents, canaries w1 55/55 w2 188/188 w3 48/48
`test_nemochonk` 223/223, and the three-mutation set RED with byte-for-byte
restores (all in `## Evidence`). The records commit carries this move; the
next step is the fresh scoped review of the branch head, then the
coordinator's merge. The 3-step GDP arm at the pinned shapes stays this
row's W3 rung and is untouched here.
