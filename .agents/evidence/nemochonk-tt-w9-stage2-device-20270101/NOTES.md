# W9 stage 2 — DEVICE WINDOW NOTES (2027-01-01/02)

The stage-2 queued device window, run by the implementer in worktree
`/home/lu_zero/Sources/vllm.cpp-w9wave`, branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w9-device-fp8`, HEAD `dde1d1f28`
(the stage-2 byte path, review PASS). Spec
`.agents/specs/nemochonk-nano-tt-w9-device-fp8.md` ## Gates device-window
list. Issue `ISSUE-LOCAL-01MB5S311ZSQWKWZSBKDRM63CB` stays OPEN (stage 3
and stage 4 remain). **No code changed in this window**: the one source
touch — the leg-4 mutation — was restored byte-for-byte (sha256
`4b87b37d…` verified) and the tree at HEAD is byte-identical before and
after; the clean rebuild exits 0.

## Verdict at a glance

| Leg | Result |
|---|---|
| Tree TT build (review F-LOW) | COMPLETE, exit 0, touched TUs in scope |
| Pin+3 identity check | COMPLETE, 8/8 files byte-identical, header shas match |
| Leg 1: FP8 rig at bands, both shapes | COMPLETE GREEN — **the recorded-crash shape IS SERVED** |
| Leg 2: FULL rig 9\|118 | COMPLETE GREEN (19:05 run; log lost to the retry overwrite, doctest summary quoted below; corroborated by leg 1's intact focused log) |
| Leg 2: FULL backend | **HUNG** — 44/146 cases, output-silent 5h47m, operator-killed |
| Leg 2: canaries w1/w2/w3 | NOT RUN (sweep killed in the w1 reset) |
| Leg 2: TT-build CPU tier | NOT RUN (sweep killed before it) |
| Leg 3: sanitized run | DEFERRED — sanitized build exit 0; the run was stopped with the card legs |
| Leg 4: card mutation | COMPLETE RED — the composed-scale corruption moved the REAL kernel's output ~80x over the band; restore sha-verified |

## The build (the stage-2 review's F-LOW, discharged)

The TREE TT configure this time, per the review: `cmake -S . -B
/tmp/nemochonk-tt-w9-device-build -DVLLM_CPP_TENSTORRENT=ON
-DCMAKE_PREFIX_PATH=/tmp/ttmetal-freshen-20261218/install/{lib64,share}/cmake
-DVLLM_CPP_WITH_DIARIZATION=OFF -DCMAKE_BUILD_TYPE=Release -G Ninja`
(`run0-configure.log`), then `ninja` built `test_nemochonk_tt`,
`test_ops_dsa_indexer`, `test_tenstorrent_backend`,
`test_qwen4_exp_tt_w1/w2/w3` and the TT-build CPU tier
(`test_nemochonk`, `test_model_registry`, `test_nemochonk_forward`) —
676 targets, exit 0 (`run0-build.log`). The touched TUs are IN SCOPE of
this TT configure, each compiled in the build log
(`run0-touched-tus-in-scope.log`): `tenstorrent_sparse_sdpa.cpp.o` (its
own TU in `vllm_tenstorrent_ops`, [628/676]),
`cpu_dsa_sparse_sdpa.cpp.o` ([533/676]),
`nemochonk_tt_forward.cpp.o` ([153/676]), `ops.cpp.o` ([667/676]). The
preflight at HEAD (`preflight-pre-edit.log`) ran to completion: 845 of
845 translation units in scope compiled on the host configuration
(208.4 s), records/commit gates green, with the SAME single recorded
environmental failure the stage-1 and stage-2 preflights carried —
`check-windows-portability.py`'s injected fake-tool contract
(`dotnet--NoProfile does not exist`, `build-windows-release.ps1:39`),
the native-aarch64 pwsh quirk recorded in
`.agents/evidence/tt-unit-reds-20261220/lane/NOTES.md` and the W8
evidence; byte-unrelated to this tree. 6 environment skips (no
arm/cuda/triton toolchains), unchanged.

## The ritual state

The stage-1 recipe, unchanged: fuser gap-poll loop first (the recorded
countermeasure — a foreign metalium-rs suite takes
`/dev/tenstorrent/0` WITHOUT the flock; scripts `window*.sh`, BLOCKED
threshold 1500 s of held gaps), then `flock -x $HOME/gpu.lock`,
`luwen reset` + 15 s settle, `rm /dev/shm/TT_UMD_LOCK.*
/dev/shm/tt_device_*_memory*`, `~/.cache/tt-metal-cache` wipe at window
open, source-root CWD,
`TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium`,
`taskset -c 32-63` per run. KMD 2.11.1, firmware 19.15.0, 1 chip,
blackhole, every reset exit 0. No foreign process touched: the flock
was never contended and no foreign holder appeared in any window (zero
gap-poll waits).

## Pin+3 provenance at window open

The stage-1 identity check re-run (`pin-identity.log`): all 8 cited
files diff EMPTY (`git diff 9cca6a3e893 6d4d8323dc -- <file>` in
`/tmp/ttmetal-freshen-20261218/src`), and the two compiled-against
headers sha-match the stage-1 blobs (`sparse_sdpa.hpp`
`1e6f6218532e924d…`, `sparse_sdpa_common.hpp` `aac6c66629fa881e…`).

## Leg 1 — the FP8 rig cases at the measured bands, on the card (19:00–19:02)

`run1-exits.log` (ritual: open 19:00:41, reset exit 0, cache wiped
19:00:58), `run1-probe.log`, `run1-rig-w9.log`.

**Both shapes covered; the recorded-crash shape IS SERVED.**

- **The select_plan datum: the bf16 q / S=12 / topk 8 shape EXECUTES.**
  The recorded accidental crash (`ShapeBase[] index out of range. 2 not
  in [-4, 2)` in `SparseSDPAProgramFactory::select_plan`, the un-ritualed
  stage-2 bring-up) did not recur: the rig's case 5 — exactly that
  shape, bf16 q staged [1,H,12,768], topk 8 — executed through the REAL
  kernel on a COLD start (cache wiped at window open, reset + settle
  first). The focused W9 run: **3 cases | 34 assertions, 0 failed**
  (`run1-rig-w9.log`), zero refusals, zero `out of range` lines. Case
  5b (geometry refusal, hd 384) behaved as recorded on the card: the
  CPU arm served, the TT arm refused by name (the 1040/256 message).
- **The probe-proven fp8-q/S=64 family re-proved bit-identical to the
  stage-1 record.** The stage-1 probe, rebuilt from the evidence source
  into `/tmp/nemochonk-tt-w9-device-probe` (recipe
  `run1-probe-configure.log`, exit 0), reproduced stage-1 run 6's clean
  profile EXACTLY (`run1-probe.log`): phase A (all-valid DSA-native)
  max_abs=512 out_of_band=3456/16384 PCC=1.000000; q0 uniform-average
  discriminator 0/16384 out of band; phase B (fork-mapped, k_dim 768 /
  v_dim 512 / 1040 B, t=8 topk=64) kv roundtrip 8320/8320 bytes
  byte-exact, max_abs=510 out_of_band=3840/16384 PCC=0.999998,
  `failures=18808` — the probe's own strict 1%-element bar, not a
  correctness verdict (stage-1 record, verbatim numbers).
- **The band table, measured on the card — digit-for-digit the stage-2
  host table.** Case 5: step 0 max_abs 5.9855e-4, step 1 3.50989e-4.
  Case 5c (deep-underflow K group): step 0 3.41147e-4, step 1
  3.47499e-4. Tokens exact at every step of every case (6|6). The
  tightened band STANDS at 1e-3 — the W4 policy's tightened value, the
  stage-2 measured worst is the same 5.9855e-4, margin 1.67x, the same
  stable-margin class the W7 case-2 tightening recorded (measured
  5.7e-4, band 1e-3); the leg-4 mutation detector moves to 4.7e-2, 47x
  above the band. No constant edit: the card measurement did not move
  the table the constants were tightened to.

## Leg 2 — the FULL TT-tier sweep (19:02 onward; partial)

One flock hold, per-gate reset (the W7 stage-2b pattern). Exits:
`run2-exits.log` (and its snapshot `run2-exits-window1run.log`, taken
before the retry overwrote entries).

- **FULL `test_nemochonk_tt` on the card: GREEN — 9 cases | 118
  assertions, 0 failed, 0 skipped** (19:05:51, `nemochonk_tt_exit=0`).
  Zero no-device skips: every case ran its card path. CAVEAT, recorded
  honestly: the log FILE of this run was overwritten by the 01:17 retry
  (below) before preservation; the doctest summary above is the
  implementer session's verbatim capture of that run, and leg 1's
  intact focused log (34/34 on the FP8 cases, same build, same ritual
  state, 2 hours earlier) corroborates it. The retry re-measured the
  same gate with the MUTATED binary — see leg 4.
- **FULL `test_tenstorrent_backend`: HUNG — the window's one genuine
  unexplained finding.** PID 35275, reset exit 0 at 19:05:52. It
  progressed normally to 44 of 146 cases (last case header at log line
  1228, `kMatmulBTQuant Q2_K serves the int8-dot arm on the DEFAULT
  path`, test_tenstorrent_backend.cpp:11002; its per-shape MESSAGEs
  logged `/17` and `/51` bad=0 zero=0 infs=0), went output-silent at
  19:29:42, and produced NOTHING for 5h47m — killed by the operator at
  ~01:16 (6h10m total; W7's same-suite baseline: 45 minutes, 2026-12-30,
  146|143+3). The sweep's exit line reads `full_backend_exit=0`
  (01:16:44) — that is the SIGTERM-graceful shape (a TERM handler
  exiting 0 skips the doctest summary), NOT a pass: the log has no
  doctest summary and 101 of 146 cases never ran
  (`run2-full-backend-hung-partial.log`, preserved verbatim). Confound
  recorded: a foreign host-CPU-heavy neighbor (an unrelated
  `burn-vllm` build/run at ~800% CPU) was active during the stall; the
  stall still exceeds the baseline by 8x with zero output, so the
  operator's HUNG disposition stands. The hang is NOT in the sdpa
  family: the suite stalled in `kMatmulBTQuant` (int8-dot arm) cases,
  which stage 2 does not touch.
- **Canaries w1/w2/w3: NOT RUN.** The first sweep reached the w1 RESET
  (exit 0, 01:16:45) after the backend kill and was killed before the
  canary binary ran; the retry (leg 4's run) was cut before the
  canaries. No `run2-w*.log` exists.
- **The TT-build CPU tier: NOT RUN** (the sweep never reached it).

## Leg 3 — the sanitized TT-target run: DEFERRED

The sanitized build COMPLETED: `cmake -VLLM_CPP_SANITIZE='address,undefined'`
(the CI job's own env, the W7 recipe) + `VT_POOL_BYPASS=1` planned at
run; 668 targets, exit 0 (`run3-san-configure.log`,
`run3-san-build.log`). The RUN is DEFERRED with reason: the operator
stopped the card legs after the backend hang (the wrap-up order); a
sanitized device run is a card leg. Not a finding — nothing failed.

## Leg 4 — the card mutation: COMPLETE RED (01:17–01:20)

The planned flow: corrupt a composed-row scale field in a scratch
build → the band gate must go RED on the card → restore byte-for-byte.

- **The mutation**: `for (int64_t i = 0; i < groups; ++i) scales[i] *=
  2.0F;` inserted in `vt::ComposePackedScaledFp8Row` (include/vt/fp8_kv.h:284
  mutated tree) — the stage-2 MUT1, doubling the composed row's V scale
  slots (in-window, so it flows through rather than refusing). Pre-mut
  sha256 `4b87b37d29dc131599a8ccbc94e6d3f3b5a363ba443dadcc1d536336372f4b17`
  (`run4-sha-premut.txt`); mutated build exit 0 (`run4-mut-build.log`).
- **The RED, on the card, through the REAL kernel**
  (`run4-mut-card-fullrig-red.log`): the FULL rig ran at 01:17–01:19
  with the mutated binary — the sweep's retry loop re-acquired the
  flock after the operator's kills and executed its first gate before
  the implementer cut the retry tree (the retry is why this run
  happened; its ritual state is fully logged and valid: cache wipe
  01:17:01, reset exit 0 01:17:02, flock held, source-root CWD,
  taskset). Result: **2 cases failed | 4 assertions failed, exactly the
  mutation's predicted signature** — case 5 band RED at :831 (step 0
  max_abs 4.7387e-2, step 1 4.8141e-2) and case 5c band RED at :950
  (4.6650e-2, 4.8519e-2); TOKENS STAYED EXACT (6|6) at every step; the
  other 7 cases and every census stayed green (the doubled scales stay
  in-window, so nothing refused). Case 5's numbers match the stage-2
  host MUT1 table digit-for-digit (4.74e-2/4.81e-2). **This is the
  proof the task asked for: the byte path is live through the REAL
  kernel** — corrupting ONLY the composed scale slots moved the
  real-kernel consumer's output ~80x past the band, at the
  recorded-crash shape, while the CPU arm (its own fork rows) stood
  still.
- **The restore**: `fp8_kv.h` copied back from the pre-mut snapshot;
  sha256 re-measured `4b87b37d…` — byte-for-byte identical
  (`run4-sha-premut.txt`). Clean rebuild exit 0
  (`run4-clean-rebuild.log`). The green re-proof after restore is the
  recorded prior state, not a new card run (no new card legs after the
  operator's stop): leg 1's focused green (34/34, intact log) and the
  19:05 FULL green (summary quoted above) — both the SAME restored
  source bytes.

## The hang forensics and the stage-3 question (NEEDS_DECISION material)

Two device-path processes were killed by the operator:

1. **PID 35275 (FULL backend)**: the genuine hang documented above —
   5h47m output-silent mid-suite. Unexplained; unrelated to the sdpa
   op (stalled in `kMatmulBTQuant`); a re-run of the backend gate is
   owed to the wave before any backend-tier conclusion.
2. **PID 11357 (the focused FP8 rig case)**: the implementer's OWN
   procedural error, recorded as such — a host-side sanity launch of
   the mutated rig at 20:11 WITHOUT the ritual (no flock, concurrent
   with the backend holding the card; its log
   `run4-mut-host-chiplock-wait.log` shows UMD device-open
   `Waiting for lock 'CHIP_IN_USE_0_PCIe'`). It sat in the chip-lock
   WAIT for its whole 5h05m life and NEVER reached select_plan or any
   kernel — so this process is evidence about the ritual requirement
   (un-ritualed concurrent access WAITS, where the stage-1 foreign
   holder ABORTED), not about the sdpa shape.

**Against the wrap-up disposition that the select_plan shape "hangs
the kernel under the tree build"**: this window's measurements say the
opposite. The exact recorded-crash shape (bf16 q / S=12 / topk 8)
executed GREEN through the real kernel TWICE under the ritual — leg 1's
cold-start focused run (34/34) and leg 4's mutated full-rig run (which
consumed the composed rows at that shape again, band-RED on values,
tokens exact). The one process that hung on this shape hung in the UMD
chip-lock wait, before the kernel. Recorded as NEEDS_DECISION for the
operator because the disposition differs: this window's evidence gives
stage 3 NO shape-workaround requirement for bf16 q / S=12 / topk 8, and
this datum requests no pin-side fix. The open device debt is the
backend-suite hang and the unrun legs, not this shape.

## Deviations

- Leg 4 ran through the retry loop's first gate instead of the planned
  dedicated window (window3.sh never launched); the ritual state and
  the RED evidence are complete and logged, so the leg stands.
- The 19:05 FULL-rig log file was lost to the retry's `>` truncation
  before preservation; its doctest summary is quoted from the
  implementer session and corroborated by leg 1's intact focused log
  and the exit line `nemochonk_tt_exit=0` at 19:05:51.
- The optional stage-2 red-capture recapture (the review's INFO) is
  discharged as a mapping table, NOT a re-run: the red capture was
  taken on the PRE-change tree, whose line numbers the log cites
  correctly for that tree; the log ships verbatim (evidence is never
  rewritten). The landed-tree equivalents, mechanically shifted by the
  stage-2 change: 768→784 (case-5 TEST_CASE), 803→819 (case-5 step
  MESSAGE), 824→842, 825→843, 826→844 (case-5 census CHECKs), 840→858
  (case-5b TEST_CASE), 867→885 (case-5b REQUIRE), 886→904 (case-5c
  TEST_CASE), 925→944 (case-5c step MESSAGE), 935→956 (case-5c census
  CHECK).

## Owed from this window (each with its owner)

- FULL `test_tenstorrent_backend` green-or-dispositioned on the card:
  the wave's next device window (the 01:16 exit-0 line is not a pass;
  no doctest summary exists). Owner: the row's next device window.
- Canaries w1/w2/w3 and the TT-build CPU tier on the card: owner, the
  same window (the sweep order is recorded in `window2-inner.sh`).
- The sanitized TT-target run: owner, the same window (build stands).
- The backend-hang root cause (if the re-run hangs again): owner, the
  operator via NEEDS_DECISION.

## Environment note

`.env` stays absent in this worktree (untracked, first use). No gate
this window must pass needs an environment value (no push, no PR; the
device work is the local P150 under the standing file-mutex ritual), so
every environment gate stays PENDING per policy — reported, not assumed.

## Errata

The `db4c1a758` commit body says the backend silent-span was
"output-silent 5h40m"; the recorded endpoints (output-silent 19:29:42,
exit line 01:16:44, `run2-exits.log:6`) give 5h47m. Landed messages
cannot change, so the correction lives here; NOTES, the spec Evidence
entry, and the issue now all carry 5h47m. The HUNG disposition is
unchanged.
