# tt-metal pin advance: bfd2468bf19 -> 9cca6a3e893

Date: 2026-12-18. Source worktree `/tmp/ttmetal-freshen-20261218/src`, branch
`vllm-cpp-pin/20261218` (local, nothing pushed). Install and build under
`/tmp/ttmetal-freshen-20261218/`. The vllm.cpp adaptation is in
`/tmp/vllm-ttmetal-adapt` on `row/BACKEND-TENSTORRENT-ttmetal-advance`.
Issue: `ISSUE-LOCAL-01MA3ZEF689C224PRSSBRFE5ZY` (row `BACKEND-TENSTORRENT`).

This record follows the 2026-12-07 advance (`tt-metal-pin-advance-20261207.md`
on branch `record/tt-metal-pin-advance-20261207`, commit `3c904d7c4`). The old
pin's install at `/tmp/ttmetal-freshen/install` and the old source worktree at
`/tmp/ttmetal-freshen/wt` were left untouched and were used as the A/B
baseline.

## Result

| Item | Value |
|---|---|
| Old pin | `bfd2468bf19a0f0c712847c9bbd62c77089e5087` (`vllm-cpp-pin/20261207`) |
| New pin | `9cca6a3e893c625085ba2b51efc9691eda72841e` (`origin/main`, 2026-12-18 01:00 UTC, `v0.85.0-dev20261207-739-g9cca6a3e893`) |
| Pin branch | `vllm-cpp-pin/20261218` (head `88225937679`, 4 commits on the target) |
| Built revision | `6d4d8323dc` (3 commits on the target): the HEAD the install was built at; the 4th commit is packaging-only and postdates it (see below) |
| Drift | **731 commits** (`bfd2468bf19..9cca6a3e893`); 0 in the other direction, so the target is a descendant of the old pin |
| SFPI | **8.6.0** (the tree pins 8.6.0; `tenstorrent/sfpi-DIY:8.6.0` version string), built locally from the `sfpi` 8.6.0 tag with host GCC 16.2.1 |
| tt-umd submodule | `f2b56bc7469a8224866addcdefaf8df66b668c27` (`v0.9.19-6-gf2b56bc74`), was `b25589df1d2529eb63dc0153237da6fa8635153` (`v0.9.17-129-gb25589df`) |
| Host toolchain | clang 20.1.8, CMake 4.3.5, Ninja 1.13.2, host GCC 16.2.1, mold 2.41.0 |

The SFPI pin moved from 8.4.0 to 8.6.0 with this advance. There is still no
aarch64 Gentoo SFPI tarball, so the build compiles SFPI from source. The
configure step did it (the `sfpi-info.sh BUILD` path); with `MAKEFLAGS=-j8` it
finished in about 20 minutes, well under the script's 10-CPU-hour estimate.

## Patch dispositions

The target is `origin/main` at `9cca6a3e893`. The three portability commits from
the previous advance were cherry-picked onto it:

| Old commit | New commit | Disposition |
|---|---|---|
| `650e9833483` build: select the aarch64 toolchain from the host arch | `ea1acb41c89` | **Partly dropped.** The `build_metal.sh` hunk no longer applies: upstream now selects the toolchain from `$ARCH` itself, with a `case` that also covers `riscv64`, so our selection is superseded. The `tt_metal/hw/CMakeLists.txt` hunk (drop the hardcoded `-Werror` so `CMAKE_COMPILE_WARNING_AS_ERROR` owns the policy) is **kept**. |
| `36a94f2f4eb` Add Gentoo support and aarch64 host portability | `2a1bf3aa901` | **Kept, applied cleanly.** `create_venv.sh`, `install_dependencies.sh`, `tt_metal/sfpi-info.sh` (Gentoo probe, GCC-16 `char8_t` workaround, dependency check, local-patch loop), `mem_bench.cpp`, and the inert `rvtt-replay` reference patch. |
| `7bf1ee40f59` dispatch: non-temporal memcpy_to_device for non-x86 hosts | `25580a8f4d3` | **Kept, applied cleanly.** `tt_metal/impl/dispatch/memcpy.hpp`. Upstream PR #44787 is still closed unmerged, so this stays local-only. |
| (new) `88225937679` topk_large_indices: install the kernels beside the api headers | `88225937679` | **Added, after the install.** The installed `topk_large_indices_program_factory.hpp` includes `kernels/...` relative to its own directory, but the kernels install only under `libexec`. This is the same upstream packaging defect the previous advance fixed uncommitted in its worktree; here it is a committed pin-branch commit so the install is reproducible. The measured install predates the commit (below), with the change present uncommitted. |

Nothing was dropped because upstream adopted it except the `build_metal.sh`
hunk, which is recorded above. No patch was re-derived or deferred.

## Built revision versus pin-branch head

The pin branch head is `88225937679` (four commits on `9cca6a3e893`), but the
install was built at `6d4d8323dc` (three commits): `configure.log` reports
`0.85.0-dev20261207+742.6d4d8323dc`. The fourth commit, `88225937679`, is
packaging-only: it installs the `topk_large_indices` kernels beside the API
headers, because `topk_large_indices_program_factory.hpp` includes
`kernels/...` relative to itself. Its author date is 05:31 on 2026-12-18
(it was rebased later), after the install completed at 04:29.

The retained install nevertheless contains those kernels:
`install/include/ttnn/operations/experimental/topk_large_indices/device/kernels/`
holds all seven files of the file set (four `.hpp` plus `compute.cpp`,
`reader.cpp`, `writer.cpp`), and `libexec/tt-metalium/ttnn/cpp/...` holds them
too. The 04:29 install wrote them, so the packaging change was in the working
tree then; the commit is what makes it reproducible from the branch. No
rebuild was done for this record, and the gate matrix was measured on the
install as it stands.

## Validation ladder

All device runs on the P150, serialized with `flock -x $HOME/gpu.lock`,
`tt-smi -r 0` and a 15 s settle, and pinned with `taskset -c 32-63` (a peer
session held NUMA node 0). The early rungs used the **source** tree
`/tmp/ttmetal-freshen-20261218/src` as `TT_METAL_RUNTIME_ROOT`; the completed
matrix below used the install root
`/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium`.

| Rung | Result |
|---|---|
| Host build and install of tt-metal | **PASS.** Release, Ninja, clang-20, aarch64 toolchain, `-j 8`. Configure 342 s, build plus install 1532 s, install 1.2 GB. |
| ctest | **PASS 3/3** (fullbench, fuzzer, zstreamtest) after building the zstd test targets explicitly; `playTests` excluded as before (it registers no build target here). |
| P150 device smoke (`test_clean_init`) | **log not retained - unverifiable from artifacts.** The run reported rc=0, opening the Blackhole P150 (KMD 2.11.1 / FW 19.15.0) with a clean teardown, but no log of it survives under `/tmp/ttmetal-freshen-20261218/` or in the adapt worktree, so a PASS cannot be re-derived from artifacts. |
| P150 ttnn normalisation (`NormalizationSmoke.*`) | **PASS 42/42** (one more than the previous advance's 41). |
| P150 ttnn matmul | **SKIPPED** (4 tests: `TTNNFixtureWithDevice.TestGenericOpMatmul`, `QueryOpConstraints/MatmulOpIfTest.Matmul/{0,1,2}`). A skip is not a pass. |
| `test_tenstorrent_backend` representative subset (capture, matmul, pure paged attention, layer norm, rms norm) | **49 cases: 43 passed, 6 failed.** The **same six fail on the old pin** (which fails seven: it also fails `kMatmulBT M=9 bfp8 with unsynced staging temporary`), so the advance introduces **no new failure**. The six are pre-existing on `main`: `kMatmulBT bf16 BFP8 M=9 repeated warm calls`, `kMatmulBTQuantGrouped ... ratified envelope`, `kRmsNormGated ... CPU f32 oracle`, `kLayerNorm ... host F32 reference`, `batched decode RAC is capture-safe (num_slots=2)`, `kRmsNormGated ... committed gate shadow`. |
| SACRED qwen35 golden gate | **GREEN on all three arms after an anchor re-record** (see below). |

Ratified by the developer 2026-12-18.

### SACRED gate: anchor drift, adjudicated and re-recorded

The first run on the new pin failed the exact-anchor REQUIRE at
`prompt[10] tok=8` (engine 760, committed anchor 332). The committed pairs were
captured on the old pin. Before touching them:

- The old pin still **passes** the committed pair (16/16, 14 strict + 2
  near-tie, max gap 0.25 nats, 0 forward-divergent), so the harness and host
  are sane.
- The **old** gap table already recorded that cell as `our=332,
  vLLM_greedy=760, tf_argmax=760, gap=0.25 nats`. The new pin emits 760, which
  is both the vLLM greedy token and the teacher-forced argmax.
- Each arm was re-dumped with `VT_DUMP_IDS=1` and teacher-forced with
  `scripts/qwen3-neartie-gap-transformers.py` (transformers 5.20.2, snapshot
  `2fc06364`). Every changed cell stays inside the 500-mnat near-tie band, so
  there is no forward divergence.

| arm | cells changed | max gap, new | max gap, old | forward-divergent |
|---|---|---|---|---|
| capture | 8 | 0.125 nats | 0.25 nats | 0 |
| ambient (`VT_TT_DECODE_CAPTURE=0`) | 17 | 0.25 nats | 0.125 nats | 0 |
| host-free off (`VT_TT_HOST_FREE_DECODE=0`) | 3 | 0 nats | 0.125 nats | 0 |

Both gap columns are whole-array maxima of the committed
`neartie_gap_mnats_tenstorrent*.npy` arrays (old: `65e4aab46^`, new:
`65e4aab46`), in nats; the files store mnats. Over only the changed cells the
old max is capture 0.25, ambient 0, host-free off 0.

Re-run without `VT_DUMP_IDS`: capture 16/16 (15 strict + 1 near-tie), ambient
16/16 (14 + 2), host-free off 16/16 (15 + 1), all **0 forward-divergent**. On
the capture arm the 8 changed cells are all cells where the new token equals
the oracle greedy and the committed anchor did not (0 the other way). No
tolerance, band or checker changed; the anchor REQUIRE stays a hard REQUIRE.

Direction of the changed cells against `greedy_ids.npy` (the vLLM greedy
tokens), stated plainly because the re-record is not a uniform improvement:

- capture: all 8 move **toward** greedy (old token not greedy, new token
  greedy, 8/8).
- ambient: 17 changed, and they move **away** from greedy: 14 had the old token
  equal to greedy and the new one not, and 3 move between two non-greedy tokens
  (none toward).
- host-free off: all 3 move **away** from greedy (3/3).

Every changed cell still has a new gap of at most 0.25 nats, inside the
500-mnat near-tie band (`kNearTieMnats`,
`tests/parity/test_qwen35_paged_engine.cpp:86`). That is what the band is for: a
near-tie flip is admissible, a forward divergence is not.

### stage2 canary

The full `test_flint_tt_stage2_gate` binary needs `VT_FLINT_KEEP_QUANT=1` (it
REQUIREs the env, so an unset run fails at the first line of each case rather
than skipping). With it set, the full binary had not finished the permutation
case after 1800 s and was killed by the timeout (rc=124).

The first case, run alone with a 3000 s budget, **PASSES** on the new pin:
`flint TT stage-2 gate: the device-attention arm holds the host arm's
drift-tolerant band at model level`, 1 test case passed, 11/11 assertions,
3 skipped (1110 s). The permutation and keep-quant cases are **owed**; the
canary is not claimed fully green.

## Gate matrix (completed 2026-12-18)

The full gate enumeration of the row, one leg per line. `Result` is exactly one
of PASS, FAIL, SKIP, WAIVED or PENDING; a SKIP is never a PASS. Every log the
table names is committed beside this file in this directory, byte-identical to
the run it records: legs 7-8 and 11-22 were produced under
`/tmp/ttmetal-freshen-20261218/matrix-logs/`, legs 4-5 and the leg-1 relink log
directly under `/tmp/ttmetal-freshen-20261218/`. Legs 9-10 cite their prior
logs by provenance only; leg 3 honestly records that its log was not retained.

| # | Leg | Result | Log |
|---|---|---|---|
| 1 | Host build and install of tt-metal `9cca6a3e893` | **PASS** (configure 342 s, build plus install 1532 s) | - |
| 2 | tt-metal ctest | **PASS 3/3** | - |
| 3 | P150 clean-init smoke | **PASS**, log not retained (unverifiable from artifacts) | - |
| 4 | P150 ttnn normalisation | **PASS 42/42** | `device-ttnn-norm.log` |
| 5 | P150 ttnn matmul | **SKIP 4** (not a pass) | `device-ttnn-matmul.log` |
| 6 | `test_tenstorrent_backend` representative subset | **43/49**, the 6 failures pre-exist on the old pin | - |
| 7 | FULL `test_tenstorrent_backend`, new pin | **137 cases: 122 passed, 15 failed, 0 skipped**; 2529 s | `01-full-test_tenstorrent_backend-new.log` |
| 8 | The same 15 failing cases, old pin | **16 selected: 1 passed, 15 failed**; every failing name is in #7's set, so the advance adds **no new failure** | `02-failing15-test_tenstorrent_backend-old.log` |
| 9 | SACRED qwen35, three arms | **PASS** after the ratified re-record (capture 15+1, 0.125 nats; ambient 14+2, 0.25; host-free off 15+1, 0; 0 forward-divergent) | prior logs |
| 10 | stage2 canary, case 1 | **PASS 11/11** assertions, 1110 s | prior log |
| 11 | stage2 permutation, order `a` | **PASS 10/10**, 553 s | `03-perm-a.log` |
| 12 | stage2 permutation, order `b` | **PASS 14/14**, 460 s | `03-perm-b.log` |
| 13 | stage2 permutation, order `c` | **PASS 14/14**, 521 s | `03-perm-c.log` |
| 14 | stage2 permutation, order `d` | **PASS 18/18**, 505 s | `03-perm-d.log` |
| 15 | stage2 composed RmsNorm | **PASS 406/406**, 27 s | `04-composed-rmsnorm.log` |
| 16 | stage2 keep-quant core slice | **PASS 16/16**, 493 s | `05-keepquant-core-slice.log` |
| 17 | `qwen35-q4km` gate and int8-dot lanegate, new pin | **FAIL**: `REQUIRE(anchor_ok)` anchor drift, and `REQUIRE(have_pair)` (lane pair absent); 124 s | `07-qwen35-q4km.log` |
| 18 | The same two cases, old pin | **FAIL identically**: the same two FATAL REQUIREs, so pre-existing | `09-qwen35-q4km-old.log` |
| 19 | 27B keep-quant gate, new pin | **FAIL**: anchor drift `prompt[6] tok=2 engine=13 committed anchor=303`; 1255 s | `10-qwen38-27b-q4km-new.log` |
| 20 | 27B keep-quant gate, old pin | **FAIL**: anchor drift `prompt[1] tok=4 engine=2512 committed anchor=2944`; pre-existing; 539 s | `11-qwen38-27b-q4km-old.log` |
| 21 | Flint W0 gate | **PASS**: 2 cases, 18 assertions, 1052 s; greedy chain match 4/8 against the CPU reference | `08-flint-tt-w0.log` |
| 22 | Same-binary perf A/B | **WAIVED**: the old runtime root aborts under the new binary (below) | `06-ab-*.log` |

The stage2 case that timed out at 1800 s in the earlier single-process run
(`rc=124`) is complete here: the four permutation orders were run one process
each, which is the driver shape the test documents, all inside its 1800 s
budget.

The `kAdd` elementwise and bias-broadcast cases are in the pre-existing failing
set on both pins, by case identity, and the logged magnitudes are: new pin
`max_abs_diff` **1.4** and **2.15** (`01-full-test_tenstorrent_backend-new.log:31,39`),
old pin **4.70165e+35** and **4.71158e+35**
(`02-failing15-test_tenstorrent_backend-old.log:53,61`). The adjacent `kRelu`
case logs **1.5** on the new pin (`01-...-new.log:46`).

## Same-binary perf A/B

One binary, `build-tt-9cca/tests/test_qwen35_paged_engine`, built once against
the new install, run on the SACRED ambient arm (`VT_TT_DECODE_CAPTURE=0`) with
`TT_METAL_RUNTIME_ROOT` switched between the new install and the old one
(`/tmp/ttmetal-freshen/install/libexec/tt-metalium`). Interleaved, same zone
(`taskset -c 32-63`), durations from the runner, which excludes the 15 s settle.

| Rep | Runtime root | Result | Duration |
|---|---|---|---|
| 1 | new install | PASS 16/16 | 324 s (cold JIT) |
| 2 | old install | **ABORT rc=134** | 0 s |
| 3 | new install | PASS 16/16 | 66 s |
| 4 | old install | **ABORT rc=134** | 0 s |
| 5 | new install | PASS 16/16 | 67 s |

**The A/B is waived, not faked.** Against the old runtime root the same binary
aborts in `tt::llrt::RunTimeOptions` with `TT_FATAL` at
`metal_soc_descriptor.cpp:511`: `dram_views in
/tmp/ttmetal-freshen/install/libexec/tt-metalium/tt_metal/soc_descriptors/blackhole_140_arch.yaml
gives no noc2axi_ports entry for subchannel 2 of channel 0`. The old runtime
assets do not describe the hardware to host code built at the new pin, so no
same-binary measurement across the two runtime roots exists. The new-pin warm
durations (66 s, 67 s; median 66.5 s) are recorded as a reference, not as a
ratio.

## vllm.cpp adaptation

The row branch was based on `60f8401cd`, while `origin/main` had advanced 4
commits to `62e866150` (23 files: `.agents/`, `docs/FEATURES.md`,
`docs/USAGE.md`, `CMakeLists.txt`, `include/vllm/model_executor/models/nemochonk.h`,
`src/vllm/entrypoints/model_loader.cpp`,
`src/vllm/model_executor/models/nemochonk_*.cpp`, `tests/` and `tools/`). It was
rebased onto `origin/main` (`git rebase origin/main`, conflict-free, nothing to
resolve), so the branch is `origin/main` plus the two commits below. Its two
commits from the previous advance (`a7bbae2bf`, `9740637ca`) had already landed
on `main` as `5cf0e075b` and `de433ff73`, so they were not replayed.

New commits on `row/BACKEND-TENSTORRENT-ttmetal-advance`:

- `ba46e742a` build(tenstorrent): adapt vllm.cpp to the 9cca6a3e893 tt-metal
  APIs. `MeshDevice::mesh_command_queue()` is deprecated in favour of an
  explicit `uint8_t cq_id`; nine call sites (keepquant 7, paged 1, residency 1)
  now pass `uint8_t{0}`, the queue the implicit overload resolved to. No
  arithmetic change. `SDPAProgramConfig` and the GDN/SDPA signatures vllm.cpp
  uses are unchanged at this pin, so nothing else needed adapting.
- `0ae2afd8e` fix(BACKEND-TENSTORRENT-ttmetal-advance): re-record the
  Qwen3.5-0.8B TT anchor pairs on 9cca6a3e893, with the evidence table above.

The vllm.cpp build against the new install
(`-DVLLM_CPP_TENSTORRENT=ON -DVLLM_CPP_CUDA=OFF`, no suppression flags) is
green. After the rebase onto `62e866150`, `ninja -C build-tt-9cca
test_tenstorrent_backend -j 32` (configured with `-DVLLM_CPP_TENSTORRENT=ON` and
`CMAKE_PREFIX_PATH=/tmp/ttmetal-freshen-20261218/install/lib64/cmake;/tmp/ttmetal-freshen-20261218/install/share/cmake`)
relinked green in 15.8 s, rc=0 (log `build-after-rebase.log`, produced at
`/tmp/ttmetal-freshen-20261218/build-after-rebase.log`).

## Owed

- **The pin swap itself.** The pin value is recorded here only. The main tree,
  the `docs/USAGE.md` pin and the live install were deliberately not changed;
  the swap is the next step. Tracked by
  `ISSUE-LOCAL-01MA3ZEF689C224PRSSBRFE5ZY`, with a one-line status on
  `ISSUE-LOCAL-01M4GPEZ987KVAXCYBFB2EVNT7`.
- **The checkpoint-gated framing is corrected.** The GGUFs and golden pairs for
  `qwen35-q4km`, the 27B golden and Flint W0 are present on this host
  (`/mnt/models/...`), so they were run instead of being marked PENDING for
  missing artifacts. `qwen35-q4km`, its int8-dot lanegate and the 27B gate are
  **red on both pins** (anchor drift, plus an absent lane pair for the lanegate),
  so they are neither new regressions nor passes; they need their own golden
  re-capture under their own row. Flint W0 passes.
- **The 4 ttnn matmul cases are SKIPPED**, which is not a pass.
- **Same-binary perf A/B** is waived: the old runtime root cannot run the binary
  built at the new pin (see the table above). No ratio is claimed.
- The 137-case suite keeps **15 pre-existing failures** on both pins (listed in
  the log of #7); none is caused by this advance.
- The pin-advance branch's `scripts/agent-preflight.sh` reports two failures
  unrelated to the change: `test_every_fetch_content_site_is_pinned_off` counts
  the untracked build directories' `_deps`, and `check-windows-portability.py`
  needs a working `dotnet`.
- **Mutation evidence** (the qwen35 row's gate 4) is a fresh-reviewer activity
  and was not run as part of this matrix.
- Upstream: `chunk_gated_delta_rule.hpp` and its config header are still absent
  from the transformer api header set (vllm.cpp mirrors the types), and the
  topk kernels install defect still exists upstream (fixed locally here).

## Reproduce

```sh
# source: /home/lu_zero/Sources/tt/tt-metal is the shared tt-metal checkout
git -C /home/lu_zero/Sources/tt/tt-metal worktree add \
  /tmp/ttmetal-freshen-20261218/src -b vllm-cpp-pin/20261218 9cca6a3e893c
git -C /tmp/ttmetal-freshen-20261218/src submodule update --init --recursive
# cherry-pick 650e9833483 36a94f2f4eb 7bf1ee40f59 from the previous pin branch,
# then the packaging fix; the measured install was built after the first three
# with the packaging change uncommitted, so it predates 88225937679
git -C /tmp/ttmetal-freshen-20261218/src cherry-pick \
  650e9833483 36a94f2f4eb 7bf1ee40f59 88225937679
export MAKEFLAGS=-j8
cmake -S /tmp/ttmetal-freshen-20261218/src -B /tmp/ttmetal-freshen-20261218/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=/tmp/ttmetal-freshen-20261218/src/cmake/aarch64-linux-clang-20-libstdcpp-toolchain.cmake \
  -DCMAKE_INSTALL_PREFIX=/tmp/ttmetal-freshen-20261218/install \
  -DENABLE_TRACY=ON -DENABLE_DISTRIBUTED=ON \
  -DTT_METAL_BUILD_TESTS=ON -DTTNN_BUILD_TESTS=ON
ninja -C /tmp/ttmetal-freshen-20261218/build -j 8
cmake --install /tmp/ttmetal-freshen-20261218/build
```

## Preflight note (vllm.cpp tree)

`scripts/agent-preflight.sh` in `/tmp/vllm-ttmetal-adapt` reports two failing
gates, neither attributable to this change:

- `test_check_test_registration` -> `test_every_fetch_content_site_is_pinned_off`
  finds 9 FetchContent sites instead of 3. The 6 extra come from the untracked
  `build-tt-9cca/` and `build-tt-bfd/` `_deps` directories; the same test
  passes 93/93 on a clean `origin/main` checkout.
- `check-windows-portability.py` fails because `dotnet` is unusable in this
  environment. It fails identically on a clean `origin/main` checkout.
