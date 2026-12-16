# SPEC — keep-quant word shadows must die with the borrowed mmap

- Owning row: `BACKEND-TENSTORRENT-KEEPQUANT-SHADOW-RETENTION`
- State: DRAFT (2026-12-11)
- Issue: `ISSUE-LOCAL-01M9KEWA23TQAWDSXDV55XYGF3`
- Trigger: P150 measurement 2026-12-11. After ONE full 27B forward,
  `KeepQuantWordShadows` (`src/vt/tenstorrent/tenstorrent_internal.h`) held
  9273 entries / 3.321 GiB, keyed by borrowed-mmap host pointers.
  Unmapping the `GgufFile` returned 0.000 GiB. A second mapping at a different
  address doubled the map to 18546 entries / 6.643 GiB. With the out-slice fix
  applied the VALUES are unaffected (two forwards are bit-identical), so this
  is pure retention, not a correctness bug in the served words.

## Problem

A keep-quant weight that is consumed IN PLACE out of the GGUF mapping is
never passed through `Backend::Free`/`Alloc`, so `UnregisterHostBuffer`
(`src/vt/tenstorrent/tenstorrent_residency.cpp:1403`) is never called for it
and the only dropper of `KeepQuantWordShadows`/`KeepQuantRowShadows` never
runs. The maps are function-local statics that are deliberately never
destroyed (#1486), so every borrowed weight's INT32 word tensor lives until
process exit, and a second mapping stages a second full set at new addresses.

## Lifetime map (2026-12-11)

- INSERT: `EnsureKeepQuantWords` (`tenstorrent_keepquant.cpp`), key
  `packed.data`; `EnsureKeepQuantRowWords` insert into `KeepQuantRowShadows`.
- READ: the same functions (cache hit), `KeepQuantWordShadowWordsForTest`, the
  decode/dense arms that serve the resident words.
- The host bytes are owned by `vllm::detail::ReadOnlyFileMapping` (one
  `mmap`), held by `GgufMapping` (refcounted), held by each borrowed weight's
  `OwnedBytes::owner_` (`GgufMapping::Mapping()`). The last borrower's
  destruction is `ReadOnlyFileMapping::~ReadOnlyFileMapping` (the `munmap`).
- DROP: `UnregisterHostBuffer` -> `DropKeepQuantWordShadow(host)` by exact
  pointer (free/recycle path only). `MarkHostWritten` drops it too. Neither
  runs for a borrowed mmap.
- CORRECTNESS CONSTRAINT: a shadow may be dropped only when no device op can
  still read it. The release hook therefore drains the mesh command queue
  before destroying the tensors (the `DropWeightViewShadowsInRange` drain
  precedent). During a trace capture the shadows may be pinned by the graph,
  so the hook leaves them (a leak, never a use-after-free) exactly as the
  capture-time refusal policy does elsewhere.

## Design

Reuse the refcounted ownership model instead of adding a registry:

1. `vt::Backend::OnHostRangeReleased(const void* p, size_t bytes)` (default
   no-op), plus `vt::NotifyHostRangeReleased`, which calls each DISTINCT
   registered backend once. This mirrors the existing
   `OnScratchBlockAcquired` seam.
2. `ReadOnlyFileMapping::~ReadOnlyFileMapping` calls
   `vt::NotifyHostRangeReleased(data_, size_)` before `munmap`. That is the
   exact point at which the last borrower is gone.
3. The Tenstorrent backend overrides the hook with
   `DropKeepQuantShadowsInRange`: collect keys in `[p, p+bytes)` from both
   keep-quant maps, drain the queue if any, then erase. No new global state.

## Risks

- Drain at release is a `finish()`; the release is a teardown point, so the
  cost is not on a hot path. Skipping it would be a device use-after-free.
- A mapping released during a capture is not dropped (documented above); the
  lifecycle is already invalid there.

## Tests

Red-first, `tests/vt/test_tenstorrent_backend.cpp` (skipped without a card):
map two real files through `ReadOnlyFileMapping`, stage a kQ4_K weight from
each, assert 2 entries / 2x bytes, release the first (1 / 1x), release the
last (baseline, zero on a clean run). Before the fix both entries survive and
the case fails.

## Gates

1. The new case red before / green after.
2. `test_tenstorrent_backend` TT unit suites that consume the keep-quant path.
3. The W0-W6 Qwen4 TT suites.
4. Gate 4 PENDING (2026-12-11): P150 memory probe — retained GiB after a full
   forward plus unmap drops from ~3.3 to ~0 (before/after). The probe needs a
   27B checkpoint that is not on this host, so the device-scale run was not
   rerun for this PR. What was verified instead, at unit scale on the P150: the
   case stages from two real mappings and counts 2 -> 1 -> 0 entries (768 B ->
   0 per mapping, 1536 -> 768 -> 0 for two mappings) with no doubling across
   mappings, and the release path is static refcount reasoning — the last
   borrower's destruction is the `munmap`, and the hook drains the queue before
   dropping every key in the released range.
5. `scripts/agent-preflight.sh`, `check-agent-record.py`, commit style and
   trailers, `agent-pr-body.py`.

## Stop conditions

- NEEDS_DECISION if the shadow must outlive the mapping for a legitimate
  asynchronous device read that the queue drain cannot cover.
- NEEDS_CONTEXT if the P150 cannot run.

## Git integration

One pull request (spec + fix + test), branch
`row/BACKEND-TENSTORRENT-KEEPQUANT-SHADOW-RETENTION`.

## Owed

- `ISSUE-LOCAL-01M9KEWA23TQAWDSXDV55XYGF3` - the borrowed-mmap keep-quant shadow retention (this spec).

### Addendum (2026-12-15 rebase onto `0757a1433`)

The row was moved from its gated head `8a8d34207` onto `0757a1433`, the
out-slice row's head, whose base is origin/main `4146f9796` (carrying #3630's
keep-quant dot-micro series, #3623's composed-RmsNorm fix, and #3625's
out-of-slice bound). Heads after the rebase: fix `7495ebf2c` -> `3725a53ac`,
records `8a8d34207` -> `f9d709d1b`. The rebase raised zero conflicts (the
merge-tree prediction held) and the fix's hunks are patch-identical: every
added and removed line of all nine files in `3725a53ac` is byte-equal to
`7495ebf2c`'s, with only the test file's include-block context shifted by the
new base's `<utility>` include (the range-diff `=` record of the records
commit is untouched). The semantics survive the merged tree: the
`tenstorrent_keepquant.cpp` delta is a pure addition (`DropKeepQuantShadowsInRange`
plus the two test probes, 59 lines) and does not touch the out-slice bound or
the dot-micro kernel header, and the `NotifyHostRangeReleased` seam
(`include/vt/backend.h`, `src/vt/backend.cpp`,
`read_only_file_mapping.cpp`) is intact at the merged locations.

Gates re-run on the rebased tree, build `/tmp/tt-shadow-build`
(`-DVLLM_CPP_TENSTORRENT=ON`, `CMAKE_PREFIX_PATH=/tmp/ttmetal-freshen/install/lib64/cmake;/tmp/ttmetal-freshen/install/share/cmake`),
`~/.cache/tt-metal-cache/*` wiped first, one `flock -x $HOME/gpu.lock` lane
per sweep, `luwen` reset + sleep 15 + `/dev/shm` cleanup,
`TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen/wt`, source-root CWD, no timeout
guards; logs `/tmp/tt-shadow-rebase-logs/`. Zone: every completed leg ran on
NUMA zone 1 (`taskset -c 32-63`). A peer briefly re-reserved node 1
mid-sweep; the first `*eep*uant*` leg was cut short and restarted in full on
the freed node, and no further reservation landed before the remaining legs,
so no leg ran elsewhere. Outcomes, each against the recorded number:

- Gate 1, the shadow case (`test_tenstorrent_backend -tc='*shadows die with
  the borrowed mmap*'`): PASS, 1 case, 14/14 assertions - the recorded
  14/14 exactly (`02-shadow.log`).
- Gate 2 (`-tc='*eep*uant*'`): 30 passed, 0 failed, 105 skipped, 749286
  assertions - the recorded 29 passed / 749272 assertions plus exactly this
  row's new case (the filter also matches "keep-quant"; its 14 assertions
  account for the deltas) (`03-kq-unit.log`).
- Coexistence, #3630 dot-micro (`-tc='*int8-dot*'`): 15 cases, 251983
  assertions, all green; the microbench checksums
  `18232310463427528159` (2048/4096), `14393400252402523721` (2048/2048),
  `1323775576535217027` (256/4096), `17483341606387527231` (256/256) are
  bit-identical to #3630's record (`04-kq-dot.log`).
- Coexistence, #3625 out-slice canary (`test_flint_tt_stage2_gate -tc='*int8dot
  out write*'`): PASS 16/16; all four L0 gate sums -14213.9 displayed, within
  the 0.5 band of the recorded -14213.871292 (`05-canary.log`).
- Gate 3, the W0-W6 Qwen4 TT suites: hc_device 11/11, matmul_bt_dtype 3/3,
  gguf_weights 19/19, scaffold 12/12, layer_loop 14/14, runner 5/5, and
  gguf_load_plan 9/10 with the ONE failure the pre-rebase records already
  carry - the pre-existing IQ4_NL stacked-expert residency expectation
  (`test_qwen4_exp_gguf_load_plan.cpp:452`), identical on the old base
  (`06`-`12-qw-*`, all zone 1).
- Gate 4 REMAINS PENDING, unchanged: the 3.321 GiB full-forward probe still
  needs a 27B checkpoint that is not on this host, and the unit-scale
  2 -> 1 -> 0 verification above again stands in for it. Not closed by this
  rebase.

Mutation re-proof on the rebased tree, the spec's own red-first mutation
(the `NotifyHostRangeReleased` call dropped from
`ReadOnlyFileMapping::~ReadOnlyFileMapping`, the only change): the shadow
case FAILS for the intended reason - 8 passed, 6 failed of the 14 assertions,
the recorded red shape exactly (the post-release drops never fire)
(`14-mutation-red.log`, zone 1). Restored byte-for-byte (git blob
`15d6b9cf9162c1e73740bc3980f8449cfdd5a3f6`, verified equal to HEAD before
the rebuild), rebuilt, PASS 14/14 again (`15-mutation-full.log`), tree clean.

### Skip-rebase addendum (2026-12-16, onto `ccd3ac621`)

#3624 (flint rope cache), #3625 (the out-of-slice bound) and #3626 (the
oracle re-pin) landed on main as rebase series, so this branch was
skip-rebased onto `ccd3ac621`: the landed out-of-slice commits dropped as
patch-identical and this row's series replayed unchanged (`017532258`,
`8cfa05711`, `7a757ee3c`). The tree grew by the landed rows' content.
`git diff` over this row's gate surfaces (`src/vt/`, `tests/vt/`,
`tests/vllm/models/test_qwen4_exp*`) is empty except one file:
`tests/vt/test_ops_rope_cache.cpp` (+186), the landed
FLINT-CPU-ROPE-CACHE row's own new test file, which none of this row's
gates run. The shadow case, the
`*eep*uant*` and `*int8-dot*` coexistence legs, the W0-W6 set and the
mutation record all stand as re-verified at the previous trap. Gate 4
remains PENDING (27B checkpoint).
