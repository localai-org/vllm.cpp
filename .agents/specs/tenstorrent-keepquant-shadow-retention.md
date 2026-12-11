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
