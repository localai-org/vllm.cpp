ID: ISSUE-LOCAL-01M9KEWA23TQAWDSXDV55XYGF3
Title: KeepQuantWordShadows retains every borrowed-mmap weight shadow for the process lifetime
Row: -
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-11
Updated: 2026-12-11
Closed: 2026-12-11

## Problem

P150 2026-12-11: after ONE 27B forward KeepQuantWordShadows held 9273 entries / 3.321 GiB keyed by borrowed-mmap host pointers; unmapping the GgufFile returned 0.000 GiB, and a second mapping at a different address doubled it to 18546 entries / 6.643 GiB. UnregisterHostBuffer is the only dropper and mmap-borrowed weights never pass through Backend::Free. Values are unaffected (two forwards bit-identical).

## Resolution

11 December 2026: repaired in `7495ebf2cf463822076a600ba4a4f8b64878cd45` on
`row/BACKEND-TENSTORRENT-KEEPQUANT-SHADOW-RETENTION` (PR #3628). The mapping's
refcounted destruction is now the release point: `ReadOnlyFileMapping::~ReadOnlyFileMapping`
calls the new `vt::NotifyHostRangeReleased` seam before `munmap`, and the
Tenstorrent backend drops every keep-quant shadow keyed in the released range
(`DropKeepQuantShadowsInRange`) after draining the mesh command queue, so no
queued op can still read a dying tensor.

Evidence, P150 2026-12-11, red-first: the new case
`kTENSTORRENT keep-quant word shadows die with the borrowed mmap`
(`tests/vt/test_tenstorrent_backend.cpp`) failed 6 assertions with the
`NotifyHostRangeReleased` call dropped, and passed 14/14 with it. Retained
bytes fell 768 B -> 0 for one mapping and 1536 -> 768 -> 0 across two mappings
-- the second mapping no longer doubles the map.

The device-scale Gate 4 of
[`.agents/specs/tenstorrent-keepquant-shadow-retention.md`](../../specs/tenstorrent-keepquant-shadow-retention.md)
(the 3.321 GiB full-forward probe) was not rerun: it needs a 27B checkpoint
that is not on this host. The spec records that gate PENDING with the unit-scale
verification that stands in for it (2 -> 1 -> 0 entries, no doubling, static
refcount reasoning on the release path).
