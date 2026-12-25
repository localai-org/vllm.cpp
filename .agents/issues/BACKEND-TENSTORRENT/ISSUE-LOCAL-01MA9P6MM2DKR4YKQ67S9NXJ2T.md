ID: ISSUE-LOCAL-01MA9P6MM2DKR4YKQ67S9NXJ2T
Title: ASan heap-buffer-overflow in LoadElemF32 via NhdToTtnnLayoutPrefix aborts the sanitized full device suite
Row: BACKEND-TENSTORRENT
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-20
Updated: 2026-12-25
Closed: 2026-12-25

## Problem

Under address,undefined the FULL test_tenstorrent_backend aborts: READ of size 2, one byte past an 8192-byte heap buffer. Chain: LoadElemF32 (tenstorrent_residency.cpp:312) <- NhdToTtnnLayoutPrefix (tenstorrent_paged.cpp:121) <- WarmPagedKvShadow (tenstorrent_paged.cpp:2269), reached from 'kTENSTORRENT batched decode RAC is capture-safe (num_slots=2)' (tests/vt/test_tenstorrent_backend.cpp:2692, alloc at :2662). Pre-existing: both files byte-unchanged in a47d5dd1b..c5bad05db (reviewer finding 5, 2026-12-20). This is why the sanitized full suite cannot run end-to-end; the non-sanitized run stands as the gate record.

## Resolution

2026-12-25 (row/BACKEND-TENSTORRENT-asan-readfix, base 58b2fe166): FIXED — the
overflow was a test-side caller-contract violation, and the sanitized full
suite now runs end-to-end clean.

Root cause. `WarmPagedKvShadow` documents and implements the production driver
contract: its two pointers are the dim-1 unbind(1) slices of ONE combined
`[nb,2,bs,nkv,d]` store (qwen3.cpp:851 / qwen3_5.cpp:13121 pass `base` and
`base+half`; the view carries block stride `2*bs*nkv*d`,
tenstorrent_paged.cpp:2253). The two capture-safe cases in
tests/vt/test_tenstorrent_backend.cpp handed it instead two STANDALONE dense
caches of `nb*bs*nkv*d` bf16 elements each (8192 B). Under the hook's
geometry block 1 begins at element 4096 = byte offset 8192 of an 8192-byte
buffer, so `NhdToTtnnLayoutPrefix`'s first block-1 element read
(`LoadElemF32` bf16 path, READ of size 2) landed exactly one byte past the
region. src/ was never wrong: the read is exactly the described view.

Why it survived until ASan. Before the stride fix the hook fabricated dense
strides (block stride `bs*nkv*d`), which read the NEIGHBOUR slab — the
slab-confusion bug tenstorrent_paged.cpp:2234-2243 records — invisibly,
because the cases seeded both caches with the same pattern. The stride fix
turned the unfaithful test geometry into an out-of-bounds read. The cases'
probes only check RAC-written positions, so the poisoned initial shadow
content never failed an assertion in non-sanitized runs (the run-to-run flake
this issue names); under ASan the abort is deterministic.

Fix (tests-only; src byte-untouched; in-bounds reads unchanged). Both cases
allocate one combined store (`2*cache_elems`) and pass `base`/`base+slice` to
the hook, and hand RAC/PA the same KvSlice strided views the driver hands
them (every kernel path is stride-driven; the warm hook primes the shadows at
exactly those base pointers). Reshaping the hook's buffers to satisfy a view
it never described was rejected — that hides the mismatch instead of fixing
the caller's premise.

Evidence (this tree, tt-metal freshen-20261218 pin, P150 via gpu.lock ritual):
- Red: /tmp/tt-asan-logs/red-asan.log — exit 134, heap-buffer-overflow READ
  of size 2, 0 bytes after the 8192-byte region allocated at
  test:2663 (`be.Alloc`), stack LoadElemF32:360 <- NhdToTtnnLayoutPrefix:121
  <- EnsurePagedKvTtnn:508 <- WarmPagedKvShadow:2259/2269 <- test:2693.
- Green (focused): /tmp/tt-asan-logs/green-asan.log — exit 0, no ASan report,
  token-exact K 128/128 V 128/128.
- Sanitized FULL (the payoff this issue gates): full-san-asan.log — doctest
  `test cases: 146 | 146 passed | 0 failed | 0 skipped`, `assertions: 821760 |
  821760 passed | 0 failed`, `Status: SUCCESS!`, ZERO AddressSanitizer reports
  end-to-end. The lane is usable.
- Non-sanitized on the same tree: FULL `146 | 145 passed | 1 failed` — the one
  failure is the TT-PA-SMALL-WINDOW RAC-seeded sweep, the standing
  run-to-run intermittent this record's addendum already dispositioned; both
  fixed cases pass. Canaries unchanged: w1 55|55, w2 188|188, w3 48|48,
  nemochonk 238|238, registry 1299|1299.
