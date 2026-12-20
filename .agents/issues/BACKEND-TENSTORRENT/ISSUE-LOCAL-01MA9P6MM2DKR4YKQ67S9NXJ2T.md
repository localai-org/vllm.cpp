ID: ISSUE-LOCAL-01MA9P6MM2DKR4YKQ67S9NXJ2T
Title: ASan heap-buffer-overflow in LoadElemF32 via NhdToTtnnLayoutPrefix aborts the sanitized full device suite
Row: BACKEND-TENSTORRENT
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-20
Updated: 2026-12-20
Closed: -

## Problem

Under address,undefined the FULL test_tenstorrent_backend aborts: READ of size 2, one byte past an 8192-byte heap buffer. Chain: LoadElemF32 (tenstorrent_residency.cpp:312) <- NhdToTtnnLayoutPrefix (tenstorrent_paged.cpp:121) <- WarmPagedKvShadow (tenstorrent_paged.cpp:2269), reached from 'kTENSTORRENT batched decode RAC is capture-safe (num_slots=2)' (tests/vt/test_tenstorrent_backend.cpp:2692, alloc at :2662). Pre-existing: both files byte-unchanged in a47d5dd1b..c5bad05db (reviewer finding 5, 2026-12-20). This is why the sanitized full suite cannot run end-to-end; the non-sanitized run stands as the gate record.

## Resolution

-
