ID: ISSUE-LOCAL-01M9D0DBB68C53X5RKW0WK7S06
Title: The int8dot out write loop ignores rowc and writes pad groups past the core slice into the next buffer
Row: -
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-09
Updated: 2026-12-09
Closed: -

## Problem

kKeepQuantInt8DotKernelSrc zero-fills its out CB over mr * tcols floats but the out write loop (src/vt/tenstorrent/tenstorrent_keepquant.cpp:2084) iterates every group up to tcols / 4 and ignores rowc (:1957), the core's real column count. The last active core therefore writes the all-zero pad groups [rowc/4, tcols/4) past its own slice. Measured shape M=5, K=2048, N=6144, grid 11x10, tcols=56, rowc=40 (overflow 16 B): dev_out's per-bank extent 0x6000 ends exactly at the committed gate buffer base 76fe80 (address() is the first-bank address, buffer.hpp:173; per-bank size from calculate_bank_size_spread, allocator.cpp:734), so the pad writes land at the gate's per-bank base for banks 0-4, zeroing face0 rows 0-1 of tiles 0-4: five 64-byte runs at 2048-byte stride, 160 bf16 elements, which MoeSiluMulKernel then consumes. A keep-alive ring did not remove it (moved, not removed), so it is not a recycling issue. The same loop also races row r+1 columns 0-15 inside dev_out. Fix: for (uint32_t g = 0; g < (rowc + 3u) / 4u; ++g) and correct the misleading :2002-2004 comment.

## Resolution

-
