ID: ISSUE-LOCAL-01M8K5E8SE3M2BT5AR70D290Q5
Title: VT_KOLIBRI1_TT_STAGE_DUMP underallocates the download buffer to 2 bytes/element and corrupts the heap on F32 stage buffers
Row: MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-29
Updated: 2026-11-29
Closed: -

## Problem

StageDump (src/vllm/model_executor/models/kolibri1_forward.cpp:1385) allocates n*2 bytes unconditionally, but DBuf::Download copies SizeOf(dtype)*n bytes. On the now-F32 kolibri11 embedding/stage buffers it writes n*4 bytes into an n*2 allocation (heap overflow observed as a double-free abort) and decodes the checksum as bf16 pairs, so F32 stage checksums are garbage. The identical copy in kolibri1_tt_forward.cpp:107 carries the same defect. Fix: size the buffer by vt::SizeOf(t.dtype) and decode per dtype, with a red-first regression test on an F32-shaped dump.

## Resolution

FIXED 2026-11-29: StageDump (CPU arm) moved to vllm scope and the download buffer sized by vt::SizeOf(t.dtype) with a dtype-branched decode; the identical TT-arm copy got the same sizing fix. Red-first: tests/vllm/models/test_kolibri11_stagedump.cpp aborts (exit 134, heap corruption) on the pre-fix body and passes 9/9 on the fix. Evidence: docs/bench-evidence/kolibri11-u3-oracle-20261125/stagedump-f32-fix-redgreen.txt
