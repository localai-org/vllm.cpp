ID: ISSUE-LOCAL-01MA9TJT2Q3Z6EYB1GD7V73R9X
Title: QkvSplitKernel commits the bf16 tile slices into f32 q/k/v destination slots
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

Found during the class-A widening campaign, pre-existing on origin/main d6a5a409d. QkvSplitKernel's device arm (tenstorrent_ops.cpp:2461-2463) slices the bf16 staging shadow of the packed qkv operand and commits the three bf16 slices into the f32 q/k/v destination slots with no widening. EnsureHostBytes (tenstorrent_residency.cpp:1698-1703) writes the shadow's dtype, so the host readback half-writes the n*4 buffers and Backend::Copy delivers stale aligned_alloc heap in the upper half. The focused case kTENSTORRENT kQkvSplit device path matches host within BF16 envelope reads garbage magnitude at d6a5a409d: assertion :1569 CHECK(1.50599e+09 < 0.05) on 2026-12-20 (/tmp/tt-g1-logs/red-10-qkvsplit.log), 2.95935e+09 on the post-campaign head (/tmp/tt-g1-logs/head-qkvsplit.log). The other two kQkvSplit focused cases (BIT-EXACT unequal widths, rank-3 OPT shape) pass at both trees — they take the host fallback arm. The repair is the landed pattern beside the three commits: typecast dq/dk/dv to FLOAT32 when the respective out is f32 (ClampSquareReluKernel tenstorrent_ops.cpp:610, MulScalarKernel :2518-2522). The class-A campaign lane deliberately left this site untouched: its brief recorded QkvSplit as already fixed, which the tree and the device runs falsify.

## Resolution

-
