ID: ISSUE-LOCAL-01MA9TJT2Q3Z6EYB1GD7V73R9X
Title: QkvSplitKernel commits the bf16 tile slices into f32 q/k/v destination slots
Row: BACKEND-TENSTORRENT
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-20
Updated: 2026-12-20
Closed: 2026-12-20

## Problem

Found during the class-A widening campaign, pre-existing on origin/main d6a5a409d. QkvSplitKernel's device arm (tenstorrent_ops.cpp:2461-2463) slices the bf16 staging shadow of the packed qkv operand and commits the three bf16 slices into the f32 q/k/v destination slots with no widening. EnsureHostBytes (tenstorrent_residency.cpp:1698-1703) writes the shadow's dtype, so the host readback half-writes the n*4 buffers and Backend::Copy delivers stale aligned_alloc heap in the upper half. The focused case kTENSTORRENT kQkvSplit device path matches host within BF16 envelope reads garbage magnitude at d6a5a409d: assertion :1569 CHECK(1.50599e+09 < 0.05) on 2026-12-20 (/tmp/tt-g1-logs/red-10-qkvsplit.log), 2.95935e+09 on the post-campaign head (/tmp/tt-g1-logs/head-qkvsplit.log). The other two kQkvSplit focused cases (BIT-EXACT unequal widths, rank-3 OPT shape) pass at both trees — they take the host fallback arm. The repair is the landed pattern beside the three commits: typecast dq/dk/dv to FLOAT32 when the respective out is f32 (ClampSquareReluKernel tenstorrent_ops.cpp:610, MulScalarKernel :2518-2522). The class-A campaign lane deliberately left this site untouched: its brief recorded QkvSplit as already fixed, which the tree and the device runs falsify.

## Resolution

- 2026-12-20: CLOSED AS FALSIFIED on the rebased content. The red this file
  records was measured on the pre-merge base (d6a5a409d content, where the kRelu
  widening was absent): 1.50599e+09 at :1569 and 2.95935e+09 on that lane's own
  head (/tmp/tt-g1-logs/red-10-qkvsplit.log, head-qkvsplit.log). After the
  campaign rebased onto the kRelu merge, the focused case is GREEN -- the
  failing set of full-backend-rebased.log contains no kQkvSplit entry -- because
  QkvSplitKernel reads the packed qkv slot whose shadow is now f32, so its
  commits are f32 end to end. The kernel's missing widening remains a real
  hazard only for a caller that feeds a bf16 shadow; that boundary is recorded
  in the kAdd issue 01M9GJ9HTN0WWRN8X7S07DAGJ2, and no test reaches the state.
  Per the protocol, an issue the tree falsifies closes with that evidence and is
  not re-specced.
