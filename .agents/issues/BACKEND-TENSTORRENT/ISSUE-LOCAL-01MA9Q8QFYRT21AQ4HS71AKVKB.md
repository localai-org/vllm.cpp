ID: ISSUE-LOCAL-01MA9Q8QFYRT21AQ4HS71AKVKB
Title: SiluAndMulKernel commits the bf16 tile result into an f32 destination slot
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

Pre-existing on origin/main d6a5a409d. SiluAndMulKernel (tenstorrent_ops.cpp:1284) slices the merged [T,2I] operand, runs ttnn::silu + ttnn::multiply in the bf16 staging dtype and commits that bf16 tile into the f32 destination slot. EnsureHostBytes (tenstorrent_residency.cpp:1698-1703) writes n*2 bytes of the n*4 f32 host buffer, so Backend::Copy delivers stale aligned_alloc heap in the upper half; the focused kSiluAndMul case reads garbage above the bf16-pair floor 0.90. Repair with the landed pattern beside the commit: if (out.dtype == DType::kF32) dev_y = ttnn::typecast(dev_y, ttnn::DataType::FLOAT32); (ClampSquareReluKernel ops:610, MulScalarKernel ops:2518-2522).

## Resolution

-
