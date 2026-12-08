ID: ISSUE-LOCAL-01M9BFFEN1DDDXZ9YRQ5983HA5
Title: VT_TT_RMSNORM_COMPOSED variant 2 reads stale tile padding, making later forwards wrong
Row: -
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-08
Updated: 2026-12-08
Closed: -

## Problem

The composed RmsNorm default row-scale delivery (VT_TT_RMSNORM_COMPOSED=2, tenstorrent_ops.cpp:1047-1053 and :1070-1076) multiplies reshape(norm_f32,[rows,1,d]) by reshape(inv,[rows,1,1]). inv is a TILE [rows,1] tensor, so only column 0 of each tile row is logical, and the multiply reads the whole tile. MEASURED 2026-12-08 on the P150 (logs /tmp/flint-l0q-mech-20261208/, instrumentation.diff): sq/ms/inv/norm_f32/wf32 are BIT-IDENTICAL across forwards and only the broadcast multiply differs. Arm 1 of the process: bcast sum=39.166169 nz=0. Later arms: sum=37.257024 nz=32, 35.889638 nz=48, 15.553510 nz=240 - the [rows,1,1] operand's non-logical bytes are recycled from a previous tenant and the multiply consumes them. The first forward of a process is bit-exact vs CPU; later forwards are wrong (normed rel_rms 5.3e-2..1.6e-1). The Flint TT L0 q sum is 161.180835 on the first arm and 160.496021 on later arms. Variant 3 (ROW_MAJOR inv multiply) is exact every forward (rel_rms=0) with the same chain. Every TT model reaches this op.

## Resolution

-
