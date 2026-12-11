ID: ISSUE-LOCAL-01M9JY72A9XN6JM9YXR43XFXV9
Title: TT matmul throws on a ROW_MAJOR activation served from the keep-quant shadow
Row: BACKEND-TENSTORRENT-QWEN4-EXP
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-11
Updated: 2026-12-11
Closed: 2026-12-11

## Problem

The keep-quant int8-dot arm persists its activation on the slot as a ROW_MAJOR shadow (tenstorrent_keepquant.cpp). A later plain matmul that reads the same live activation is served that shadow, and ttnn::matmul requires TILE operands: at T < 32 it throws 'per_core_M must be greater than 0', at T >= 32 'Inputs to matmul must be tilized'. Measured on the Qwen4-EXP shared expert: MatmulF32D(d, h, w.shared_gate_proj) poisons h, then MatmulF32D(d, h, w.shared_gate) throws. The [H,1] gate weight is TILE; the activation is the ROW_MAJOR operand.

## Resolution

Fixed in this change: TilizeMatmulOperand in tenstorrent_ops.cpp converts a ROW_MAJOR operand to TILE before both kMatmul and kMatmulBT. Value-preserving; only inputs that previously threw change. Gated at T=8 and T=36 by the one-layer Qwen4-EXP forward against the CPU arm (rel_rms 0.0199 and 0.0152).
