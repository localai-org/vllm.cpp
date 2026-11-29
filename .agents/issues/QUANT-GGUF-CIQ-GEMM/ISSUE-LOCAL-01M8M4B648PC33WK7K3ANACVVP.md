ID: ISSUE-LOCAL-01M8M4B648PC33WK7K3ANACVVP
Title: Q4_K/Q6_K repack matmul arms absent from QuantRepackMatmul; QuantizeRowQ8_K contract=off bytes diverge from oracle
Row: QUANT-GGUF-CIQ-GEMM
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-29
Updated: 2026-11-29
Closed: -

## Problem

The serving oracle (llama.cpp 5f4d22289, NEON+i8mm host) computes every Q4_K and Q6_K matmul with ne[1]%8==0 through REPACKED kernels: rows<=3 -> ggml_gemv_q4_K_8x8_q8_K / ggml_gemv_q6_K_8x8_q8_K, rows>3 -> the i8mm ggml_gemm arm (repack.cpp:5011-5017/:5052-5059). The shared seam vt::cpu::QuantRepackMatmul is Q8_0-only, so every consumer (e.g. kolibri11-u3) must transcribe kernels model-locally; the kolibri lane's comparator (docs/bench-evidence/kolibri11-u3-oracle-20261125/repack-gemv-comparator-20261129.txt) proves repack-vs-oracle max=0 bit-exact while our vec_dot path differs up to 3.5e-3 relRMS on blk.4.attn_output. Separately, the oracle binary compiles quantize_row_q8_K_ref under -ffp-contract=fast so nearest_int's magic add fuses into one vfma; our contract=off build differs at 1-ULP ties (measured 396/7008 activation bytes on a live row, 0/7008 random). Evidence: /tmp/kolibri11-u3/PROCESS.md (2026-11-29 entries), tap tree /tmp/llamacpp-kolibri11-tap at 5f4d22289.

## Resolution

-
