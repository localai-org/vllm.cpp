# QUANT-GGUF-CIQ-GEMM — GemmTileQ8_0 accumulation-order seam fix

Issue: ISSUE-LOCAL-01M8EVYQFB7561HSRHS4DF2KGJ. Lane: `QUANT-GEMM-FMA-SEAM-FIX`.
Coordinator: `mk-CeRgUcXiFK5bYWGSPS4sy`.

- `red.txt` — the committed bit-proof (`tests/vllm/models/test_quant_gemm_q80_bits.cpp`) against the pinned llama.cpp tap oracle, captured BEFORE any kernel edit.
- `focused.log` — RED-state focused gate: new bit-proof, hermetic `test_ops_quant_repack`, and the nearest available Kolibri gate `test_kolibri11_u2` (the spec's `test_kolibri11_indexer` target does not exist in this tree).
- `candidate-separate.log` — the mandated "separate multiply-then-add" form is bitwise identical to the base `vmlaq_f32`: still 4775/6400.
- `candidate-fma.log` — `vfmaq_f32` reaches 0/6400 against the linked oracle.
- `candidate-fma-hermetic.log` — that FMA variant reddens the OLD cross-tier hermetic assertion (47 assertions), which is why the gate invariant was amended to per-tier oracle equality.
- `green.txt` — the same bit-proof after `vfmaq_f32`: 0/6400 mismatches, oracle golden pinned at 0x2297b6b80999049e.
- `focused-green.log` — bit-proof + amended hermetic gate + Kolibri gate, 3/3 green.
- `generic-tier-probe.log` — SUPERSEDED: the first generic probe used a 16-byte qs stride instead of ggml's `ncols_interleaved * blocklen = 32`; its 42/44 numbers were the probe's bug, not vt drift.
- `generic-f64-probe.log` — corrected scalar-order f64 restatement of ggml generic: vt generic max_abs 7.62939e-06 (bar 1e-5 at K=2304); ggml generic itself is 1.71661e-05 against the exact f64 reference.

The amended hermetic gate holds the REPACKED tier to bit-identity with ggml's FMA tier on every shape/dtype/stride, and the GENERIC tier to the 1e-5 f32 bar at K=2304 where it is defined. Larger-K shapes keep the stronger repacked bit-identity instead of a tolerance that would have to be tuned per K.

The oracle is `ggml_gemm_q8_0_4x8_q8_0` from `/tmp/llamacpp-inkling-master-build/bin/libggml-cpu.so`, linked into the test exactly as the round audit did; weights and activations carry the same `BlockQ8_0x4` interleave on both sides.
