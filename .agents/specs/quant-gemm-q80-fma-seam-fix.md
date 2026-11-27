# SPEC — `QUANT-GGUF-CIQ-GEMM` seam fix: GemmTileQ8_0 accumulation order must match ggml's gemm (separate multiply, no FMA)

- Owning row: `QUANT-GGUF-CIQ-GEMM`. Issue: ISSUE-LOCAL-01M8EVYQFB7561HSRHS4DF2KGJ.
- Worktree `/tmp/quant-gemm-fma`, branch `row/QUANT-GGUF-CIQ-GEMM-gemm-q80-fma`, base `ee9c3de77`.
- Kind: shared-seam kernel transcription fix. One PR carries spec + fix + re-proofs of both consumers.

## Trigger / problem

Bit-proof of `vt::cpu::QuantRepackMatmul` (`src/vt/cpu/cpu_quant_repack_arm.cpp:185`, transcribed from `ggml_gemm_q8_0_4x8_q8_0`) against the pinned ggml reference FAILED: 4,656 of 6,400 outputs differ bit-for-bit across 100 randomized cases ([4,2304] activations × [16,2304] Q8_0 weights, same `QuantRepackWeight`/`BlockQ8_0x4` interleave both sides; example 3144487.75 vs 3144492.5, rel 1.5e-6; large-magnitude rows included). Root cause, isolated by diff against the pinned ggml ARM source (`/tmp/llamacpp-inkling-master/ggml/src/ggml-cpu/arch/arm/repack.cpp:5780`): ggml's NEON+i8mm gemm accumulates with the FUSED `vfmaq_f32` (one rounding), while `GemmTileQ8_0` used the NON-FUSED `vmlaq_f32` (product rounded, then added — two roundings). The mirror direction is vt -> FMA. The original prose of this spec had the two sides inverted; it is corrected here from the pinned source and the linked-oracle byte-compare.

Consequence downstream: wherever the f32 dot lands near an F16 rounding boundary, the one-ULP-of-f32 difference flips the F16 rounding of the cached K/V — measured as a uniform ~1e-3 K residual across all ten positions by the Inkling-2-Mini W1 lane (validated three-way: attention ULP on identical bytes; evidence `/tmp/inkling2-w1/docs/bench-evidence/new-candidate-inkling2-w1-20261125/` and the Kolibri lane's `/tmp/kolibri11-u3/docs/bench-evidence/kolibri11-u3-oracle-20261125/`). The seam is shared: kolibri1's proven parity and inkling2's W1 both route projections through `MatmulBTQuant`/`GemmTileQ8_0`, so the fix requires re-proving both consumers. Developer approved the seam-fix unit 2026-11-27.

## Upstream anchors (oracle)

- `ggml_gemm_q8_0_4x8_q8_0` from the pinned llama.cpp tap build (`/tmp/llamacpp-inkling-master-build`, inkling oracle; and the Kolibri tap build `/tmp/llamacpp-kolibri11-32891-build` at PR #32891 head — both compile the same ggml-cpu gemm; read the function from source and link it for byte-compare, as the round audit did).
- The dispatch condition (`ggml/src/ggml-cpu/repack.cpp:5119-5123`): NEON+i8mm present, `ne[1] % 4 == 0`, GGML_TYPE_Q8_0 weights, F32 activations.

## Scope

IN: `GemmTileQ8_0` in `src/vt/cpu/cpu_quant_repack_arm.cpp` — replace `vmlaq_f32(acc, int_to_float, b_d*a_d)` with ggml's fused `vfmaq_f32(acc, int_to_float, b_d*a_d)`, matching ggml's exact per-block order. Unit tests: the existing bit-proof harness promoted to a committed test (randomized + edge rows, byte-compare vs the linked reference, golden bits pinned). Consumer re-proofs: Kolibri-1.1 layer-4 K ULP proof re-run (`/tmp/kolibri11-u3` harness or its committed fixture), Inkling W1 per-op table re-run at the failing position. OUT: other GemmTile types (audit them for the same FMA pattern and record; fix only Q8_0 in this unit), the Kolibri-1.1 U3 lane's live-forward work, the Inkling W2 Tenstorrent arm, any dtype change.

## Design decisions

- The fix mirrors ggml's accumulation order exactly — this is the same parity discipline as every kernel in the two port waves (Q8_0, NVFP4, BF16, Q5_K/Q8_K were all bit-proven the same way; the quantized dots and the f32 SIMD reductions each required transcribing ggml's per-op structure).
- The hermetic gate's old "repacked == generic, bit-identical" assertion was a WRONG invariant, not a weak one: ggml's own repack tier (FMA) and generic tier (scalar f32) differ bit-for-bit. It is replaced by per-tier reference equality: repacked output is bit-identical to ggml's FMA gemm; generic output is held to a scalar-order f64 restatement of ggml's generic source (`sumf[m][j] += sumi * dw * da` in source order, floored to f32) at max-abs 1e-5 (measured 7.6e-6 at K=2304). This is strictly stronger: either tier drifting from its own counterpart now fails.
- No env switch: ggml selects the gemm unconditionally for these shapes; vt must match it unconditionally. The nrc==1 generic dot path is out of scope (ggml's own nrc==1 vs nrc>=2 relationship is recorded in the W1 lane's evidence; this unit only fixes the gemm tier).
- Consumers are re-proved, not assumed: Kolibri-1.1 layer-4 K and Inkling il=0 per-op table both re-run against the oracle taps after the fix.

## Tests (TDD)

1. **Red:** promote the existing offline bit-proof harness to `tests/vllm/models/test_quant_gemm_q80_bits.cpp` (or the tree's canonical location for vt::cpu kernel bit-tests): randomized [1..4, 2304] activations × [16, 2304] Q8_0 weights (100 cases minimum, plus large-magnitude and block-boundary rows), byte-compare `QuantRepackMatmul` vs the linked tap-build `ggml_gemm_q8_0_4x8_q8_0`. Currently 4,656/6,400 mismatch → RED. Capture under `docs/bench-evidence/quant-gemm-fma-20261127/red.txt`.
2. **Green:** the FMA→separate fix; the same test must reach 0 mismatches (golden bits pinned).
3. **Consumer re-proofs:** Kolibri-1.1 layer-4 K ULP harness re-run (expect ULP-clean, possibly changed bits vs the previously recorded run — the fixture is the oracle tap, not our old output); Inkling W1 per-op table re-run at the failing position (coordinated with the Inkling W1 lane owner; this lane provides the fixed kernel, the W1 lane re-runs its own table).
4. Hermetic dtype tests for GemmTileQ8_0 stay green.

## Gates / evidence

- Focused: the new bit-proof test + `test_kolibri11_indexer` + the Kolibri layer-4 harness; log to `docs/bench-evidence/quant-gemm-fma-20261127/focused.log`.
- Consumer re-proofs attached: Kolibri layer-4 K table, Inkling per-op table (the W1 lane owner supplies its re-run; reference it by path).
- Full gate: `scripts/agent-preflight.sh --staged`; `python3 scripts/check-agent-record.py --report`.
- Build: `cmake -S . -B /tmp/build-quant-gemm-fma -G Ninja -DCMAKE_BUILD_TYPE=Release -DVLLM_CPP_CUDA=OFF -DVLLM_CPP_TENSTORRENT=OFF`.

## Risks / decisions

- **Both consumers change bits.** Kolibri-1.1's previously recorded ULP-parity runs were made with the FMA variant; after the fix, Kolibri's K bits will differ from those recordings at the 1e-6 level — but the ORACLE comparison is the bar, and the oracle's K is produced by ggml's separate-multiply order, so the fix moves TOWARD the oracle. Re-proof against the oracle taps is mandatory, not optional.
- **Other GemmTile types** may carry the same FMA pattern; audit and record in Owed, fix only Q8_0 here.

## Stop conditions

Stop with NEEDS_DECISION if the fix changes bits in a direction away from the oracle taps, or if a consumer re-proof fails. Stop with NEEDS_CONTEXT if the pinned ggml gemm source has drifted. Do not stop at a correctable test failure. No push anywhere but `mine`; no merge.

## Owed

- DONE: no other `GemmTile` types exist in `cpu_quant_repack_arm.cpp`. The Q4_K/Q6_K/Q5_K tiers live in `cpu_quant_dot_arm.cpp` and use the NON-FUSED `vmlaq_f32`, matching ggml's own non-fused `vmlaq_f32` in those dot paths — no FMA gap found there.
- The Inkling W2 Tenstorrent arm checks whether its kernels carry the same gap.

## Now

ACTIVE — spec written before implementation on `/tmp/quant-gemm-fma`.

## Git integration

One PR carrying spec + fix + re-proofs; push `row/QUANT-GGUF-CIQ-GEMM-gemm-q80-fma` to `mine`; PR against `localai-org/vllm.cpp:main`; the developer merges.
