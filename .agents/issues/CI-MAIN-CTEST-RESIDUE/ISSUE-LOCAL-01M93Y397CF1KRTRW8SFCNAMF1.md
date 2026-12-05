ID: ISSUE-LOCAL-01M93Y397CF1KRTRW8SFCNAMF1
Title: deepseek-v4 keep-quant expert/group slice refuses (and silently mis-decodes) the auto-repacked stacked-expert weights on i8mm arm64
Row: CI-MAIN-CTEST-RESIDUE
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-05
Updated: 2026-12-05
Closed: -

## Problem

Every scheduled arm64-full CI run since Nov 22 reds test_deepseek_v4_gguf_load and test_deepseek_v4_mm_reach (8 sub-cases): on an i8mm host the auto repack lever (vt::cpu::QuantRepackActive() default auto) interleaves the stacked-expert Q8_0 weights into block_q8_0x4 at load, and GemmRowSlice refuses them (deepseek_v4.cpp:631 'requires non-repacked blocks'). Worse, the refusal MASKED a second silent defect: the forward's full-tensor GEMMs consume weights through OwnedTensor::View(), whose ViewOn deliberately drops the LAYOUT markers (qwen3_5_weights.cpp), so a repacked weight decoded as plain q8_0 yields NaN logits with no refusal (the #2031 failure mode).

## Resolution

2026-12-05. Fixed on row/CI-MAIN-CTEST-RESIDUE-deepseek-repack-slice (worktree /tmp/ds4-repack-fix, base ac79c2eeb), option (a) - teach the paths to consume repacked blocks; no option-(b) gate needed:
1. GemmRowSlice accepts a repacked stacked weight when the slice is GROUP-ALIGNED (row_off and N multiples of vt::cpu::kQ8_0xNrowsInterleaved=4): the interleave is size-neutral (block_q8_0x4 == 4*block_q8_0), so a group-aligned slice maps to the same byte offset and stays a valid operand for QuantRepackMatmul via kMatmulBTQuant's b.repacked dispatch; carries wt.repacked; refuses group-crossing slices and device queues loudly. Tiny shapes (mi=olr=32) and the real arch (moe_intermediate %4==0) are always aligned.
2. GemmGroupedExpertsKq accepts repacked with N%4==0 (the CPU grouped provider already carries repacked onto its per-expert slices, cpu_quant_gemm.cpp:260-263).
3. ROOT CAUSE of the NaNs: Gemm / GemmGroupedExpertsKq / GemmIntoKq now carry the repacked/q8_0_aligned markers back onto the View() operand (OwnedTensor::ViewOn drops them by design; qwen3_5.cpp does the same carry for its tower). A repacked weight never exists on a device queue (QuantRepackForDevice, gguf_keep_quant.cpp:97), so the device arms are unaffected.

RED-first evidence: local i8mm aarch64 host reproduced the CI failure verbatim ("keep-quant expert/group slice requires non-repacked blocks" at deepseek_v4.cpp:631) in test_deepseek_v4_gguf_load and test_deepseek_v4_mm_reach (8/20 cases failing) BEFORE the fix. GREEN-after: both tests 100% with the repack lever ON (default) and with VT_CPU_QUANT_REPACK=0; test_deepseek_v4_forward/scaffold/moe + test_ops_quant_dot pass. MUTATIONS (each restored byte-for-byte after): (1) delete the Gemm marker carry -> NaN logits, new CIQ G7 case reds; (2) strip wt.repacked in GemmRowSlice -> mm_reach reds. NEW hermetic case "CIQ G7: the repacked stacked-expert weights serve the forward (arm64 i8mm)" enters at ModelRegistry::Forward and reds under both mutants.
