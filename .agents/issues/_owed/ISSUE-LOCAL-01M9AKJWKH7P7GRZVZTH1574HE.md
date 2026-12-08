ID: ISSUE-LOCAL-01M9AKJWKH7P7GRZVZTH1574HE
Title: Route the Flint keep-quant routed-expert loop through the grouped GEMM
Row: -
State: CLOSED
Kind: performance
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-08
Updated: 2026-12-08
Closed: 2026-12-08

## Problem

Measured 2026-12-08 on origin/main 39786ce9b (thalia aarch64, 16t, bench zone, idle-gated; baseline reproduced on the A/B binary): serving step 131.23 ms = 7.62 tok/s, and the MoE routed-expert loop is the dominant phase at 54.516 ms (41.5%). The loop scans 256 experts serially (src/vllm/model_executor/models/flint.cpp:1027) and issues three separate FlintLinearMatmul calls per non-empty expert (:1043-1053), each of which re-quantizes the activation and fans the threadpool out over 512-2048 weight rows (src/vt/cpu/cpu_quant_gemm.cpp:172-181,197): 18 serialized fan-outs per layer, ~792 per step. The CPU grouped keep-quant GEMM (MatmulBTQuantGrouped, cpu_quant_gemm.cpp:239) already exists and is documented byte-identical to the per-expert path, so the fan-outs can collapse onto it without a numeric change. Scope and design: .agents/specs/flint-kq-routed-grouped.md.

## Resolution

2026-12-08: fixed on row/FLINT-KQ-ROUTED-GROUPED (spec .agents/specs/flint-kq-routed-grouped.md). The routed tier loads as one contiguous keep-quant tower per projection and the decode step runs one grouped GEMM per projection through vt::MatmulBTQuantGrouped, whose CPU provider now covers the whole group with one parallel region. Interleaved same-binary A/B, 3 reps per arm, 16t, bench zone, idle-gated: routed 55.07 -> 21.46 ms, step 131.27 -> 96.16 ms, 7.41 -> 10.05 tok/s. The keep-quant token gate is unchanged (53/60, 0 hard, worst 2.48648), and a decode-shaped forward through ModelRegistry::Forward is bit-identical to the per-expert path on the same weights (test_flint_gguf).
