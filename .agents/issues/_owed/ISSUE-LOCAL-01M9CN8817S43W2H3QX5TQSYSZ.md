ID: ISSUE-LOCAL-01M9CN8817S43W2H3QX5TQSYSZ
Title: Flint CPU decode recomputes RoPE pow/cos/sin per head per token per layer
Row: -
State: OPEN
Kind: performance
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-09
Updated: 2026-12-09
Closed: -

## Problem

Measured 2026-12-09 on the 32t NUMA-spread Flint Q4_K_M decode run (logs /tmp/flint-norm-split-20261209/): attention is 33.62 ms/step and norm+RoPE+cache is 25.0% of it. Inside that bucket a sliding layer costs 0.2208 ms against 0.0460 for a full layer (4.8x); RoPE q 0.1551 + RoPE k 0.0192 is 99.5% of the delta. Mechanism: vt::RopeNeox -> RopeRotateHead (src/vt/cpu/cpu_ops.cpp:1474-1488) recomputes std::pow(base,-2i/rot) + cos + sin in double per pair per head per token per layer (theta 10000, rot 128), and a t=1 decode step runs it serially (ParallelForRows nr=1 inline): ~2304 transcendental triples at ~76 ns is ~0.174 ms/layer. The in-tree alternative is vt::RopeFromCache + RopeCosSinCache (include/vt/ops.h:3856), whose kernel reproduces RopeNeox bit-for-bit (cpu_ops.cpp RopeCosSinCacheKernel); vLLM computes the table once (rotary_embedding/base.py:160-252).

## Resolution

-
