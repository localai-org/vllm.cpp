# SPEC: the int8-dot keep-quant scalar dot

Row: `BACKEND-TENSTORRENT-KEEPQUANT-DOT-MICRO` (absent from the roadmap; the
owning row is `BACKEND-TENSTORRENT-KEEPQUANT` and this work is listed under
`## Owed` here). Parent: [tenstorrent-keepquant.md](tenstorrent-keepquant.md).
Shape evidence: the weight-row prefetch spec
(`tenstorrent-keepquant-prefetch.md`, on
`row/BACKEND-TENSTORRENT-KEEPQUANT-PREFETCH`, falsified) and the Qwen4
decode-step attribution recorded in the Qwen4 row branch's spec (§Outcome).

## Problem (measured 2026-12-12/13, P150)

The Qwen4 decode step (2479.7 ms wall) attributes 85.0% to the token-bound
scalar quantized dot. The int8-dot kernel runs at **1.34 GMAC/s useful
in-model** and **2.7-3.0 GMAC/s in micro** (Q6_K, M=1, K=2048, N=4096) against
59-72 GMAC/s measured on pure ttnn bf16 GEMMs. The weight-row prefetch
(`BACKEND-TENSTORRENT-KEEPQUANT-PREFETCH`, PR #3629) was bit-exact and
measured 0.8-2.4% on the wide shapes and slower on the HC short dot, so the
weight read is not the wall: the dot is.

The kernel is
`src/vt/tenstorrent/kernels/keepquant_kernel_code.h`, served by
`src/vt/tenstorrent/tenstorrent_keepquant.cpp`
(`kKeepQuantInt8DotKernelSrc`, the `MatmulBTQuantInt8DotKernel` path). It runs
on ONE RISC-V core per Tensix core (the dataflow processor), and the device
has no vector unit and no packed int8 dot instruction: the dot is scalar
RV32 integer code.

## Instruction-mix analysis

Disassembly of the shipped `kq_vec_dot_q6_K_q8_K` compiled for the device
(`riscv-tt-elf-g++ -O2 -mcpu=tt-bh`, the ttnn JIT flags) shows the per-element
dot loop:

```
lb  q8; lb a; mul; sext.h; mul scale; lw aux32[l]; add; sw aux32[l]; ...
```

The eight `aux32` lane accumulators live in a stack array, so every MAC does
one load and one store of its accumulator and the eight lanes are cycled
through registers by a rolled loop. A first pass (`aux8[256]`) also
materializes all 256 unpacked weights to the stack and reads them back. Both
the `aux8` pass and the accumulator spill are pure overhead: no arithmetic
depends on them.

## Scope

Bit-exact micro-optimization of the scalar dot only. No summation-order
change, no kernel restructure (no K split, no second RISC core, no grid
change): those are named as separate hypotheses in the ranked list and would
each need their own red-first item.

## Design

Fuse the `aux8` unpack into the dot pass and hold the eight lane
accumulators in named registers, with the lane loop unrolled so the
accumulator index is a compile-time constant. The int32 accumulation is
exact (`int16` product truncation is exact by upstream design and each lane
stays under 2^24), so reordering the int32 adds cannot change a bit; the f32
tail (`d * aux32[l]`, `sums[l]`, the ascending lane sum) is untouched.

## Risks

- Code size: full unrolling grows the kernel. The device has a small
  instruction cache; a size regression that costs more than it gains is
  measured, not assumed.
- The compiler may not promote the accumulator array to registers. The
  disassembly of the built kernel is the evidence, not the source.

## Tests (red-first)

1. A dot micro benchmark (M=1, `(K, N)` = the HC short-dot shape and the
   K=2048 shapes), printing ms/call, GMAC/s, and an FNV-1a checksum of the
   output, so the A/B asserts bit-exactness across binaries.
2. The int8-dot sweep in `tests/vt/test_tenstorrent_backend.cpp` (the
   bit-exact CPU comparison across the registered encodings) stays green and
   bit-identical.

## Gates

- >= 5% on the target shape (K=2048, N=4096), 3 interleaved reps; otherwise
  NO-GO with the measured ceiling.
- Mutation: disable the change in a scratch copy; the gain must disappear and
  the checksum must not move.
- TT keep-quant suites, Qwen4 W0-W6, CPU consumers.
- Build against `/tmp/ttmetal-freshen/install`; one device lane under
  `flock -x "$HOME/gpu.lock"`, `tt-smi -r`, the shm cleanup, source-root CWD,
  `taskset --cpu-list 32-63`, `TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen/wt`.
- `scripts/agent-preflight.sh` (only the host dotnet failure),
  `check-agent-record.py`, commit style and trailers, `agent-pr-body.py`.

## Stop conditions

- `NEEDS_DECISION` if the only real lever changes the summation order or
  needs a kernel restructure (K split, a second RISC core, a new grid).
- `NEEDS_CONTEXT` if the build or the device cannot run.

## Owed

- `ISSUE-LOCAL-01M9Q16BG6B2EG1JKX7TAWSRJ5` — the dot's issue, at
  `.agents/issues/BACKEND-TENSTORRENT-KEEPQUANT-DOT-MICRO/`. The row is not in
  the roadmap, so this spec owns the record.

## Outcome (2026-12-13, P150)

**LANDED: the fused dot is bit-exact and measures -31.2% on the target shape
(+45% GMAC/s), above the 5% gate.**

### Instruction-mix analysis

Device ELF (BRISC, `riscv-tt-elf-g++ -O2 -mcpu=tt-bh`, the ttnn JIT flags;
AICLK 800 MHz read from `tt-smi -s`, `AICLK=0x320`). `kq_vec_dot_q6_K_q8_K`
before: 0x330 bytes, 204 instructions. The per-element dot loop was 12
instructions and included `lw aux32[l]` and `sw aux32[l]`: every MAC paid a
load and a store of its lane accumulator, and a separate 256-element pass
materialized `aux8[]` to the stack. After: 0x860 bytes, 536 instructions,
64 `mul` in the unrolled lane body, 0 `sext.h`, no `aux8`, no per-MAC
accumulator spill. The unrolled lane body is 365 instructions for 32 MACs
(11.4 instructions/MAC).

Theoretical: a MAC needs two 32-bit multiplies (`q*v`, then `*scale`) on a
scalar RV32 core with no vector unit and no packed int8 dot, so the floor is
2 cycles/MAC (0.5 MAC/cycle/core) before the unpack. Measured per core
(110 cores, 37.3 weight rows each, 296 blocks per call):

| | cycles/block | MAC/cycle/core | device GMAC/s |
|---|---|---|---|
| before | 7577 | 0.034 | 2.99 |
| after | 5213 | 0.049 | 4.35 |

The gap to the 0.5 floor is the unpack (5 instructions/element), the
soft-float tail (the core has no FPU: `__mulsf3`/`__addsf3` calls per block),
and IPC ~0.8.

### Ranked bit-exact optimizations

1. **Fused unpack + register accumulators (LANDED).** Removes the `aux8`
   pass and the accumulator spill. Measured -31%.
2. **Packed `q8` loads (MEASURED, NOT LANDED).** `q[0]`, `q[32]`, `q[64]`,
   `q[96]` per lane are 32 byte-loads per 8 lanes. One aligned `lw` per four
   lanes replaces them, but every byte then needs `srli` + `sext.b` to recover
   the signed value, so the 8-lane group trades 32 `lb` for 8 `lw` + 64 ALU
   instructions. Measured against the landed hoist: -1.1% with an asm-opaque
   load, +0.6% with `__builtin_assume_aligned` (the compiler folds the word
   back into byte loads otherwise), i.e. within session noise. The `q4`/`qh`
   loads cannot widen: the 210-byte block stride leaves them 2-byte aligned.
3. **Hoist the scale loads (LANDED).** `sbase` is constant across each
   eight-lane group, so the four scale bytes load once per group instead of
   once per lane. Measured -5.45%.
4. **Second RISC core / K split / grid change (NOT implemented).** The
   Tensix core has five RISC processors and the kernel uses one. Sharing the
   N range across them is bit-exact but needs a kernel restructure
   (multiple kernels, CB coordination); a K split changes the summation
   order and is rejected as such. This is the largest remaining lever and
   the next hypothesis.

### A/B (3 interleaved reps per binary, 50 calls per rep, same binary, the
header content is the only difference)

Q6_K, M=1. ms/call, median of 3:

| K | N | before | after | delta | GMAC/s |
|---|---|---|---|---|---|
| 2048 | 4096 | 2.8033 | 1.9293 | **-31.2%** | 3.05 -> 4.35 |
| 2048 | 2048 | 1.6071 | 1.1683 | -27.3% | 2.61 -> 3.59 |
| 256 | 4096 | 0.4006 | 0.2920 | -27.1% | 2.62 -> 3.60 |
| 256 | 256 | 0.1186 | 0.1079 | -9.0% | 0.555 -> 0.608 |

### Bit-exactness and the mutation

The bench prints an FNV-1a checksum of the output. Every A and B run agrees
at every shape: `18232310463427528159` (2048/4096), `14393400252402523721`
(2048/2048), `1323775576535217027` (256/4096), `17483341606387527231`
(256/256). The mutation is the A arm itself: with the change disabled (the
pre-change header, same binary) the gain disappears and the checksums do not
move. A host-side equivalence harness also compared the new function against
the verbatim pre-change body over 20,000 random block sets: bit-identical
f32 results.

### Regression suites

- `test_tenstorrent_backend -tc="*kMatmulBTQuant*"`: 15/16, 21912/21942
  assertions. The one failure is the pre-existing grouped-envelope case
  (`test_tenstorrent_backend.cpp:10927/10932`, 30 assertions), identical on
  the pre-change header.
- `test_qwen4_exp_hc_device` 11/11, `test_qwen4_exp_matmul_bt_dtype` 3/3,
  `test_qwen4_exp_gguf_weights` 19/19, `test_qwen4_exp_scaffold` 12/12,
  `test_qwen4_exp_layer_loop` 14/14, `test_qwen4_exp_runner` 5/5.
- `test_qwen4_exp_gguf_load_plan` 9/10: the IQ4_NL stacked-expert residency
  expectation fails. It is unrelated to this change: no host target
  compiles the changed header (the host build reports "no work to do" when
  it changes), and the failure is in the GGUF routing policy.
- `test_gguf_keep_quant` (CPU): 63/63 cases, 12205 assertions.

## Outcome 2 (2026-12-13, P150): scale-load hoist landed, packed q8 loads measured

**LANDED: hoisting the four scale bytes to one load per eight-lane group is
bit-exact and measures -5.45% on the target shape (4.35 -> 4.60 GMAC/s),
above the 5% gate. Packed q8 loads are measured and NOT landed: they do not
reproduce a gain over the hoist and grow the instruction mix.**

### Instruction mix

Device ELF (BRISC, the ttnn JIT flags: `-O2 -mcpu=tt-bh
-fno-tree-loop-distribute-patterns`, `-ffast-math -fno-finite-math-only
-fsigned-zeros -fno-associative-math`). `kq_vec_dot_q6_K_q8_K`:

| variant | instructions | `mul` | `lb` | `lbu` | `lw` |
|---|---|---|---|---|---|
| pre-change (fused) | 541 | 64 | 64 | 30 | 26 |
| hoist (landed) | 488 | 64 | 36 | 30 | 24 |
| packed 4-lane + hoist | 366 | 32 | 4 | 18 | 33 |

The hoist removes 28 `lb` (the 24 redundant scale loads per eight-lane group
plus address arithmetic) with no other change. The packed form has one
runtime `h` loop over two four-lane halves, so its static count covers half
the body; per eight lanes it pays 8 `lw` + 64 shift/`sext.b` against 32 `lb`.
Stack stores stay at ~40 in both forms (no spill regression).

### A/B (3 interleaved reps per binary, 50 calls per rep, same binary, the header content is the only difference)

Q6_K, M=1. ms/call, median of 3 (the per-rep medians agreed to 1e-4):

| K | N | before | after | delta | GMAC/s |
|---|---|---|---|---|---|
| 2048 | 4096 | 1.9285 | 1.8234 | **-5.45%** | 4.35 -> 4.60 |
| 2048 | 2048 | 1.1681 | 1.1153 | -4.52% | 3.59 -> 3.76 |
| 256 | 4096 | 0.2922 | 0.2788 | -4.59% | 3.59 -> 3.76 |
| 256 | 256 | 0.1079 | 0.1065 | -1.24% | 0.608 -> 0.615 |

The packed arm, measured separately against the hoist, gave 1.8032 (-1.1%)
with an asm-opaque word load and 1.8343 (+0.6%) with `assume_aligned`; the
two are the same source except for the load helper, so the spread is the
measurement's resolution at this size, not a lever. The hoist's own numbers
reproduced across four device sessions (1.8234-1.8238).

### Bit-exactness and the mutation

Every A and B run prints the same FNV-1a checksums as the pre-change binary:
`18232310463427528159` (2048/4096), `14393400252402523721` (2048/2048),
`1323775576535217027` (256/4096), `17483341606387527231` (256/256). The
mutation is the A arm itself (the pre-change header in the same binary path):
the gain disappears and the checksums do not move. The host harness compared
the new body against the verbatim pre-change fused body over 30,000 random
block sets (nb=5): bit-identical f32. It also still matches the original
pre-fused reference over 20,000 block sets.

### Regression suites (rebuilt against this header)

- `test_tenstorrent_backend -tc="*kMatmulBTQuant*"`: 15/16, 21912/21942
  assertions. The one failure is the pre-existing grouped-envelope case
  (`test_tenstorrent_backend.cpp:10927/10932`, 30 assertions).
- `test_qwen4_exp_hc_device` 11/11, `test_qwen4_exp_matmul_bt_dtype` 3/3,
  `test_qwen4_exp_gguf_weights` 19/19, `test_qwen4_exp_scaffold` 12/12,
  `test_qwen4_exp_layer_loop` 14/14, `test_qwen4_exp_runner` 5/5.
- `test_qwen4_exp_gguf_load_plan` 9/10: the pre-existing IQ4_NL
  stacked-expert residency expectation fails.
- `test_gguf_keep_quant` (CPU): 63/63 cases, 12205 assertions.

## Outcome 3 (2026-12-13, P150): the grid is the device maximum; the multi-core occupancy lever is NO-GO

**NO-GO: the launch grid is the device maximum (11x10 = 110 compute cores,
measured on the device) and the column split already reaches the
group-granularity lower bound on the critical path at every in-model shape.
Using the idle cores needs a sub-group split, whose measured ceiling on the
target shape is 3.9%, below the 5% gate.**

### The grid (measured, not assumed)

`device.compute_with_storage_grid_size()` returns **11x10 = 110** on this P150
(device query inside the int8-dot launch, 2026-12-13). tt-metal's core
descriptor gives this 2x-harvested part 12 logical Tensix worker columns x 10
rows and reserves one column (10 cores) for the Tensix dispatch core
(`tt_metal/core_descriptors/blackhole_140_arch.yaml`), so 11x10 is the maximum a
program may launch on. Moving dispatch to the ETH cores is refused on Blackhole
without the fabric tensix MUX (`ttnn::create_cluster_aware_dispatch_config`:
ETH dispatch needs a ROW axis, and Blackhole without the MUX resolves COL,
`ttnn/api/ttnn/device.hpp:20-27`). Slow dispatch would expose the full 12x10
grid, but it is not a ttnn path. 110 is therefore the maximum usable compute
grid.

### Grid formula and per-core work

Host (`tenstorrent_keepquant.cpp:2728-2735`):

```
grid_cores      = grid.x * grid.y          # 110
groups_total    = ceil(N / 4)
groups_per_core = ceil(groups_total / grid_cores)
tcols           = 4 * groups_per_core      # columns assigned per core
```

Kernel (`tenstorrent_keepquant.cpp:1953-1967`): `c = y*grid_x + x`,
`row0 = c*tcols`, `rowc = min(tcols, N - row0)`. Each core then runs `rowc`
output columns, each with `nb = K/256` blocks (Q6_K), inside the m-tile loop.

### Occupancy and imbalance (M=1, Q6_K)

| K | N | groups | groups/core | tcols | cores used | idle | max cols/core | min nonzero | nb |
|---|---|---|---|---|---|---|---|---|---|
| 2048 | 4096 | 1024 | 10 | 40 | 103 | 7 | 40 | 16 | 8 |
| 2048 | 2048 | 512 | 5 | 20 | 103 | 7 | 20 | 8 | 8 |
| 256 | 4096 | 1024 | 10 | 40 | 103 | 7 | 40 | 16 | 1 |
| 256 | 256 | 64 | 1 | 4 | 64 | 46 | 4 | 4 | 1 |

Occupancy is 103/110 = 93.6% at the wide shapes and 64/110 = 58.2% at the HC
shape. The idle cores cannot shorten the critical path, though:
`max cols/core = 4*ceil(groups_total/110)` is the lower bound for any split
whose atomic write unit is a 4-column group. 1024 groups over 110 cores cannot
put more than 10 groups on one core, and the balanced 34x10 + 76x9 split still
peaks at 10 groups. Rebalancing at group granularity changes the minimum, never
the maximum.

The MoE expert shapes follow the same formula. At the Qwen4
`moe_intermediate_size` of 640 (N=640) it gives 160 groups, 2 groups per core,
tcols=8, 80 cores used and 8 columns on the busiest core.

### Why sub-group splitting is the only way to use the idle cores, and its ceiling

The 16-B DRAM write unit (`NOC_DRAM_WRITE_ALIGNMENT_BYTES`) gives each 4-column
group exactly one writer. Two cores writing halves of one sector would race,
the leg36 scattered-cell signature. A sub-group split therefore needs either a
padded `[M, 4N]` out plus a strided gather, or redundant boundary groups, and
the redundant form gains nothing: a 38-column range still covers 10 whole
groups = 40 columns.

Measured ceiling: at K=2048 the same 103 cores run N=4096 (40 columns,
1.82379 ms median) and N=2048 (20 columns, 1.11599 ms median). The marginal
cost is (1.82379 - 1.11599)/160 = 0.00442 ms per block-dot, and the fixed
per-core cost is 0.408 ms. The best possible sub-group split is
ceil(4096/110) = 38 columns, which saves 2 columns x 8 blocks = 16 block-dots =
0.071 ms = **3.9%** of 1.82379 ms, below the 5% gate. The K=256 pair gives
0.0048 ms per block-dot, the same slope.

### Mutation

No production change, so there is no mutation. This outcome is a measurement
and an arithmetic bound, not a landed lever.

### Bit-exactness

The benchmark prints the recorded checksums unchanged:
`18232310463427528159` (2048/4096), `14393400252402523721` (2048/2048),
`1323775576535217027` (256/4096), `17483341606387527231` (256/256).

### Regression suites (tree unchanged at 982b6d377, rebuilt)

- `test_tenstorrent_backend -tc="*kMatmulBTQuant*"`: 15/16, 21912/21942
  assertions. The one failure is the pre-existing grouped-envelope case
  (`test_tenstorrent_backend.cpp:10932`).
- `test_qwen4_exp_hc_device` 11/11, `test_qwen4_exp_matmul_bt_dtype` 3/3,
  `test_qwen4_exp_gguf_weights` 19/19, `test_qwen4_exp_scaffold` 12/12,
  `test_qwen4_exp_layer_loop` 14/14, `test_qwen4_exp_runner` 5/5.
- `test_qwen4_exp_gguf_load_plan` 9/10: the pre-existing IQ4_NL stacked-expert
  residency expectation.
- `test_gguf_keep_quant` (CPU): 63/63 cases, 12205 assertions.

### Ranked list update

Item 4 (second RISC core / K split / grid change) narrows: the **grid change is
measured NO-GO**. What remains is the second RISC core (a kernel restructure)
and the K split (a summation-order change, rejected unless a developer decides
otherwise).
