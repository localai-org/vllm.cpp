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
| before | 7432 | 0.034 | 3.05 |
| after | 5213 | 0.049 | 4.35 |

The gap to the 0.5 floor is the unpack (5 instructions/element), the
soft-float tail (the core has no FPU: `__mulsf3`/`__addsf3` calls per block),
and IPC ~0.8.

### Ranked bit-exact optimizations

1. **Fused unpack + register accumulators (LANDED).** Removes the `aux8`
   pass and the accumulator spill. Measured -31%.
2. Packed `q8` loads: `q[0]`, `q[32]`, `q[64]`, `q[96]` per lane are 32
   byte-loads per 8 lanes; two `lw` per 8 lanes replace them (~7% of the
   body). The `q4`/`qh` loads cannot widen: the 210-byte block stride leaves
   them 2-byte aligned.
3. Hoist the scale loads by unrolling 16 lanes: `sbase` is constant for 16
   consecutive `l`, so 4 of the 8 `lw`/`lb` per 8-lane group fold (~2%).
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
