# SPEC: the int8dot keep-quant out write loop must stop at the core's slice

Row: `BACKEND-TENSTORRENT-KEEPQUANT-OUT-SLICE`. The roadmap carries no row for
this work yet; the local issue lives under `_owed` and this spec owns it (see
`## Owed`). Parent: `BACKEND-TENSTORRENT-KEEPQUANT`.

## Problem (measured 2026-12-09)

`kKeepQuantInt8DotKernelSrc` (`src/vt/tenstorrent/tenstorrent_keepquant.cpp`)
zero-fills its out circular buffer over `mr * tcols` floats, but its out write
loop at `:2084` iterates `g < tcols / 4` for every core. `rowc` (`:1957`) is the
core's real column count, and it is smaller than `tcols` on the last active core
whenever the padded tile width crosses `N`. That core therefore writes the
all-zero pad groups `[rowc/4, tcols/4)` past its own slice.

Measured shape `M=5, K=2048, N=6144`, grid `11x10`, `tcols=56`, last core
`rowc=40` (16 columns of overflow). `Buffer::address()` is the first-bank
address (`tt-metalium/buffer.hpp:173`) and the per-bank extent is
`calculate_bank_size_spread` (`tt_metal/impl/allocator/allocator.cpp:734`), so
`dev_out`'s per-bank extent `0x6000` ends exactly at the committed gate buffer's
per-bank base `76fe80`. The pad writes land at that base for banks 0-4 and zero
face0 rows 0-1 of tiles 0-4: five 64-byte runs at 2048-byte stride, 160 bf16
elements, which `MoeSiluMulKernel` then consumes. A keep-alive ring did not
remove the corruption (it moved), so this is not a recycling defect. The same
loop also races row `r+1` columns 0-15 inside `dev_out`.

## Upstream anchors

No vLLM implementation exists for this kernel: it is the project's own
TT-Metal keep-quant dot, written because tt-metal has no packed-weight matmul.
The reference is the kernel's own documented contract, the 16-byte NOC write
unit (`NOC_DRAM_WRITE_ALIGNMENT_BYTES`, `noc_parameters.h:380`), and the
allocator/buffer address model above.

## Blast radius (shared kernel)

`MatmulBTQuantInt8DotKernel` is a shared TT keep-quant seam, reached by the
dense f32-out arm and every TT keep-quant consumer that routes through
`vt::MatmulBT` when `VT_TT_KEEPQUANT_INT8DOT` is on (the default since the
`tenstorrent-keepquant-int8dot-default` flip), including the Flint dense MLP,
the Qwen3.8-27B decode path and the grouped E=1 fallback shapes. Any consumer
whose `N` is not a multiple of the per-core tile width has the last core's pad
groups. The fix narrows writes to the core's own slice for all of them; it
changes no arithmetic and no valid cell.

## Design

One line in the out write loop:

```cpp
for (uint32_t g = 0; g < (rowc + 3u) / 4u; ++g)
```

The rounding keeps the partial last 4-column group, whose pad floats share the
16-byte sector with the last valid columns, and drops every fully-pad group.
Correct the `:2002-2004` comment, which currently claims the pad floats always
land in the out page's alignment padding: that is false when `rowc % 4 == 0` and
`row0 + tcols > N`.

## Tests

Red-first, at the smallest reproducing shape. A unit-level canary is hard here:
`dev_out` is allocated inside the host dispatch (`ttnn::empty`, page = align4(N)
* 4) and the caller never sees it, so the neighbouring buffer a canary would
protect is chosen by the ttnn allocator, not by the test. The test therefore
drives the same keep-quant dense-MLP shape the corruption was measured at and
asserts what the corruption changes: the layer-0 gate stage sums printed by the
existing `FLINT_TT_W0_DUMP` dump must be identical across repeated forwards.
Pre-fix the corrupted forward reads a different gate sum; post-fix every forward
reads the same correct value.

## Gates

- the Flint keep-quant token gate: 53/60 exact, 0 hard, worst 2.48648
- `test_flint_paged`: 208/208
- the TT keepquant unit tests
- the L0 gate sums from the existing dump: all arms equal
- `scripts/agent-preflight.sh`, `check-agent-record.py`, style/trailers,
  `agent-pr-body.py`

## Evidence

`/tmp/flint-gate-writer-20261209/REPORT.md` and its logs (`exp1_alloc.log`:
allocation table with no live-buffer overlap; `exp3_rowc.log`: all four L0 gate
sums `-14213.871292` with the bound; `exp2_keepalive.log`: keep-alive moves the
poison instead of removing it).

## Measured (2026-12-09, local P150, tt-metal `/tmp/ttmetal-freshen/install`)

- Red-first, buggy bound restored: the four L0 gate sums read `-14213.9`,
  `-14198.1`, `-14198.1`, `-14198.1`; 16 assertions, 13 passed, 3 failed.
- Fixed: all four read `-14213.871292`; 16/16 assertions pass.
- TT keep-quant unit cases (`test_tenstorrent_backend -tc='*eep*uant*'`):
  29 passed, 0 failed, 104 skipped, 749272 assertions.
- `test_flint_paged`: 208/208.
- Flint keep-quant paged token gate: 53/60 exact, 7 near-tie, 0 hard, worst
  gap 2.48648.
- `scripts/agent-preflight.sh`: 3 failed, 6 skipped, the rest ok. Two failures
  are `upstream-inventory` / `test_upstream_inventory` (the shared upstream
  checkouts moved; the same check fails on the shared checkout, independent of
  this branch) and one is `check-windows-portability.py` (the host has no
  dotnet).

## Stop conditions

- `NEEDS_DECISION` if the correct bound needs a semantic change beyond the
  `rowc` grouping.
- `NEEDS_CONTEXT` if no tt-metal environment compiles.

## Owed

- ISSUE-LOCAL-01M9D0DBB68C53X5RKW0WK7S06
