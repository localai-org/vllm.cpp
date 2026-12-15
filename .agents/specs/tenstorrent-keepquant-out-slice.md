# SPEC: the int8dot keep-quant out write loop must stop at the core's slice

Row: `BACKEND-TENSTORRENT-KEEPQUANT-OUT-SLICE`. The roadmap carries no row for
this work yet; the local issue lives under `_owed` and this spec owns it (see
`## Owed`). Parent: `BACKEND-TENSTORRENT-KEEPQUANT`.
Rebased (2026-12-15) without changing scope onto the stacked target
`81e617d98`, the pushed head of
row/BACKEND-TENSTORRENT-RMSNORM-COMPOSED-STALE (#3623, itself rebased onto
`origin/main` `362df8624`); the original base was `39786ce9b9`. See the rebase
re-verification section.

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

## Rebase re-verification (2026-12-15, P150/thalia, rebased onto `81e617d98`)

The rebase conflicts in exactly one file,
`tests/vllm/models/test_flint_tt_stage2_gate.cpp`, where this row, #3619 and
#3623 all append cases. The resolution is a pure append:
`git diff 81e617d98..HEAD -- tests/vllm/models/test_flint_tt_stage2_gate.cpp`
contains only additions — the 3-include preamble addition plus the out-slice
canary case — and zero deletions, in the deliberate order the stack already
established: the drift-band case, then #3619's permutation case immediately
after it and #3623's composed-RmsNorm case after that, each exactly where
`81e617d98` holds them (so the #3619 record's in-process history keeps its
recorded placement), and this row's out-slice canary LAST, which is also the
position its own W1 record used (end of file). The appended canary region is
byte-identical to its source in `61594856c8`; the stacks' two regions are
byte-identical to `81e617d98`'s. `tenstorrent_keepquant.cpp` rebased clean: the
HEAD blob's sha256
`f45c54a762dd1750c7ee8bd8e1701977e01f76d072b763d8705901602e5e56ae` equals
`61594856c8`'s.

Gates re-run on the rebased tree, build
`/tmp/build-tt-kq-outfix` (`-DVLLM_CPP_TENSTORRENT=ON`,`CMAKE_PREFIX_PATH=/tmp/ttmetal-freshen/install/lib64/cmake;/tmp/ttmetal-freshen/install/share/cmake`),
one lane under `flock -x $HOME/gpu.lock`, `luwen` reset + sleep 15 +
`/dev/shm` cleanup, `TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen/wt`,
source-root CWD, NUMA zone `taskset -c 32-63` (node 1 idle, no zone change
needed), no timeout guards; logs `/tmp/tt-kq-outfix-logs/`:

- Out-slice canary (`test_flint_tt_stage2_gate -tc='*int8dot out write*'`):
  PASS 16/16, all four L0 gate sums identical (displayed -14213.9, within the
  0.5 band of the recorded -14213.871292).
- Drift-band case: PASS 11/11; host rel_rms 2.159e-1 / max_abs 3.171e+1 (the
  #3623 rebase record unchanged), device 3.271e-2 / max_abs 6.709e+0.
- #3619 permutation case, default orders `a,b,c,d` in one process: PASS
  38/38; every value finite, every chain token recorded, NO chain flip. The
  in-suite order dependence this row's class owned is gone: every device arm
  reads the SAME rel_rms 3.271e-2 whatever its in-process predecessor
  (`04-perm-def.log`). Per-order: a PASS 10/10 (D 3.271e-2), b PASS 14/14
  (H 2.159e-1, then D 3.271e-2), c PASS 14/14 (D 3.271e-2, then D 3.271e-2).
  The #3619 (#`d9ec559eb`) finding recorded fresh 2.540e-2, host-then-device
  2.200e-1 and device-then-device 5.050e-1, and #3623's rebase record carried
  c's second arm at 1.855e-1; those records measured trees without this fix,
  and the permutation case fences no band (order-independent invariants only),
  so the collapse this fix produces — the device-then-device distance falling
  to the fresh-process 3.271e-2 — is recorded here, under this row, not
  re-banded or adjudicated against #3619's record.
- #3623 composed-RmsNorm case: PASS 406/406; `captured norm calls: first=197
  second=197`, oracle failures 0, repeat mismatches 0.
- `test_flint_paged`: PASS 208/208.
- `test_tenstorrent_backend -tc='*eep*uant*'`: 29 passed, 0 failed, 104
  skipped, 749272 assertions — the W1 record exactly.
- Flint keep-quant paged token gate (`test_flint_gguf -tc='*paged arm replays
  the oracle golden in-band*'`): 53/60 exact, 7 near-tie, 0 hard, worst gap
  2.48648 — the W1 record exactly.

Mutation re-proof on the rebased tree: the bound restored to
`g < tcols / 4` (the only change,
`src/vt/tenstorrent/tenstorrent_keepquant.cpp:2087`), the canary FAILS for
the intended reason — first forward -14127.8 against later -14213.2,
"a previous GEMM wrote past its slice", and -14127.8 outside the
recorded-correct band; 12/16 assertions, 4 failed (`12-mutation-red.log`).
The W1 red record read -14213.9/-14198.1 x3 with 3 of 16 failed; the corrupted
value is allocator-state dependent, as the Measured section and the canary's
own comment record (the measured report's first forward read -14127.841193,
the value class this run reproduced), so the spread's shape, not its exact
values, is the recorded guarantee. Restored byte-for-byte (sha256
`f45c54a762dd1750c7ee8bd8e1701977e01f76d072b763d8705901602e5e56ae`, verified
equal to HEAD before the rebuild), rebuilt, PASS 16/16 again
(`13-mutation-full.log`), tree clean.

`scripts/agent-preflight.sh` keeps its host-owned failure set on this branch:
`check-windows-portability.py` (no dotnet on this host). A run may also
surface `check-agent-record`'s dangling-link message: that is the known
`test_agent_record.py` in-place mutation of `.agents/benchmark-record.md`
leaked mid-suite by the first preflight run of this session (the
CHECKER-HARDENING-2 defect recorded by the operator's 2026-12-14 review
pass; its issue file is not yet committed to this lineage, so it is named,
not referenced); the tracked file is clean at HEAD and
`git checkout -- .agents/benchmark-record.md` restores it. The first session
run also still failed `upstream-inventory`/`test_upstream_inventory` (the
shared upstream checkouts moved, branch-independent); that pair did not recur
in the final staged run.

### Addendum (2026-12-15 rebase onto `8d0c29c02`)

The stacked base moved again: the composed row rebased onto `4146f9796`,
which carries #3630's keep-quant dot-micro series (fused Q6_K unpack, scale
hoist, occupancy records). This branch rebased its two own commits onto
`8d0c29c02`, the stacked row's rebased head, and the rebase was fully clean:
git recognised the sibling's rebased series (`67c3c3958`, `d722542f1`,
`7506c2d40`) as patch-identical to the three commits this branch already
carried (`f01ef5ff0`, `2b666360d`, `81e617d98`) and skipped them, so only
`46d3388b0` and `580237605` replayed (now `5f0a2f065` and `ee4d3d3e1`,
content unchanged, parents moved). No textual conflict materialised:
#3630's only product-code delta is `src/vt/tenstorrent/kernels/keepquant_kernel_code.h`
plus its test additions; `tenstorrent_keepquant.cpp` is untouched between
`362df8624` and `8d0c29c02`, so the bound landed byte-identical — the HEAD
blob sha256 is still
`f45c54a762dd1750c7ee8bd8e1701977e01f76d072b763d8705901602e5e56ae`, the
recorded value. The out-write bound's semantics are therefore untouched by
#3630's reorganisation (which lives in the kernel header's unpack/scale
lines), so the stop condition for a semantic change did not fire. The test
union resolution is intact without any merge work:
`git diff 8d0c29c02..HEAD -- tests/vllm/models/test_flint_tt_stage2_gate.cpp`
is still pure additions (135 lines, zero deletions), the populations hold the
recorded order — drift-band, then #3619 permutation, then #3623 composed, then
this row's canary last — and the canary region is byte-identical to its
version at `580237605`.

Every gate re-ran on the rebased tree with #3630's dot-micro in place.
`~/.cache/tt-metal-cache/*` wiped first (the #3630 header edit does not
invalidate it reliably), same build and reset ritual, one `flock -x`
lane, source-root CWD, no timeout guards; logs
`/tmp/tt-kq-outfix-rebase2-logs/`. Zone split by leg: node 1 was free when
the flock lane started, so the whole gate leg ran under `taskset -c 32-63`;
a peer session reserved node 1 mid-leg for a clean-build sweep, and per the
zone protocol the mutation leg that followed ran on node 3
(`taskset -c 96-127`). Every correctness band in this spec is zone-insensitive
and no recorded value moved on either zone. Outcomes, every one equal to the
2026-12-15 record except where named:

- Out-slice canary (`test_flint_tt_stage2_gate -tc='*int8dot out write*'`):
  PASS 16/16, all four L0 gate sums -14213.9 displayed, within the 0.5 band of
  the recorded -14213.871292 (`02-focused.log`, zone 1).
- Drift-band case: PASS 11/11; host rel_rms 2.159e-1 / max_abs 3.171e+1,
  device 3.271e-2 / max_abs 6.709e+0 — the recorded numbers exactly, including
  the out-slice collapse class this row owns (`03-band.log`, zone 1).
- #3619 permutation default orders: PASS 38/38, eight `[flint-tt-perm]`
  lines, every device arm 3.271e-2 chaining 12834, NO chain flip
  (`04-perm-def.log`, zone 1). Per-order: a PASS 10/10 (D 3.271e-2), b PASS
  14/14 (H 2.159e-1, then D 3.271e-2), c PASS 14/14 (D 3.271e-2, then D
  3.271e-2) (`05`–`07`, zone 1).
- #3623 composed-RmsNorm case: PASS 406/406; `captured norm calls: first=197
  second=197`, oracle failures 0, repeat mismatches 0 (`08-composed.log`,
  zone 1).
- Probe (`test_flint_tt_attention_probe`): PASS, 4/4 assertions carrying the
  64/64 per-head slices over both window modes — t=600 worst head 6 rel_rms
  5.348e-3, t=96 worst head 17 rel_rms 3.309e-3, band 0.0792 (`09-probe.log`,
  zone 1).
- `test_flint_paged`: PASS 208/208 (`10-paged.log`, zone 1).
- `test_tenstorrent_backend -tc='*eep*uant*'`: 29 passed, 0 failed, 749272
  assertions — passed set and assertion count identical to the record; the
  skipped count moved 104 -> 105 because #3630's `b0238f3af` added the
  `int8-dot dot microbench` TEST_CASE to the binary and it does not match this
  filter (`11-kq-unit.log`, zone 1).
- #3630's own dot-micro obligations in the same binary (`-tc='*int8-dot*'`:
  the bit-exact registered-set sweep, the default-path arms, both capture
  legs, and the dot microbench): 15 cases, 251983 assertions, all green. The
  microbench checksums
  `18232310463427528159` (2048/4096), `14393400252402523721` (2048/2048),
  `1323775576535217027` (256/4096), `17483341606387527231` (256/256) are
  bit-identical to #3630's record, so dot-micro is bit-exact on this tree with
  the out-slice bound in place — the interference question this rebase owed
  (`12-kq-dot.log`, zone 1).
- Flint keep-quant paged token gate (`test_flint_gguf -tc='*paged arm replays
  the oracle golden in-band*'`): 53/60 exact, 7 near-tie, 0 hard, worst gap
  2.48648 — the record exactly (`13-token.log`, zone 1).

Mutation re-proof on the rebased tree, zone 3 (`96-127`): the bound restored
to `g < tcols / 4` (the only change,
`src/vt/tenstorrent/tenstorrent_keepquant.cpp:2087`), the canary FAILS for the
intended reason — first forward -14127.8 against later -14213.2, the
recorded value class ("a previous GEMM wrote past its slice", -14127.8
outside the recorded band), 12/16 assertions, 4 failed
(`14-mutation-red.log`). Restored byte-for-byte (sha256
`f45c54a762dd1750c7ee8bd8e1701977e01f76d072b763d8705901602e5e56ae`, verified
equal to HEAD), rebuilt, PASS 16/16 again (`15-mutation-full.log`), tree
clean.

Replay note (2026-12-15, same day): while this row's gates were running,
the sibling row's branch was repaired (one commit-message reword adding
the bare `FOLLOWING_AGENTS_PROTOCOL` paragraph — no tree change — and one
records word-fix naming the JIT includer of the keep-quant kernel header),
moving its head from `8d0c29c02` to `64dba7251`. This branch was then
mechanically replayed onto `64dba7251` (new own-commit shas `ff3017b9b`,
`8d9a9bd7a`, `4e11ea2f9`, content identical; the tree delta over the gated
tree is exactly the sibling's two-line word-fix in
`tenstorrent-rmsnorm-composed-stale.md`). Product code is unchanged —
`tenstorrent_keepquant.cpp` blob `f45c54a7…5e56ae` at every point — so
every gate recorded above ran on a tree identical in all product code and
stands without re-running.

## Stop conditions

- `NEEDS_DECISION` if the correct bound needs a semantic change beyond the
  `rowc` grouping.
- `NEEDS_CONTEXT` if no tt-metal environment compiles.

## Owed

- ISSUE-LOCAL-01M9D0DBB68C53X5RKW0WK7S06
