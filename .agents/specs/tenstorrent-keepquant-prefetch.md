# SPEC: double-buffered weight-row prefetch in the int8-dot keep-quant row loop

Row: `BACKEND-TENSTORRENT-KEEPQUANT-PREFETCH` (absent from the roadmap; the
owning row is `BACKEND-TENSTORRENT-KEEPQUANT` and this work is listed under
`## Owed` here). Parent: [tenstorrent-keepquant.md](tenstorrent-keepquant.md).
Shape evidence: `tenstorrent-qwen4-exp.md` §Outcome (on the Qwen4 row branch).

## Problem (measured 2026-12-12, P150)

The Qwen4 decode step (2479.7 ms wall) attributes 85.0% to the token-bound
scalar quantized dot, 13.2% to fixed weight streaming / NOC latency, 4.7% to
dispatch and 1.0% to M=1 tile padding. The keep-quant path runs at
**1.34 GMAC/s useful** against 59-72 GMAC/s measured on pure ttnn bf16 GEMMs.

The int8-dot kernel (`src/vt/tenstorrent/tenstorrent_keepquant.cpp`,
`kKeepQuantInt8DotKernelSrc`, the `MatmulBTQuantInt8DotKernel` path) streams one
weight row into `CB_W`, then runs
`noc_async_read(...)` + `noc_async_read_barrier()` **serially before every dot**:

```c
for (uint32_t n = 0; n < rowc; ++n) {
  ... noc_async_read(row n -> wp) ...
  noc_async_read_barrier();          // waits for row n
  ... dot row n against every activation row ...
}
```

The NOC read latency of row `n+1` is therefore not overlapped with the dot of
row `n`. The measured K-dependence is the signature: 0.61 GMAC/s at K = 256
(HC), 1.4 at K = 2048 (GDN, QSA), 3.3 at K = 2048 with N = 248320 (lm_head).
Short dots run at a quarter of long ones because the fixed per-row read cost is
amortised over fewer MACs.

## Proposed change

Double-buffer `CB_W` (two pages) and issue the read for row `n+1` into the
alternate page **before** dotting row `n`:

```c
issue_read(0 -> buf[0]);
for (n in 0..rowc) {
  noc_async_read_barrier();          // row n is complete
  if (n + 1 < rowc) issue_read(n + 1 -> buf[(n+1) & 1]);
  dot(buf[n & 1]);                   // overlaps read of n+1
}
```

The barrier sits before the prefetch issue, so it waits only for the row that
is about to be dotted; the next read then runs concurrently with the dot. The
bytes read, the read order, the dot order and the accumulator are unchanged:
only the timing of each load moves. **Bit-exact by construction.**

The `CB_W` page count goes from one to two, and the per-core L1 budget check
in the host function accounts for the second page. The second page is
addressed by the CB_W page stride, `align16(weight_row_bytes)` -- the same
value the host passes as the page size. That is `align16(word_bytes)` for
row-packed staging (where `wpb` is the whole row) and `align16(nb * word_bytes)`
for the legacy per-block grid; using the per-block stride for both overlapped
the two buffers whenever `nb > 1` and raced the dot against the prefetch.

## Risks

- L1 budget: the second `CB_W` page adds `align16(weight_row_bytes)` per core.
  The host's `l1_bytes <= 768 KiB` refusal already names the budget; it is
  updated to count two pages.
- The read for the last row is not issued (no row past `rowc`), and a
  `rowc == 1` slice prefetches nothing.
- No arithmetic, dot-order, accumulator, or staging change.

## Tests

1. **Bit-exactness (red-first gate, must stay green):** the int8-dot sweep
   (`tests/vt/test_tenstorrent_backend.cpp`, "matches the CPU integer vec_dot
   bit-exactly across the registered set") is unchanged bit-for-bit, and the
   grouped / per-expert envelope tests and the Qwen4 first-token logits are
   unchanged.
2. **Rate benchmark:** a keep-quant micro at the HC shape (M=1, K=256) and at
   K=2048, reporting GMAC/s, 3 interleaved reps. Baseline is measured on the
   pre-change binary; the changed binary is measured with the same workload.
3. **Mutation:** with the prefetch disabled in a scratch copy (single buffer,
   barrier before dot), the measured gain must disappear while test 1 stays
   green. That proves the benchmark measures timing, not numerics.

## Gates

- Build against `/tmp/ttmetal-freshen/install`.
- One device lane under `flock -x "$HOME/gpu.lock"` with the standard reset and
  shm cleanup, `taskset --cpu-list 32-63`, source-root CWD.
- TT keep-quant suites, Qwen4 W0-W6 suites, CPU consumers.
- `scripts/agent-preflight.sh` (only the known host dotnet failure),
  `check-agent-record.py`, commit style and trailers, `agent-pr-body.py`.
- Falsified if the measured gain is < 5% on the target phase.

## Stop conditions

- `NEEDS_DECISION` if double-buffering needs a kernel restructure beyond the
  two-page `CB_W` and the prefetch schedule (e.g. a per-row completion
  primitive the runtime does not provide).
- `NEEDS_CONTEXT` if the build or the device cannot run.

## Owed

- `ISSUE-LOCAL-01M9P42PP9B6TF6VM38NS08X9B` — the prefetch lever's issue. The
  row ID `BACKEND-TENSTORRENT-KEEPQUANT-PREFETCH` is not in the roadmap, so the
  issue lives under `.agents/issues/_owed/` and this spec owns it.

## Outcome (2026-12-12, P150)

**The projected gain is FALSIFIED.** The prefetch is bit-exact and lands a
real but small improvement on the wide shapes; it does not reach the 5%
target on the HC short-dot phase and is measured slightly SLOWER there.

### Implementation

Two `CB_W` pages, `cb_reserve_back(CB_W, 2)`, and the read of row `n+1`
issued after the barrier for row `n` and before its dot. The host L1 budget
counts both pages and the CB total size is `2 * align16(weight_row_bytes)`.

The first cut addressed the second page with `align16(word_bytes)`. That is
the page stride only for row-packed staging; the legacy per-block grid's page
is `align16(nb * word_bytes)`, so the two buffers overlapped for `nb > 1` and
raced the dot against the prefetch. The full sweep caught it (13 of 16
`kMatmulBTQuant` cases failed against 1 on the baseline), and the stride is
now `align16(blk_bytes != 0 ? word_bytes : nb * word_bytes)`. After the fix
the new binary fails exactly the same pre-existing grouped-envelope case as
the baseline (`test_tenstorrent_backend.cpp:10927/10932`, 30 assertions, not
this kernel).

### A/B, 3 interleaved reps per binary, 50 calls per rep

Q6_K, M=1, same binary pair old-vs-new (the baseline binary is the stashed
prefetch, i.e. the mutation). ms/call, median of 3:

| K | N | baseline | prefetch | delta | GMAC/s base -> new |
|---|---|---|---|---|---|
| 256 | 256 (HC, tcols=4) | 0.11807 | 0.12324 | **+4.4% slower** | 0.555 -> 0.532 |
| 256 | 4096 | 0.40120 | 0.39162 | -2.4% | 2.614 -> 2.678 |
| 2048 | 2048 | 1.58011 | 1.63178 | +3.3% slower | 2.655 -> 2.570 |
| 2048 | 4096 | 2.75004 | 2.72909 | -0.8% | 3.051 -> 3.074 |

Only `K=2048, N=4096` is a stable improvement (0.8%, three samples within
0.0002 ms). The narrow shapes are noisy and do not improve. The HC pair
(330 MMAC) at the measured HC rate is ~595 ms baseline and ~620 ms
prefetched, against the 543 ms the decode-step attribution measured; the
projected -310 to -440 ms does not exist. The read latency this lever hides
is a small fraction of the row cost, which is consistent with the
attribution's 85% token-bound dot share: the dot, not the read, is the wall.

### Bit-exactness (the mutation test)

The bench prints an FNV-1a checksum of the output. Baseline and prefetch
agree at every shape in every rep (e.g. `10963700379295444806` at
K=256/N=256, `16496401173017902073` at K=2048/N=4096). With the prefetch
disabled (the stashed baseline binary) the checksums are identical and the
timing gain disappears: the benchmark measures load timing, not numerics.

### Regression suites

- `test_tenstorrent_backend -tc="*kMatmulBTQuant*"`: 15/16 pass on both
  binaries; the one failure is the pre-existing grouped-envelope case.
- `test_gguf_keep_quant` (CPU): 63/63 cases, 12205 assertions.
- `test_qwen4_exp_hc_device`: 11/11. `test_qwen4_exp_matmul_bt_dtype`: 3/3.

### Disposition

The change is bit-exact and kept for the operator's decision, with the
falsification recorded. The next traceable hypothesis is the dot itself
(scalar `kq_vec_dot_*` throughput), not the weight load.
