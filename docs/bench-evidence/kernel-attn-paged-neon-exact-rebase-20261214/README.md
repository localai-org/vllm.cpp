# KERNEL-ATTN-PAGED-NEON-EXACT — the rebase-adjudication gate evidence

Row: `KERNEL-ATTN-PAGED-NEON-EXACT` · parent row `MODEL-TEXT-FLINT` · spec:
`.agents/specs/kernel-attn-paged-neon-exact.md` · date 2026-12-14 · worktree
`/tmp/flint-neon-exact`, branch `row/KERNEL-ATTN-PAGED-NEON-EXACT`, record
head `f545a865d` (kernel source identical to `960dde277`) · host thalia
(aarch64). Build: `/tmp/build-neon-exact` (ninja, same configured tree).

This directory replaces the original `/tmp/neon-rebase-gate-*.log` capture so
the re-adjudication at `3924575ed` is verifiable from the tree. The
logs captured for this re-adjudication record the knob, binary, and head
in a leading `#` header line, while the six copied
`neon-rebase-gate-*.log` files are verbatim unannotated doctest captures
(their first line is the doctest banner). The three pairs
`neon-rebase-gate-{flint,kolibri-w3,kolibri-gguf}-{off,on}.log` are the
2026-12-14 re-runs preserved verbatim (`cmp` shows every pair byte-identical;
see the spec's re-adjudication table for their climates — the GGUF pair is
FAIL on both arms, pre-existing on main, and byte-identical between arms).

## Gates re-run 2026-12-14 (this capture)

| log | gate | result |
|---|---|---|
| `unit-neon.log` | `tests/vt/test_ops_paged_attn_neon` | 15,200,901/15,200,901 assertions, 0 failed (the test manages the knob itself) |
| `flint-paged-off.log` | `test_flint_paged`, `VT_CPU_PAGED_ATTN_NEON=0` | 4 cases, 208/208 assertions |
| `flint-paged-on.log` | `test_flint_paged`, `VT_CPU_PAGED_ATTN_NEON=1` | 4 cases, 208/208 assertions |
| `flint-paged-arms.diff.txt` | the two logs above | identical below the per-arm annotation header (`diff` from line 2: empty; the full files differ only in the annotation) |
| `flash-order.log` | `tests/vt/test_ops_paged_attn_ggml_flash_order` (main-touched by `ebc27b530`) | 5 cases, 18/18 assertions |
| `ops-paged-attn.log` | `tests/test_ops_paged_attn` (shared scalar sweep) | 16 cases, 1840/1840 assertions |
| `mutation-red.log` | `cpu_paged_attn.cpp` restored to `origin/main` (`3924575ed`), `test_ops_paged_attn_neon` rebuilt | exit 1, 1 failed assertion at the first memcmp case (bit-diff 2232/28672) |
| `mutation-restore-green.log` | file restored byte-for-byte (sha256 `fd921df0…`, `git status` clean), rebuilt | exit 0, 15,200,901/15,200,901 |
