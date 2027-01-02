# W9 stage 1 — NOTES (2027-01-01)

Questions (spec `.agents/specs/nemochonk-nano-tt-w9-device-fp8.md` stage 1):
(1) does `transformer::sparse_sdpa` / `sparse_sdpa_msa` with
`SparseKVFormat::SCALED_FP8` EXECUTE on the P150 at the pin — the wave's
first device run; (2) how does the fork's 528-byte row map into the pin's
packed row format, and are the fork's UE8M0 scales inside the scale window
the pin asserts (2^-23 .. 2^7, block max 57344)?

## Probe verdicts

- Geometry mapping (HOST, `probe_geometry_map`): **LOSSLESS in-window —
  PASS**, `host-run1-geometry.log`, probe exit 0. Details below.
- sdpa executability (DEVICE, `probe_sdpa_exec`): **EXECUTES — and matches
  the decoded-operand double reference at PCC ≥ 0.99956 in every phase**,
  `device-run6-clean-mutate-restore.log`. The wave's first device run is a
  GO: the op runs, gathers, masks sentinels, applies the per-128 scales, and
  the fork-mapped composition (phase B) produces consistent attention
  output. Details in ## Device results.

## The mapping decision (the one recorded outcome stage 1 owes)

The pin's row contract is a function of (K_DIM, v_dim):
`packed_kv_payload_bytes(k_dim, v_dim) = v_dim + (v_dim/128)*4 +
(k_dim - v_dim)*2` (`kernels/sparse_sdpa_common.hpp:84-87` @ pin), fields
`[v_dim FP8 latent | v_dim/128 FP32 scales | K_DIM-v_dim BF16 tail]`, and
the op's own validation additionally forces **v_dim ≡ 0 (mod 512)**:
`v_dim % 128 == 0` and `(v_dim + v_dim/32) % 16 == 0`
(`sparse_sdpa_device_operation.cpp:134-142` @ pin) have only the multiples
of 512 as solutions (33·v_dim ≡ 0 mod 512, gcd(33,512)=1). NemoChonk is
NoPE with hd 256 (`nemochonk_tt_forward.cpp:611`), and its K and V are
INDEPENDENT vectors (wq/wk/wv, MQA single shared KV head) — so the DSA
reading the op is built around, "V = kv[..., :v_dim]", the LEADING columns
OF THE SAME row (`sparse_sdpa.hpp:23-27` @ pin), does not hold for it.

Candidates considered, with the rejection reasons:

1. **Identity reinterpretation at K_DIM = v_dim = 512** — the fork row
   [K 256 | V 256 | 4 scales] is byte-identical to the pin row at that
   geometry (512 + 16 + 0 = 528). REJECTED: the op would read K = the whole
   [K|V] concat and V = K's first 256, corrupting both the score and the
   output. Geometrically exact, semantically wrong.
2. **The spec's preferred "write the pin geometry at cache-update time"
   with the DSA 512+64 shape** — REJECTED as inapplicable: it presupposes
   V = a prefix of K, which NemoChonk does not have. The stage-2 writer
   cannot synthesize a K whose leading 512 columns are V.
3. **V-latent + K-in-the-BF16-tail (RECORDED)** — row = [V fp8 (256) | zero
   pad (256) | scales 4×f32 | K bf16 (256)] at v_dim 512, K_DIM 768, 1040 B
   per row; q = [0 (512) | q_k (256)] so the op's score sees exactly
   q_k·K (the zero latent contributes nothing), and the op's output reads
   p·dequant(latent)[0:256] = p·V. The ONLY composition that is correct in
   both halves under the op's prefix-V contract. Costs recorded: row 1040 B
   vs the fork's 528 B (+97%), K carried bf16 (K loses its fp8 compression;
   the fork's decode arm reads K fp8), and the stage-4 FP8-vs-FP8 parity
   anchor would compare a TT K that is bf16-EXACT against a CPU K that is
   fp8-quantized — a precision asymmetry the gate must name. Whether the
   wave consumes this or stays on the dequantized composition is gated on
   the device probe below plus those costs.
4. **Host dequant fallback** — the standing W8 composition; the stop-
   condition anchor if sdpa refuses (spec ## Stop conditions).

## Geometry mapping lossless/lossy table (probe-geometry, host only)

`packed_kv_payload_bytes(768, 512) = 1040` verified by static_assert. Every
fork row was produced by the in-tree codec `vt::WriteFp8DsMlaRow`
(include/vt/fp8_kv.h:165 — the fork's exact algorithm, byte-pinned by
tests/vt/test_ops_dsa_indexer.cpp:1021,1050), fixtures on exact e4m3-grid
values times a pow2 scale, one boundary row at block max (57344 = 448·2^7)
and the floor value (448·2^-23).

| field | fork row | pin row | verdict |
|---|---|---|---|
| V payload | 256 fp8 bytes @ [256,512) | latent[0:256] | **byte-exact verbatim** |
| V scales | 2 f32 slots @ [512,520) | scale slots 0-1 | **bit-exact verbatim** |
| K payload | 256 fp8 bytes @ [0,256) | tail bf16[0:256] | **exact, carried wider** — fp8-grid × pow2 fits bf16 (4 significand bits ≤ 8), decode identity |
| K scales | 2 f32 slots @ [512,512+8) | dropped — bf16 K needs no scale | **bit-exact reproduction on unmap** (amax unchanged → same ceil-pow2) |
| pad latent[256:512] | absent | zero bytes, scale slots 2-3 = 1.0 | benign: 0×1 = 0 |
| roundtrip | 64/64 rows map in-window and **unmap byte/bit-exact** | | lossless in-window |

The reverse direction was also verified: pin row → fork row via the codec's
requant reproduces every payload byte and every scale bit (the tail values
are already on the fp8×pow2 grid, so RNE encode is identity).

## Scale bounds (the assertion the case-1 gate will carry)

The pin's mechanism is `fused_dequant_fp16_scale`
(`kernels/sparse_sdpa_common.hpp:40-57` @ pin), included by the probe so
the assertion runs the PIN's arithmetic: scales ride fp16 biased by 2^9,
so the window [2^-23, 2^7] is exactly the fp16-representable pow2 range,
`block max = 448·2^7 = 57344` recomputed and confirmed.

| scale | pin kernel outcome | in-window? |
|---|---|---|
| 0 (all-zero group) | fp16 0 → dequant 0 | benign-correct (bytes are 0) |
| 2^-26 | flushed to 0 → block reads as 0 | **NO — silent wrong output** |
| 2^-23 (floor) | exact | YES |
| 2^0 | exact | YES |
| 2^7 (ceil) | exact | YES |
| 2^8, 2^12 | saturated to fp16 max → garbage | **NO — silent wrong output** |

Which scales the FORK codec actually produces (512 swept single-exponent
groups, `vt::QuantE4m3Ue8m0Groups`, amax bins 2^-40..2^20):

- with amax floor 0 (the fork default, `dsa_fp8_kv_cache_scale_floor=0.0`,
  sparse_mqa.py:483): **225/512 groups produce scales BELOW 2^-23** — the
  default floor is not conservative for the pin window; deep-underflow
  blocks would silently zero on device.
- with amax floor 448·2^-23: **0 below** — the fork's own config knob set
  to `2^-23` makes the mapping window-safe at the floor.
- scales ABOVE 2^7 occur exactly when some |x| > 57344 (bf16 can carry up
  to ~3.4e38, so this is reachable in real weights): **37/512** of the
  deliberately-huge fixtures crossed. The mapping gate must clamp |x| to
  57344 pre-quant (lossy clamp) or refuse; the fork's byte clamp to ±448
  does NOT bound the scale.

**Recorded bound policy for the case-1 gate: fixture bytes are only
accepted when every group scale ∈ {0} ∪ [2^-23, 2^7]; the composition
records `dsa_fp8_kv_cache_scale_floor ≥ 2^-23` beside the cache-write call
site, and an |x| > 57344 clamp-or-refuse decision is owed to stage 2.**

## Substrate pin and provenance (identity check at window open)

Pin `9cca6a3e893c625085ba2b51efc9691eda72841e`; installed runtime embeds
`6d4d8323dc` = pin + 3. The per-file identity check re-run this session,
all diffs empty (`git diff 9cca6a3e893 6d4d8323dc -- <file>` in
`/tmp/ttmetal-freshen-20261218/src`):

- `ttnn/.../sdpa/sparse_sdpa.hpp` — 0
- `ttnn/.../sdpa/sparse_sdpa.cpp` — 0
- `ttnn/.../sdpa/device/sparse_sdpa_device_operation.cpp` — 0
- `ttnn/.../sdpa/device/kernels/sparse_sdpa_common.hpp` — 0
- `tt_metal/impl/tensor/tensor_spec.cpp` — 0
- `tt_metal/impl/tensor/host_tensor_factory.cpp` — 0
- `tt_metal/impl/data_format/float8.cpp` — 0
- `ttnn/.../copy/typecast/typecast.cpp` — 0

The two headers the probes COMPILE against were additionally verified
byte-identical to the pin blobs by sha256
(`install/include/ttnn/.../sparse_sdpa.hpp` =
`1e6f6218532e924d…`, the kernels header in the runtime root = `aac6c66629fa881e…`).
The runtime root copy
(`install/libexec/tt-metalium/ttnn/cpp/...`) is where the kernels header
lives; the install `include/` tree does not carry it.

## Build recipe (the spike's, unchanged except the kernels include dir)

Scratch standalone CMake, registered nowhere:

```sh
cmake -S .agents/evidence/nemochonk-tt-w9-stage1-20270101 \
  -B /tmp/nemochonk-tt-w9-stage1-build \
  -DCMAKE_PREFIX_PATH="/tmp/ttmetal-freshen-20261218/install/lib64/cmake;/tmp/ttmetal-freshen-20261218/install/share/cmake" \
  -DCMAKE_BUILD_TYPE=Release -G Ninja      # exit 0
ninja -C /tmp/nemochonk-tt-w9-stage1-build -j 16   # exit 0
```

Binaries: probe_geometry_map
`69b26a20e24d8798618daec994d3e18a86f074d21e1eb504ed72881bdd158c2a`,
probe_sdpa_exec (sha recorded at the device section, re-hashed after the
mutation restore). The only addition over the spike's CMakeLists is the
runtime-root include dir for `kernels/sparse_sdpa_common.hpp` (the pin's
own scale constexpr — the assertion must run the pin's arithmetic, not a
copy). `vt::F32ToBF16` (src/vt/dtype.cpp:340-347) is mirrored LOCALLY in
the probes as `F32ToBf16Mirror` (NaN quiet-truncate + RNE), because the
scratch probes deliberately do not link the tree's objects.

## Device ritual state (all windows)

Every window ran the full sequence: `flock -x` on `$HOME/gpu.lock`,
`luwen reset` (exit 0 every time, "Chip initialization complete", 1 chip),
15 s settle, `/dev/shm/TT_UMD_LOCK.*` + `tt_device_*_memory*` cleanup,
`~/.cache/tt-metal-cache/*` wipe, run from the worktree source root,
`TT_METAL_RUNTIME_ROOT` set, `taskset -c 32-63`. KMD 2.11.1, firmware bundle
19.15.0, 1 chip, IOMMU on, UMD reports `architecture: blackhole`. The script
as run is `device-ritual-script.sh`.

**The flock was never contended; the CARD was.** A foreign `metalium-rs`
benchmark suite on this host (`silicon_bench_nemochonk-…/
nemochonk_decode_through_the_expert_pager`, PID 78118, then successors)
takes `/dev/tenstorrent/0` WITHOUT participating in the flock — the #777
two-mutexes failure shape, on the other side. Windows 1 and 4 died at
`Cluster::start_device` with the UMD's "Host memory … mapped at NOC address
… another process holds the sysmem NOC address space" abort (exit 134),
excerpted verbatim in `device-run1-umd-abort-excerpt.log` and
`device-run4-umd-abort-excerpt.log`.
Windows 2/3/5/6 ran in holder-free gaps; window 6 used a poll-for-gap loop
(15 s `fuser` polls, then immediate flock + ritual + run). No foreign
process was touched. The gap-loop is recorded in `device-ritual-script.sh`
and is the recommended shape for this host's next windows.

## Device results (window 6, the recorded run; six windows total)

The probe evolved through the windows, and the chain is itself evidence:

- run 2 (first execution): the op RETURNED from both phases — **the wave's
  first device run of sparse_sdpa/SCALED_FP8 — no refusal, no crash** — but
  the probe's own reference carried a vdim bug (`v_f32.size()/H` instead of
  `/T`), so the comparison numbers were meaningless. Traceable in
  `device-run2-first-exec-excerpt.log`: both `op RETURNED` lines and the
  bug's signature `max_rel=7.36e+04 out_of_band=4096 of 4096` →
  `probe-sdpa FAIL: failures=8064`.
- run 3: added the BF16 control and the kv staging roundtrip. Staging
  **byte-exact** in both phases (5248/5248, 8320/8320, 0 mismatches;
  `device-run3-control-added-excerpt.log`, the two `kv roundtrip … 0
  mismatches (byte-exact)` lines).
- run 5: fixed reference. phase-a-q0 (q all zero → the uniform average of
  the valid rows' dequantized latent) came out **0 of 16384 out of band** —
  sentinel masking and the per-128 scale application are EXACT
  (`device-run5-fixed-reference-excerpt.log`, `phase-a-q0: max_abs=63.3
  max_rel=0.00909 out_of_band=0 of 16384`).
- run 6 (recorded): PCC added; then the IMP-MUTATE cycle. Full log:
  `device-run6-clean-mutate-restore.log`; the five earlier windows ship as
  probe-stdout excerpts: `device-run1-umd-abort-excerpt.log`,
  `device-run2-first-exec-excerpt.log`,
  `device-run3-control-added-excerpt.log`,
  `device-run4-umd-abort-excerpt.log`,
  `device-run5-fixed-reference-excerpt.log` (grep captures of the probe's
  stdout and, for windows 1/4, the UMD sysmem-NOC abort block and
  `exit=134`).

| phase | what it proves | out-of-band (1% bar) | max_abs | PCC |
|---|---|---|---|---|
| control-bf16 | plain BF16 framing, sentinel tail | 4491/16384 (27%) | 6.7e-2 | 0.999974 |
| control-bf16-allvalid | same, 64 valid, no sentinels | 6509/16384 (40%) | 0.22 | 0.999563 |
| phase-a | DSA 576/512, fp8 q, SCALED_FP8 kv, 656 B rows | 512/16384 (3.1%) | 512 | 1.000000 |
| phase-a-allvalid | same, no sentinels | 3456/16384 (21%) | 512 | 1.000000 |
| phase-a-q0 | q=0: uniform average over valid rows | **0/16384** | 63.3 | 1.000000 |
| phase-b | the fork-mapped composition, 1040 B rows, q=[0\|q_k] | 3840/16384 (23%) | 510 | 0.999998 |

Reading of the table:

- **The op EXECUTES** at this pin on the P150, end to end, for fp8 q and
  SCALED_FP8 kv, in both the DSA-native and the fork-mapped geometries.
- **The SCALED_FP8 field mapping is confirmed in-vivo**: phase-a-q0's
  expectation is the exact uniform average over the VALID rows only, and the
  device returned it with 0 elements outside a 1% bar — the sentinel mask,
  the row gather, and the per-128 scale application are all exact on a
  fixture whose dequant legs are exact by construction.
- **The residual divergence is the device softmax's numeric profile**, not a
  field error: every phase matches at PCC ≥ 0.99956, and max_abs is dominated
  by the boundary row's 57344-magnitude columns where a sub-1% softmax
  difference is ~500 absolute. One sentence to read the numbers correctly:
  the probe's strict bar flags an element only when its absolute difference
  is >1%·|want| AND >1e-4 (`probe_sdpa_exec.cpp:184`), so flagged elements
  are >1% relative by construction — the ~0.9% figure is the boundary-column
  ratio 512/57344, dominated by max_abs and itself below the bar, not the
  flagged elements' error — and the clean run's own strict-bar verdict line
  was `probe-sdpa FAIL: failures=18808`
  (`device-run6-clean-mutate-restore.log:128`), the FAIL word being the
  probe's bar, not a correctness verdict. This is the profile the W4
  loose-band policy exists for; the probe's 1%-element bar is STRICTER than
  the W4 bands, and the stage-2/3 equivalence gates should carry measured
  bands per that policy, not this bar.
- **Staging is byte-exact**: the host→device kv roundtrip returned 0
  mismatched bytes in every scaled phase (the `aligned_page_size` padding is
  invisible to the logical readback).

Page stride / accumulate dtype / q-side fp8 arm, per the spec's stage-1
record list: the kv row stride is the tensor's `aligned_page_size()`
(`sparse_sdpa_program_factory.cpp:117` @ pin — both write and read paths use
it, so the packed rows stage and read consistently); the accumulate dtype is
fp32 for any fp8 input (`sparse_sdpa.cpp:69-76` @ pin, `default_fp32_acc=
any_fp8`, matching the fused-dequant fp16-scale comment's 32-bit dest); the
q-side fp8 arm engages by dtype (`sparse_sdpa_device_operation.cpp:119-122`
@ pin, `q_is_fp8`), which phase A exercised with an fp8 q.

## IMP-MUTATE (window 6, same ritual)

The probe's reference decode line `const float v = vt::F8E4M3ToF32(byte) *
scales[g];` (probe_sdpa_exec.cpp, BuildPackedRow) was corrupted in place to
`... * scales[g] + 0.25f;` — one seeded +0.25 shift on the EXPECTED values,
inputs untouched — rebuilt, and run in the same window:

| phase | clean out-of-band | mutated out-of-band | clean max_rel | mutated max_rel |
|---|---|---|---|---|
| phase-a | 512/16384 | **14080/16384** | 0.086 | 16 |
| phase-a-allvalid | 3456/16384 | **14464/16384** | 6.7 | 179 |
| phase-a-q0 | **0/16384** | **12288/16384** | 0.00909 | 1.52 |
| phase-b | 3840/16384 | **15616/16384** | 0.153 | 3.99 |

The previously-EXACT q0 case flags 12288 of 16384 — the probe detects a
wrong expected value. The source was then restored from the pre-mutation
copy and the restore **sha256-verified byte-identical**
(`d5dd968eb57f7363f53a1147942a2d2652e4dfe056a5cca41abf97a00962ada1`, the
value recorded before the window opened), and the clean binary rebuilt.
This corrects the spike's erratum discipline: this time the restore IS
sha-recorded.

## Distributional gate

NOT opened. Both probes compare against exact decoded-operand references
(the in-tree codec on host, a CPU double on device); no distributional
question is touched. The op's SFPU softmax / fp32 accumulation order is
the expected divergence source and is carried by the 1% relative bar and
the reported max_abs/max_rel, per the W4 band policy spirit for a probe.
