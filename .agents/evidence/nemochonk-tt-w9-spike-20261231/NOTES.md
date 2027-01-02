# W9 stage-0 spike — NOTES (2026-12-31)

Question (spec `.agents/specs/nemochonk-nano-tt-w9-device-fp8-spike.md`): does
the pinned tt-metal expose an E4M3-capable compute surface on the P150 that a
W9 device-FP8 wave could build on?

## Verdict: GO — an E4M3 surface exists, with three recorded sharp edges

An `FP8_E4M3` storage dtype and an in/out `typecast` arm executed on the
P150, as did the `bfp8_b` matmul probe (UMD reports
`architecture: blackhole`). The `transformer::sparse_sdpa` /
`sparse_sdpa_msa` ops ("Sparse MLA prefill (DeepSeek DSA), **Blackhole
single-chip**") with `SparseKVFormat::FP8_E4M3` and `SCALED_FP8` EXIST at
pin `9cca6a3e893` (`sparse_sdpa.hpp:14-18,57-62`; `sparse_sdpa_msa.cpp:63`
`q_is_fp8`) but did NOT execute here: no sdpa/sparse op appears in any
shipped run log — only `typecast` and `matmul` ran. sdpa executability is
therefore owed to the W9 wave's first device run (## Owed). The full
surface table with file:line citations, including the absences (no FP8 arm
in matmul, no binary eltwise, MX = Quasar-only), is `enumeration.md`
beside this file.

GO does not land anything (spec §Scope). The wave spec authors against the
constraints below.

## The three sharp edges (what the W9 spec must design around)

1. **Device-side E4M3 quantization TRUNCATES toward zero; the in-tree codec is
   RNE.** Encode direction, 4096-element probe, vs `vt::F32ToF8E4M3`:
   **1262/4096 bytes differ**, and every sampled diff rounds DOWN —
   `1.1875 → 0x39` (RNE tie; codec 0x3A), `3.375 → 0x45` (exact tie; codec
   0x46), `4.375 → 0x48` (closer to 4.5; device picks 4.0). Rounding-mode
   match: **FAIL** (truncation, not `nearbyint`). Overflow encodes to
   **0x7F — the NaN code — not the saturation code 0x7E** the codec (and tt's
   own host codec) produce; `-0.0` loses its sign (`0x80 → 0x00`); subnormal
   inputs flush to zero on encode, as the pin's host codec already predicts
   (`float8.cpp` "HW does not support FP8 subnormals"). Consequence: a W9 arm
   that quantizes ON DEVICE cannot byte-match the W8 oracle bytes; parity
   keeps the quant host-side (the standing W8 dequantized composition) or the
   gate is re-baselined. Device-side DECODE, by contrast, is byte-exact
   across the 240 non-NaN normal-domain codes — the 242 normal-domain codes
   less the two NaN codes 0x7F/0xFF, which are normal-domain and mismatch
   (edge 2 below). The printed **normal-domain max_abs = 0** is literal: a
   NaN comparison never moves max_abs. The 14 subnormal codes diverge by
   design (flushed; max_abs 0.0137 in the table below).
2. **The NaN codes decode wrong.** Device decode of `0x7F`/`0xFF` yields
   **±511.75 finite**, not NaN. tt's own host codec and the in-tree codec both
   produce NaN at 0x7F. Anything reading FP8 rows containing the NaN code
   through this pin's typecast gets a large finite value.
3. **`bfp8_b` cannot host the fork's scale placement — measured.** bfp8_b
   shares ONE implicit, data-derived exponent per 16 elements
   (`bfloat8.cpp:133` @ pin, `data_index >> 4`). On the contrast row
   (alternating 1.0 / 1e-3 per 16-block, dynamic range INSIDE one 128-group):
   bfp8_b roundtrip max_abs **7.08e-06**; the fork's per-128 UE8M0 fp8 quant
   (`vt::QuantE4m3Ue8m0Groups`, group=128) on the same row: max_abs
   **2.34e-05**. Different granularity AND different scale provenance
   (data-derived vs model-provided). The `sparse_sdpa::SCALED_FP8` input
   format, not bfp8_b, matches the fork's scheme: per-token packed rows
   `[v_dim FP8 | v_dim/128 FP32 scales | RoPE BF16]` with "every scale must be
   a power of two" (`sparse_sdpa.hpp:57-62` @ pin) — the NemoChonk 528-byte
   `[K|V|4 scales]` row (fork 16916ca8, `sparse_mqa_fp8_cache.py:6-16`) is the
   same scheme under a different geometry (656 B for the pin's 512+64 vs the
   fork's 528 B for 256+256).

## Numbers (the probes)

Probe 2 (elementwise, `FP8_E4M3` [64,64] row-major, device `typecast` vs the
in-tree codec `vt::F8E4M3ToF32` / `vt::F32ToF8E4M3`):

| direction | measure | value |
|---|---|---|
| decode (byte→f32) | normal-domain max_abs vs codec | **0** (exact across the 240 non-NaN normal codes × 16; the 2 NaN codes mismatch — edge 2) |
| decode | subnormal-domain max_abs | 0.0137; 224/224 slots flushed to zero (14 codes × 16) |
| decode | NaN-code behavior | 0x7F→511.75, 0xFF→-511.75 (NOT NaN) |
| encode (f32→byte) | byte mismatches vs codec | **1262/4096** (truncation; ties round down) |
| encode | overflow 1e30 | 0x7F (NaN code) vs codec 0x7E |
| encode | subnormals | flushed (0x001953125→0x00); -0.0 sign lost |

Probe 3 (matmul, [128,128]×[128,128], `BFLOAT8_B` inputs via on-device
typecast, `FLOAT32` output):

| measure | value |
|---|---|
| max_abs vs CPU double over the SAME decoded operands | **0** (fixture is dyadic — bfp8 mantissas and partial sums stay exactly representable in f32, so fp32 accumulation is exact; the accumulate dtype is `fp32` by source: `matmul_device_operation.cpp:3829-3833,3884` @ pin — LoFi fidelity for bfp8_b pairs, `default_fp32_acc` when the output is FLOAT32) |
| max_abs vs CPU double over the original f32 | 2.37e-05 (quantization-dominated end-to-end) |
| bfp8_b per-16-exponent block roundtrip (row 0) | max_abs 7.08e-06 |
| in-tree per-128 UE8M0 fp8 quant, same row | max_abs 2.34e-05 |

Probe 3 verdict: **PASS**.

## How the probes ran (commands and exit status)

Build (worktree `/home/lu_zero/Sources/vllm.cpp-w9`, scratch build dir in
/tmp so no gate or registered target ever sees it):

```sh
cmake -S .agents/evidence/nemochonk-tt-w9-spike-20261231 -B /tmp/nemochonk-tt-w9-build \
  -DCMAKE_PREFIX_PATH="/tmp/ttmetal-freshen-20261218/install/lib64/cmake;/tmp/ttmetal-freshen-20261218/install/share/cmake" \
  -DCMAKE_BUILD_TYPE=Release -G Ninja          # exit 0 (configure.log)
ninja -C /tmp/nemochonk-tt-w9-build -j 16       # exit 0 (build.log)
```

Run (each device run preceded by the full ritual: `flock -x` on
`$HOME/gpu.lock` (never contended; held outright each time), `luwen reset`
(exit 0, "Chip initialization complete"), 15 s settle, `/dev/shm/TT_UMD_LOCK.*`
+ `tt_device_*_memory*` cleanup, `~/.cache/tt-metal-cache` wipe, then from the
worktree source root):

```sh
TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium \
  taskset -c 32-63 /tmp/nemochonk-tt-w9-build/probe_elementwise_fp8   # see run log
TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium \
  taskset -c 32-63 /tmp/nemochonk-tt-w9-build/probe_matmul_bfp8       # exit 0, PASS
```

Binary sha256: probe_elementwise_fp8
`515320b722f1bf92def50341b805e5dc2bc77d32df10693439cb51f98bfd1853`,
probe_matmul_bfp8
`507f656172e27a8f00473078421c9deccae41bbfdc267a1abcd5441970f2162a`.
Environment: KMD 2.11.1, firmware bundle 19.15.0, 1 chip, IOMMU on.

Run logs (in this directory): `device-run6-final-probe2.log` is the FINAL
probe2 (both directions, the numbers above);
`device-run1-clean-mutate-probe3.log` carries the run-1 clean decode + the
IMP-MUTATE corrupted run + the probe3 PASS;
`device-run3-getshard-segv.log` / `device-run4-downstream-op-segv.log` /
`device-run5-vals-move-segv.log` are the three readback-mechanism attempts
(see the finding below).

## IMP-MUTATE adaptation (the probe can fail)

The probe's own comparison was corrupted in a scratch build and shown to
flag: `want` for byte 0x38 in the decode comparison was replaced by
`want + 1.0f` (one perl substitution into the source, rebuilt). The
corrupted run (inside `device-run1-clean-mutate-probe3.log`) prints the
seeded `DECODE MISMATCH byte=0x38 want=2 got=1` 16 times (log :131-176) and
moves decode `normals_max_abs` 0 → 1 (:179; the clean run prints 0 at :91)
— the probe detects a wrong answer. Its encode phase then aborts at the
pre-fix `to_vector` readback TT_FATAL before any failures total prints
(`probe2-corrupt exit=134`, log :180-196): no `failures=` total exists for
the corrupted run. Clean run 1 aborts at the same TT_FATAL (that is the
readback finding below), so the mutation evidence is the decode-side
movement, not an exit-code change. The corrupted variant was built from the
pre-readback-fix source: the surviving pre-mutation binary is
`probe_elementwise_clean` in the scratch build dir,
`fa1c29c114a596b1494fa35d5e55fc082d1bfe2e585400ea6af015db0053bab8`, versus
final `515320b7…` above — the difference is the post-mutation readback fix,
and the restore was not sha-recorded at run time, so no
byte-identical-restore claim is made. Probe3's PASS is likewise produced by
the same comparison structure; its `max_abs=0` would flip to mechanism-scale
under any seeded corruption of the double reference.

## Readback finding (environment-level, recorded per spec §Risks)

At this pin an `FP8_E4M3` tensor produced as an OP OUTPUT (typecast
f32→FP8) is readable back only through `cpu()` +
`DistributedHostBuffer::apply()` raw-byte extraction (4096/4096 bytes).
Three other paths fail, each with a run log here: `to_vector<uint8_t>`
aborts (`"Unsupported data type for to_vector: got DataType::FP8_E4M3"`,
`host_tensor_factory.cpp:220` @ pin — run 1);
`buffer().get_shard(MeshCoordinate(0,0))` SEGFAULTS (runs 2-3); consuming
the FP8 tensor in a downstream device op (typecast FP8→f32) SEGFAULTS
(run 4) — while the SAME typecast works on a host-built FP8 tensor that
reached the device via `to_device` (decode direction, all runs). Host-side
`to_vector<float>` on FP8_E4M3 is unsupported by source
(`host_tensor_factory.cpp` `to_vector_float` has no FP8 case). One probe-side
bug was also found and fixed along the way: the encode fixture vector was
moved-from into the HostBuffer, so the comparison loop read an empty vector
(run 5) — the fixture copy is taken before the move in the final source.

## Provenance

Pin `9cca6a3e893` on branch `vllm-cpp-pin/20261218`; the installed runtime
embeds `6d4d8323dc` = pin + 3 commits (`git rev-list --count`), with every
cited file byte-identical across the delta — the measurement speaks for the
pin. The `/tmp/ttmetal-freshen-20261218/src` worktree HEAD is ~743 commits
ahead of the pin; all `.cpp` citations were taken from `git show
9cca6a3e893:<path>` blobs, and the cited headers were diffed equal between
the install tree and the pin blob. The known preflight
`check-windows-portability` pwsh fake-tool quirk is the recorded host
preflight failure; not this spike's finding (spec §Gates).

## Distributional gate

NOT opened: both probes compare against byte/numeric references (the in-tree
codec and a CPU double), per spec §Gates.

## Owed beyond this report

None owed beyond this report (spec §Owed). The W9 wave spec owns: the
SCALED_FP8 geometry adaptation, the truncation-vs-RNE quant placement
decision, the NaN-code handling policy, and the sdpa executability
measurement — no `sparse_sdpa` op ran in this spike; that is the wave's
first device run.

## Errata

The `85cfef14c` commit body says the scratch probe sources live under
`spikes/nemochonk-tt-w9-fp8/`; that path is wrong. The sources live in this
evidence directory (`.agents/evidence/nemochonk-tt-w9-spike-20261231/`),
which is the actual and spec-conformant location (spec ## Evidence:
"scratch, inside this evidence directory, built by an explicit
standalone-CMake invocation, registered nowhere"). Landed messages cannot
change, so the correction lives here. The same body's "restores
byte-identical" phrase is corrected by §IMP-MUTATE above: the restore was
not sha-recorded, and the final binary differs from the pre-mutation one by
the readback fix.
