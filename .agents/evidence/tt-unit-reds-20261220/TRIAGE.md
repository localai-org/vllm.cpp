# TT backend triage: the 15 failing cases (COMPLETE; the FINAL REPORT section is the deliverable)

Scope: `tests/vt/test_tenstorrent_backend` on a P150. Logs: NEW pin `01-full-test_tenstorrent_backend-new.log`
(N), OLD pin `02-failing15-test_tenstorrent_backend-old.log` (O), kRelu reruns `/tmp/tt-krelu-logs/pre-*` (A1..A4, B).
Source: `/tmp/ttmetal-swap` @ a47d5dd1b. Assertion lines are the LOG's (binary of 2026-12-18); the tree at
a47d5dd1b added lines since (N-log line + offset = tree line; offsets: kAdd/kRelu +2, kEmbedding..kQkvSplit +58,
kL2Norm/kGdnPostConv +188, kRmsNormGated +315/+274). ClampSquareReluKernel did not exist in that binary (a9317b64f).

## Mechanism M1 (read from source, confirmed by the floors below)

1. Op kernels stage f32 inputs as TILE **BFLOAT16** and compute in bf16; `CommitDevice2D` stores the bf16 shadow
   (`tenstorrent_ops.cpp:43-48` -> `tenstorrent_residency.cpp:1299-1303`, host marked stale).
2. `Backend::Copy` calls `EnsureHostBytes(src)` then memcpy of the CALLER's byte count (`tenstorrent_backend.cpp:89-90`).
3. `EnsureHostBytes` writes `n*4` bytes only when the shadow is FLOAT32; a bf16 shadow writes `n` uint16 = `n*2`
   bytes (`tenstorrent_residency.cpp:1698-1703`). For an f32 `out` (n*4 bytes) the upper half of the HOST buffer
   is never written.
4. `Alloc` is `std::aligned_alloc` (`tenstorrent_backend.cpp:40-47`); the untouched half is glibc heap content.

Predicted readback for such a case (bf16 pairs in the first half: slot i shows ~element 2i+1; second half = stale):

| case | predicted floor | NEW pin | OLD pin | extra runs |
|---|---|---|---|---|
| kAdd same-rank :305 | 1.4 | 1.4 (N:31) | 4.70165e+35 (O:53) | B: 5.57651e+35 |
| kAdd bias bcast :337 | 2.15 | 2.15 (N:39) | 4.71158e+35 (O:61) | B: 1.4411e+35 |
| kRelu :374 | 1.5 | 1.5 (N:46) | 4.71158e+35 (O:68) | A1 1.5, A2 2.67738e+17, A3 3.47808e+09, A4 1.5, B 1.4411e+35 |
| kEmbedding :539 | 1.20018 (first half, exact) | 6.56262e+13 (N:67) | 1.20018 (O:75) | - |
| kLayerNorm affine :621 | 1.73866 | 1.73866 (N:75) | 7.05202e+35 (O:83) | - |
| kLayerNorm plain :621 | 1.81917 | 2.20936e+29 (N:83) | 7.14105e+35 (O:91) | - |
| kSiluAndMul :899 | 0.90 | 2.69785 (N:90) | 2.39598 (O:98) | B: 6.29356 |
| kMoeSiluMul :954 | 0.83 | 1.56048 (N:97) | 0.836215 (O:105) | - |
| kQkvSplit :1511 | 1.55 (q tail) / 1.39989 (k first half) | 1.55 (N:104) | 1.39989 (O:112) | - |

Floor values computed offline from each test's own inputs (bf16 RNE pairs + zero tail). Six logged values equal the
prediction to all printed digits (1.4, 2.15, 1.5, 1.20018, 1.73866, 1.55/1.39989): the first half is deterministic,
and every value above the floor is the stale second half.

Decisive stale-host evidence for kRelu: A3 ran with `MALLOC_PERTURB_=176`; glibc fills fresh allocations with
`0xB0^0xFF = 0x4F`, and f32 `0x4F4F4F4F = 3.47808e+09` = the logged value exactly. A4 (`255` -> fill 0x00) gives
1.5 = the floor. The issue's first-run value 7.68308e+31 has bits 0x74726f6d = ASCII "motr": heap text, not device DRAM.
The same stale bytes recur across cases in one process (O:61 and O:68 both 4.71158e+35; B kAdd-bcast and kRelu both
1.4411e+35): the freed block is re-allocated by the next case.

(The floors above are for cases 1-7 in the table below; kAdd is one case with two sub-cases.) The remaining 6 cases were then traced in source; full report follows.

## Non-M1 notes
- kGdnPostConv: 20 `out=f32` sub-cases fail (60 assertions) on both pins, all `out=bf16` sub-cases pass, g/beta pass.
  Pin difference in one sub-case (T=3 Hk=2 Hv=4 conv=f32 ab=f32 out=f32): NEW 0.272645/0.295092/1.91466,
  OLD 25.0829/25.0578/4.83887e+36 (O:489) = stale tail on the old pin.
- kMatmulBTQuantGrouped: tt[0]=679.049 vs cpu[1]=677.024, tt[1]=-1202.13 vs cpu[3]=-1193.48, tt[3]=-34.9414 vs
  cpu[7]=-33.7643: slot i shows ~element 2i+1 (a bf16 pair); tt[8..15]=0 exactly = the untouched half.
- kMatmulBT M=9: with the program cache disabled the same RAC-seeded sweep is clean at every seq
  (N:2490-2500, `garbage seqs = []`); Copy-seeded arm clean (N:2285); so the garbage needs a program-cache HIT.
- History: the same "garbage-magnitude" failing set is recorded since 2026-11-16 in
  docs/bench-evidence/qwen38-dflash2-stage-c-w3-20261115/gdn-failing-set.txt (a stable 15, partly other names);
  README.md:401 there already states "EnsureDevice2D REFUSES row-strided views outright (residency.cpp:930)".

# FINAL REPORT (complete)

Line refs: `T:` = tests/vt/test_tenstorrent_backend.cpp at a47d5dd1b (the log's line in parentheses; the
2026-12-18 binary predates two test commits). ops/ gdn/ kq/ res/ be/ = src/vt/tenstorrent/{tenstorrent_ops,
tenstorrent_gdn, tenstorrent_keepquant, tenstorrent_residency, tenstorrent_backend}.cpp. N/O = new/old-pin log.

## Table of the 15

| # | Case, assertion | NEW pin | OLD pin | Class | Evidence (kernel, how it writes `out`) | Proposed fix | Side |
|---|---|---|---|---|---|---|---|
| 1a | kAdd same-rank, `T:307` (305) `max_abs_diff<0.1` | 1.4 | 4.70165e+35 (O:53) | A (A2 symptom) | AddKernel ops:537-566: f32 in -> bf16 TILE (`res:1085-1103`), `ttnn::add` :564, CommitDevice2D :565, no widening | Widen to F32 when `out.dtype==kF32`, as ops:610 does | kernel |
| 1b | kAdd bias-broadcast, `T:339` (337) | 2.15 | 4.71158e+35 (O:61) | A | same kernel, `b` replicated via `from_vector<float>` TileSpec (ops:524-529) | same line | kernel |
| 2 | kRelu, `T:376` (374) | 1.5 | 4.71158e+35 (O:68) | A | ReluKernel ops:569-582: `ttnn::relu` :580 on the bf16 shadow, commit :581 | same line | kernel |
| 3 | kEmbedding, `T:597` (539) | 6.56262e+13 | 1.20018 (O:75) | A | EmbeddingKernel ops:640-736: bf16 ROW_MAJOR table :698, `ttnn::embedding` TILE :700-701, commit :735; only the block-quant branch widens (:694-696) | `if (out.dtype==kF32) dev_out = typecast(FLOAT32)` after :707 | kernel |
| 4 | kLayerNorm, `T:679` (621), 2 sub-cases | 1.73866 / 2.20936e+29 | 7.05202e+35 / 7.14105e+35 (O:83,91) | A | LayerNormKernel ops:789-818: `ttnn::layer_norm` :816, commit :817 | widen at :817 | kernel |
| 5 | kSiluAndMul, `T:957` (899) | 2.69785 (B run 6.29356) | 2.39598 (O:98) | A | SiluAndMulKernel ops:1257-1285: slice/silu/multiply in bf16, commit :1284 | widen at :1284 | kernel |
| 6 | kMoeSiluMul, `T:1012` (954) | 1.56048 | 0.836215 (O:105) | A | MoeSiluMulKernel ops:1296-1314, commit :1313 | widen at :1313 | kernel |
| 7 | kQkvSplit, `T:1569` (1511) | 1.55 | 1.39989 (O:112) | A | QkvSplitKernel ops:2449-2464: bf16 slices of the relu'd slot committed to f32 q/k/v :2461-2463 | widen dq/dk/dv when f32 | kernel |
| 8 | kL2Norm, `T:3358` (3170), 8 sub-cases | max_abs 0.297-0.327 | identical | A | L2NormKernel gdn:1429-1450, `DeviceRows` bf16 (:1383-1408), commit :1449 | widen at :1449 | kernel |
| 9 | kRmsNormGated, `T:3564` (3249), 16 sub-cases | 1.33-2.78 | same +/-0.3 (e.g. 1.95921 vs 1.96312) | A | RmsNormGatedKernel gdn:1458+, commit :1651 | widen at :1651 | kernel |
| 10 | kRmsNormGated committed-shadow, `T:3650` (3376) | 3.43251 | 3.43251 | A | same kernel, same commit :1651 | (same fix) | kernel |
| 11 | kGdnPostConv, `T:6758-6760` (6570-6572), 20 out=f32 sub-cases | q~0.3 k~0.3 v~1.9 | same; one sub-case 25.08/25.06/4.84e+36 (O:489) | A | GdnPostConvKernel gdn:18-96: q/k/v are bf16 tile results committed :94-96; g/beta are f32 end to end and PASS; every out=bf16 sub-case passes | widen q_dev/k_dev/v_dev when f32, before :94 | kernel |
| 12 | kMatmulBTQuantGrouped, `T:11217/11222` (11029/11034), 15 indices of P=1 N=16 K=256 E=2 enc=11 | tt=679.049 cpu=-158.25 bound=23.95; tt=0 for i=8..15 | identical | A | kq:1884-1903 expert-tower arm: `if (P == 1) assembled = std::move(outs[0])` :1889 commits the bf16 tile matmul output as-is; P>1 typecasts to F32 (:1896). 16 bf16 = 32 B cover 8 f32 slots | typecast to F32 for P==1 when out is f32 | kernel |
| 13 | EnsureDevice2D row-strided bf16 view, `T:4678` (4490): THREW | "expects contiguous rank-2" res:930 | identical | D | Test builds a [9,6144] bf16 view, stride[0]=16384 (T:4693-4700) and calls EnsureDevice2DForTest (T:4702); EnsureDevice2D VT_CHECKs contiguous first (res:929-931). No strided upload arm exists | Decide: add a row-strided bf16 bulk-upload arm, or make the case assert the refusal (as README.md:401 documents it) | kernel (capability) or test |
| 14 | kGdnStateGather/Scatter, `T:6047` (5859): THREW | ScatterRowsExact refusal gdn:1925 | identical | F (guarded real miswrite) | 7 gather_scatter steps pass (max_abs=0); the "untouched rows" step uses idx {1,3} (T:6161, call T:6188), the strictly-ascending gapped form refused by design at gdn:1906-1934 because ttnn::indexed_fill miswrites it (row k lands at id[k]+k) | Kernel: an exact elementwise scatter for the gapped form so the guard can lift. Otherwise test: use an admitted form (leaves untouched-rows unproven) | kernel (or test) |
| 15 | kMatmulBT bf16 BFP8 M=9 repeated warm calls, `T:15835` (15501), seq=2..64 (63 assertions) | 2.36108.. ; bf16-reread 2.3567 | 3.20344e+38 / inf | F; op undetermined (G) | Despite the name the case runs `PaSmallWindowSweep(rac_seeded=true,1,64)` (T:15831-15836): one RAC device write (T:15657) + PA decode (T:15484) per seq. seq=1 clean 0.00121. The same sweep with the program cache DISABLED is clean at every seq (T:16132; N:2490-2500 `garbage seqs = []`); Copy-seeded clean (N:2285) | Kernel: find the cached program that serves stale run-args on the RAC->PA path, or keep that op out of the program cache | kernel |

Values 1.4, 2.15, 1.5, 1.20018, 1.73866, 1.55 and 1.39989 equal offline predictions (bf16 pairs in the first half,
zero or benign tail) to every printed digit; every other logged value is the untouched second half of the buffer.
The stale half is HOST heap, not device DRAM: `Alloc` is `std::aligned_alloc` (be:40-47); A3 (`MALLOC_PERTURB_=176`)
fills fresh allocations with 0x4F and f32 0x4F4F4F4F = 3.47808e+09, the logged value; the issue's 7.68308e+31 is
bits 0x74726f6d = ASCII "motr". In one process the same block is re-allocated: O:61 and O:68, and B's kAdd-bcast and
kRelu, each share one value.

## 5. Grouping, ranked by (cases) x (confidence)

1. **G1, 12 cases, high confidence: missing F32 widening at commit** = cases 1-12. One pattern, 11 commit sites:
   ops:565, 581, 735, 817, 1284, 1313, 2461-2463; gdn:1449, 1651, 94-96; kq:1889-1890. A single helper that
   typecasts to FLOAT32 when `out.dtype == kF32` (the pattern of ops:610 and ops:694-696) fixes all 12 in one change.
   Do not put it in `CommitDeviceLogical2D` without a review of bf16-shadow consumers (f32 slots that feed bf16
   device chains). Score 12.
2. **G2, 1 case, high: refused scatter id form** = case 14 (kGdnStateGather/Scatter). Score 1.
3. **G3, 1 case, class high / mechanism medium: program-cache-dependent RAC->PA garbage** = case 15 (M=9). Score 1.
4. **G4, 1 case, high: test asserts an upload arm that does not exist** = case 13 (EnsureDevice2D). Score 1.

## 6. kRelu: what the repaired kernel does that ReluKernel does not

- ReluKernel ops:569-582: `EnsureDevice2D(x)` (:579) hands back a TILE BFLOAT16 shadow (`res:925-929`), `ttnn::relu`
  (:580) keeps it bf16, `CommitDevice2D(out, dev_y)` (:581) stores that bf16 shadow on an f32 slot.
- ClampSquareReluKernel ops:589-612 is identical in shape and adds exactly one statement:
  `if (out.dtype == DType::kF32) dev_y = ttnn::typecast(dev_y, ttnn::DataType::FLOAT32);` (:610), with the reason
  at :607-609, before the same commit (:611). Nothing else differs in how it writes its destination.
- That one line explains the run-to-run variation. With it the shadow is FLOAT32, so `EnsureHostBytes` takes the
  `dev.dtype() == FLOAT32` branch and memcpys n*4 bytes (res:1698-1700): every byte of the destination is written.
  Without it the next branch writes n uint16 = n*2 bytes (res:1701-1703) and `Backend::Copy` then memcpys the
  caller's n*4 (be:89-90), so the second half of the host buffer is whatever `aligned_alloc` returned.
  Evidence: A3 3.47808e+09 (= 0x4F4F4F4F, the perturb fill), A4 1.5 (= the floor with a zero tail), A1 1.5,
  A2 2.67738e+17, B 1.4411e+35; the first half is deterministic (its predicted maximum, 1.5 at slot 5, is the floor).
  The issue's class is therefore right, with one correction: the stale bytes are host heap left by the half-write,
  not device memory, and "no Synchronize" plays no part. ClampSquareRelu passes in the same process as kRelu fails
  (pre-B-neighbours.log: 4 cases, 1 passed).

## 7. Where the two pins differ

- Same assertion on both pins for all 15. Magnitude differs only through the stale half for cases 1-7 and 11
  (kGdnPostConv T=3 Hk=2 Hv=4 f32/f32/f32: old pin garbage tail).
- Case 15 (M=9/RAC sweep): same failing seqs [2..64]; new pin ~2.4 with bf16-reread 2.36, old pin 3.20344e+38 then inf.
  The dtype-width re-read does NOT clear either pin, so this case is not M1.
- Case 9 kRmsNormGated: identical maxima for 9 of 16 sub-cases, the rest differ by <=0.3 (e.g. 2.05262 vs 2.33233):
  bf16 numerics under the same half-write, not a different failure.
- Cases 8 (kL2Norm), 12 (grouped), 13 (strided), 14 (scatter): byte-identical values or messages.
- No case is new with the pin advance.

## Measurements not made read-only

1. Per-element dump of the failing slot for each G1 case (tests log only the maximum): confirms slot i ~ element 2i+1
   and shows the tail bytes. Decides cases 8, 9 and 11, where a zero tail and the pair maximum give the same number.
2. Case 7 (kQkvSplit) old pin: 1.39989 is below the 1.55 zero-tail floor, so the q tail held non-zero bytes there; a tail dump decides.
3. Case 15: bisect RAC vs PA by disabling the program cache around each op alone, and dump the cache shadow after the
   RAC write at seq=2. Names the op and whether the stale item is a run-arg or a buffer address.
4. Case 14 (scatter): a dump of the device cache after `indexed_fill` with ids {1,3} would show whether the P150 miswrite
   class still holds at both pins (the guard cites W21 measurements only).
5. The bf16-shadow-in-f32-slot question for a central fix: which production consumers read an f32 slot's bf16 shadow
   on device. Needed before moving the widening into `CommitDeviceLogical2D`.
