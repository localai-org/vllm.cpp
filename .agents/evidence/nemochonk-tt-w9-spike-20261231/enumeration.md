# W9 spike — the FP8-surface enumeration at the pin (probe 1, no device)

Pin `9cca6a3e893c625085ba2b51efc9691eda72841e` (tt-metal, branch
`vllm-cpp-pin/20261218`). Provenance caveat: the installed runtime the probes
executed against embeds commit `6d4d8323dc` = the pin + 3 commits
(`git rev-list --count 9cca6a3e893..6d4d8323dc` = 3), and every file cited
below is byte-identical across those 3 commits (`git diff 9cca6a3e893
6d4d8323dc -- <file>` empty for each). Header citations use the install tree
the probe compiled against; `.cpp` citations use the pin blob at
`/tmp/ttmetal-freshen-20261218/src` (`git show 9cca6a3e893:<path>`), the same
bytes as the src worktree HEAD for every cited file.

Device the probes ran on: P150, KMD 2.11.1, firmware bundle 19.15.0, UMD
reports `architecture: blackhole` — the enum's "Blackhole only" caveat names
THIS arch.

## The DataType enum

`install/include/tt-metalium/memory/tensor/tensor_types.hpp:20-38`
(pin-identical):

| value | name | status at this pin |
|---|---|---|
| 0 | BFLOAT16 | universal carrier |
| 3 | BFLOAT8_B | block-float, TILE only (see below) |
| 4 | BFLOAT4_B | block-float, TILE only |
| **8** | **FP8_E4M3** | **present**; "WARNING: narrowly supported — Blackhole only, ROW-MAJOR only for now, used exclusively by the DeepSeek V3 prefill combine and dispatch ops" (`tensor_types.hpp:29-31`) |
| 10-17 | MXFP8_E4M3, MXFP8_E5M2, MXFP6_*, MXFP4, MXINT8, MXINT4, MXINT2 | "OCP microscaling … Quasar only, TILE layout only" (`tensor_types.hpp:33`) — NOT Blackhole, excluded |

So: a native E4M3 storage dtype exists at this pin, and the card the spike
targets is the arch it names. MX formats are out.

## Layout and creation constraints

- FP8_E4M3 device tensors are **ROW_MAJOR only**:
  `tt_metal/impl/tensor/spec/tensor_spec.cpp:164-172` @ pin —
  `TT_FATAL(layout == Layout::ROW_MAJOR, "Only ROW_MAJOR layout is supported for FP8_E4M3 dtype!")`,
  with the note that arch validation is each producer op's job and the dtype
  is "produced exclusively as the row-major output of the DeepSeek V3 Prefill
  combine op".
- BFLOAT8_B / BFLOAT4_B are **TILE only**:
  `tensor_spec.cpp:151` (`"Only TILE layout is supported for BFLOAT8_B dtype!"`).
- `full`/`zeros`/`ones` **reject** FP8_E4M3 host-side construction:
  `ttnn/cpp/ttnn/operations/creation/creation.cpp:272-276` @ pin —
  `"full/zeros/ones: FP8_E4M3 is an output-only dtype … host-side construction via fill is not supported."`
  A byte-exact host FP8_E4M3 tensor is still constructible via the raw
  `Tensor(HostBuffer, TensorSpec)` constructor (`ttnn/api/ttnn/tensor/tensor.hpp:69`)
  over `std::vector<::float8_e4m3>` (`float8_e4m3` is a GLOBAL-namespace class,
  `tt-metalium/data_formats/float8.hpp:12-30`, with `from_bits`/`to_bits`).
  That is what probe 2 does.
- Readback is restricted too: `Tensor::to_vector<uint8_t>()` on an FP8_E4M3
  tensor aborts (`"Unsupported data type for to_vector: got DataType::FP8_E4M3,
  expected: DataType::UINT8"`, `tt_metal/impl/tensor/host_tensor_factory.cpp:220`
  @ pin, hit live in the first probe2 run). Byte-exact readback goes through
  `cpu()` then `host_tensor().buffer().apply(...)`, pulling
  `HostBuffer::view_bytes()` per shard inside the callback — what the fixed
  probe 2 does (`probe_elementwise_fp8.cpp:132-145`); the direct
  `buffer().get_shard(MeshCoordinate)` route SEGFAULTS on the `cpu()`'d
  tensor (`device-run3-getshard-segv.log`).
- The host E4M3 codec shipped at the pin is E4M3FN with the HW semantics
  already mirrored host-side: no inf (clamp to ±448 = 0x7E/0xFE), canonical NaN
  only at 0x7F, subnormals flushed to zero on encode —
  `tt_metal/impl/data_format/float8.cpp` @ pin (`fp32_to_fp8_e4m3_bits`,
  "HW does not support FP8 subnormals … flushes them to zero").

## Which core ops accept FP8_E4M3 at the pin

`git grep FP8_E4M3 9cca6a3e893` over non-test, non-model paths lands on:

| op family | accepts FP8_E4M3? | citation @ pin |
|---|---|---|
| typecast (device) | YES, in and out | `ttnn/cpp/ttnn/operations/copy/typecast/typecast.cpp:61` (`output_dtype == DataType::FP8_E4M3 or input_dtype == DataType::FP8_E4M3` forces fp32 dest acc) |
| data movement (tilize, to_layout, copy, pad, reshape plumbing) | storage-level yes (row-major) | `tilize/device/tilize_*_program_factory.cpp`, `data_movement/common/common.cpp`, `copy/device/copy_device_operation.cpp` |
| unary eltwise | sizing hook only — no unary op consumes FP8 input beyond typecast's shared device op | `eltwise/unary/device/unary_device_operation.cpp:355` (a `sizeof(float8_e4m3)` output-page case) |
| binary eltwise (`mul`, `add`) | **NO** — no FP8_E4M3 reference anywhere under `eltwise/binary/` (absence proven by `git grep FP8_E4M3 9cca6a3e893 -- 'ttnn/cpp/ttnn/operations/eltwise/binary*'` → empty) | absence |
| **matmul** | **NO FP8 arm.** Only config-hook mentions; the device op's precision branches enumerate BFLOAT8_B/BFLOAT4_B pairs and MXFP4 pairs, never FP8_E4M3 | `operations/matmul/device/matmul_device_operation.cpp:3829-3833` (`are_inputs_low_precision_df` = BFLOAT8_B/BFLOAT4_B only), `:2851` (MXFP4 pair); the FP8_E4M3 hits in `matmul/config/model/matmul_model_hook.cpp:108-110` are a model-config heuristic, not op validation |
| **sparse_sdpa / sparse_sdpa_msa** | **YES — the DeepSeek DSA attention op** | `ttnn/cpp/ttnn/operations/transformer/sdpa/sparse_sdpa.hpp:14-18` (`enum class SparseKVFormat { BF16, FP8_E4M3, SCALED_FP8 }`), `:20-22` ("Sparse MLA prefill (DeepSeek DSA), Blackhole single-chip"; q/kv "bf16 or fp8_e4m3 ROW_MAJOR"), `:57-62` (SCALED_FP8 contract, below) |
| quasar deepseek_prefill combine/dispatch (the enum's named producers) | yes, as producers/consumers | `ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/*` |

## The two FP8-bearing compute surfaces, in one line each

1. **`bfp8_b` tiles** (BFLOAT8_B): a matmul-consumable FP8-ish format, but
   block-float with ONE shared exponent per 16 elements
   (`tt_metal/impl/data_format/bfloat8.cpp:133` @ pin —
   `exponent_index = (data_index >> 4) + …`), implicit (derived from the data
   at pack time), TILE layout only.
2. **`sparse_sdpa` with `SCALED_FP8`**: per-token packed rows
   `[v_dim FP8 latent bytes | v_dim/128 FP32 scales | K_DIM-v_dim BF16 RoPE]`
   (656 logical bytes for the DSA 512+64 geometry), "Every scale must be a
   power of two from 2^-23 to 2^7 (per_token_cast_to_fp8 with
   round_scale_to_power_of_two=True …)" — `sparse_sdpa.hpp:57-62` @ pin.
   That is the fork's scheme (per-token fp8 rows, per-128 power-of-two UE8M0
   scales) as a first-class op input, gathered and scale-applied in-op.

## Granularity vs the fork's row (the spec-critical question)

The fork's NemoChonk FP8 KV row is 528 bytes =
`[K e4m3 (256) | V e4m3 (256) | 4 fp32 scales]`, one power-of-two scale per
128 values (`/tmp/nemochonk-fork` @ 16916ca8,
`vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py:6-16`;
the FP8 score consumer is `csrc/cpu/sgl-kernels/paged_mqa_logits.cpp`).
The in-tree codec that stores these bytes is `vt::QuantE4m3Ue8m0Groups` /
`vt::WriteFp8DsMlaRow` (`include/vt/fp8_kv.h:110-196`), pinned by
`tests/vt/test_ops_dsa_indexer.cpp:1021-1092`.

- `bfp8_b` cannot carry that placement: its exponent granularity is 16
  elements and is data-derived, not model-provided. A per-128 scale would have
  to be applied by pre-scaling the tile (host repack) — the probe measures the
  resulting error profiles of both schemes on the same row.
- `sparse_sdpa::SCALED_FP8` matches the SCHEME (per-token packed fp8 +
  per-128 power-of-two fp32 scales) but not the NemoChonk layout: the pin's
  row interleaves latent | scales | RoPE (656 B for 512+64), the fork's is
  [K|V|4 scales] (528 B for 256+256). Geometry adaptation is W9-wave design
  work, not a spike deliverable.
