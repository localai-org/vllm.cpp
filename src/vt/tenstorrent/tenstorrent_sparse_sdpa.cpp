// kDsaSparseSdpa — the Tenstorrent arm of the packed-row sparse SDPA consumer
// (nemochonk-nano-tt-w9-device-fp8, stage 2; BACKEND-TENSTORRENT). Its own TU
// in the vllm_tenstorrent_ops object library, the tenstorrent_gdn.cpp pattern:
// the op pulls `sparse_sdpa.hpp` and nothing else new, so the matmul.hpp /
// nlohmann ABI hazard the object library split exists for (CMakeLists.txt
// "tenstorrent_ops.cpp is the ONE exception") never gains a second front.
//
// The op is the stage-1 probe's execution contract, byte for byte:
//   q       FP8/bf16 [1, H, S, K_DIM] ROW_MAJOR — here bf16, the fork consumer's
//           model dtype, with the latent half zero-filled by the composition
//           (probe_sdpa_exec.cpp phase B's fork-mapped q framing);
//   kv      ONE byte-addressed FP8_E4M3 tensor [1, 1, T, row_bytes] ROW_MAJOR,
//           the packed SCALED_FP8 rows staged VERBATIM (the staging roundtrip
//           was byte-exact in every scaled probe phase);
//   indices [1, 1, S, TOPK] UINT32 ROW_MAJOR — the vt i32 selection reinterpreted
//           bit-for-bit (-1 IS 0xFFFFFFFF), sentinel tail contiguous;
//   out     BF16 [1, H, S, v_dim] ROW_MAJOR, committed into the vt out tensor.
// The dispatch wrapper (vt::DsaSparseSdpa) has already validated the row
// geometry, the producer preconditions, and the scale window; this kernel
// re-checks shapes cheaply and stages.

#include "vt/tenstorrent/tenstorrent_internal.h"

#include <ttnn/operations/transformer/sdpa/sparse_sdpa.hpp>

namespace vt::tenstorrent {
namespace {

// One FP8_E4M3 ROW_MAJOR operand, packed bytes verbatim, on device — the
// StageFp8E4M3 body (tenstorrent_staging.cpp:56) minus the never-destroyed
// residency registry: these rows are a per-forward transient.
ttnn::Tensor StageFp8Bytes(const void* host, uint32_t rows, uint32_t cols,
                           MeshDevice& device) {
  const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  std::vector<uint8_t> bytes(static_cast<const uint8_t*>(host),
                             static_cast<const uint8_t*>(host) + n);
  auto spec = tt::tt_metal::TensorSpec(
      tt::tt_metal::Shape({rows, cols}),
      tt::tt_metal::TensorLayout(ttnn::DataType::FP8_E4M3,
                                 tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR),
                                 tt::tt_metal::MemoryConfig{}));
  // The raw bytes ARE the tensor's physical encoding (one fp8 byte per
  // element, row-major) — no value conversion anywhere on this path.
  ttnn::Tensor host_tensor(tt::tt_metal::HostBuffer(std::move(bytes)), spec);
  return host_tensor.to_device(&device, spec.memory_config());
}

void DsaSparseSdpaKernel(Queue& q, Tensor& out, const Tensor& q_states,
                         const Tensor& kv_rows, const Tensor& indices,
                         const DsaSparseSdpaArgs& args) {
  TT_OP_TRACE("DsaSparseSdpa");
  VT_CHECK(q_states.rank == 3 && kv_rows.rank == 2 && indices.rank == 2 &&
               out.rank == 3,
           "tenstorrent kDsaSparseSdpa: q [H,S,K_DIM], kv [T,row_bytes], "
           "indices [S,topk], out [H,S,v_dim]");
  VT_CHECK(q_states.dtype == DType::kBF16 && out.dtype == DType::kBF16 &&
               kv_rows.dtype == DType::kI8 && indices.dtype == DType::kI32,
           "tenstorrent kDsaSparseSdpa: bf16 q/out, kI8 packed rows, i32 indices");
  VT_CHECK(q_states.IsContiguous() && kv_rows.IsContiguous() &&
               indices.IsContiguous() && out.IsContiguous(),
           "tenstorrent kDsaSparseSdpa: every operand must be contiguous");
  const int64_t heads = q_states.shape[0];
  const int64_t seq = q_states.shape[1];
  const int64_t k_dim = q_states.shape[2];
  const int64_t tokens = kv_rows.shape[0];
  const int64_t row_bytes = kv_rows.shape[1];
  const int64_t topk = indices.shape[1];
  const int64_t v_dim = args.v_dim;
  VT_CHECK(out.shape[0] == heads && out.shape[1] == seq && out.shape[2] == v_dim,
           "tenstorrent kDsaSparseSdpa: out shape mismatch");
  VT_CHECK(indices.shape[0] == seq, "tenstorrent kDsaSparseSdpa: indices rows != seq");
  VT_CHECK(v_dim > 0 && v_dim % 512 == 0 && v_dim < k_dim,
           "tenstorrent kDsaSparseSdpa: v_dim must be a positive multiple of "
           "512 below K_DIM (sparse_sdpa_device_operation.cpp:134-142 @ pin)");

  EnsureHost(q_states);
  EnsureHost(kv_rows);
  EnsureHost(indices);
  MeshDevice& device = SharedMeshDevice();

  // q: [H, S, K_DIM] bf16 host bits -> the pin's [1, H, S, K_DIM] ROW_MAJOR.
  // The bits ARE bf16's encoding (StageBf16's verbatim rule), so the span
  // reinterpret is the conversion.
  const size_t q_values = static_cast<size_t>(heads) * seq * k_dim;
  const ttnn::Tensor dev_q = ttnn::Tensor::from_span(
      ttsl::Span<const bfloat16>(reinterpret_cast<const bfloat16*>(q_states.Ptr<uint16_t>()),
                                 q_values),
      SpecOf(tt::tt_metal::Shape({1u, static_cast<uint32_t>(heads),
                                  static_cast<uint32_t>(seq),
                                  static_cast<uint32_t>(k_dim)}),
             ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR),
      &device);

  // kv: the packed rows verbatim (the probe's kv staging; its roundtrip was
  // byte-exact — the aligned_page_size padding is invisible to the op).
  const ttnn::Tensor dev_kv =
      StageFp8Bytes(kv_rows.data, static_cast<uint32_t>(tokens),
                    static_cast<uint32_t>(row_bytes), device);

  // indices: the vt i32 -1 sentinel IS the pin's 0xFFFFFFFF — same bits, one
  // reinterpretation, no value conversion.
  const int32_t* sel = indices.Ptr<int32_t>();
  const size_t n_sel = static_cast<size_t>(seq) * topk;
  std::vector<uint32_t> sel_host(n_sel);
  for (size_t i = 0; i < n_sel; ++i) {
    VT_CHECK(sel[i] >= -1, "tenstorrent kDsaSparseSdpa: sentinel must be -1");
    sel_host[i] = static_cast<uint32_t>(sel[i]);
  }
  const ttnn::Tensor dev_idx = ttnn::Tensor::from_vector<uint32_t>(
      std::move(sel_host),
      SpecOf(tt::tt_metal::Shape({1u, 1u, static_cast<uint32_t>(seq),
                                  static_cast<uint32_t>(topk)}),
             ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR),
      &device);

  ttnn::Tensor dev_out = ttnn::transformer::sparse_sdpa(
      dev_q, dev_kv, dev_idx, static_cast<uint32_t>(v_dim),
      ttnn::transformer::SparseKVFormat::SCALED_FP8, args.scale,
      static_cast<uint32_t>(args.k_chunk_size));

  CommitDeviceLogical2D(out, std::move(dev_out),
                        static_cast<uint32_t>(heads * seq),
                        static_cast<uint32_t>(v_dim));
  (void)q;
}

}  // namespace

// Declared in tenstorrent_internal.h; registered beside the other DSA ops in
// tenstorrent_ops.cpp's registrar. The kernel body is shape-generic in S vs T
// (the op contract separates kv [T, row_bytes] from indices [S, topk]), so
// stage 3's decode arm is the SAME body: the decode identity is the wrapper's
// decode-shape contract and the op id, not a second kernel.
void DsaSparseSdpaKernelEntry(Queue& q, Tensor& out, const Tensor& q_states,
                              const Tensor& kv_rows, const Tensor& indices,
                              const DsaSparseSdpaArgs& args) {
  DsaSparseSdpaKernel(q, out, q_states, kv_rows, indices, args);
}

void DsaSparseSdpaDecodeKernelEntry(Queue& q, Tensor& out, const Tensor& q_states,
                                    const Tensor& kv_rows, const Tensor& indices,
                                    const DsaSparseSdpaArgs& args) {
  DsaSparseSdpaKernel(q, out, q_states, kv_rows, indices, args);
}

}  // namespace vt::tenstorrent
