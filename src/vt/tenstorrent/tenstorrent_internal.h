// Tenstorrent internal seam shared by the tenstorrent_ops.cpp split TUs
// (BACKEND-TENSTORRENT-SPLIT stage 1). Content moved verbatim from
// tenstorrent_ops.cpp: the include/forward-declaration preamble, the
// file-local capture flag / caches / staging counters (now inline), the
// BufferSlot slot table, and the host/device residency declarations.
#ifndef VT_TENSTORRENT_TENSTORRENT_INTERNAL_H_
#define VT_TENSTORRENT_TENSTORRENT_INTERNAL_H_

// merged qkv already has a resident shadow (post MatmulBT), else host memcpy.
#include "vt/backend.h"
#include "vt/cpu/cpu_threadpool.h"
#include "vt/dtype.h"
#include "vt/ops.h"
#include "vt/quant.h"
// This OBJECT library is not the `vllm` target, so it does not inherit the
// PUBLIC VLLM_CPP_TENSTORRENT define. Force the real declarations; the
// header's inline no-ops are only for CPU/Vulkan/Windows TUs.
#ifndef VLLM_CPP_TENSTORRENT
#define VLLM_CPP_TENSTORRENT
#endif
#include "vt/tenstorrent/tenstorrent_device.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <execinfo.h>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <ttnn/tensor/tensor.hpp>
#include <ttnn/core.hpp>
// W4 lever 1 (#2107): the bulk bf16 upload hands the master's own bytes to
// ttnn::Tensor::from_span<bfloat16> — these two headers provide the element
// type and the span view it takes.
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt_stl/span.hpp>
// W5 (#2244): the persistent staging route re-uploads through tt-metal's
// in-place H2D (ttnn::copy_to_device) instead of a fresh from_span creation.
#include <tt-metalium/observability/memory_reporter.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/tensor/shape/shape.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/operations/normalization/layernorm/layernorm.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <ttnn/operations/transformer/sdpa_decode/sdpa_decode.hpp>
#include <ttnn/operations/transformer/sdpa_config.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/common/queue_id.hpp>
// experimental/paged_cache pulls op_profiler which expects a 6-arg
// ___tracy_alloc_srcloc (with color); the TracyC.h on this tree only has 5-arg.
// Temporarily disable Tracy for this include chain so the op headers compile.
#ifdef TRACY_ENABLE
#undef TRACY_ENABLE
#define VT_RESTORE_TRACY_ENABLE 1
#endif
#include <ttnn/operations/experimental/paged_cache/paged_cache.hpp>
#include <ttnn/operations/experimental/plusone/plusone.hpp>
#include <ttnn/operations/core/to_memory_config/to_memory_config_op.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp>

// Forward declare clone (header not in installed includes)
namespace ttnn { Tensor clone(const Tensor&, const std::optional<DataType>&, const std::optional<MemoryConfig>&, const std::optional<DeviceComputeKernelConfig>&); }
// chunked_scaled_dot_product_attention lives in sdpa.hpp and
// ttnn::transformer::chunk_gated_delta_rule in its own op header, but neither
// is in the installed TT-NN include set at our pin; both symbols are exported
// by TTNN::TTNN's _ttnncpp.so. Forward-declare, link via TTNN (same doctrine
// as clone above).
namespace ttnn::transformer {
// chunk_gated_delta_rule's program-config types (chunk_gated_delta_rule_config.hpp)
// are not installed either, so mirror them here exactly: the parameter type is
// part of the symbol's mangled name, and std::variant is transparent in it. These
// definitions are token-identical to the upstream header to stay ODR-clean.
struct ChunkGdnMonoProgramConfig {};
struct ChunkGdnPhasedProgramConfig {
    bool use_mcast = true;
    bool scan_serial = false;
    bool prep_serial = false;
};
struct ChunkGdnFusedProgramConfig {
    std::optional<uint32_t> num_producers;
    std::optional<uint32_t> num_receivers;
    std::optional<bool> row_local;
    std::optional<uint32_t> handoff_depth;
    bool unicast = true;
    bool posted = false;
    std::optional<bool> producer_pool;
    std::optional<float> pool_extra_share;
    bool handoff_checks = false;
    uint32_t handoff_fault = 0;
    std::optional<uint32_t> wave_heads;
};
using ChunkGdnProgramConfig =
    std::variant<ChunkGdnMonoProgramConfig, ChunkGdnPhasedProgramConfig, ChunkGdnFusedProgramConfig>;
enum class ChunkGdnWyInverse : uint32_t { AUTO = 0, HORNER = 1, FORWARD_SUBSTITUTION = 2 };

ttnn::Tensor chunked_scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q, const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v, const ttnn::Tensor& page_table_tensor,
    int64_t chunk_start_idx, std::optional<float> scale = std::nullopt,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config = std::nullopt,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    std::optional<ttnn::operations::transformer::PagedCacheGeometryOverride>
        paged_cache_geometry = std::nullopt,
    // Added at the bfd2468bf19 pin; both default to the old (absent) behavior.
    std::optional<uint32_t> sliding_window_size = std::nullopt,
    const std::optional<ttnn::Tensor>& attention_sink = std::nullopt);
// The GDN chunked scan (BACKEND-TENSTORRENT-GDN W1): the pinned source tree
// carries ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/
// chunk_gated_delta_rule.hpp; the signature below mirrors it 1:1. At the
// bfd2468bf19 pin `use_mcast` moved into ChunkGdnPhasedProgramConfig and the
// op gained program_config, wy_inverse and num_key_heads.
std::tuple<ttnn::Tensor, std::optional<ttnn::Tensor>> chunk_gated_delta_rule(
    const ttnn::Tensor& q, const ttnn::Tensor& k, const ttnn::Tensor& v,
    const ttnn::Tensor& g, const ttnn::Tensor& beta,
    std::optional<float> scale = std::nullopt,
    const std::optional<ttnn::Tensor>& initial_state = std::nullopt,
    bool output_final_state = false, uint32_t chunk_size = 64,
    bool use_qk_l2norm = false, bool output_head_major = false,
    const std::optional<ChunkGdnProgramConfig>& program_config = std::nullopt,
    ChunkGdnWyInverse wy_inverse = ChunkGdnWyInverse::AUTO,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    const std::optional<ttnn::Tensor>& eye = std::nullopt,
    const std::optional<ttnn::Tensor>& tril = std::nullopt,
    const std::optional<ttnn::Tensor>& ones = std::nullopt,
    const std::optional<ttnn::Tensor>& masks = std::nullopt,
    std::optional<uint32_t> num_key_heads = std::nullopt);
}  // namespace ttnn::transformer
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>  // create_device_tensor, copy_to_device
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/utils/work_split.hpp>
// W4b int8-dot (#3031): the raw below-ttnn device kernel path. The host API
// (CreateProgram/CreateKernelFromString/CreateCircularBuffer/SetRuntimeArgs),
// the program/workload types, the data-movement kernel config, the CB config,
// and the mesh-aware TensorAccessorArgs — the last so the kernel reads the
// staged PACKED words / ROW_MAJOR activation / f32 out through tt-metal's own
// bank-interleave math instead of hand-rolled DRAM addressing.
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "tt_tensor_spec_compat.hpp"
#include <filesystem>
// Exact row gather/scatter for the GDN caches (BACKEND-TENSTORRENT-GDN W2):
// ttnn::gather (data_movement/gather/gather.hpp) and ttnn::indexed_fill
// (indexed_fill/indexed_fill.hpp) are not in the installed include set at our
// pin; the declarations below mirror the source-tree signatures 1:1 (same
// doctrine as the transformer declarations above — the symbols are exported
// by _ttnncpp.so).
namespace ttnn {
Tensor gather(const Tensor& input_tensor, int8_t dim,
              const Tensor& input_index_tensor, bool sparse_grad,
              const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
              std::optional<Tensor> optional_output_tensor = std::nullopt,
              const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids =
                  std::nullopt);
Tensor indexed_fill(const Tensor& batch_id, const Tensor& input_tensor_a,
                     const Tensor& input_tensor_b,
                     const std::optional<tt::tt_metal::MemoryConfig>& memory_config =
                         std::nullopt,
                     int64_t dim = 0);
// data_movement/transpose/transpose.hpp is also outside the include set.
Tensor transpose(const Tensor& input_tensor, int64_t dim1, int64_t dim2,
                 float pad_value = 0.0f);
}  // namespace ttnn
#ifdef VT_RESTORE_TRACY_ENABLE
#define TRACY_ENABLE 1
#undef VT_RESTORE_TRACY_ENABLE
#endif


namespace vt::tenstorrent {

// Bisection diagnostic: logs op entry during capture (VT_TT_TRACE_DEBUG).
#define TT_OP_TRACE(name)                                          \
  do {                                                             \
    if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr &&             \
        tt_capture_active())                                       \
      std::fprintf(stderr, "[TT-OP] %s\n", name);                  \
  } while (0)

// ---- Host/device residency -------------------------------------------------
// vt::Tensor.data is always a host pointer from Backend::Alloc. A shadow map
// (Metal AllocMap shape) holds an optional device-resident ttnn::Tensor for
// that host base so multi-op chains need not download after every matmul.

// File-scope capture flag (flipped by TraceBeginCapture/TraceEndCapture) so the
// residency helpers below can detect readbacks during capture (ttnn prohibits
// them). Defined here, before the helpers that query it.
inline bool& tt_capture_active() {
  static bool b = false;
  return b;
}

// Capture-safe reshape (W4 of the capture-warmup redesign): BOTH passes run
// the FREE ttnn::reshape, always. The member-view branch this replaced
// relabeled the capture pass's tensors with the ORIGINAL padded shape (the
// double-failure `return t` fallback returned the input unchanged), so the
// first consumer saw a different spec than every warmed program — the
// mid-capture program-cache miss ("Cannot load new binaries during trace
// capture") the rows2d scatter fatalled on
// (ISSUE-LOCAL-01M3918KQ580Z3NHVRNXVF15FZ). One code path in both passes
// makes the capture's reshape spec IDENTICAL to the eager warmup's by
// construction: the free reshape is a program-cache HIT under capture (the
// eager step created the program for the same input/output spec), and a spec
// the warmup did NOT warm fatals LOUDLY at the miss — which is the W4 audit's
// divergence detector, not a defect to paper over. The free reshape's own
// to_device runs only on the program-creation (cache-miss) path, which the
// loud fatal names anyway; the metadata-view (same-tile-count) cases launch
// no program in either pass.
inline ttnn::Tensor CaptureSafeReshape(const ttnn::Tensor& t, const ttnn::Shape& shape) {
  return ttnn::reshape(t, shape);
}

// KEEPQUANT W3 capture-safety probe (tenstorrent_device.h): staging writes the
// keep-quant decode performed while a capture was active. The staged arm must
// hold this at zero across a captured run (the W3 red-first test reads it).
// The counter lives at internal linkage; the accessors below the file's
// anonymous namespace give the parity/test TUs the external surface.
inline std::atomic<int64_t>& KeepQuantCaptureStagingWritesCounter() {
  static std::atomic<int64_t>* c = new std::atomic<int64_t>(0);  // never destroyed (#1486)
  return *c;
}

// W4a wave-3a: the E=1 slice-decode chunk-rows override (0 = production
// policy). Internal linkage; the ForTest setter below the anonymous
// namespace is the external surface (the staging-counter pattern).
inline std::atomic<int64_t>& KeepQuantChunkRowsOverride() {
  static std::atomic<int64_t> v{0};
  return v;
}

// ITEM 5 (rope): persistent device cos/sin (expanded per head), built OUTSIDE
// capture and ttnn::copy'd in-region — the UploadRows in RopeApplyDeviceNeox
// was the enqueue_write that killed capture at mid-layer-0. The cache is
// keyed by (tokens*heads, half) + the exact host cos/sin CONTENT: if the
// step's positions changed the table, we must NOT silently reuse a stale
// cached tensor — during capture that is a hard error (the driver must warm
// the new table first, the SizeSlot::Refresh pattern).
inline std::mutex& RopeCSMutex() {
  static std::mutex m;
  return m;
}
struct RopeCSEntry {
  ttnn::Tensor cos;
  ttnn::Tensor sin;
  std::vector<float> cos_host;  // content identity for the reuse check
};
inline std::map<std::string, RopeCSEntry>& RopeCSCache() {
  // Every cache accessor in this file follows this shape: the singleton is
  // HEAP-ALLOCATED and deliberately never destroyed (#1486). A static-storage
  // ttnn::Tensor dies in a __run_exit_handlers destructor that unwinds AFTER
  // tt-metal's own teardown — its deallocate reaches GraphTracker::is_enabled()
  // on a torn-down tracker and the process SIGSEGVs after an all-green
  // summary. The destructor registered at first use is always NEWER in the
  // LIFO exit order than any drain we could register at load, so an exit hook
  // cannot fix this; not destroying the cache does. The OS reclaims the pages;
  // the device teardown frees the allocations it backs.
  static std::map<std::string, RopeCSEntry>* c = new std::map<std::string, RopeCSEntry>();
  return *c;
}
inline std::string RopeCSKey(uint32_t th, uint32_t half) {
  return std::to_string(th) + "x" + std::to_string(half);
}

inline std::mutex& AttnCSMutex() {
  static std::mutex m;
  return m;
}
// kAttnQkNormRopeGate's per-step cos|sin table [T, rot] f32 TILE at a fixed
// device address. Same doctrine as RopeCSCache above: content-keyed, and a
// captured op must never see the tensor replaced under it — the refresh is an
// in-place copy_to_device (WarmRopeCosSin's).
struct AttnCSEntry {
  ttnn::Tensor cs;
  std::vector<float> cs_host;  // content identity for the reuse check
};
inline std::map<std::string, AttnCSEntry>& AttnCSCache() {
  // Heap-allocated, never destroyed (#1486 — every cache accessor here).
  static std::map<std::string, AttnCSEntry>* c =
      new std::map<std::string, AttnCSEntry>();
  return *c;
}
inline std::string AttnCSKey(uint32_t t, uint32_t rot) {
  return std::to_string(t) + "x" + std::to_string(rot);
}

inline std::mutex& ZeroCacheMutex() {
  static std::mutex m;
  return m;
}
inline std::map<std::string, ttnn::Tensor>& ZeroCache() {
  static std::map<std::string, ttnn::Tensor>* c = new std::map<std::string, ttnn::Tensor>(); // never destroyed (#1486)
  return *c;
}
inline std::string ZeroCacheKey(const ttnn::Shape& shape, ttnn::DataType dt,
                         ttnn::Layout lt) {
  std::string k;
  for (auto d : shape.view()) k += std::to_string(d) + "x";
  k += std::to_string(static_cast<int>(dt)) + "x" +
       std::to_string(static_cast<int>(lt));
  return k;
}

struct BufferSlot {
  void* host = nullptr;
  size_t bytes = 0;
  std::optional<ttnn::Tensor> device;
  uint32_t dev_rows = 0;
  uint32_t dev_cols = 0;
  bool host_current = true;    // host bytes match the latest value
  bool device_current = false; // device tensor matches the latest value
  // #2812: the gemma (w+1) F32 baked affine form, staged once and reused.
  // Separate from `device` (the raw BF16 form EnsureAffine1D caches) so a
  // non-gemma consumer of the same buffer never reads the +1 values. The
  // per-call transient upload this replaces is a host write, which a trace
  // capture forbids — the Qwen3.5 captured arm fatalled here on every norm.
  std::optional<ttnn::Tensor> gemma_device;
  // tenant (MarkScratchAcquired) and no producer has established its content
  // yet. The resident allocation and the host bytes both hold the PREVIOUS
  // tenant's bytes — undefined for the new tenant, whose pending device op
  // overwrites the buffer it is served. EnsureDevice2D therefore stages
  // NOTHING for a reserved slot: it serves the resident persistent buffer at
  // the same geometry, or hands out an empty one at a new geometry. Restage
  // semantics: the service ALIASES the slot's persistent buffer in place (W5)
  // — no fresh snapshot is created. The shadow-installing transitions clear
  // the flag (CommitHost, MarkHostWritten, the device commits, the staging
  // commits, the memset/copy arms); paths that install content without
  // spending it (the plain staging arm, the embed-table patch) are still safe
  // because they set device_current, and the reserved arm refuses whenever
  // device_current is set — a leaked flag can cost a restage but never
  // discards a live shadow (the #2282 drift: a stale [5,1024] persistent
  // served over a live [8,256] commit poisoned prompt 1's first token).
  bool device_reserved = false;
  // BACKEND-TENSTORRENT-GDN W2: the conv-state shadow is stored TIME-MAJOR
  // ([sl+1, slots*C], one scratch row) because ttnn slice/concat are exact on
  // dim 0 only at this pin (sub-tile last-dim slice/concat is broken — see
  // the W2 evidence). When set, host materialization transposes back into
  // the caller's [slots, C, sl] byte order. Cleared by every commit/host
  // write that replaces the shadow with a different layout.
  bool conv_transposed = false;
  uint32_t conv_slots = 0, conv_c = 0, conv_sl = 0;
  // BACKEND-TENSTORRENT-QWEN35 W5 (#2244): the slot's PERSISTENT staged-device
  // buffer. Allocated once per (slot, staging geometry) by the bulk bf16 arm
  // and rewritten IN PLACE through the mesh command queue on every later
  // staging, so an identical-geometry upload no longer pays from_span's fresh
  // MeshBuffer allocation / tensor creation path. `device` above remains the
  // consumer-visible shadow (dropped by every host write, replaced by commits
  // and reshapes); `persistent` survives those drops and holds the resident
  // device allocation. Its content is only ever observed through a shadow
  // that a full staging write has just refreshed, so a stale resident buffer
  // is unreachable. The slot lives in the never-destroyed Slots() map
  // (#1486), so the tensor is never destroyed after tt-metal teardown.
  std::optional<ttnn::Tensor> persistent;
  uint32_t persist_rows = 0, persist_cols = 0;
  // The f32 twin of a block-encoded weight, decoded once and reused. The
  // hyper-connection mix decodes its three constant weight matrices on every
  // call (a ~20-launch keep-quant chain each) although they never change; the
  // twin is the same tensor the decode produced, so the numerics are
  // bit-identical and only the launches disappear. Keyed by the view's own
  // address plus its geometry (one stored tensor can serve two views, e.g.
  // down and inject, and two views of one shape are still different data), and
  // cleared
  // by every event that can replace this slot's bytes: MarkHostWritten (an
  // in-place rewrite), MarkScratchAcquired (a new tenant) and the slot's own
  // destruction on UnregisterHostBuffer.
  struct DecodedF32View {
    uintptr_t view = 0;  // the view's own address inside this slot
    uint32_t rows = 0, cols = 0;
    DType enc = DType::kF32;
    ttnn::Tensor device;
  };
  std::vector<DecodedF32View> decoded_f32;
};

// ---- Persistent weight-view staging (TILE BF16 on device) ------------------
ttnn::Tensor EnsureDevice2D(const Tensor& t, MeshDevice& device);
// MatmulBT receives interior weight views: the packed GDN projections are
// Slice'd per call (qwen3_5.cpp qkvz/z splits), and EnsureDevice2D refuses to
// serve an interior view from the base's tracked staging (W2c: those are the
// wrong offset's bytes). The view therefore re-staged anonymously on every
// call — a per-call host write that trace capture forbids (#2812: the
// Qwen3.5-0.8B captured battery fatalled in exactly this arm, fd_mesh_command_queue.cpp:760,
// 2/2 deterministic) and a pure eager tax. Key the shadow by the VIEW's own
// data pointer plus its geometry: a view's address is stable for the model's
// lifetime (the parent host buffer outlives the step loop), and a recycled
// address must also match rows x cols to collide. Weight windows are
// immutable after load; if a mutable weight window ever appears, its parent's
// MarkHostWritten must drop the views' shadows the way DropEmbedTableShadow
// does for the vocab table.
struct WeightViewShadow {
  std::optional<ttnn::Tensor> device;
  uint32_t rows = 0, cols = 0;
};

inline std::string DevShapeStr(const ttnn::Tensor& t) {
  const auto s = t.logical_shape();
  std::string r;
  for (uint32_t i = 0; i < s.rank(); ++i) {
    if (i != 0) r += 'x';
    r += std::to_string(s[i]);
  }
  r += " dt=" + std::to_string(static_cast<int>(t.dtype())) +
       " lay=" + std::to_string(static_cast<int>(t.layout()));
  return r;
}
struct BufferSlot;  // defined above
// ---- moved declarations (definitions in tenstorrent_residency.cpp) ---------
std::mutex& SlotMutex();
std::map<uintptr_t, BufferSlot>& Slots();
BufferSlot* FindSlot(void* p);
tt::tt_metal::TensorSpec SpecOf(tt::tt_metal::Shape shape, ttnn::DataType dtype,
                                ttnn::Layout layout);
tt::tt_metal::TensorSpec TileSpecOf(uint32_t rows, uint32_t cols);
float LoadElemF32(const Tensor& t, int64_t i);
void StoreElemF32(Tensor& t, int64_t i, float v);
bool IsFloatDType(DType d);
void DownloadToHost(ttnn::Tensor& dev, Tensor& out, const char* ctx);
// EnsureHost moved to the PUBLIC header tenstorrent_device.h (with a non-TT
// no-op stub), so always-compiled TUs can call it without this ttnn-pulling
// header — ISSUE-LOCAL-01M7W2ZKR8HRBYJF6HCPP46AGH. This header includes the
// public one, so the declarations below are unchanged for TT TUs.
std::vector<float> ToHostF32(const Tensor& t);
ttnn::Tensor UploadRows(const float* data, uint32_t rows, uint32_t cols, MeshDevice& device);
ttnn::Tensor UploadRowsBf16(const Tensor& t, uint32_t rows, uint32_t cols,
                            MeshDevice& device);
ttnn::Tensor ZeroCacheGet(const ttnn::Shape& shape, ttnn::DataType dt,
                          ttnn::Layout lt, MeshDevice& device);
ttnn::Tensor ZeroCacheGet(const ttnn::Tensor& like, MeshDevice& device);
void ZeroCachePrime(const ttnn::Shape& shape, ttnn::DataType dt,
                    ttnn::Layout lt, MeshDevice& device);
std::mutex& WeightViewMutex();
std::map<uintptr_t, WeightViewShadow>& WeightViewShadows();
bool IsTrackedBase2D(const Tensor& t);
ttnn::Tensor EnsureWeightViewDevice(const Tensor& t, MeshDevice& device);
ttnn::Tensor EnsureMatmulWeightDevice(const Tensor& b, MeshDevice& device);

// ---- The OWNED staged-weight seam (the memo-owner repair) -----------------
// The kolibri1 TT routed-expert memo dequants a 7.86 MB bf16 slot buffer per
// expert and frees it on eviction. Its views keyed into WeightViewShadows
// made every eviction a full re-staging at the next touch and kept the
// UnregisterHostBuffer scan and the MarkScratchAcquired drain on the decode
// hot path (ISSUE-LOCAL-01M54CJVSXAW32PB9AVKGJG2RH). Here the CALLER owns
// the staging: StageOwnedWeightDevice stages the contiguous rank-2 bf16 view
// once and returns a shared_ptr whose deleter erases the lookup entry, so
// the map holds exactly the live stagings, the transient-buffer hazard the
// range sweeps exist for cannot arise for these buffers, and a memo entry
// carries its staged device tensors through its lifetime. Because the entry
// dies with its owner, a freed address never serves a new tenant (the
// stale-serve property the sweeps enforce).
std::mutex& OwnedWeightMutex();
std::map<uintptr_t, std::shared_ptr<ttnn::Tensor>>& OwnedWeightShadows();
std::shared_ptr<ttnn::Tensor> StageOwnedWeightDevice(const Tensor& t,
                                                     MeshDevice& device);
// Serves the live owned staging for `host` whose shape is exactly
// [rows, cols], or nullptr. EnsureMatmulWeightDevice consults this BEFORE
// any other residency, so a memo-owned view never (re)enters the
// pointer-keyed transient maps.
ttnn::Tensor* OwnedWeightLookup(const void* host, uint32_t rows,
                                uint32_t cols);
ttnn::Tensor EnsureDevice2D(const Tensor& t, MeshDevice& device);
bool DeviceShadowExact(const Tensor& t, uint32_t rows, uint32_t cols);
// ---- BFP8 weight residency (spec .agents/specs/tenstorrent-bfp-weight-
// residency.md) ----------------------------------------------------------
// VT_TT_WEIGHT_RESIDENCY=bfp8: a bf16 matmul WEIGHT operand stages once as a
// device-resident BFLOAT8_B tensor (bf16 upload, device typecast, bf16 staging
// dropped) and the native ttnn matmul consumes it (bf16 activation x BFP8
// weight). Read fresh on every call so a test can flip the env mid-process.
bool Bfp8WeightsEnabled();
ttnn::Tensor EnsureBfp8WeightDevice(const Tensor& b, MeshDevice& device);
// W25 repair (the lens corruption map, ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H):
// re-run the cold BFP8 staging unconditionally — fresh typecast = fresh
// allocation = clean bytes — and install it as the weight's shadow. See the
// residency TU for the defect this repairs.
ttnn::Tensor Bfp8RestageWeight(const Tensor& b, MeshDevice& device);
// W26 detect-and-repair: re-stage ONLY the weight whose 512 B header
// fingerprint differs from the cold-staging reference; clean weights cost one
// KB-scale D2H probe each. See the residency TU.
ttnn::Tensor Bfp8DetectRepair(const Tensor& b, ttnn::Tensor& dev_b,
                              MeshDevice& device);
// W27 red-proof plant (diagnostic only): zero the working buffer's first 8
// tile exponent headers on demand — see the residency TU.
void Bfp8PlantHeaderZero(ttnn::Tensor& dev_b);
// The 9cca6a3e893 pin's raw-byte IO (the detail:: Read/Write/DRAM-channel
// APIs the W31 instruments were written against are gone; ttnn::
// read_buffer/write_buffer need a non-const Tensor&).
std::vector<uint8_t> Bfp8ReadRawBytes(ttnn::Tensor& dev,
                                      tt::tt_metal::Buffer* buf, size_t bytes);
void Bfp8WriteRawBytes(ttnn::Tensor& dev, const std::vector<uint8_t>& raw);
// W28 writer-catch canary (diagnostic only, VT_TT_BFP8_CANARY=1): at the
// spec-geometry matmul, reads the weight's buffer identity + the DRAM block
// table + a slice-free full header scan; never writes, never repairs.
void Bfp8WriterCanaryTick(const Tensor& b, ttnn::Tensor& dev_b,
                          MeshDevice& device);
void Bfp8MatmulUse();  // a matmul consumed a BFP8-resident weight operand
// Probes for the focused tests (declared in the test TU, defined here — the
// test TU never includes internal headers).
uint64_t Bfp8ResidentWeights();   // conversions completed
uint64_t Bfp8MatmulUses();        // matmul calls that consumed a BFP8 weight
uint64_t Bfp8Refusals();          // named refusals (fell through to the bf16 arm)
const char* Bfp8LastRefusal();    // the last refusal reason, "" if none
void NoteBfp8Refusal(std::string reason);  // record one named refusal
// ---- KEEPQUANT W3: the resident i32 word shadow -------------------------
struct KeepQuantWordShadow {
  ttnn::Tensor words;  // {B, wpb} INT32 ROW_MAJOR — the packed stream, word-staged
  int64_t rows = 0;
  int64_t nb = 0;
  int wpb = 0;
};

inline std::mutex& KeepQuantWordMutex() {
  static std::mutex m;
  return m;
}

// Decode ONE whole block-encoded [rows, nb] packed tensor to an f32 device
// tensor through the same keep-quant chain the packed matmul slices
// (`DecodeKeepQuantWordsF32`, tenstorrent_keepquant.cpp). The hyper-connection
// mix weights are the caller (W6): they are small, so a decoded f32 twin is a
// few MiB, and this keeps the packed words as the only full-size staging.
ttnn::Tensor DecodeKeepQuantBlocksF32(const Tensor& packed, DType enc,
                                      int64_t rows, int64_t nb,
                                      MeshDevice& device);
// Keyed by the packed tensor's host base pointer — the EnsureMatmulWeightDevice
// persistent-shadow pattern. An interior view carries its own pointer, so a
// differently-offset view stages its own shadow and never consumes another
// slice's bytes (the Qwen3.5 BA interior-view fatality).
inline std::map<const void*, KeepQuantWordShadow>& KeepQuantWordShadows() {
  static std::map<const void*, KeepQuantWordShadow>* m =
      new std::map<const void*, KeepQuantWordShadow>();  // never destroyed (#1486)
  return *m;
}

// TT-STAGING-FOOTPRINT: the ROW-PACKED word shadow — one weight row per
// accessor page (nb GGML blocks tight, zero-padded to the 64-B page
// multiple). Same keying and mutex discipline as the legacy map above; the
// two maps coexist by design, because the consumers that need per-block
// word rows (the decode chains, the grouped/E=1 arm) stage legacy words on
// demand while the dense int8-dot arm and the load-time pre-pass stage
// this tight form.
struct KeepQuantRowShadow {
  ttnn::Tensor words;  // {rows, row_words} INT32 ROW_MAJOR — one page per row
  int64_t rows = 0;
  int64_t nb = 0;
  int row_words = 0;
};

inline std::map<const void*, KeepQuantRowShadow>& KeepQuantRowShadows() {
  static std::map<const void*, KeepQuantRowShadow>* m =
      new std::map<const void*, KeepQuantRowShadow>();  // never destroyed (#1486)
  return *m;
}

// dense keep-quant matmul no longer inserts (it serves packed words through
// the E=1 grouped arm), so a populated entry for a matmul weight is exactly
// the regression the probe names. Same collision discipline as before: the
// free path drops by host pointer (UnregisterHostBuffer).
struct DecodedWeightShadow {
  std::optional<ttnn::Tensor> device;
  uint32_t rows = 0, cols = 0;
  DType enc = DType::kF32;
};
inline std::mutex& DecodedWeightMutex() {
  static std::mutex m;
  return m;
}
inline std::map<uintptr_t, DecodedWeightShadow>& DecodedWeightShadows() {
  static std::map<uintptr_t, DecodedWeightShadow>* m =
      new std::map<uintptr_t, DecodedWeightShadow>(); // never destroyed (#1486)
  return *m;
}

// (W3 of the capture-warmup redesign narrowed the GroupedActShadow staging
// to the HOST-STAGED fallback: the engine's activations are served from
// their resident device shadows in-region (the serve in
// MatmulBTQuantGroupedKernel), and this pointer-keyed cache now only serves
// activations that were HOST-STAGED by the same kernel's from_span fallback
// — a pattern where pointer identity holds by construction (one buffer,
// staged eagerly then captured, no pool recycling in between: the op-level
// capture tests). The engine's pool-recycled activations structurally miss
// this cache and reach the by-name refusal, as designed —
// ISSUE-LOCAL-01M3918KQ580Z3NHVRNXVF15FZ.)
struct GroupedActShadow {
  ttnn::Tensor device;
  uint32_t rows = 0, cols = 0;
  DType dtype = DType::kF32;
};
inline std::mutex& GroupedActMutex() {
  static std::mutex m;
  return m;
}
inline std::map<uintptr_t, GroupedActShadow>& GroupedActShadows() {
  static std::map<uintptr_t, GroupedActShadow>* m =
      new std::map<uintptr_t, GroupedActShadow>(); // never destroyed (#1486)
  return *m;
}

// ---- moved declarations (definitions in tenstorrent_keepquant.cpp) ----
ttnn::Tensor EnsureKeepQuantWords(const Tensor& packed, DType enc, int64_t rows,
                                  int64_t nb, MeshDevice& device);
bool KeepQuantRowPacked(DType enc);
int64_t KeepQuantRowBytes(DType enc, int64_t nb);
ttnn::Tensor EnsureKeepQuantRowWords(const Tensor& packed, DType enc,
                                     int64_t rows, int64_t nb,
                                     MeshDevice& device);
void TTReclaimPlanes(MeshDevice& device, std::vector<ttnn::Tensor>& planes);
void KeepQuantDecodeKernel(Queue&, Tensor& out, const Tensor& packed);
void MatmulBTQuantKernel(Queue& q, Tensor& out, const Tensor& a, const Tensor& b);
void MatmulBTQuantGroupedKernel(Queue&, Tensor& out, const Tensor& act,
                                const Tensor& weight, const Tensor& expert_ids);
void MatmulBTQuantGroupedKernel(Queue&, Tensor& out, const Tensor& act,
                                const Tensor& weight);
void MatmulBTQuantInt8DotKernel(Queue& q, Tensor& out, const Tensor& a,
                                const Tensor& b);
void DropKeepQuantWordShadow(void* host);
void DropDecodedWeightShadow(void* host);
void DropGroupedActShadow(void* host);
void CommitDeviceLogical2D(Tensor& out, ttnn::Tensor dev, uint32_t rows,
                           uint32_t cols);
// The decoded-f32 weight twin (BufferSlot::decoded_f32): a hit returns the
// exact tensor a prior decode committed, so a caller can skip the decode chain
// and stay bit-identical. `host` may be an interior pointer; FindSlot resolves
// it to the owning slot. A miss returns nullopt.
std::optional<ttnn::Tensor> CachedDecodedF32(void* host, uintptr_t view,
                                            uint32_t rows, uint32_t cols,
                                            DType enc);
void StoreDecodedF32(void* host, uintptr_t view, uint32_t rows, uint32_t cols,
                     DType enc, ttnn::Tensor device);

// ---- BACKEND-TENSTORRENT-GDN W2: GDN state/conv-shadow traffic counters ----
// Written by the GDN decode / cache-I/O kernels at every state upload,
// download and decode step; read through the tenstorrent_device.h API so the
// no-per-token round-trip claim is asserted by evidence, not assumed.
inline std::atomic<uint64_t>& GdnStateH2dBytes() {
  static std::atomic<uint64_t> v{0};
  return v;
}
inline std::atomic<uint64_t>& GdnStateD2hBytes() {
  static std::atomic<uint64_t> v{0};
  return v;
}
inline std::atomic<uint64_t>& GdnDecodeSteps() {
  static std::atomic<uint64_t> v{0};
  return v;
}
// Device bytes the decode state COMMIT moves: 2x the slot row when the rows
// land in place with one copy, 4x when the full-cache indexed_fill pass runs
// first (read old + write new, then read new + write cache).
inline std::atomic<uint64_t>& GdnStateCommitBytes() {
  static std::atomic<uint64_t> v{0};
  return v;
}

// ---- GDN decode idx-derived device constants (BACKEND-TENSTORRENT-GDN-DEVICE-PURE)
// The captured decode step may not cross PCIe in-region (trace capture
// refuses enqueue_write and enqueue_read alike), so every tensor derived
// from the state-slot indices — the x-scatter ids, the out-row gather ids,
// the conv roll blend masks, the ssm one-hot, the split-block scatter ids —
// is a persistent cache keyed by the INDEX CONTENT plus geometry. An eager
// step refreshes the entry when the content changed (the same single upload
// the inline path already paid); the captured step requires the entry to
// match its indices. Decode slots are stable across a sequence's steps, so
// the captured graph serves the entry the cold step warmed; a slot change
// goes through the eager boundary lane, which resets the graph and re-warms
// (the spec's bake-and-recapture clause). Precedent: RacIdxCache (content
// refreshed outside capture) and the rope cos/sin content-identity reuse
// check.
inline std::mutex& GdnIdxCacheMutex() {
  static std::mutex m;
  return m;
}
struct GdnIdxCacheEntry {
  std::vector<int32_t> idx;  // content identity
  bool warmed_conv = false;
  bool warmed_gdn = false;
  // causal_conv1d_update arms:
  ttnn::Tensor idx_scatter;  // [nd] u32 — indexed_fill bid for the x scatter
  ttnn::Tensor idx_rows;     // [nd, C] u32 TILE — broadcast row ids for the
                             // dim-0 out-row gather (ConvGatherIdx shape rule:
                             // the index's last dim spans the input's)
  ttnn::Tensor zeros_rc;     // [slots, C] f32 TILE — the x-scatter base
  ttnn::Tensor mv, mk;       // [1, R] f32 TILE — roll restore/keep masks
  // gdn_decode arms:
  ttnn::Tensor oh;           // [nd*sf, slots*sf] f32 TILE — ssm one-hot gather
  ttnn::Tensor scatter_bid;  // [nd*sf] u32 ROW_MAJOR — split-block scatter ids
};
inline std::map<std::array<uint64_t, 3>, GdnIdxCacheEntry>& GdnIdxCacheMap() {
  static std::map<std::array<uint64_t, 3>, GdnIdxCacheEntry>* c =
      new std::map<std::array<uint64_t, 3>, GdnIdxCacheEntry>();  // never destroyed (#1486)
  return *c;
}

// ---- conv weight/bias tiles and constant ids -------------------------------
// Weights are immutable across steps, so the [taps, R] / [1, R] tiles are
// built once per (tensor, geometry) and served from the cache in-region; an
// upload during capture is an enqueue_write the trace refuses. The builder
// reads HOST weight bytes, which stay current for the model's lifetime. The
// cached HOST content is kept and compared (the rope cos/sin discipline): a
// test allocator can hand the next case the same address with different
// values, and a pointer key alone would serve the previous case's tile.
struct ConvTileEntry {
  std::vector<float> host;  // content identity
  ttnn::Tensor dev;
};
inline std::mutex& ConvTileCacheMutex() {
  static std::mutex m;
  return m;
}
inline std::map<std::array<uint64_t, 4>, ConvTileEntry>& ConvTileCacheMap() {
  static std::map<std::array<uint64_t, 4>, ConvTileEntry>* c =
      new std::map<std::array<uint64_t, 4>, ConvTileEntry>();  // never destroyed (#1486)
  return *c;
}

// ---- moved declarations (definitions in tenstorrent_ops.cpp; shared with the
// GDN TU) ----
void CommitHost(Tensor& out);
ttnn::Tensor DeviceRows(const Tensor& t, uint32_t rows, uint32_t cols,
                        MeshDevice& device);
ttnn::Tensor UploadTensor(std::vector<float> host, const ttnn::Shape& shape,
                          ttnn::DataType dtype, ttnn::Layout layout,
                          MeshDevice& device);
ttnn::Tensor UploadIdxU32(std::vector<uint32_t> host, const ttnn::Shape& shape,
                           ttnn::Layout layout, MeshDevice& device);
ttnn::Tensor GatherRowsExact(const ttnn::Tensor& cache2d,
                             const std::vector<int32_t>& idx, int64_t cols,
                             MeshDevice& device);
ttnn::Tensor ScatterRowsDevice(const ttnn::Tensor& cache2d,
                               const ttnn::Tensor& bid_dev,
                               const ttnn::Tensor& rows2d, int64_t slots,
                               int64_t cols, int64_t factor);
ttnn::Tensor ScatterRowsExact(const ttnn::Tensor& cache2d,
                              const std::vector<int32_t>& idx,
                              const ttnn::Tensor& rows2d, int64_t slots,
                              int64_t cols, int64_t factor, MeshDevice& device);
std::vector<int32_t> ReadIdxHost(const Tensor& idx, int64_t slots, const char* op,
                                 bool allow_null);
ttnn::Tensor ServeActF32(const Tensor& t, uint32_t rows, uint32_t cols,
                         const char* what, MeshDevice& device);
bool ServePostConvAB(const Tensor& t, uint32_t rows, uint32_t cols,
                     ttnn::Tensor& out);
ttnn::Tensor CachedTile(const void* owner, uint64_t g0, uint64_t g1, uint64_t g2,
                        const std::function<std::vector<float>()>& build,
                        const ttnn::Shape& shape, MeshDevice& device);

// ---- Persistent embedding-table shadows (ROW_MAJOR BF16 on device) ----
// The vocab table is multi-hundred MB for Qwen3; re-uploading every forward
// was a pure tax. Keyed by host table base; invalidated by MarkHostWritten /
// UnregisterHostBuffer. Split stage 5 lifted the struct here (the capture
// TU's EmbedDeviceIdsInto reads the map); the accessor definitions stay in
// tenstorrent_ops.cpp with the eager embedding paths.
struct EmbedTableShadow {
  std::optional<ttnn::Tensor> device;
  uint32_t vocab = 0, h = 0;
};
std::mutex& EmbedTableMutex();
std::map<uintptr_t, EmbedTableShadow>& EmbedTableShadows();

// TT-EMBED-DUAL-RESIDENCY: a BLOCK-QUANT gather table (kEmbeddingQuant) keeps
// NO full-table device twin. Each eager step (or replay refresh) decodes the
// t gathered rows on host into the bf16 TWIN's exact bits and stages them as a
// persistent [t, h] BFLOAT16 device shadow keyed on the table's host pointer —
// the WarmDecodeIds pattern. The capture TU's EmbedDeviceIdsInto reads the map.
struct QuantEmbedRowShadow {
  std::optional<ttnn::Tensor> device;
  uint32_t rows = 0, h = 0;
};
std::mutex& QuantEmbedMutex();
std::map<uintptr_t, QuantEmbedRowShadow>& QuantEmbedRows();
// Decode the n gathered ids' rows on host and refresh the persistent shadow
// (from_vector on the MISS, allocation-free copy_to_device on the HIT).
ttnn::Tensor RefreshQuantEmbedRows(const Tensor& table, const uint32_t* ids,
                                   int64_t n, MeshDevice& device);

// ---- moved declarations (definitions in tenstorrent_ops.cpp; shared with the
// capture TU) ----
std::atomic<int64_t>& LastTraceBytes();

// ---- moved declarations (definitions in tenstorrent_capture.cpp; shared with
// the paged TU and the staying ops.cpp rope-warm path) ----
int GraphCapturesDone();
bool ReplayRegimeBisectSkip(const char* flag);
// W28: the capture-end DRAM allocated-block snapshot and its membership test
// (the trace-replay writer hypothesis's decisive check; see capture.cpp).
void SnapshotTraceCaptureBlocks(MeshDevice& device);
bool TraceCaptureBlockHit(uint64_t addr);

// ---- moved declarations (definitions in tenstorrent_paged.cpp) ----
void DropPagedKvShadow(void* host);
void ReshapeAndCacheKernel(Queue&, const Tensor& k, const Tensor& v,
                           Tensor& k_cache, Tensor& v_cache,
                           const Tensor& slot_mapping);
void PagedAttentionKernel(Queue&, Tensor& out, const Tensor& query,
                          const Tensor& k_cache, const Tensor& v_cache,
                          const Tensor& block_table, const Tensor& seq_lens,
                          const Tensor& query_start_loc,
                          const PagedAttentionArgs& args);

// ---- moved declarations (definitions in tenstorrent_gdn.cpp) ----
// kDsaSparseSdpa's kernel lives in tenstorrent_sparse_sdpa.cpp (its own TU:
// sparse_sdpa.hpp joins the object library without widening the matmul.hpp
// ABI hazard the library split exists for).
void DsaSparseSdpaKernelEntry(Queue& q, Tensor& out, const Tensor& q_states,
                              const Tensor& kv_rows, const Tensor& indices,
                              const DsaSparseSdpaArgs& args);
// Stage 3: the decode arm — the same kernel body, the decode op id's entry
// (the decode identity is the wrapper's shape contract, not a second kernel).
void DsaSparseSdpaDecodeKernelEntry(Queue& q, Tensor& out, const Tensor& q_states,
                                    const Tensor& kv_rows, const Tensor& indices,
                                    const DsaSparseSdpaArgs& args);
void GdnPostConvKernel(Queue& q, Tensor& q_out, Tensor& k_out, Tensor& v_out,
                       Tensor& g_out, Tensor& beta_out, const Tensor& conv,
                       const Tensor& araw, const Tensor& braw,
                       const Tensor& a_log, const Tensor& dt_bias,
                       const L2NormArgs& args);
void GdnPrefillKernel(Queue&, Tensor& out, const Tensor& q_in, const Tensor& k_in,
                      const Tensor& v_in, const Tensor& g, const Tensor& beta,
                      Tensor& state, const Tensor& qsl, const GdnArgs& args);
void GdpDeltaRuleKernel(Queue&, Tensor& out, const Tensor& q_in, const Tensor& k_in,
                        const Tensor& v_in, const Tensor& g, const Tensor& beta,
                        Tensor& state, const Tensor& qsl, const GdnArgs& args);
void GdnDecodeKernel(Queue&, Tensor& out, const Tensor& q_in, const Tensor& k,
                     const Tensor& v, const Tensor& g, const Tensor& beta,
                     Tensor& state, const Tensor* state_idx, const GdnArgs& args);
void GdnSpecDecodeKernel(Queue&, Tensor& out, const Tensor& q_in, const Tensor& k,
                         const Tensor& v, const Tensor& g, const Tensor& beta,
                         Tensor& state, const Tensor& cu_seqlens,
                         const Tensor& state_indices,
                         const Tensor& num_accepted_tokens, const GdnArgs& args);
void GdnStateGatherKernel(Queue&, Tensor& working, const Tensor& cache,
                          const Tensor& state_idx, const Tensor* has_initial_state);
void GdnStateScatterKernel(Queue&, Tensor& cache, const Tensor& working,
                           const Tensor& state_idx);
// Split stage 6: these kernels moved verbatim from tenstorrent_ops.cpp into
// tenstorrent_gdn.cpp (L2Norm/RmsNormGated/CausalConv1d*) and the staging
// helpers into tenstorrent_residency.cpp; ops.cpp keeps the Registrar.
void L2NormKernel(Queue&, Tensor& out, const Tensor& x, const L2NormArgs& args);
void RmsNormGatedKernel(Queue&, Tensor& out, const Tensor& x, const Tensor& gate,
                        const Tensor& weight, const RmsNormGatedArgs& args);
void CausalConv1dFwdKernel(Queue&, Tensor& out, const Tensor& x, const Tensor& w,
                           const Tensor* bias, Tensor& conv_state,
                           const Tensor& qsl, const Tensor& his,
                           const CausalConv1dArgs& args);
void CausalConv1dUpdateKernel(Queue&, Tensor& out, const Tensor& x, const Tensor& w,
                              const Tensor* bias, Tensor& conv_state,
                              const Tensor* conv_state_indices,
                              const CausalConv1dArgs& args);
void CausalConv1dSpecUpdateKernel(Queue&, Tensor& out, const Tensor& x, const Tensor& w,
                                  const Tensor* bias, Tensor& conv_state,
                                  const Tensor& conv_state_indices,
                                  const Tensor& num_accepted_tokens,
                                  const Tensor& cu_seqlens,
                                  const CausalConv1dArgs& args);
ttnn::Tensor EnsureEmbedTableDevice(const Tensor& table, MeshDevice& device);
ttnn::Tensor EnsureAffine1D(const Tensor& t, uint32_t d, MeshDevice& device);
bool ServeDeviceShadowRaw(const Tensor& t, uint32_t rows, uint32_t cols,
                          ttnn::Tensor& out);
bool ServeDeviceWindow(const Tensor& t, uint32_t rows, uint32_t cols,
                       ttnn::Tensor& out);
ttnn::Tensor NormalizeDevF32Tile(ttnn::Tensor x, uint32_t rows, uint32_t cols);
ttnn::Tensor CachedRepeatIdx(uint64_t t, uint64_t heads, uint64_t half,
                             MeshDevice& device);
double Llama3ScaleFreq(double freq, const RopeArgs& a);
void ExpandCosSinPerHead(const float* cos_t, const float* sin_t, int64_t tokens,
                         int64_t heads, int64_t half, std::vector<float>& cos_exp,
                         std::vector<float>& sin_exp);
void BuildCosSinFromPositions(const Tensor& pos, int64_t tokens, int rot, double base,
                              const RopeArgs& args, std::vector<float>& cos_t,
                              std::vector<float>& sin_t);

// ---- BACKEND-TENSTORRENT-QWEN35 W4 (#2107): bulk staging counters ----
std::atomic<uint64_t>& StagingBulkUploads();
std::atomic<uint64_t>& StagingBulkBytes();
std::atomic<uint64_t>& StagingF32Elems();
std::atomic<uint64_t>& StagingPersistentWrites();
std::atomic<uint64_t>& StagingPersistentAllocs();
std::atomic<uint64_t>& StagingPersistentBytes();
std::atomic<uint64_t>& StagingAvoidedReservation();
std::atomic<uint64_t>& StagingAvoidedMemset();
std::atomic<uint64_t>& StagingAvoidedDeviceCopy();
}  // namespace vt::tenstorrent

#endif  // VT_TENSTORRENT_TENSTORRENT_INTERNAL_H_
