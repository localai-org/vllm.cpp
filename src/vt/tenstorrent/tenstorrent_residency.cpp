// Tenstorrent host/device residency (BACKEND-TENSTORRENT-SPLIT stage 1).
// Definitions moved verbatim from tenstorrent_ops.cpp; declarations live
// in tenstorrent_internal.h.
#include "vt/tenstorrent/tenstorrent_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <filesystem>
#include <fstream>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/observability/memory_reporter.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include <ttnn/async_runtime.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>

#include "vllm/config/tt_weight_residency.h"


namespace vt::tenstorrent {

// W28 stage-time check helper (defined with the canary below).
size_t Bfp8DirectZeroHeaders(ttnn::Tensor& dev_b);

namespace {
// Per-check cost ledger (VT_TT_BFP8_DNR_TRACE=1 prints one line per check;
// the totals answer the <10 ms/step gate). W27 adds the repair transport
// split (d2d vs host) and the repair microseconds — the D2D target is
// <50 ms per clobbered weight, <3 s/step total.
struct Bfp8DnrLedger {
  std::atomic<int64_t> checks{0};
  std::atomic<int64_t> repairs{0};
  std::atomic<int64_t> check_us{0};
  std::atomic<int64_t> repairs_d2d{0};
  std::atomic<int64_t> repair_us{0};
  std::atomic<int64_t> masters{0};
  std::atomic<int64_t> master_fail{0};
};
Bfp8DnrLedger& Bfp8DnrLedgers() {
  static Bfp8DnrLedger* l = new Bfp8DnrLedger();  // never destroyed (#1486)
  return *l;
}
}  // namespace

// W26 forward decls (defined below EnsureBfp8WeightDevice, which captures the
// fingerprint at cold staging).
std::vector<uint8_t> Bfp8HeaderProbe(ttnn::Tensor& dev_b);
ttnn::Tensor Bfp8DetectRepair(const Tensor& b, ttnn::Tensor& dev_b,
                              MeshDevice& device);

namespace {
// Attribution probe gate (ISSUE-LOCAL-01M54CJVSXAW32PB9AVKGJG2RH): the env
// must read exactly "1" so an empty shell default stays silent.
bool ShadowDropTraceOn() {
  const char* e = std::getenv("VT_TT_SHADOW_DROP_TRACE");
  return e != nullptr && e[0] == '1';
}
}  // namespace

namespace {
void DropEmbedTableShadow(void* host) {
  if (host == nullptr) return;
  {
    std::lock_guard<std::mutex> g(EmbedTableMutex());
    EmbedTableShadows().erase(reinterpret_cast<uintptr_t>(host));
  }
  // TT-EMBED-DUAL-RESIDENCY: a freed block-quant table drops its row shadow
  // too, so a recycled address can never alias a stale [t, h] stage (the
  // DropKeepQuantWordShadow address-recycling lesson).
  std::lock_guard<std::mutex> gq(QuantEmbedMutex());
  QuantEmbedRows().erase(reinterpret_cast<uintptr_t>(host));
}

}  // namespace

// ---- TT-EMBED-DUAL-RESIDENCY: the block-quant gather's row shadows --------

std::mutex& QuantEmbedMutex() {
  static std::mutex m;
  return m;
}

std::map<uintptr_t, QuantEmbedRowShadow>& QuantEmbedRows() {
  static std::map<uintptr_t, QuantEmbedRowShadow> m;
  return m;
}

// Decode the n gathered rows on HOST into the bf16 twin's exact bits and
// refresh the persistent [n, h] BF16 device shadow (bf16-rounded values,
// upcast; see the spec note below). The three-step decode
// is the exact pipeline the removed full-table twin rode: the CPU row decoder
// (cpu_quant_dequant.cpp BlockToFloat, the CPU W6a gather's decoder) ->
// vt::F32ToBF16 (round-to-nearest-even, the loader's OwnBf16 expansion,
// gguf_dequant.cpp:228) -> vt::BF16ToF32 (a pure 16-bit left shift) ->
// from_vector<float> against the BFLOAT16 spec (EnsureEmbedTableDevice's
// upload). A value that already went through F32ToBF16 is bf16-representable,
// so ttnn's own f32->bf16 cast on upload is the identity: the gathered rows
// are bit-identical to the twin's.
ttnn::Tensor RefreshQuantEmbedRows(const Tensor& table, const uint32_t* ids,
                                   int64_t n, MeshDevice& device) {
  VT_CHECK(IsBlockQuant(table.dtype),
           "tenstorrent RefreshQuantEmbedRows: block-quant table required");
  VT_CHECK(table.rank == 2 && table.IsContiguous(),
           "tenstorrent RefreshQuantEmbedRows: rank-2 contiguous table");
  const int64_t h = table.shape[1];
  const int64_t vocab = table.shape[0];
  const vt::cpu::ToFloatFn to_float = vt::cpu::BlockToFloat(table.dtype);
  VT_CHECK(to_float != nullptr,
           "tenstorrent RefreshQuantEmbedRows: no row decoder for block dtype " +
               std::string(vt::Name(table.dtype)));
  EnsureHost(table);
  const size_t row_bytes = RowSizeBytes(table.dtype, h);
  const uint8_t* base = table.Ptr<uint8_t>();
  std::vector<float> host_rows(static_cast<size_t>(n) * static_cast<size_t>(h));
  std::vector<float> row(static_cast<size_t>(h));
  for (int64_t i = 0; i < n; ++i) {
    VT_CHECK(ids[i] < static_cast<uint32_t>(vocab),
             "tenstorrent RefreshQuantEmbedRows: id out of range");
    to_float(base + static_cast<size_t>(ids[i]) * row_bytes, row.data(), h);
    float* dst = host_rows.data() + static_cast<size_t>(i) * h;
    for (int64_t j = 0; j < h; ++j)
      dst[j] = BF16ToF32(F32ToBF16(row[static_cast<size_t>(j)]));
  }
  // The shadow is staged BF16 ROW_MAJOR: the host decode already produced the
  // bf16 twin's exact bits (bf16-rounded values), and from_vector's f32->bf16
  // upload cast is the identity on them (EnsureEmbedTableDevice's argument).
  // Staging the SLOT dtype removes EVERY conversion op from the captured
  // region: the recorded copy is PURE (bf16 ROW_MAJOR -> bf16 slot), because
  // the in-region typecast/to_layout of a ROW_MAJOR f32 source bakes
  // capture-time bytes the per-step refresh never reaches (the W3 captured
  // divergence — the refresh wrote fresh rows into the same address the trace
  // pinned, and the replay still read the capture-time conversion snapshot).
  // The eager path that needs f32 rows typecasts AFTER the refresh, outside
  // any trace. The doubling of the shadow bytes is [t, h] — decode-batch
  // sized, not vocab-sized.
  const auto spec = SpecOf(tt::tt_metal::Shape({static_cast<uint32_t>(n),
                                                static_cast<uint32_t>(h)}),
                           ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR);
  {
    std::lock_guard<std::mutex> g(QuantEmbedMutex());
    QuantEmbedRowShadow& s =
        QuantEmbedRows()[reinterpret_cast<uintptr_t>(table.data)];
    if (s.device.has_value() && s.rows == static_cast<uint32_t>(n) &&
        s.h == static_cast<uint32_t>(h)) {
      // Allocation-free refresh: host staging tensor + H2D copy into the SAME
      // device buffer (the WarmDecodeIds pattern).
      ttnn::Tensor hst = ttnn::Tensor::from_vector<float>(host_rows, spec, nullptr);
      // VT_TT_EMB_POISON: stall bisection only — zero the first row before the
      // H2D copy. A captured replay that still emits the unperturbed stream
      // does not read this buffer at replay; a changed stream proves the read.
      if (std::getenv("VT_TT_EMB_POISON") != nullptr) {
        for (size_t j = 0; j < host_rows.size(); ++j) host_rows[j] = 0.f;
        std::fprintf(stderr, "[TT-EMB-DBG] poison applied n=%lld\n", (long long)n);
      }
      ttnn::copy_to_device(hst, *s.device);
      if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr) {
        auto hsh = [](const float* p, size_t k) {
          uint32_t h = 2166136261u;
          for (size_t i = 0; i < k; ++i) {
            uint32_t b;
            std::memcpy(&b, p + i, 4);
            h = (h ^ b) * 16777619u;
          }
          return h;
        };
        const size_t k = std::min<size_t>(host_rows.size(), 1024);
        std::fprintf(stderr,
                     "[TT-EMB-DBG] RefreshQuantEmbedRows HIT n=%lld addr=%u "
                     "hash=%08x v0=%a\n",
                     (long long)n,
                     static_cast<uint32_t>(s.device->mesh_buffer().address()),
                     hsh(host_rows.data(), k), host_rows.empty() ? 0.f : host_rows[0]);
      }
      return *s.device;
    }
    // MISS = the one staging write this (table, n) shape ever pays. Same
    // capture-time refusal as the word shadow: a captured graph pins
    // capture-time bytes its replay cannot refresh (#2812), so the engine's
    // pre-capture eager step (and the driver's per-step WarmEmbedQuantRows)
    // refreshes this first.
    if (tt_capture_active()) {
      if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr)
        std::fprintf(stderr,
                     "[TT-UP] RefreshQuantEmbedRows from_vector WRITE during "
                     "capture\n");
      VT_CHECK(false,
               "tenstorrent RefreshQuantEmbedRows: cold row-shadow staging "
               "inside capture — warm with one eager embedding step first");
    }
    AllocTraceSnapshot(device, "RefreshQuantEmbedRows/pre");
    s.device = ttnn::Tensor::from_vector<float>(host_rows, spec, &device);
    s.rows = static_cast<uint32_t>(n);
    s.h = static_cast<uint32_t>(h);
    if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr)
      std::fprintf(stderr,
                   "[TT-EMB-DBG] RefreshQuantEmbedRows MISS(STAGE) n=%lld "
                   "addr=%u capture=%d\n",
                   (long long)n,
                   static_cast<uint32_t>(s.device->mesh_buffer().address()),
                   tt_capture_active() ? 1 : 0);
    AllocTraceSnapshot(device, "RefreshQuantEmbedRows/post");
    return *s.device;
  }
}

ttnn::Tensor EnsureEmbedTableDevice(const Tensor& table, MeshDevice& device) {
  VT_CHECK(table.rank == 2 && table.IsContiguous(), "EnsureEmbedTable: rank-2 contiguous");
  const uint32_t vocab = static_cast<uint32_t>(table.shape[0]);
  const uint32_t h = static_cast<uint32_t>(table.shape[1]);
  {
    std::lock_guard<std::mutex> g(EmbedTableMutex());
    auto it = EmbedTableShadows().find(reinterpret_cast<uintptr_t>(table.data));
    if (it != EmbedTableShadows().end() && it->second.device.has_value() &&
        it->second.vocab == vocab && it->second.h == h) {
      return *it->second.device;
    }
  }
  EnsureHost(table);
  std::vector<float> host_table = ToHostF32(table);
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
    std::fprintf(stderr, "[TT-UP] EnsureEmbedTableDevice from_vector WRITE during capture\n");
  AllocTraceSnapshot(device, "EnsureEmbedTableDevice/pre");
  ttnn::Tensor dev_table = ttnn::Tensor::from_vector<float>(
      host_table,
      SpecOf(tt::tt_metal::Shape({vocab, h}), ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR),
      &device);
  std::lock_guard<std::mutex> g(EmbedTableMutex());
  EmbedTableShadow& s = EmbedTableShadows()[reinterpret_cast<uintptr_t>(table.data)];
  s.device = dev_table;
  s.vocab = vocab;
  s.h = h;
  AllocTraceSnapshot(device, "EnsureEmbedTableDevice/post");
  return dev_table;
}


// Upload a rank-1 affine vector as TILE BFLOAT16 [1, d], caching on the weight's
// host buffer slot so RmsNorm/LayerNorm do not re-upload every layer call.
// ttnn's TILE-gamma path requires padded height == tile_height (32); from_vector
// with TILE pads a [1,d] tensor to that.
ttnn::Tensor EnsureAffine1D(const Tensor& t, uint32_t d, MeshDevice& device) {
  VT_CHECK(t.rank == 1 && t.IsContiguous() && t.shape[0] == static_cast<int64_t>(d),
           "tenstorrent EnsureAffine1D: rank-1 [d] contiguous");
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(t.data);
    // Hit only for the BASE pointer (same interior-view hazard as
    // EnsureDevice2D — a differently-offset rank-1 view must not consume the
    // base's staged affine).
    if (s != nullptr && t.data == s->host && s->device_current &&
        s->device.has_value() && s->dev_rows == 1 && s->dev_cols == d) {
      return *s->device;
    }
  }
  EnsureHost(t);
  std::vector<float> host(d);
  for (uint32_t i = 0; i < d; ++i) host[i] = LoadElemF32(t, i);
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
    std::fprintf(stderr, "[TT-UP] EnsureAffine1D from_vector WRITE during capture\n");
  ttnn::Tensor dev = ttnn::Tensor::from_vector<float>(
      host, SpecOf(tt::tt_metal::Shape({1, d}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE),
      &device);
  std::lock_guard<std::mutex> g(SlotMutex());
  BufferSlot* s = FindSlot(t.data);
  if (s != nullptr && t.data == s->host) {
    s->device = dev;
    s->dev_rows = 1;
    s->dev_cols = d;
    s->device_current = true;
    s->host_current = true;
    s->device_reserved = false;  // real bytes staged — the reservation is spent
  }
  return dev;
}

ttnn::Tensor ZeroCacheGet(const ttnn::Shape& shape, ttnn::DataType dt,
                          ttnn::Layout lt, MeshDevice& device) {
  const std::string key = ZeroCacheKey(shape, dt, lt);
  std::lock_guard<std::mutex> g(ZeroCacheMutex());
  auto& c = ZeroCache();
  auto it = c.find(key);
  if (it == c.end()) {
    VT_CHECK(!tt_capture_active(),
             "tenstorrent: zero-cache miss during capture — warm the "
             "host-free path eagerly (VT_TT_HOST_FREE_DECODE warmup) first");
    it = c.emplace(key, ttnn::zeros(shape, dt, lt, std::ref(device))).first;
  }
  return it->second;
}

ttnn::Tensor ZeroCacheGet(const ttnn::Tensor& like, MeshDevice& device) {
  return ZeroCacheGet(like.logical_shape(), like.dtype(), like.layout(),
                      device);
}

void ZeroCachePrime(const ttnn::Shape& shape, ttnn::DataType dt,
                    ttnn::Layout lt, MeshDevice& device) {
  const std::string key = ZeroCacheKey(shape, dt, lt);
  std::lock_guard<std::mutex> g(ZeroCacheMutex());
  auto& c = ZeroCache();
  if (c.find(key) == c.end()) {
    c.emplace(key, ttnn::zeros(shape, dt, lt, std::ref(device)));
  }
}



std::mutex& SlotMutex() {
  static std::mutex m;
  return m;
}
std::map<uintptr_t, BufferSlot>& Slots() {
  static std::map<uintptr_t, BufferSlot>* m = new std::map<uintptr_t, BufferSlot>(); // never destroyed (#1486)
  return *m;
}

// Base slot for `p` or any interior pointer into a registered allocation.
BufferSlot* FindSlot(void* p) {
  if (p == nullptr) return nullptr;
  auto& m = Slots();
  const uintptr_t key = reinterpret_cast<uintptr_t>(p);
  auto it = m.upper_bound(key);
  if (it == m.begin()) return nullptr;
  --it;
  BufferSlot& s = it->second;
  const uintptr_t base = reinterpret_cast<uintptr_t>(s.host);
  if (key < base || key >= base + s.bytes) return nullptr;
  return &s;
}

tt::tt_metal::TensorSpec SpecOf(tt::tt_metal::Shape shape, ttnn::DataType dtype,
                                ttnn::Layout layout) {
  return tt::tt_metal::TensorSpec(
      std::move(shape),
      tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout),
                                 tt::tt_metal::MemoryConfig{}));
}

tt::tt_metal::TensorSpec TileSpecOf(uint32_t rows, uint32_t cols) {
  return SpecOf(tt::tt_metal::Shape({rows, cols}), ttnn::DataType::BFLOAT16,
                ttnn::Layout::TILE);
}

// OPT-125m (and the rest of the dense path) runs BF16 weights/activations with
// F32 logits. Host-stage every float dtype to f32 for from_vector, then round
// back on download — ttnn already computes in BFLOAT16 tiles.
float LoadElemF32(const Tensor& t, int64_t i) {
  switch (t.dtype) {
    case DType::kF32: return t.Ptr<float>()[i];
    case DType::kBF16: return BF16ToF32(t.Ptr<uint16_t>()[i]);
    case DType::kF16: return F16ToF32(t.Ptr<uint16_t>()[i]);
    default: VT_CHECK(false, "tenstorrent: unsupported float dtype"); return 0.0f;
  }
}

void StoreElemF32(Tensor& t, int64_t i, float v) {
  switch (t.dtype) {
    case DType::kF32: t.Ptr<float>()[i] = v; break;
    case DType::kBF16: t.Ptr<uint16_t>()[i] = F32ToBF16(v); break;
    default: VT_CHECK(false, "tenstorrent: unsupported out dtype (f32/bf16)");
  }
}

bool IsFloatDType(DType d) {
  return d == DType::kF32 || d == DType::kBF16 || d == DType::kF16;
}

void DownloadToHost(ttnn::Tensor& dev, Tensor& out, const char* ctx) {
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
    std::fprintf(stderr, "[TT-TRACE] to_vector readback DURING CAPTURE\n");
  std::vector<float> result = dev.to_vector<float>();
  if (result.size() != static_cast<size_t>(out.Numel())) {
    void* bt[8];
    const int nbt = ::backtrace(bt, 8);
    char** sym = ::backtrace_symbols(bt, nbt);
    std::fprintf(stderr, "[TT-SLOT] MISMATCH self=%p frames=%d\n",
                 reinterpret_cast<const void*>(&DownloadToHost), nbt);
    for (int i = 0; sym != nullptr && i < nbt; ++i)
      std::fprintf(stderr, "[TT-SLOT]   bt[%d]=%p %s\n", i, bt[i], sym[i]);
    std::fflush(stderr);
    std::free(sym);
  }
  VT_CHECK(static_cast<int64_t>(result.size()) == out.Numel(),
           std::string("tenstorrent: unexpected result size: got ") +
               std::to_string(result.size()) + " want " +
               std::to_string(out.Numel()) + " out_shape=" +
               std::to_string(out.shape[0]) + "x" + std::to_string(out.shape[1]) +
               "x" + std::to_string(out.shape[2]) + "x" + std::to_string(out.shape[3]) +
               " rank=" + std::to_string(out.rank) +
               " ctx=" + std::string(ctx) +
               " dev[" + DevShapeStr(dev) + "]");
  for (int64_t i = 0; i < out.Numel(); ++i)
    StoreElemF32(out, i, result[static_cast<size_t>(i)]);
}

// Pull device → host if the host view is stale (required before host kernels).
void EnsureHost(Tensor& t) {
  std::lock_guard<std::mutex> g(SlotMutex());
  BufferSlot* s = FindSlot(t.data);
  if (s == nullptr || s->host_current) return;
  VT_CHECK(s->device_current && s->device.has_value(),
           "tenstorrent: EnsureHost with no current device or host copy");
  if (std::getenv("VT_TT_SLOT_TRACE") != nullptr)
    std::fprintf(stderr,
                 "[TT-SLOT] ensure t=%p numel=%" PRId64
                 " slot=%p bytes=%zu dev=%ux%u dt=%d ht=%d dc=%d ct=%d\n",
                 static_cast<const void*>(t.data), t.Numel(),
                 static_cast<void*>(s->host), s->bytes, s->dev_rows,
                 s->dev_cols, static_cast<int>(s->device->dtype()),
                 s->host_current, s->device_current, s->conv_transposed);
  if (s->conv_transposed) {
    std::vector<float> v = s->device->to_vector<float>();
    for (int64_t i = 0; i < t.Numel(); ++i) {
      // host[s*C*sl + c*sl + j] == device[j*R + s*C + c]
      const int64_t j = i % s->conv_sl, rc = i / s->conv_sl;
      const int64_t col = rc % s->conv_c, slot = rc / s->conv_c;
      StoreElemF32(t, i, v[static_cast<size_t>(j * (s->conv_slots * s->conv_c) +
                                               slot * s->conv_c + col)]);
    }
    s->host_current = true;
    return;
  }
  // Interior contiguous view of the owner slot: the host tensor is a window
  // (a strided row view, a rank-3 activation) whose bytes live at one flat
  // span of the owner's device plane. Download the owner once and copy the
  // span — the owner plane is what the device holds, the span is what this
  // view owns. Without this branch EnsureHost compared the OWNER's numel
  // against the WINDOW's and refused by name (the vllm-bench chunked-prefill
  // GdnPrefillKernel readback, ISSUE-LOCAL-01M2E5F69CMWDERKXG32YY9P8N). A
  // non-contiguous view is not served — its bytes are not one span.
  const int64_t total_dev =
      static_cast<int64_t>(s->dev_rows) * s->dev_cols;
  // A slot whose registered allocation does not COVER this view is not this
  // view's owner: the slot map is never erased (#1486) and a freed tensor's
  // range can be re-allocated to an unrelated later tensor (the vllm-bench
  // prefill chunk buffers). Treat it as untracked host memory — the bytes
  // are whoever the current producer wrote.
  const int64_t t_elem =
      t.dtype == DType::kF32 ? 4 : 2;  // host-side float storages
  const uintptr_t slot_base = reinterpret_cast<uintptr_t>(s->host);
  if (reinterpret_cast<uintptr_t>(t.data) + t.Numel() * t_elem >
      slot_base + s->bytes)
    return;
  if (total_dev != t.Numel()) {
    // A device plane SMALLER than the view cannot back the view's bytes at
    // all — the slot's shadow is a stale per-step commit (the captured
    // decode web commits one token's plane into a chunk-sized arena slot;
    // the prefill chunk then reuses the arena and its producer writes the
    // host bytes directly). The host bytes are the truth here: read them,
    // touch nothing on the slot (ISSUE-LOCAL-01M2E5F69CMWDERKXG32YY9P8N).
    if (total_dev < t.Numel()) return;
    VT_CHECK(t.IsContiguous(),
             "tenstorrent: EnsureHost on a non-contiguous window of a "
             "device-authoritative owner is not served");
    const int64_t elem_bytes =
        s->device->dtype() == ttnn::DataType::FLOAT32 ? 4 : 2;
    const int64_t delta = static_cast<const char*>(t.data) -
                          static_cast<const char*>(s->host);
    if (!(delta >= 0 && delta % elem_bytes == 0 &&
          delta / elem_bytes + t.Numel() <= total_dev)) {
      std::fprintf(stderr,
                   "[TT-WINDOW] reader t=%p rank=%d shape=%" PRId64 "x%" PRId64
                   "x%" PRId64 "x%" PRId64 " strides=%" PRId64 "x%" PRId64
                   "x%" PRId64 "x%" PRId64 " dt=%d delta=%" PRId64
                   " numel=%" PRId64 " dev=%s total_dev=%" PRId64 "\n",
                   static_cast<const void*>(t.data), t.rank, t.shape[0],
                   t.shape[1], t.shape[2], t.shape[3], t.stride[0], t.stride[1],
                   t.stride[2], t.stride[3], static_cast<int>(t.dtype), delta,
                   t.Numel(), DevShapeStr(*s->device).c_str(), total_dev);
      void* bt[10];
      const int nbt = ::backtrace(bt, 10);
      char** sym = ::backtrace_symbols(bt, nbt);
      for (int i = 0; sym != nullptr && i < nbt; ++i)
        std::fprintf(stderr, "[TT-WINDOW]   bt[%d]=%p %s\n", i, bt[i], sym[i]);
      std::fflush(stderr);
      std::free(sym);
    }
    VT_CHECK(delta >= 0 && delta % elem_bytes == 0 &&
                 delta / elem_bytes + t.Numel() <= total_dev,
             "tenstorrent: EnsureHost window is not an in-bounds flat span "
             "of the owner slot (delta=" + std::to_string(delta) +
                 " elem_bytes=" + std::to_string(elem_bytes) +
                 " off=" + std::to_string(delta / elem_bytes) +
                 " numel=" + std::to_string(t.Numel()) +
                 " total_dev=" + std::to_string(total_dev) +
                 " dev=" + DevShapeStr(*s->device) + ")");
    const int64_t off = delta / elem_bytes;
    std::vector<float> v = s->device->to_vector<float>();
    for (int64_t i = 0; i < t.Numel(); ++i)
      StoreElemF32(t, i, v[static_cast<size_t>(off + i)]);
    // The OWNER slot's host buffer is NOT filled — only this window's bytes
    // are. Leave the slot device-authoritative (host_current stays false) so
    // no consumer reads stale owner bytes outside the span.
    return;
  }
  DownloadToHost(*s->device, t, "EnsureHost");
  s->host_current = true;
}

void EnsureHost(const Tensor& t) {
  // const_cast: host bytes are filled in place; logical tensor is unchanged.
  EnsureHost(const_cast<Tensor&>(t));
}

std::vector<float> ToHostF32(const Tensor& t) {
  EnsureHost(t);
  const int64_t n = t.Numel();
  std::vector<float> host(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) host[static_cast<size_t>(i)] = LoadElemF32(t, i);
  return host;
}

ttnn::Tensor UploadRows(const float* data, uint32_t rows, uint32_t cols, MeshDevice& device) {
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
    std::fprintf(stderr, "[TT-UP] UploadRows ptr=%p rows=%u cols=%u\n",
                 static_cast<const void*>(data), rows, cols);
  // tt-27b-region-capture: an H2D write issued while a trace capture is open
  // is recorded INLINE into the trace buffer — the 27B whole-graph
  // 3,153,969,152 B demand was ~1,037 such payloads, not tt-metal record
  // overhead (docs/bench-evidence/tt-trace-record-audit-20260928.md). The
  // eager pass warms every upload; an upload that still fires under capture is
  // a warm hole and is refused by name.
  if (tt_capture_active()) {
    if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr)
      std::fprintf(stderr, "[TT-UP] UploadRows from_vector WRITE during capture\n");
    VT_CHECK(false,
             "tenstorrent: UploadRows f32 H2D upload refused inside an open "
             "trace capture — the payload would be recorded inline into the "
             "trace; warm the tensor in the eager pass before "
             "TraceBeginCapture (tt-27b-region-capture)");
  }
  std::vector<float> host(data, data + static_cast<size_t>(rows) * cols);
  return ttnn::Tensor::from_vector<float>(host, TileSpecOf(rows, cols), &device);
}

// ---- BACKEND-TENSTORRENT-QWEN35 W4 (#2107): bulk staging counters ----
// Incremented by EnsureDevice2D's two staging routes; read through the
// tenstorrent_device.h API (GetStagingStats below) so the W4 route pin is
// evidence, not assumption. At vt::tenstorrent scope so both the staging
// paths above and the readers below see them.
std::atomic<uint64_t>& StagingBulkUploads() {
  static std::atomic<uint64_t> v{0};
  return v;
}
std::atomic<uint64_t>& StagingBulkBytes() {
  static std::atomic<uint64_t> v{0};
  return v;
}
std::atomic<uint64_t>& StagingF32Elems() {
  static std::atomic<uint64_t> v{0};
  return v;
}
// W5 (#2244): the persistent-route counters — in-place mesh CQ writes into
// the per-slot buffer, the (re)allocations of that buffer, and the bytes
// pushed through it. Read through GetStagingStats below.
std::atomic<uint64_t>& StagingPersistentWrites() {
  static std::atomic<uint64_t> v{0};
  return v;
}
std::atomic<uint64_t>& StagingPersistentAllocs() {
  static std::atomic<uint64_t> v{0};
  return v;
}
std::atomic<uint64_t>& StagingPersistentBytes() {
  static std::atomic<uint64_t> v{0};
  return v;
}
// BACKEND-TENSTORRENT-QWEN35 W7 (#2282): staging writes the precise-residency
// arms eliminate, one counter per class — reservation (EnsureDevice2D serving
// a pool-acquired block from its resident allocation), device_memset
// (MemsetDeviceFill keeping the shadow across an eager full-slot zero-fill),
// device_copy (CopyDeviceDeviceIfResident skipping the download+restage pair).
std::atomic<uint64_t>& StagingAvoidedReservation() {
  static std::atomic<uint64_t> v{0};
  return v;
}
std::atomic<uint64_t>& StagingAvoidedMemset() {
  static std::atomic<uint64_t> v{0};
  return v;
}
std::atomic<uint64_t>& StagingAvoidedDeviceCopy() {
  static std::atomic<uint64_t> v{0};
  return v;
}

// W4 lever 1 (#2107): bulk upload of a contiguous bf16 master. The host
// bytes ARE the payload: one from_span over the tensor's own memory — no f32
// intermediate, no per-element dtype dispatch, no extra vector copy, and no
// bfloat16::from_float round-trip on the ttnn side. Bit-identical to the f32
// path: bf16→f32 widening is exact, and packing a value whose low 16 mantissa
// bits are zero back to bf16 returns the same bits under any rounding rule.
//
// W5 (#2244): the upload no longer pays tt-metal's per-upload creation path
// on every step. A tracked base slot stages through its PERSISTENT device
// buffer: the first staging for a geometry runs the full from_span creation
// (and the buffer stays resident in the slot); every later staging packs the
// host bytes with the SAME function from_span calls (tt-metal
// host_tensor_from_span_with_pad_value, ttnn/core/tensor/tensor.cpp:170) and
// writes them through tt-metal's in-place H2D — ttnn::copy_to_device into the
// resident MeshTensor, which reaches MeshCommandQueue::enqueue_write /
// enqueue_write_shards against the existing buffer. No fresh MeshBuffer, no
// cluster/chip rediscovery, no new tensor attributes. The bytes on the device
// are the same packed bytes from_span writes, into a buffer of the same
// geometry, fully overwritten each time: bit-identical. Untracked pointers
// and interior views keep the anonymous from_span arm (W2c: a view must
// never store against the base slot).
ttnn::Tensor UploadRowsBf16(const Tensor& t, uint32_t rows, uint32_t cols,
                            MeshDevice& device) {
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
    std::fprintf(stderr, "[TT-UP] UploadRowsBf16 from_span WRITE during capture ptr=%p rows=%u cols=%u\n",
                 (const void*)t.data, rows, cols);
  // tt-27b-region-capture: same refusal as UploadRows — every arm below
  // (from_span, persistent enqueue_write, allocating arm) is an H2D write that
  // a capture would record inline.
  if (tt_capture_active())
    VT_CHECK(false,
             "tenstorrent: UploadRowsBf16 bf16 H2D upload refused inside an "
             "open trace capture — the payload would be recorded inline into "
             "the trace; warm the tensor in the eager pass before "
             "TraceBeginCapture (tt-27b-region-capture)");
  const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  // The bytes at t.Ptr are the window's own bf16 bits (bfloat16 is a 2-byte
  // class wrapping the same uint16 pattern).
  const bfloat16* src = reinterpret_cast<const bfloat16*>(t.Ptr<uint16_t>());
  // Short locked probe: resolve the persistent buffer once. The CQ write runs
  // OUTSIDE the lock — the same probe/upload/re-lock discipline EnsureDevice2D
  // uses — and the copied handle (shared TensorAttributes) keeps the resident
  // MeshBuffer alive even if the slot is unregistered mid-upload.
  std::optional<ttnn::Tensor> persistent;
  bool tracked_base = false;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(t.data);
    tracked_base = (s != nullptr && t.data == s->host);
    if (tracked_base && s->persistent.has_value() &&
        s->persist_rows == rows && s->persist_cols == cols) {
      persistent = s->persistent;
    }
  }
  if (!tracked_base) {
    // Untracked pointer or interior view (W2c): anonymous staging, no
    // persistent buffer, no W5 counters — the caller's bulk counters still see it.
    return ttnn::Tensor::from_span(ttsl::Span<const bfloat16>(src, n),
                                   TileSpecOf(rows, cols), &device);
  }
  if (persistent.has_value()) {
    // In-place arm. Host half: exactly the packing from_span performs
    // (tt-metal ttnn/core/tensor/tensor.cpp:170 — same function, same spec,
    // same pad), with no device argument so no device work happens. Device
    // half: tt-metal's own in-place H2D (ttnn/core/tensor/tensor_ops.cpp:161
    // copy_to_device → enqueue_write_tensor into the EXISTING MeshTensor,
    // tt_metal/impl/tensor/tensor_apis.cpp:149) — the same write path
    // from_span's to_device takes, minus the fresh MeshBuffer allocation and
    // tensor creation. Bytes on the device are the same packed bytes, into a
    // buffer of the same geometry, fully overwritten: bit-identical.
    if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
      std::fprintf(stderr, "[TT-UP] UploadRowsBf16 persistent enqueue_write during capture ptr=%p rows=%u cols=%u\n",
                   (const void*)t.data, rows, cols);
    ttnn::Tensor host = ttnn::Tensor::from_span(ttsl::Span<const bfloat16>(src, n),
                                                TileSpecOf(rows, cols),
                                                /*device=*/nullptr);
    ttnn::copy_to_device(host, *persistent);
    if (std::getenv("VT_STAGING_TRACE") != nullptr)
      std::fprintf(stderr,
                   "[TT-UP-PERSIST] ptr=%p [%u,%u] in-place CQ write\n",
                   t.data, rows, cols);
    StagingPersistentWrites().fetch_add(1, std::memory_order_relaxed);
    StagingPersistentBytes().fetch_add(static_cast<uint64_t>(n) * 2,
                                       std::memory_order_relaxed);
    return *persistent;
  }
  // Allocating arm (cold slot or staging-geometry change): the full W4
  // creation path, and the returned tensor becomes the slot's persistent
  // buffer. The stale resident buffer, if any, is released here.
  ttnn::Tensor dev = ttnn::Tensor::from_span(ttsl::Span<const bfloat16>(src, n),
                                             TileSpecOf(rows, cols), &device);
  if (std::getenv("VT_STAGING_TRACE") != nullptr)
    std::fprintf(stderr,
                 "[TT-UP-ALLOC] ptr=%p [%u,%u] from_span alloc arm\n",
                 t.data, rows, cols);
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(t.data);
    if (s != nullptr && t.data == s->host) {
      s->persistent = dev;
      s->persist_rows = rows;
      s->persist_cols = cols;
    }
  }
  StagingPersistentWrites().fetch_add(1, std::memory_order_relaxed);
  StagingPersistentAllocs().fetch_add(1, std::memory_order_relaxed);
  StagingPersistentBytes().fetch_add(static_cast<uint64_t>(n) * 2,
                                     std::memory_order_relaxed);
  return dev;
}

std::mutex& WeightViewMutex() {
  static std::mutex m;
  return m;
}
std::map<uintptr_t, WeightViewShadow>& WeightViewShadows() {
  static std::map<uintptr_t, WeightViewShadow>* m =
      new std::map<uintptr_t, WeightViewShadow>(); // never destroyed (#1486)
  return *m;
}

// True iff `t` is a rank-2 contiguous tensor whose pointer is a tracked BASE
// (EnsureDevice2D's fast-path condition). Views and untracked pointers are
// the ones EnsureDevice2D stages anonymously.
bool IsTrackedBase2D(const Tensor& t) {
  if (t.rank != 2 || !t.IsContiguous()) return false;
  std::lock_guard<std::mutex> g(SlotMutex());
  BufferSlot* s = FindSlot(t.data);
  return s != nullptr && t.data == s->host;
}

// Persistent device staging for an interior/untracked BF16 weight view.
// Stages the window's own bytes once (the same from_span the anonymous arm
// runs, so the packed device bytes are identical) and reuses the resident
// tensor from then on — capture-safe and eager-cheap.
ttnn::Tensor EnsureWeightViewDevice(const Tensor& t, MeshDevice& device) {
  VT_CHECK(t.rank == 2 && t.IsContiguous() && t.dtype == DType::kBF16,
           "tenstorrent EnsureWeightViewDevice: contiguous rank-2 bf16");
  const uint32_t rows = static_cast<uint32_t>(t.shape[0]);
  const uint32_t cols = static_cast<uint32_t>(t.shape[1]);
  const uintptr_t key = reinterpret_cast<uintptr_t>(t.data);
  {
    std::lock_guard<std::mutex> g(WeightViewMutex());
    auto it = WeightViewShadows().find(key);
    if (it != WeightViewShadows().end() && it->second.device.has_value() &&
        it->second.rows == rows && it->second.cols == cols) {
      return *it->second.device;
    }
  }
  EnsureHost(t);
  const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
    std::fprintf(stderr,
                 "[TT-UP] EnsureWeightViewDevice from_span WRITE during "
                 "capture ptr=%p rows=%u cols=%u\n",
                 t.data, rows, cols);
  ttnn::Tensor dev = ttnn::Tensor::from_span(
      ttsl::Span<const bfloat16>(static_cast<const bfloat16*>(t.data), n),
      TileSpecOf(rows, cols), &device);
  // The view stage IS a bulk bf16 staging: report it through the same
  // counters EnsureDevice2D's bf16 arm bumps, so the W4 contract ("each view
  // stage is its own bulk upload") holds for the shadow arm too. Later calls
  // serve the resident shadow and, like a resident serve there, count nothing.
  StagingBulkUploads().fetch_add(1, std::memory_order_relaxed);
  StagingBulkBytes().fetch_add(static_cast<uint64_t>(n) * 2,
                               std::memory_order_relaxed);
  std::lock_guard<std::mutex> g(WeightViewMutex());
  WeightViewShadow& s = WeightViewShadows()[key];
  s.device = dev;
  s.rows = rows;
  s.cols = cols;
  return dev;
}

// MatmulBT's weight staging: tracked bases keep EnsureDevice2D's fast path;
// interior views get the persistent shadow instead of the per-call anonymous
// staging.
ttnn::Tensor EnsureMatmulWeightDevice(const Tensor& b, MeshDevice& device) {
  // A caller-owned staging (the kolibri1 TT memo's expert dequant views)
  // serves FIRST: the entry's lifetime is the owner's shared_ptr, so it can
  // never outlive its host buffer (no stale-serve) and it must never enter
  // the pointer-keyed transient maps below — an eviction of the owning memo
  // entry drops the staging exactly once instead of forcing a full re-stage
  // at the next touch and keeping the UnregisterHostBuffer scan and the
  // MarkScratchAcquired drain on the decode hot path
  // (ISSUE-LOCAL-01M54CJVSXAW32PB9AVKGJG2RH). Owned stagings are bf16 by
  // contract; the VT_TT_WEIGHT_RESIDENCY arms below do not apply to them.
  if (b.rank == 2 && b.dtype == DType::kBF16) {
    if (ttnn::Tensor* owned = OwnedWeightLookup(
            b.data, static_cast<uint32_t>(b.shape[0]),
            static_cast<uint32_t>(b.shape[1]))) {
      if (ShadowDropTraceOn())
        std::fprintf(stderr, "[TT-OWNED] serve ptr=%p\n", b.data);
      return *owned;
    }
  }
  // One lever selects the residency; a future variant is a new VALUE of
  // VT_TT_WEIGHT_RESIDENCY, not a new flag.
  switch (vllm::ParseTtWeightResidency(
      std::getenv("VT_TT_WEIGHT_RESIDENCY"))) {
    case vllm::TtWeightResidency::kBfp8:
      return EnsureBfp8WeightDevice(b, device);
    case vllm::TtWeightResidency::kBfp4:
      NoteBfp8Refusal("VT_TT_WEIGHT_RESIDENCY=bfp4: not implemented; staged "
                      "bf16");
      break;
    case vllm::TtWeightResidency::kOff:
      break;
  }
  if (b.dtype == DType::kBF16 && !IsTrackedBase2D(b))
    return EnsureWeightViewDevice(b, device);
  return EnsureDevice2D(b, device);
}

// ---- Weight residency ----------------------------------------------------
// spec .agents/specs/tenstorrent-bfp-weight-residency.md. DEFAULT OFF
// (VT_TT_WEIGHT_RESIDENCY=off / unset leaves the byte-identical bf16 staging
// path —
// the inertness gate pins that). When bfp8, a bf16 matmul weight uploads once in
// bf16, is TYPECAST on device to BFLOAT8_B (BFP8: 1 sign + 7 shared-group
// mantissa bits per element, one 8-bit exponent per 16-element group —
// tt_metal/impl/data_format/blockfloat_common.cpp `convert_bfp_to_u32`,
// Bfp8_b arm), and the bf16 staging is dropped: exactly the expand-bf16
// conversion shape, no second full-precision device copy. The native
// ttnn::matmul consumes it (bf16 activation x bfloat8_b weight is a supported
// operand pair — ttnn/operations/matmul/matmul.cpp:521-532).

std::atomic<uint64_t> g_bfp8_resident{0};
std::atomic<uint64_t> g_bfp8_uses{0};
std::atomic<uint64_t> g_bfp8_refusals{0};
std::mutex& Bfp8RefusalMutex() {
  static std::mutex m;
  return m;
}
std::string& Bfp8RefusalMsg() {
  static std::string* s = new std::string();  // never destroyed (#1486)
  return *s;
}

bool Bfp8WeightsEnabled() {
  return vllm::ParseTtWeightResidency(std::getenv("VT_TT_WEIGHT_RESIDENCY")) ==
         vllm::TtWeightResidency::kBfp8;
}
uint64_t Bfp8ResidentWeights() { return g_bfp8_resident.load(std::memory_order_relaxed); }
uint64_t Bfp8MatmulUses() { return g_bfp8_uses.load(std::memory_order_relaxed); }
uint64_t Bfp8Refusals() { return g_bfp8_refusals.load(std::memory_order_relaxed); }
void Bfp8MatmulUse() { g_bfp8_uses.fetch_add(1, std::memory_order_relaxed); }
const char* Bfp8LastRefusal() {
  std::lock_guard<std::mutex> g(Bfp8RefusalMutex());
  return Bfp8RefusalMsg().c_str();
}
void NoteBfp8Refusal(std::string reason) {
  g_bfp8_refusals.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> g(Bfp8RefusalMutex());
  Bfp8RefusalMsg() = std::move(reason);
}

// Keyed by the weight's host base pointer — the EnsureWeightViewShadow
// persistent-shadow pattern. An interior view carries its own pointer, so a
// differently-offset view stages its own BFP8 tensor and never consumes
// another slice's bytes (the Qwen3.5 BA interior-view fatality).
struct Bfp8WeightShadow {
  std::optional<ttnn::Tensor> device;
  uint32_t rows = 0, cols = 0;
  // W26 detect-and-repair: the first 8 tiles' 64-byte BFP8 exponent headers
  // (512 B) as the COLD STAGING produced them — the corruption's fingerprint
  // region (the lens map: only these headers ever clobber, mantissas intact).
  // Empty until the weight's first staging captures it.
  std::vector<uint8_t> header_ref;
  // W27 device-side D2D master restore: a SECOND on-device copy of the
  // staged BFP8 bytes. The repair becomes a D2D copy from the master (device
  // bandwidth, no H2D, no typecast re-run) instead of the ~180 ms bf16 H2D +
  // typecast re-stage. POLICY (measured, the W27 leg w27-on-1 of the first
  // run): the FULL master set at cold staging OOMs the draft trunk — 156
  // masters in and the DFlash propose path's next MlpGateUp staging threw
  // "Out of Memory: 356515840 B" with 75 MB free. The master set is LAZY per
  // CLOBBERED weight instead: Bfp8RestageWeight attaches the master from the
  // fresh bytes at the weight's FIRST detected clobber (the observed writer
  // footprint is ~55-65 weights per verify step; clean weights never pay).
  // One host re-stage per clobbered weight, once, then D2D forever. If the
  // allocation fails, the master stays empty and that weight's repair keeps
  // the host re-stage — the per-availability fallback, counted in the ledger.
  std::optional<ttnn::Tensor> master;
  // How many times this weight's headers were detected clobbered. The master
  // attaches at the SECOND clobber: a weight that clobbers once may be a
  // transient; the writer's stable footprint repeats every verify step (the
  // W26 fact), so the second clobber is the admission test that keeps the
  // master set inside the device budget without a hand-tuned key list.
  int clobbers = 0;
};
std::mutex& Bfp8WeightMutex() {
  static std::mutex m;
  return m;
}
std::map<uintptr_t, Bfp8WeightShadow>& Bfp8WeightShadows() {
  static std::map<uintptr_t, Bfp8WeightShadow>* m =
      new std::map<uintptr_t, Bfp8WeightShadow>();  // never destroyed (#1486)
  return *m;
}

// Invalidate every pointer-keyed weight-view shadow whose key lies within
// the retiring allocation [host, host+bytes). These maps are keyed by the
// VIEW's host pointer — interior offsets included — so an entry outlives
// the buffer it was staged from unless it is dropped here. The address is
// about to be reused (a pool re-hand, or a free whose malloc successor lands
// on the same address), and a surviving entry would serve the PREVIOUS
// tenant's device bytes to the new tenant's views. That is the run-to-run
// decode nondeterminism this closes: the kolibri1 memo eviction frees 7.86 MB
// dequant buffers whose up/down expert-weight views are interior pointers
// cached in WeightViewShadows; malloc reuses the address for the next
// dequant, and the new expert's GEMM stale-served the OLD expert's weights
// (onset exactly when the memo cap is first crossed and evictions begin).
// The dropped tensors' consumers may still be queued when `drain` is set
// (a pool re-hand is not a drain point); the be.Free path passes false —
// its mid-run caller is the kolibri1 memo eviction, whose queue was already
// drained by the preceding expert's scatter readback.
void DropWeightViewShadowsInRange(void* host, size_t bytes, bool drain) {
  if (host == nullptr || bytes == 0) return;
  const uintptr_t lo = reinterpret_cast<uintptr_t>(host);
  const uintptr_t hi = lo + bytes;
  std::vector<uintptr_t> wv_dead, bfp8_dead;
  {
    std::lock_guard<std::mutex> g(WeightViewMutex());
    for (auto it = WeightViewShadows().lower_bound(lo);
         it != WeightViewShadows().end() && it->first < hi; ++it)
      wv_dead.push_back(it->first);
  }
  {
    std::lock_guard<std::mutex> g(Bfp8WeightMutex());
    for (auto it = Bfp8WeightShadows().lower_bound(lo);
         it != Bfp8WeightShadows().end() && it->first < hi; ++it)
      bfp8_dead.push_back(it->first);
  }
  if (wv_dead.empty() && bfp8_dead.empty()) return;
  // Attribution probe (ISSUE-LOCAL-01M54CJVSXAW32PB9AVKGJG2RH): every sweep
  // that finds live entries, with the drop and drain counts, one line each.
  if (ShadowDropTraceOn())
    std::fprintf(stderr,
                 "[TT-DROP] range=%p..%zu wv=%zu bfp8=%zu drain=%d\n", host,
                 bytes, wv_dead.size(), bfp8_dead.size(),
                 static_cast<int>(drain));
  if (drain && !tt_capture_active())
    SharedMeshDevice().mesh_command_queue(uint8_t{0}).finish();
  {
    std::lock_guard<std::mutex> g(WeightViewMutex());
    for (const uintptr_t k : wv_dead) WeightViewShadows().erase(k);
  }
  {
    std::lock_guard<std::mutex> g(Bfp8WeightMutex());
    for (const uintptr_t k : bfp8_dead) Bfp8WeightShadows().erase(k);
  }
}

// W28 stage-time check helper (defined with the canary below).
size_t Bfp8DirectZeroHeaders(ttnn::Tensor& dev_b);

// W34 STAGING-FREEZE BISECT holder (tenstorrent_residency.cpp): the retained
// bf16 staging temporaries. Under VT_TT_BFP8_FREEZE=1 every Bfp8TypecastInstall
// bf16 upload temp is MOVED here instead of being dropped, so the DRAM
// allocator never frees nor recycles a staging-temp base for the whole run.
// The bisect: if the deterministic #52/#58/#61 header strikes disappear or
// move under the freeze, the poison is the staging-temp recycle interaction;
// if they are unchanged, the recycle is exonerated too and the remaining
// candidate is the compile-time constant class.
std::vector<ttnn::Tensor>& Bfp8FrozenStagingTemps() {
  // Heap-allocated and intentionally never destroyed: a function-static
  // vector of live ttnn tensors runs its destructor after main, when the
  // device and GraphTracker are already gone (w34-freeze-1 died exactly
  // there, in vector<ttnn::Tensor> destruction at exit, not in the run).
  static std::vector<ttnn::Tensor>* v = new std::vector<ttnn::Tensor>();
  return *v;
}

// The cold staging body, shared by EnsureBfp8WeightDevice and the W25 repair:
// bf16 from_span + on-device typecast to BFLOAT8_B. The device typecast is the
// SAME single RNE BFP pack the tt-metal host packer performs
// (typecast_sharded_program_factory.cpp:48 — BFLOAT16 -> BFLOAT8_B is a
// supported TILE conversion), executed on-device so the packed operand never
// exists on the host and the bf16 staging is dropped with the temporary.
ttnn::Tensor Bfp8StageCanaryLog(ttnn::Tensor out, uint32_t rows, uint32_t cols);

ttnn::Tensor Bfp8TypecastInstall(const Tensor& b, MeshDevice& device) {
  const uint32_t rows = static_cast<uint32_t>(b.shape[0]);
  const uint32_t cols = static_cast<uint32_t>(b.shape[1]);
  const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  // W34 STAGING-SCRATCH FIX (VT_TT_BFP8_SCRATCH, DEFAULT ON; =0 restores the
  // recycled-temporary staging for regression comparison): stage the bf16
  // upload into
  // a PERSISTENT per-(rows, cols) device scratch that is never freed, instead
  // of a fresh from_span temporary that the DRAM allocator recycles the moment
  // it drops. The w34-freeze-3 bisect proved the deterministic #52/#58/#61
  // header strikes depend on that recycle (frozen staging: the whole strike
  // window passes clean; baseline: ARRIVED-ZEROED at #52/#58/#61). The scratch
  // arm keeps one buffer per distinct staging shape (~1.5 GB across the run's
  // distinct sizes instead of ~2.6 GB per-weight temporaries), so no
  // staging-temp base is ever allocated, freed, and handed to a later weight
  // while some async writer still targets it. Bytes are identical: the host
  // span reaches the scratch through from_vector + copy_to_device (the
  // RefreshQuantEmbedRows H2D pattern), and the typecast reads the scratch.
  static const bool scratch_mode = [] {
    const char* e = std::getenv("VT_TT_BFP8_SCRATCH");
    return e == nullptr || e[0] != '0';
  }();
  const auto spec = TileSpecOf(rows, cols);
  if (scratch_mode) {
    static std::mutex scratch_mutex;
    // Keyed by (rows, cols); every entry lives for the whole process.
    static auto& scratches = *new std::map<std::pair<uint32_t, uint32_t>,
                                           std::optional<ttnn::Tensor>>();
    ttnn::Tensor* slot;
    bool fresh;
    {
      std::lock_guard<std::mutex> g(scratch_mutex);
      std::optional<ttnn::Tensor>& opt = scratches[{rows, cols}];
      fresh = !opt.has_value();
      if (fresh) opt.emplace();
      slot = &*opt;
    }
    if (fresh) {
      *slot = ttnn::Tensor::from_span(
          ttsl::Span<const bfloat16>(static_cast<const bfloat16*>(b.data), n),
          spec, &device);
      std::fprintf(stderr,
                   "[W34-SCRATCH] new %ux%u addr=0x%llx\n", rows, cols,
                   (unsigned long long)
                       slot->mesh_buffer().get_reference_buffer()->address());
    } else {
      // Host staging tensor + H2D copy into the SAME device buffer.
      ttnn::Tensor hst = ttnn::Tensor::from_span(
          ttsl::Span<const bfloat16>(static_cast<const bfloat16*>(b.data), n),
          spec, nullptr);
      ttnn::copy_to_device(hst, *slot);
    }
    ttnn::Tensor out = ttnn::typecast(*slot, ttnn::DataType::BFLOAT8_B);
    return Bfp8StageCanaryLog(std::move(out), rows, cols);
  }
  ttnn::Tensor bf16_dev = ttnn::Tensor::from_span(
      ttsl::Span<const bfloat16>(static_cast<const bfloat16*>(b.data), n),
      spec, &device);
  ttnn::Tensor out = ttnn::typecast(bf16_dev, ttnn::DataType::BFLOAT8_B);
  // W34 staging-freeze bisect (VT_TT_BFP8_FREEZE=1, diagnostic): retain the
  // bf16 upload temp so its DRAM base is never freed or recycled. Cap
  // VT_TT_BFP8_FREEZE_N (default 4096, i.e. every temp) bounds the retained
  // set; each kept temp prints one [W34-FREEZE] line with the frozen base.
  // This is the bisect instrument only — it OOMs at cap >= ~90 on the
  // Q4_K_M KV64 drafter-ON arm (w34-freeze-1/2) and is not a fix.
  static const bool freeze = [] {
    const char* e = std::getenv("VT_TT_BFP8_FREEZE");
    return e != nullptr && e[0] == '1';
  }();
  static const size_t freeze_cap = [] {
    const char* e = std::getenv("VT_TT_BFP8_FREEZE_N");
    return e == nullptr ? size_t{4096} : static_cast<size_t>(atoll(e));
  }();
  if (freeze) {
    static std::atomic<int64_t> frozen{0};
    const int64_t k = frozen.load(std::memory_order_relaxed);
    if (static_cast<size_t>(k) < freeze_cap) {
      Bfp8FrozenStagingTemps().push_back(std::move(bf16_dev));
      frozen.fetch_add(1, std::memory_order_relaxed);
      std::fprintf(stderr,
                   "[W34-FREEZE] kept=%lld addr=0x%llx bytes=%zu\n",
                   (long long)k,
                   (unsigned long long)
                       Bfp8FrozenStagingTemps().back().mesh_buffer().address(),
                   rows * static_cast<size_t>(cols) * 2);
    }
  }
  return Bfp8StageCanaryLog(std::move(out), rows, cols);
}

// W28 stage-time check (VT_TT_BFP8_CANARY=1): is the FRESH typecast output
// already header-zeroed? zero>0 here convicts the typecast-into-recycled-DRAM
// write itself; zero==0 here with a later zeroed canary convicts an async
// writer between the stage and the matmul arm. Both W34 staging arms (the
// from-span temporary and the persistent scratch) report through this.
ttnn::Tensor Bfp8StageCanaryLog(ttnn::Tensor out, uint32_t rows,
                                uint32_t cols) {
  static const bool canary = [] {
    const char* e = std::getenv("VT_TT_BFP8_CANARY");
    return e != nullptr && e[0] == '1';
  }();
  if (canary) {
    static std::atomic<int64_t> stage_seq{0};
    const int64_t sq = stage_seq.fetch_add(1, std::memory_order_relaxed);
    if (sq < 400) {
      const size_t zero = Bfp8DirectZeroHeaders(out);
      std::fprintf(stderr,
                   "[W28-STAGE] #%lld %ux%u addr=0x%llx zero_headers=%zu\n",
                   (long long)sq, rows, cols,
                   (unsigned long long)out.mesh_buffer().address(), zero);
    }
  }
  return out;
}

// W27 D2D master restore: the on-device clone the repair copies from —
// ttnn::assign with no output tensor allocates a FRESH device tensor and the
// prim::copy underneath is a PURE same-dtype copy (the capture-safe lane the
// RAC proof pins), so the master's bytes equal the staged bytes by
// construction. Used at cold staging and after a host re-stage.
ttnn::Tensor Bfp8CloneOnDevice(const ttnn::Tensor& src) {
  return ttnn::assign(src, src.memory_config(), src.dtype(), std::nullopt);
}

// The master-set cap (W27, measured): each master is one extra BFP8 tensor
// (~55 MB at the model's widths). The Q4_K_M KV64 + draft-trunk budget
// absorbs ~111 masters only up to the point where a 60 MB non-master
// allocation OOMs (w27-on-1 of the second run), and cap 92 OOMs TOO —
// a 55 MB activation allocation died with 221 MB free but no block large
// enough (w27-on-1 of the cap-92 run). Cap 64 is the largest MEASURED-STABLE
// value: two full drafter-ON legs completed at it. The steady writer
// footprint it leaves uncovered is ~46 host re-stages per verify step
// (~8.4 s/step) — the <3 s/step repair target is NOT reachable at any
// measured-stable cap, because the repeating clobber set (~89 weights)
// exceeds the master budget the device can hold alongside the draft trunk.
// Beyond the cap the repair keeps the host re-stage and the ledger counts
// the fallback. Revisit only with a footprint row of its own.
constexpr size_t kBfp8MasterCap = 64;

// Attach the D2D master to `key`'s shadow from `fresh` (just-staged bytes).
// Best-effort: an allocation failure (the KV-tight arms) leaves the master
// empty and that weight's repairs fall back to the host re-stage; the ledger
// counts both outcomes.
void Bfp8AttachMaster(const uintptr_t key, const ttnn::Tensor& fresh) {
  Bfp8DnrLedger& led = Bfp8DnrLedgers();
  {
    std::lock_guard<std::mutex> g(Bfp8WeightMutex());
    size_t held = 0;
    for (const auto& [k, sh] : Bfp8WeightShadows())
      if (sh.master.has_value()) ++held;
    if (held >= kBfp8MasterCap) {
      led.master_fail.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }
  try {
    ttnn::Tensor m = Bfp8CloneOnDevice(fresh);
    std::lock_guard<std::mutex> g(Bfp8WeightMutex());
    Bfp8WeightShadows()[key].master = std::move(m);
    led.masters.fetch_add(1, std::memory_order_relaxed);
  } catch (const std::exception& e) {
    led.master_fail.fetch_add(1, std::memory_order_relaxed);
    if (!tt_capture_active())
      std::fprintf(stderr,
                   "[BFP8-DNR] master alloc failed key=%zx (%s) — repairs "
                   "fall back to the host re-stage\n",
                   key, e.what());
  }
}

// The 9cca6a3e893 pin removed tt::tt_metal::detail::{ReadFromBuffer,
// WriteToBuffer, ReadFromDeviceDRAMChannel}; ttnn::read_buffer /
// ttnn::write_buffer are the pin's raw-byte replacements. The W29/W31
// per-bank page reads collapse into one LOGICAL prefix read: for an
// interleaved buffer page p lives at logical offset p * page_size with
// bank = page % banks, so page 0 of each bank IS interleaved pages 0..7
// (the identity the W29 scan documents) and one prefix read is byte-
// identical for the header region.
std::vector<uint8_t> Bfp8ReadRawBytes(ttnn::Tensor& dev,
                                      tt::tt_metal::Buffer* buf, size_t bytes) {
  const size_t n = std::min(bytes, buf->size());
  std::vector<uint8_t> raw(n);
  ttnn::read_buffer(
      ttnn::QueueId(0), dev,
      std::vector<std::shared_ptr<void>>{
          std::shared_ptr<void>(raw.data(), [](void*) {})},
      tt::tt_metal::BufferRegion(0, static_cast<tt::tt_metal::DeviceAddr>(n)),
      /*src_offset=*/0, /*blocking=*/true);
  return raw;
}

void Bfp8WriteRawBytes(ttnn::Tensor& dev, const std::vector<uint8_t>& raw) {
  ttnn::write_buffer(
      ttnn::QueueId(0), dev,
      std::vector<std::shared_ptr<void>>{
          std::shared_ptr<void>(const_cast<uint8_t*>(raw.data()),
                                [](void*) {})},
      tt::tt_metal::BufferRegion(
          0, static_cast<tt::tt_metal::DeviceAddr>(raw.size())));
}

// W29 bracket probe: are a buffer's first-page-per-bank tile headers zero?
// Reads ONE aligned page per bank (8 x 2 KiB, one logical prefix read) so
// every staged weight can be scanned cheaply. Returns the number of banks
// whose first page's 64-byte exponent header is all zero.
size_t Bfp8BankHeaderZeros(ttnn::Tensor& dev) {
  tt::tt_metal::Buffer* buf = dev.mesh_buffer().get_reference_buffer();
  const size_t banks =
      buf->device()->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
  // The pin requires every BufferRegion to be a page multiple, and a BFP8
  // tile page is 1088 B — derive the stride from the buffer instead of the
  // W31-era 2048 constant. Byte-identical for the header region: page 0 of
  // each bank still starts at logical offset b * page_size.
  const size_t page_bytes = buf->page_size();
  const std::vector<uint8_t> raw = Bfp8ReadRawBytes(dev, buf, banks * page_bytes);
  size_t zero = 0;
  for (size_t b = 0; b < banks; ++b) {
    const size_t off = b * page_bytes;
    if (off + 64 > raw.size()) break;
    bool z = true;
    for (size_t i = 0; i < 64; ++i)  // one BFP8_B tile exponent header
      if (raw[off + i] != 0) { z = false; break; }
    if (z) ++zero;
  }
  return zero;
}

// The pin's W29 write-trace registry (an env-gated diagnostic in
// libtt_metal.so; declared here because the engine compiles against the
// durable headers, which predate the instrument). The enclosing
// vt::tenstorrent namespace is closed and reopened so tt::tt_metal is the
// real one, not vt::tenstorrent::tt::tt_metal.
}  // namespace vt::tenstorrent
namespace tt::tt_metal {
namespace wtrace {
// WEAK: the durable link lib predates the instrument; the symbol resolves at
// runtime from the instrumented libtt_metal.so when it is first in
// LD_LIBRARY_PATH, and the call site guards on presence.
void dump_overlaps(int chip, uint64_t addr, uint64_t extent)
    __attribute__((weak));
}  // namespace wtrace
}  // namespace tt::tt_metal
namespace vt::tenstorrent {

// W29 bracket scan (env VT_TT_BFP8_CANARY=1, the canary's seq==0 check): the
// per-bank header state of EVERY staged BFP8 weight at the FIRST spec-geometry
// call — i.e. after the whole prefill, before any spec compute has touched the
// weights. A weight already zeroed here was struck during load or prefill; a
// weight still clean here that the canary strikes later was struck inside the
// spec step. Rescans the struck set on every later check (new onsets).
void Bfp8ScanShadowHeaders(int seq) {
  std::vector<std::pair<uintptr_t, size_t>> hits;
  {
    std::lock_guard<std::mutex> g(Bfp8WeightMutex());
    for (auto& [key, sh] : Bfp8WeightShadows()) {
      if (!sh.device.has_value()) continue;
      tt::tt_metal::Buffer* buf = sh.device->mesh_buffer().get_reference_buffer();
      const size_t z = Bfp8BankHeaderZeros(*sh.device);
      if (z != 0) hits.emplace_back(buf->address(), z);
    }
  }
  std::fprintf(stderr, "[W29-SCAN] seq=%d zeroed_weights=%zu", seq, hits.size());
  for (const auto& [addr, z] : hits)
    std::fprintf(stderr, " 0x%llx:%zu", (unsigned long long)addr, z);
  std::fprintf(stderr, "\n");
  if (!hits.empty()) {
    // W29: who owns / last owned the struck range at flip time? Resolved via
    // dlsym: the durable link lib predates the instrument, so a link-time
    // reference would not bind.
    using DumpOverlapsFn = void (*)(int, uint64_t, uint64_t);
    static const DumpOverlapsFn dump = [] {
      return reinterpret_cast<DumpOverlapsFn>(dlsym(
          RTLD_DEFAULT, "_ZN2tt8tt_metal6wtrace13dump_overlapsEimm"));
    }();
    if (dump != nullptr) dump(0, hits.front().first, 33423360ULL);
  }
}
ttnn::Tensor EnsureBfp8WeightDevice(const Tensor& b, MeshDevice& device) {
  const uint32_t rows = static_cast<uint32_t>(b.shape[0]);
  const uint32_t cols = static_cast<uint32_t>(b.shape[1]);
  const auto refuse = [&](std::string why) {
    NoteBfp8Refusal(std::move(why));
    if (b.dtype == DType::kBF16 && !IsTrackedBase2D(b))
      return EnsureWeightViewDevice(b, device);
    return EnsureDevice2D(b, device);
  };
  if (b.dtype != DType::kBF16)
    return refuse("tenstorrent BFP8 weight residency: weight is not bf16 (" +
                  std::to_string(static_cast<int>(b.dtype)) + ")");
  if (b.rank != 2 || !b.IsContiguous())
    return refuse("tenstorrent BFP8 weight residency: non-contiguous or "
                  "non-rank-2 weight");
  if (rows % 32 != 0 || cols % 32 != 0)
    return refuse("tenstorrent BFP8 weight residency: shape " +
                  std::to_string(rows) + "x" + std::to_string(cols) +
                  " is not TILE-aligned");
  const uintptr_t key = reinterpret_cast<uintptr_t>(b.data);
  {
    std::lock_guard<std::mutex> g(Bfp8WeightMutex());
    auto it = Bfp8WeightShadows().find(key);
    if (it != Bfp8WeightShadows().end() && it->second.device.has_value() &&
        it->second.rows == rows && it->second.cols == cols) {
      // W29 load-vs-prefill bracket: at the FIRST spec-geometry-adjacent cache
      // hits (early prefill, after load), scan every staged weight's per-bank
      // headers once — a weight zeroed here was struck during LOAD.
      static std::atomic<int64_t> hits{0};
      static const bool canary = [] {
        const char* e = std::getenv("VT_TT_BFP8_CANARY");
        return e != nullptr && e[0] == '1';
      }();
      if (canary) {
        const int64_t h = hits.fetch_add(1, std::memory_order_relaxed);
        // W29 serve-time bracket: the first 300 serves each scan THEMSELVES
        // (8 per-bank page reads) — times each weight's first zeroed read
        // against its own staging without assuming a call ordering.
        if (h < 300) {
          tt::tt_metal::Buffer* sbuf =
              it->second.device->mesh_buffer().get_reference_buffer();
          const size_t z = Bfp8BankHeaderZeros(*it->second.device);
          std::fprintf(stderr, "[W29-SERVE] #%lld addr=0x%llx rows=%u cols=%u zero_banks=%zu\n",
                       (long long)h, (unsigned long long)sbuf->address(),
                       it->second.rows, it->second.cols, z);
        }
      }
      return *it->second.device;
    }
  }
  EnsureHost(b);
  ttnn::Tensor bfp8_dev = Bfp8TypecastInstall(b, device);
  g_bfp8_resident.fetch_add(1, std::memory_order_relaxed);
  ttnn::Tensor out = bfp8_dev;
  {
    std::unique_lock<std::mutex> g(Bfp8WeightMutex());
    Bfp8WeightShadow& s = Bfp8WeightShadows()[key];
    s.device = bfp8_dev;
    s.rows = rows;
    s.cols = cols;
    s.header_ref = Bfp8HeaderProbe(bfp8_dev);
  }
  static const bool canary2 = [] {
    const char* e = std::getenv("VT_TT_BFP8_CANARY");
    return e != nullptr && e[0] == '1';
  }();
  static std::atomic<int64_t> installs{0};
  const int64_t inst = installs.fetch_add(1, std::memory_order_relaxed);
  if (canary2) {
    // W29 flip-point scan (lock released): after EVERY staging, scan every
    // staged weight's per-bank headers — the line where a weight flips
    // clean->zeroed names the staging whose install hosts the writer.
    Bfp8ScanShadowHeaders(-2000 - static_cast<int>(inst));
  }
  return out;
}

// W26 detect-and-repair: the fingerprint probe. Slices the weight's FIRST 8
// tile rows region (rows 0..31, cols 0..min(cols,256)) — the corruption map's
// bad region — and reads the raw device bytes of that small slice (~8.7 KB:
// 8 BFP8_B tiles x 1088 B), extracting the 8 x 64 B exponent headers at tile
// stride 1088. KB-scale D2H per weight per check, NOT the ~104 MB full
// readback and NOT the ~104 MB re-upload of the blanket re-stage.
constexpr size_t kDnrProbeTiles = 8;
constexpr size_t kDnrHeaderBytes = 64;   // one BFP8_B tile's exponent region
constexpr size_t kDnrTileStride = 1088;  // BFP8_B tile = 64 B hdr + 1024 B data
std::vector<uint8_t> Bfp8HeaderProbe(ttnn::Tensor& dev_b) {
  // W29 THE WRITER (ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H): the legacy probe
  // body — ttnn::slice of the weight's first 8 tiles into an 8-page BFP8
  // temp — IS the corruption's writer. The slice's output temp lands on the
  // live weight's own DRAM base (allocator double-hand; caught in the act by
  // [W29-PROBE] under VT_TT_BFP8_PROBE_ADDR=1), and its exponent headers are
  // broken — zeroed — by the pin's slice-on-BFP8 header handling (the W28
  // underreport fact). The write is 8 x 64 zeroed header bytes at the first
  // page of each of the 8 DRAM banks: EXACTLY the W25-W28 corruption map.
  // The default probe below reads the same 8 headers DIRECTLY off each bank
  // (8 x 2 KiB page reads, no device allocation, no slice) and is byte-
  // identical for the header region. VT_TT_BFP8_SLICE_PROBE=1 selects the
  // legacy body for the regression/confirmation legs ONLY.
  static const bool legacy = [] {
    const char* e = std::getenv("VT_TT_BFP8_SLICE_PROBE");
    return e != nullptr && e[0] == '1';
  }();
  tt::tt_metal::Buffer* wbuf = dev_b.mesh_buffer().get_reference_buffer();
  if (legacy) {
    static const bool probe_addr = [] {
      const char* e = std::getenv("VT_TT_BFP8_PROBE_ADDR");
      return e != nullptr && e[0] == '1';
    }();
    const auto& shape = dev_b.logical_shape();
    const uint32_t cols = static_cast<uint32_t>(shape[1]);
    const uint32_t sc = std::min<uint32_t>(cols, 32u * kDnrProbeTiles);
    ttnn::Tensor head = ttnn::slice(dev_b, ttsl::SmallVector<uint32_t>{0u, 0u},
                                    ttsl::SmallVector<uint32_t>{32u, sc},
                                    ttsl::SmallVector<uint32_t>{1u, 1u});
    auto buf = head.mesh_buffer().get_reference_buffer();
    if (probe_addr)
      std::fprintf(stderr,
                   "[W29-PROBE] weight=0x%llx size=%llu slice_out=0x%llx "
                   "%s\n",
                   (unsigned long long)wbuf->address(),
                   (unsigned long long)wbuf->size(),
                   (unsigned long long)buf->address(),
                   buf->address() == wbuf->address() ? "DOUBLE-HAND" : "ok");
    const std::vector<uint8_t> raw = Bfp8ReadRawBytes(head, buf, buf->size());
    std::vector<uint8_t> out;
    out.reserve(kDnrProbeTiles * kDnrHeaderBytes);
    for (size_t t = 0; t < kDnrProbeTiles; ++t) {
      const size_t off = t * kDnrTileStride;
      if (off + kDnrHeaderBytes > raw.size()) break;
      out.insert(out.end(), raw.begin() + static_cast<long>(off),
                 raw.begin() + static_cast<long>(off + kDnrHeaderBytes));
    }
    return out;
  }
  // The slice-free default: page 0 of each DRAM bank IS pages 0..7 of the
  // interleaved buffer (bank = page_index % num_banks), so the 8 tile
  // headers are the first 64 bytes read straight off each bank. No device
  // temp is allocated, so the probe cannot write — the writer is gone.
  const size_t banks =
      wbuf->device()->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
  // page-aligned prefix read (the pin rejects a non-page-multiple region);
  // see Bfp8BankHeaderZeros for the identity
  const size_t page_bytes = wbuf->page_size();
  const std::vector<uint8_t> raw = Bfp8ReadRawBytes(dev_b, wbuf, banks * page_bytes);
  std::vector<uint8_t> out;
  out.reserve(kDnrProbeTiles * kDnrHeaderBytes);
  for (size_t b = 0; b < banks && b < kDnrProbeTiles; ++b) {
    const size_t off = b * page_bytes;
    if (off + kDnrHeaderBytes > raw.size()) break;
    out.insert(out.end(), raw.begin() + static_cast<long>(off),
               raw.begin() + static_cast<long>(off + kDnrHeaderBytes));
  }
  return out;
}

// W27 RED-PROOF PLANT (diagnostic only, env VT_TT_BFP8_PLANT_HEADERS_ZERO=1):
// reproduces the W20 runtime writer's corruption ON DEMAND — zero the 8 tile
// exponent headers (64 B at tile stride 1088, the face-packed order the W25
// lens verified) of the working buffer's first tile row, the exact region the
// corruption map convicted. One full-buffer D2H + write-back round trip
// (~55 MB, one-time). The corrupted-weights gate leg runs this with the DNR
// mechanism disabled (VT_TT_BFP8_RESTAGE=0): the poison reaches the matmul
// unrepaired, the stream degenerates, and the tie-band gate must FAIL — the
// proof that the gate separates corrupted from healthy runs.
void Bfp8PlantHeaderZero(ttnn::Tensor& dev_b) {
  auto buf = dev_b.mesh_buffer().get_reference_buffer();
  std::vector<uint8_t> raw = Bfp8ReadRawBytes(dev_b, buf, buf->size());
  size_t zeroed = 0;
  for (size_t t = 0; t < kDnrProbeTiles; ++t) {
    const size_t off = t * kDnrTileStride;
    if (off + kDnrHeaderBytes > raw.size()) break;
    std::memset(raw.data() + off, 0, kDnrHeaderBytes);
    ++zeroed;
  }
  Bfp8WriteRawBytes(dev_b, raw);
  if (!tt_capture_active())
    std::fprintf(stderr,
                 "[BFP8-DNR-PLANT] zeroed %zu tile exponent headers in the "
                 "working buffer (the W20 corruption, planted)\n", zeroed);
}

// W28 WRITER-CATCH CANARY (ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H): env
// VT_TT_BFP8_CANARY=1, dumps under VT_TT_BFP8_CANARY_DIR (default
// /tmp/tt-w28-canary). At each DNR check of the FIRST BFP8 spec-geometry
// weight it answers, independently of the slice probe path:
//   (1) the buffer identity (DRAM base address, size, page size, pages) and
//       the full DRAM BLOCK TABLE — any OTHER allocated block overlapping
//       the weight's per-bank range is a double allocation (the allocator
//       handed a live staged weight's range to another buffer);
//   (2) a DIRECT full ReadFromBuffer of the weight's own buffer (no slice):
//       how many of the buffer's tile exponent headers are zero across the
//       WHOLE buffer, not just the probe's 8-tile window — the writer's
//       true footprint — plus a raw dump of the first 64 KiB per check and
//       a FULL raw dump on the first divergent check (the offline byte-diff
//       against the clean staging);
//   (3) an immediate re-read for stability (an async hazard shows as a
//       differing second read).
// The canary NEVER writes and never repairs; gate legs run without the env.
void Bfp8WriterCanary(const Tensor& b, ttnn::Tensor& dev_b, int seq);
void Bfp8WriterCanaryTick(const Tensor& b, ttnn::Tensor& dev_b,
                          MeshDevice& device) {
  (void)device;
  (void)b;
  static const bool canary = [] {
    const char* e = std::getenv("VT_TT_BFP8_CANARY");
    return e != nullptr && e[0] == '1';
  }();
  if (!canary) return;
  static std::atomic<int64_t> canary_seq{0};
  const int64_t seq = canary_seq.fetch_add(1, std::memory_order_relaxed);
  if (seq >= 64 || dev_b.dtype() != ttnn::DataType::BFLOAT8_B) return;
  Bfp8WriterCanary(b, dev_b, static_cast<int>(seq));
}

// Count the ZERO tile exponent headers (64 B at each page's offset 0) across
// the weight's WHOLE buffer — the writer's true footprint, slice-free.
size_t Bfp8DirectZeroHeaders(ttnn::Tensor& dev_b) {
  tt::tt_metal::Buffer* buf = dev_b.mesh_buffer().get_reference_buffer();
  const uint64_t size = buf->size();
  const uint64_t page = buf->page_size();
  const uint64_t pages = buf->num_pages();
  const std::vector<uint8_t> raw = Bfp8ReadRawBytes(dev_b, buf, buf->size());
  size_t zero_pages = 0;
  for (uint64_t p = 0; p < pages && (p + 1) * page <= size; ++p) {
    const uint8_t* h = raw.data() + p * page;
    bool z = true;
    for (uint64_t i = 0; i < kDnrHeaderBytes && i < page; ++i)
      if (h[i] != 0) { z = false; break; }
    if (z) ++zero_pages;
  }
  return zero_pages;
}

void Bfp8WriterCanary(const Tensor& b, ttnn::Tensor& dev_b, int seq) {
  // (MICRO) first check only: does the pin's bf16->bfp8_b typecast WRITE the
  // tile exponent headers of its output, or leave them at the recycled/zero
  // backing bytes? Prefill a fresh bfp8 buffer with 0xFF raw, typecast a
  // nonzero bf16 [64,256] (exactly 8 tiles) INTO it, read the headers back:
  //   0xFF survives -> the typecast skips the header write and the zeros the
  //     engine sees come from zeroed recycled backing (the writer is the
  //     typecast's missing header write over zero-init/recycled DRAM);
  //   zeros -> the typecast itself zeroes the headers.
  // A fresh-allocation control typecast runs beside it.
  if (seq == 0 || seq == 63) {
    // W29 bracket scan: the per-bank header state of EVERY staged BFP8
    // weight at the first (#0) and last (#63) spec-geometry canary check.
    Bfp8ScanShadowHeaders(seq);
  }
  if (seq == 0) {
    MeshDevice& device = SharedMeshDevice();
    constexpr uint32_t mr = 64, mc = 256;
    std::vector<bfloat16> host(static_cast<size_t>(mr) * mc);
    for (size_t i = 0; i < host.size(); ++i)
      host[i] = bfloat16(0.125f * static_cast<float>(i % 13) + 1.0f);
    ttnn::Tensor bf16_dev = ttnn::Tensor::from_span(
        ttsl::Span<const bfloat16>(host.data(), host.size()),
        TileSpecOf(mr, mc), &device);
    // (1) the FRESH-allocation control.
    ttnn::Tensor fresh = ttnn::typecast(bf16_dev, ttnn::DataType::BFLOAT8_B);
    const size_t fresh_zero = Bfp8DirectZeroHeaders(fresh);
    // (2) the 0xFF-prefilled-target arm.
    ttnn::Tensor into = ttnn::zeros(
        ttnn::Shape({mr, mc}), ttnn::DataType::BFLOAT8_B, ttnn::Layout::TILE,
        std::ref(device));
    tt::tt_metal::Buffer* ib = into.mesh_buffer().get_reference_buffer();
    {
      std::vector<uint8_t> ff(ib->size(), 0xFF);
      Bfp8WriteRawBytes(into, ff);
    }
    const size_t ff_zero_before = Bfp8DirectZeroHeaders(into);
    (void)ttnn::typecast(bf16_dev, ttnn::DataType::BFLOAT8_B,
                         std::nullopt, into);
    const size_t into_zero_after = Bfp8DirectZeroHeaders(into);
    std::fprintf(stderr,
                 "[W28-MICRO] fresh_zero=%zu ff_zero_before=%zu "
                 "into_zero_after=%zu (0 => headers written; >0 => the "
                 "typecast leaves/zeroes them)\n",
                 fresh_zero, ff_zero_before, into_zero_after);
  }
  // (PRE) the direct read BEFORE anything else this tick runs — the weight's
  // state as the matmul arm is about to consume it.
  const size_t pre = Bfp8DirectZeroHeaders(dev_b);
  // (PROBE) the exact probe path every detection rides (ttnn::slice on the
  // TILE-layout bfp8 tensor + the buffer read).
  const std::vector<uint8_t> probe = Bfp8HeaderProbe(dev_b);
  size_t probe_zero = 0;
  for (size_t t = 0; t < kDnrProbeTiles && t * kDnrTileStride + kDnrHeaderBytes <= probe.size(); ++t) {
    bool z = true;
    for (size_t i = 0; i < kDnrHeaderBytes; ++i)
      if (probe[t * kDnrTileStride + i] != 0) { z = false; break; }
    if (z) ++probe_zero;
  }
  // (POST) the direct read again — PRE==POST==0 proves nothing wrote; PRE==0
  // && POST>0 convicts the probe chain itself as the writer.
  const size_t post = Bfp8DirectZeroHeaders(dev_b);
  tt::tt_metal::Buffer* buf = dev_b.mesh_buffer().get_reference_buffer();
  const uint64_t addr = buf->address();
  const uint64_t size = buf->size();
  const uint64_t page = buf->page_size();
  const uint64_t pages = buf->num_pages();
  // (1) the DRAM block table: every block, its range, its allocated flag.
  const auto& view = tt::tt_metal::detail::GetMemoryView(
      buf->device(), tt::tt_metal::BufferType::DRAM);
  const uint64_t banks = view.num_banks;
  std::fprintf(stderr,
               "[W28-CANARY] #%d addr=0x%llx size=%llu page=%llu pages=%llu "
               "banks=%llu blocks=%zu\n",
               seq, (unsigned long long)addr, (unsigned long long)size,
               (unsigned long long)page, (unsigned long long)pages,
               (unsigned long long)banks, view.block_table.size());
  size_t overlaps = 0;
  for (const auto& b : view.block_table) {
    const uint64_t ba = std::stoull(b.at("address"));
    const uint64_t bs = std::stoull(b.at("size"));
    const bool alloc = b.at("allocated") == "true";
    if (!alloc) continue;
    // An interleaved allocation occupies the same per-bank range in every
    // bank; the block table is per-bank heap space. Overlap test in that
    // space; the weight's own block is expected.
    if (ba < addr + size && addr < ba + bs) ++overlaps;
  }
  if (overlaps > 1)
    std::fprintf(stderr,
                 "[W28-CANARY] #%d OVERLAP: %zu allocated blocks intersect "
                 "the weight's per-bank range\n",
                 seq, overlaps);
  std::fprintf(stderr,
               "[W28-CANARY] #%d pre=%zu post=%zu probe_zero=%zu/%zu "
               "verdict=%s capture_hit=%d\n",
               seq, pre, post, probe_zero, kDnrProbeTiles,
               post > pre ? "PROBE-CHAIN-WRITES-WEIGHT" : (post > 0 ? "ARRIVED-ZEROED" : "clean"),
               TraceCaptureBlockHit(addr) ? 1 : 0);
  if (post > 0) {
    // W28 attribution: re-typecast the SAME host source into a fresh buffer
    // (the typecast is deterministic and exonerated by [W28-MICRO]) and diff
    // the two device buffers byte-for-byte — the differing byte set is the
    // WRITER's exact write pattern (extent, alignment, page distribution).
    tt::tt_metal::Buffer* buf0 = dev_b.mesh_buffer().get_reference_buffer();
    const std::vector<uint8_t> raw = Bfp8ReadRawBytes(dev_b, buf0, buf0->size());
    ttnn::Tensor clean = Bfp8TypecastInstall(b, SharedMeshDevice());
    tt::tt_metal::Buffer* cb2 = clean.mesh_buffer().get_reference_buffer();
    const std::vector<uint8_t> ref = Bfp8ReadRawBytes(clean, cb2, cb2->size());
    size_t diff = 0, hdr_diff = 0, data_diff = 0, zero_bytes = 0;
    uint64_t first_diff = size, last_diff = 0;
    for (uint64_t i = 0; i < size && i < ref.size(); ++i) {
      if (raw[i] != ref[i]) {
        ++diff;
        const uint64_t off = i % page;
        if (off < kDnrHeaderBytes) ++hdr_diff; else ++data_diff;
        if (raw[i] == 0) ++zero_bytes;
        if (i < first_diff) first_diff = i;
        last_diff = i;
      }
    }
  std::fprintf(stderr,
               "[W28-DIFF] #%d diff=%llu hdr=%llu data=%llu "
               "diff_zero=%llu range=[0x%llx,0x%llx] page=%llu "
               "capture_hit=%d\n",
               seq, (unsigned long long)diff,
               (unsigned long long)hdr_diff, (unsigned long long)data_diff,
               (unsigned long long)zero_bytes,
               (unsigned long long)first_diff,
               (unsigned long long)last_diff,
               (unsigned long long)page,
               TraceCaptureBlockHit(addr) ? 1 : 0);
    static const char* dir2 = std::getenv("VT_TT_BFP8_CANARY_DIR");
    if (dir2 == nullptr) dir2 = "/tmp/tt-w28-canary";
    std::error_code ec2;
    std::filesystem::create_directories(dir2, ec2);
    char path[512];
    std::snprintf(path, sizeof(path), "%s/w28-clobbered-%02d.raw", dir2, seq);
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(raw.data()),
            static_cast<std::streamsize>(std::min<uint64_t>(size, 1 << 20)));
    std::snprintf(path, sizeof(path), "%s/w28-clean-%02d.raw", dir2, seq);
    std::ofstream f2(path, std::ios::binary);
    f2.write(reinterpret_cast<const char*>(ref.data()),
             static_cast<std::streamsize>(std::min<uint64_t>(ref.size(), 1 << 20)));
    std::fprintf(stderr, "[W28-CANARY] #%d raw dumps (clobbered/clean 1MiB) -> %s\n",
                 seq, dir2);
  }
}

// W26 (2026-11-19, ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H): the DETECT-AND-
// REPAIR form of the W25 repair. The W25 unconditional re-stage removed the
// poison but paid ~18.5 s/token (7 x ~104 MB H2D + typecast per verify step).
// This form compares each spec-geometry weight's 512 B header fingerprint
// against the reference the cold staging captured, and re-stages ONLY the
// weight whose headers clobbered. Clean weights: one KB-scale D2H each.
ttnn::Tensor Bfp8DetectRepair(const Tensor& b, ttnn::Tensor& dev_b,
                              MeshDevice& device) {
  const uintptr_t key = reinterpret_cast<uintptr_t>(b.data);
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<uint8_t> cur = Bfp8HeaderProbe(dev_b);
  bool repair = false;
  bool captured = false;
  size_t bad = 0;
  {
    std::lock_guard<std::mutex> g(Bfp8WeightMutex());
    auto it = Bfp8WeightShadows().find(key);
    if (it != Bfp8WeightShadows().end() && it->second.device.has_value()) {
      if (it->second.header_ref.empty()) {
        // A shadow staged before this wave. Stored as-is: the cold path runs
        // at load time, long before the runtime writer ever lands, so
        // first-sight bytes are clean.
        it->second.header_ref = cur;
        captured = true;
      } else {
        for (size_t i = 0; i < cur.size() && i < it->second.header_ref.size(); ++i)
          if (cur[i] != it->second.header_ref[i]) ++bad;
        repair = bad != 0;
        if (repair) it->second.clobbers += 1;
      }
    }
  }
  ttnn::Tensor out = dev_b;
  bool d2d = false;
  if (repair) {
    // W27 D2D master restore: the master holds the cold-staged BFP8 bytes on
    // device, so the repair is a PURE same-dtype ttnn::copy INTO the working
    // buffer (device bandwidth, no H2D, no typecast re-run) — the shadow's
    // `device` tensor stays the served buffer and header_ref stays valid (the
    // restored bytes equal the reference by construction). Weights without a
    // master (the allocation failed) keep the W26 host re-stage fallback.
    bool have_master = false;
    {
      std::lock_guard<std::mutex> g(Bfp8WeightMutex());
      auto it = Bfp8WeightShadows().find(key);
      have_master = it != Bfp8WeightShadows().end() &&
                    it->second.master.has_value();
    }
    if (have_master) {
      // FRESH-ALLOCATION D2D restore, not an in-place overwrite: the third
      // run (w27-on-1 of the capped run) restored into the SAME buffer and
      // the writer's clobber pattern CHANGED — 755 repairs over the run
      // (vs W26's 617) and the stream diverged past the tie band, because
      // the writer re-poisons the address it knows and the poison lands
      // between the restore and the matmul read. The W25/W26 form's fresh
      // allocation is load-bearing: the repaired weight moves to an address
      // the writer has not targeted, and the freed corrupted buffer leaves
      // the writer's reach. Clone from the master (a pure same-dtype device
      // copy, ~2 ms — no H2D, no typecast re-run) and install the clone as
      // the shadow's served tensor.
      ttnn::Tensor fresh = Bfp8CloneOnDevice(*Bfp8WeightShadows()[key].master);
      {
        std::lock_guard<std::mutex> g(Bfp8WeightMutex());
        Bfp8WeightShadows()[key].device = fresh;
      }
      out = std::move(fresh);
      d2d = true;
    } else {
      out = Bfp8RestageWeight(b, device);  // re-stores header_ref from the fresh bytes
    }
  }
  const int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
  Bfp8DnrLedger& led = Bfp8DnrLedgers();
  led.checks.fetch_add(1, std::memory_order_relaxed);
  led.check_us.fetch_add(us, std::memory_order_relaxed);
  if (repair) {
    led.repairs.fetch_add(1, std::memory_order_relaxed);
    led.repair_us.fetch_add(us, std::memory_order_relaxed);
    if (d2d) led.repairs_d2d.fetch_add(1, std::memory_order_relaxed);
  }
  static const bool trace = [] {
    const char* e = std::getenv("VT_TT_BFP8_DNR_TRACE");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
  }();
  if (trace && !tt_capture_active()) {
    std::fprintf(stderr,
                 "[BFP8-DNR] key=%zx n=%zu us=%lld repair=%d d2d=%d bad=%zu "
                 "captured=%d repairs=%lld repairs_d2d=%lld repair_us=%lld "
                 "masters=%lld master_fail=%lld check_us_total=%lld\n",
                 key, cur.size(), static_cast<long long>(us), repair ? 1 : 0,
                 d2d ? 1 : 0, bad, captured ? 1 : 0,
                 static_cast<long long>(led.repairs.load(std::memory_order_relaxed)),
                 static_cast<long long>(led.repairs_d2d.load(std::memory_order_relaxed)),
                 static_cast<long long>(led.repair_us.load(std::memory_order_relaxed)),
                 static_cast<long long>(led.masters.load(std::memory_order_relaxed)),
                 static_cast<long long>(led.master_fail.load(std::memory_order_relaxed)),
                 static_cast<long long>(led.check_us.load(std::memory_order_relaxed)));
  }
  return out;
}

// W25 repair (2026-11-18, ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H): the lens
// instrument's corruption map (docs/bench-evidence/qwen38-dflash2-stage-c-w3-
// 20261115/, the W25 section) shows the staged BFP8 weight's EXPONENT HEADERS
// of its first 8 tiles (512 B at the buffer start, mantissas intact) clobbered
// at RUNTIME — zero at dump time on the failing call, with the matmul's output
// first-tile garbage (bf16-max patterns, the compute must have consumed
// foreign exp bytes) — while the metadata readback stays blind: an exp-zero
// tile decodes to all-zero through tt-metal's own reader, so the trusted
// dual-read lens saw "sane". NOT a layout mismatch: the W25 lens verified the
// staged bytes decode 100% identical to the metadata readback under the pin's
// face-packed tile order (bfloat8.cpp pack_as_bfp8_tiles) — the W23
// "two layouts" reading was a plain-BFP8 decoder artifact. The repair rides
// the W23-verified fact that a FRESH re-stage is clean every time: re-run the
// cold path unconditionally (fresh typecast = fresh allocation = fresh bytes)
// and install it as the weight's shadow. Cost: one bf16->bfp8 device typecast
// per spec-geometry weight per call (~ms); the memory footprint is unchanged.
ttnn::Tensor Bfp8RestageWeight(const Tensor& b, MeshDevice& device) {
  EnsureHost(b);
  ttnn::Tensor bfp8_dev = Bfp8TypecastInstall(b, device);
  const uintptr_t key = reinterpret_cast<uintptr_t>(b.data);
  std::unique_lock<std::mutex> g(Bfp8WeightMutex());
  Bfp8WeightShadow& s = Bfp8WeightShadows()[key];
  s.device = bfp8_dev;
  s.rows = static_cast<uint32_t>(b.shape[0]);
  s.cols = static_cast<uint32_t>(b.shape[1]);
  s.header_ref = Bfp8HeaderProbe(bfp8_dev);
  const int clobbers = ++s.clobbers;
  g.unlock();
  // W27: the master attaches at the SECOND clobber of the weight (the
  // admission test above) — from the same fresh bytes, so every later repair
  // of the weight rides the D2D lane. First-time clobbers pay the host
  // re-stage and stay masterless unless they repeat.
  if (clobbers >= 2 && !s.master.has_value())
    Bfp8AttachMaster(key, bfp8_dev);
  return bfp8_dev;
}


// Return a TILE BFLOAT16 device tensor for rank-2 `t`, uploading only when the
// device shadow is missing or stale. Same-numel reshape reuses a resident
// shadow without host round-trip — needed so qk-RmsNorm on a [T*H, Dh] view
// can consume QkvSplit's [T, H*Dh] device result.
ttnn::Tensor EnsureDevice2D(const Tensor& t, MeshDevice& device) {
  VT_CHECK(t.rank == 2 && t.IsContiguous(),
           "tenstorrent: EnsureDevice2D expects contiguous rank-2");
  const uint32_t rows = static_cast<uint32_t>(t.shape[0]);
  const uint32_t cols = static_cast<uint32_t>(t.shape[1]);
  // The per-slot cache describes the BASE allocation. An interior view
  // (e.g. packed_weight.Slice(0, Hv, 2*Hv) fed to a matmul) resolves to the
  // base slot but must NEVER hit nor store against it: the cached tensor is
  // the BASE's staging, and returning it for a differently-offset view makes
  // the consumer read another slice's bytes (Qwen3.5 BA: TT computed the `a`
  // projection with the `b` weight rows — BACKEND-TENSTORRENT-QWEN35 W2c).
  bool tracked_base = false;
  bool need_host_refresh = false;
  bool reserved_base = false;
  {
    // W4 lever 2 (#2107): ONE locked probe resolves everything this call
    // needs — the tracked fast paths (exact-shape hit and same-numel
    // reshape), the interior-view refusal, and whether the base's host
    // master must be pulled back from the device before its bytes are read.
    // The pre-W4 shape re-probed the slot map under the mutex up to four
    // times per call.
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(t.data);
    tracked_base = (s != nullptr && t.data == s->host);
    reserved_base = tracked_base && s->device_reserved;
    if (tracked_base && s->device_current && s->device.has_value()) {
      if (s->dev_rows == rows && s->dev_cols == cols) {
        const auto ls = s->device->logical_shape();
        if (ls.rank() == 2 && ls[0] == rows && ls[1] == cols) {
          // FLINT-TT-DENSE-MLP-STAGING: the exact-shape serve. Trace it
          // (default off) — this is the arm whose stale-serve the row's
          // one-consumer-per-forward poison rides.
          if (std::getenv("VT_STAGING_TRACE") != nullptr)
            std::fprintf(stderr,
                         "[TT-EXACT-SERVE] ptr=%p [%u,%u] bf16 shadow serve\n",
                         t.data, rows, cols);
          return *s->device;
        }
        // ONE chain in BOTH passes (W4 doctrine; ISSUE-LOCAL-01M3JXEFQKSZP2
        // 3PP2HWY9G0VQ). The tt_capture_active() arm this replaced ran a bare
        // ttnn::reshape on the TILED shadow, a program the eager pass never
        // warmed (its row-major reshape is a free view), so the first decode
        // capture on a rank-3-committed slot (CommitDeviceLogical2D, e.g. the
        // 27B attention output) created ReshapeViewTiledProgramFactory's
        // program mid-capture and died on its to_device write. The chain
        // below is warmed by the eager pass at this exact spec, so under
        // capture it is a program-cache hit with no writes.
        ttnn::Tensor reshaped = ttnn::to_layout(
            ttnn::reshape(ttnn::to_layout(*s->device, ttnn::Layout::ROW_MAJOR),
                          ttnn::Shape({rows, cols})),
            s->device->layout());
        s->device = reshaped;
        return *s->device;
      }
      const uint64_t have =
          static_cast<uint64_t>(s->dev_rows) * static_cast<uint64_t>(s->dev_cols);
      const uint64_t want = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
      if (have == want) {
        if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr)
          std::fprintf(stderr,
                       "[TT-RESHAPE] arm726 rows=%u cols=%u dev=%ux%u cap=%d\n",
                       rows, cols, s->dev_rows, s->dev_cols,
                       (int)tt_capture_active());
        if (tt_capture_active()) {
          ttnn::Tensor reshaped =
              CaptureSafeReshape(*s->device, ttnn::Shape({rows, cols}));
          s->device = reshaped;
          s->dev_rows = rows;
          s->dev_cols = cols;
          return *s->device;
        }
        ttnn::Tensor reshaped =
            ttnn::reshape(*s->device, ttnn::Shape({rows, cols}));
        s->device = reshaped;
        s->dev_rows = rows;
        s->dev_cols = cols;
        return *s->device;
      }
    }
    // Interior view over a base whose host master is neither current nor
    // device-refreshable would read stale bytes — refuse loudly, the same
    // state the post-refresh check below the old probe observed.
    need_host_refresh = (s != nullptr && s->device_current && !s->host_current);
    VT_CHECK(tracked_base || s == nullptr || need_host_refresh || s->host_current,
             "tenstorrent: EnsureDevice2D interior view of a device-current "
             "base is unsupported (would read stale bytes); stage via the "
             "base tensor");
  }
  // The reservation arm is bf16-only: it serves the slot's W5 persistent
  // staging buffer (BFLOAT16/TILE) or a fresh BFLOAT16 empty, so a master of
  // any other dtype taking the arm would receive a bf16 device tensor for its
  // declared dtype. A non-bf16 master whose first device use lands on an
  // acquired block falls through to the normal staging path below, whose f32
  // arm keeps the declared dtype (the W7 invariant).
  if (reserved_base && t.dtype == DType::kBF16) {
    // W7 (#2282) reservation: see BufferSlot::device_reserved. The previous
    // tenant's bytes sit on BOTH sides and the new tenant's pending device op
    // overwrites the buffer it is served — stage NOTHING. Serve the resident
    // persistent allocation at the same geometry, or hand out an empty one at
    // a new geometry (no bytes move in either direction). Restage semantics:
    // the service ALIASES the slot's persistent buffer in place (W5), it does
    // not create a fresh snapshot. The re-check under the lock covers a host
    // write that raced the probe: once the bytes are real, the upload
    // contract applies again.
    bool served = false;
    ttnn::Tensor dev;
    {
      std::lock_guard<std::mutex> g(SlotMutex());
      BufferSlot* s = FindSlot(t.data);
      // The reservation describes a slot whose bytes are still the previous
      // tenant's on both sides. A live shadow means some producer already
      // established the content — serving the resident persistent buffer here
      // would discard it and hand the consumer stale bytes (the W7 drift,
      // #2282). Refuse: the normal paths below serve or restage the truth.
      if (s != nullptr && t.data == s->host && s->device_reserved &&
          !s->device_current) {
        if (s->persistent.has_value() && s->persist_rows == rows &&
            s->persist_cols == cols) {
          dev = *s->persistent;
        } else {
          dev = ttnn::empty(ttnn::Shape({rows, cols}), ttnn::DataType::BFLOAT16,
                            ttnn::Layout::TILE, &device, ttnn::MemoryConfig{});
        }
        s->device = dev;
        s->dev_rows = rows;
        s->dev_cols = cols;
        s->device_current = true;
        s->host_current = false;
        s->device_reserved = false;
        // FLINT-TT-DENSE-MLP-STAGING: the arm this row chases. A reservation
        // serve hands the consumer the PREVIOUS tenant's buffer (aliased in
        // place) with NO staging — correct only when the pending op WRITES
        // the full geometry. When the consumer instead READS, the value is
        // whatever the previous tenant left. Trace it (default off).
        if (std::getenv("VT_STAGING_TRACE") != nullptr)
          std::fprintf(stderr,
                       "[TT-RESERVE-SERVE] ptr=%p [%u,%u] bf16 — served %s, "
                       "no staging\n",
                       t.data, rows, cols,
                       s->persistent.has_value() ? "persistent" : "empty");
        StagingAvoidedReservation().fetch_add(1, std::memory_order_relaxed);
        served = true;
      }
    }
    if (served) return dev;
  }
  if (need_host_refresh) EnsureHostBytes(t.data);
  // HOST-FREE-FORWARD defect: this loop consumed HOST bytes without checking
  // slot residency. Under host-free decode a producer commits device-only
  // (host_current=false), so the next consumer staging through here uploaded
  // pool-fresh zeros and then marked the slot host_current=true — corrupting
  // both the value and the record. Refresh the host bytes from the device
  // shadow before reading them.
  EnsureHostBytes(t.data);
  ttnn::Tensor dev;
  const bool stg_trace = std::getenv("VT_STAGING_TRACE") != nullptr;
  if (t.dtype == DType::kBF16) {
    // W4 lever 1 (#2107): contiguous bf16 masters skip the f32 intermediate
    // entirely — the raw window bytes go to the device in one from_span.
    if (stg_trace)
      std::fprintf(stderr,
                   "[TT-STAGE-UPLOAD] ptr=%p [%u,%u] bf16 bulk upload\n",
                   t.data, rows, cols);
    dev = UploadRowsBf16(t, rows, cols, device);
    StagingBulkUploads().fetch_add(1, std::memory_order_relaxed);
    StagingBulkBytes().fetch_add(static_cast<uint64_t>(rows) * cols * 2,
                                 std::memory_order_relaxed);
  } else {
    // f16/f32 masters keep the f32 reference arm (genuine conversion); the
    // element count is hoisted — the old loop evaluated Numel() per element.
    const int64_t n = t.Numel();
    std::vector<float> host(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
      host[static_cast<size_t>(i)] = LoadElemF32(t, i);
    dev = UploadRows(host.data(), rows, cols, device);
    StagingF32Elems().fetch_add(static_cast<uint64_t>(n),
                                std::memory_order_relaxed);
  }
  if (HostFreeDecodeEnabled()) {
    // Prime the persistent-zero cache for this spec during the eager warmup
    // (capture-safe zeroing replays ttnn::copy(zero, dst) — see MemsetDevice).
    ZeroCachePrime(ttnn::Shape({rows, cols}), ttnn::DataType::BFLOAT16,
                   ttnn::Layout::TILE, device);
  }
  std::lock_guard<std::mutex> g(SlotMutex());
  BufferSlot* s = FindSlot(t.data);
  if (s != nullptr && t.data == s->host) {
    if (stg_trace)
      std::fprintf(stderr,
                   "[TT-STAGE-INSTALL] ptr=%p [%u,%u] slot installed\n",
                   t.data, rows, cols);
    s->device = dev;
    s->dev_rows = rows;
    s->dev_cols = cols;
    s->device_current = true;
    s->host_current = true;
  }
  return dev;
}

// (StageWeightBf16ForTest is defined at vt::tenstorrent scope below — it
// needs external linkage for the focused test and calls EnsureDevice2D,
// which stays TU-internal here.)

// Test surface for the stale-serve fix (external linkage, same pattern):
// StageWeightViewForTest stages an INTERIOR bf16 weight view exactly as
// EnsureMatmulWeightDevice routes it (a WeightViewShadows entry keyed by
// the view's pointer), and WeightViewShadowCountForTest reports the map
// size, so a focused case can verify that freeing the owning buffer drops
// the entries keyed inside it.
void StageWeightViewForTest(const Tensor& t) {
  (void)EnsureWeightViewDevice(t, SharedMeshDevice());
}
size_t WeightViewShadowCountForTest() {
  std::lock_guard<std::mutex> g(WeightViewMutex());
  return WeightViewShadows().size();
}

// ---- The OWNED staged-weight seam -----------------------------------------
// See tenstorrent_internal.h. The map holds one shared_ptr per live owner
// staging; the returned handle's aliasing deleter erases the entry, so the
// resident tensor dies exactly when the caller's handle does — never before
// its host buffer can be reused by a new tenant, and never carried into the
// range the transient sweeps must police.
std::map<uintptr_t, std::shared_ptr<ttnn::Tensor>>& OwnedWeightShadows() {
  static std::map<uintptr_t, std::shared_ptr<ttnn::Tensor>>* m =
      new std::map<uintptr_t, std::shared_ptr<ttnn::Tensor>>();  // #1486
  return *m;
}

std::mutex& OwnedWeightMutex() {
  static std::mutex m;
  return m;
}

std::shared_ptr<ttnn::Tensor> StageOwnedWeightDevice(const Tensor& t,
                                                     MeshDevice& device) {
  VT_CHECK(t.rank == 2 && t.IsContiguous() && t.dtype == DType::kBF16,
           "tenstorrent StageOwnedWeightDevice: contiguous rank-2 bf16");
  const uint32_t rows = static_cast<uint32_t>(t.shape[0]);
  const uint32_t cols = static_cast<uint32_t>(t.shape[1]);
  const uintptr_t key = reinterpret_cast<uintptr_t>(t.data);
  {
    std::lock_guard<std::mutex> g(OwnedWeightMutex());
    auto it = OwnedWeightShadows().find(key);
    if (it != OwnedWeightShadows().end()) return it->second;
  }
  EnsureHost(t);
  const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
    std::fprintf(stderr,
                 "[TT-UP] StageOwnedWeightDevice from_span WRITE during "
                 "capture ptr=%p rows=%u cols=%u\n",
                 t.data, rows, cols);
  auto staged = std::make_shared<ttnn::Tensor>(ttnn::Tensor::from_span(
      ttsl::Span<const bfloat16>(static_cast<const bfloat16*>(t.data), n),
      TileSpecOf(rows, cols), &device));
  if (ShadowDropTraceOn())
    std::fprintf(stderr, "[TT-OWNED] stage ptr=%p rows=%u cols=%u\n", t.data,
                 rows, cols);
  // Same counters EnsureWeightViewDevice bumps: an owned stage IS a bulk
  // bf16 staging under the W4 contract, and later calls serve the resident
  // entry and count nothing.
  StagingBulkUploads().fetch_add(1, std::memory_order_relaxed);
  StagingBulkBytes().fetch_add(static_cast<uint64_t>(n) * 2,
                               std::memory_order_relaxed);
  std::lock_guard<std::mutex> g(OwnedWeightMutex());
  auto handle = std::shared_ptr<ttnn::Tensor>(staged.get(), [key](ttnn::Tensor*) {
    std::lock_guard<std::mutex> g(OwnedWeightMutex());
    OwnedWeightShadows().erase(key);
  });
  OwnedWeightShadows()[key] = std::move(staged);
  return handle;
}

ttnn::Tensor* OwnedWeightLookup(const void* host, uint32_t rows,
                                uint32_t cols) {
  std::lock_guard<std::mutex> g(OwnedWeightMutex());
  auto it = OwnedWeightShadows().find(reinterpret_cast<uintptr_t>(host));
  if (it == OwnedWeightShadows().end()) return nullptr;
  const auto shape = it->second->logical_shape();
  if (shape.rank() != 2 ||
      static_cast<uint32_t>(shape[0]) != rows ||
      static_cast<uint32_t>(shape[1]) != cols)
    return nullptr;
  return it->second.get();
}

std::shared_ptr<void> StageOwnedWeight(const Tensor& t) {
  return StageOwnedWeightDevice(t, SharedMeshDevice());
}

// DEBUG (BACKEND-TENSTORRENT-QWEN35 W2c): ensure the tensor is staged on
// device exactly as a consuming kernel would, then read the DEVICE copy back.
// Comparing this against the host master exposes staging corruption that a
// host-side dump cannot see.
// True when `t` already has a device-resident shadow matching [rows, cols]
// (exact shape). Used to pick device vs host kernels without forcing upload.
bool DeviceShadowExact(const Tensor& t, uint32_t rows, uint32_t cols) {
  std::lock_guard<std::mutex> g(SlotMutex());
  BufferSlot* s = FindSlot(t.data);
  return s != nullptr && s->device_current && s->device.has_value() &&
         s->dev_rows == rows && s->dev_cols == cols;
}

// ISSUE-LOCAL-01M3JXEFQKSZP23PP2HWY9G0VQ test surfaces (external linkage, the
// DeviceShadowExact pattern — the test TU stays free of ttnn headers).
// CommitRank3DeviceLogicalForTest reproduces the slot state a decode op
// leaves after CommitDeviceLogical2D on a rank-3 device result: the shadow's
// logical shape stays [b, h, d] while the slot records the flat 2D geometry
// [b*h, d]. The next EnsureDevice2D at [b*h, d] takes the exact-rows/cols arm
// whose logical shape mismatches — the arm that must run ONE chain in both
// passes. EnsureDevice2DForTest is that call.
void CommitRank3DeviceLogicalForTest(Tensor& out, uint32_t b, uint32_t h, uint32_t d) {
  VT_CHECK(out.IsContiguous(), "CommitRank3DeviceLogicalForTest expects contiguous out");
  VT_CHECK(out.Numel() == static_cast<int64_t>(b) * h * d, "numel mismatch");
  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev = EnsureDevice2D(out, device);
  ttnn::Tensor r3 = ttnn::reshape(dev, ttnn::Shape({b, h, d}));
  CommitDeviceLogical2D(out, std::move(r3), b * h, d);
}

void EnsureDevice2DForTest(Tensor& t) { (void)EnsureDevice2D(t, SharedMeshDevice()); }


// to host (the residency win). Host is marked stale until EnsureHost.
// Device tensor is stored as logical [rows, cols] TILE (may differ from out's
// rank-3 view as long as numel matches) so a later Reshape+EnsureDevice2D hits.
void CommitDeviceLogical2D(Tensor& out, ttnn::Tensor dev, uint32_t rows, uint32_t cols) {
  VT_CHECK(out.IsContiguous(), "tenstorrent: CommitDeviceLogical2D expects contiguous out");
  VT_CHECK(out.Numel() == static_cast<int64_t>(rows) * static_cast<int64_t>(cols),
           "tenstorrent: CommitDeviceLogical2D numel mismatch");
  {
    int64_t vol = 1;
    const auto ds = dev.logical_shape();
    for (uint32_t i = 0; i < ds.rank(); ++i) vol *= ds[i];
    VT_CHECK(vol == static_cast<int64_t>(rows) * static_cast<int64_t>(cols),
             std::string("tenstorrent: CommitDeviceLogical2D device volume ") +
                 std::to_string(vol) + " != rows*cols " +
                 std::to_string(rows * cols));
  }
  std::lock_guard<std::mutex> g(SlotMutex());
  BufferSlot* s = FindSlot(out.data);
  // W20: the commit's address ledger — gated to the spec step's qkvz
  // geometries (rows==9, the z [9,6144] and mixed [9,10240] commits) so the
  // log stays readable. A NEW address equal to a LIVE neighbour's is the
  // alias; the z slot's stable address across calls is the reuse cycle.
  if ((rows == 9 && (cols == 6144 || cols == 10240)) &&
      (std::getenv("VT_TT_SLOT_TRACE") != nullptr ||
       std::getenv("VT_DUMP_TRUST") != nullptr)) {
    const auto ds = dev.logical_shape();
    int64_t vol = 1;
    for (uint32_t i = 0; i < ds.rank(); ++i) vol *= ds[i];
    std::fprintf(stderr,
                 "[TT-COMMIT] out=%p rows=%u cols=%u tracked=%d vol=%" PRId64
                 " dt=%d new_addr=%llx old_addr=%llx old_live=%d\n",
                 static_cast<const void*>(out.data), rows, cols,
                 s != nullptr ? 1 : 0, vol, static_cast<int>(dev.dtype()),
                 static_cast<unsigned long long>(dev.mesh_buffer().address()),
                 (s && s->device.has_value())
                     ? static_cast<unsigned long long>(
                         s->device->mesh_buffer().address())
                     : 0ull,
                 (s && s->device.has_value()) ? 1 : 0);
  }
  if (s == nullptr) {
    // Untracked buffer (e.g. stack/test scratch): fall back to host write.
    DownloadToHost(dev, out, "CommitDeviceLogical2D(untracked)");
    return;
  }
  s->device = std::move(dev);
  s->dev_rows = rows;
  s->dev_cols = cols;
  s->device_current = true;
  s->host_current = false;
  s->conv_transposed = false;  // logical [rows, cols] — oracle layout
  s->device_reserved = false;  // real bytes committed — the reservation is spent
}



// Llama-3 frequency rescale (cpu_ops Llama3ScaleFreq); no-op when scaling_factor
// is unset. Kept so Qwen3 / Llama rope paths share one host implementation.
double Llama3ScaleFreq(double freq, const RopeArgs& a) {
  const double sf = static_cast<double>(a.llama3_scaling_factor);
  if (!(sf > 0.0)) return freq;
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  const double lo = static_cast<double>(a.llama3_low_freq_factor);
  const double hi = static_cast<double>(a.llama3_high_freq_factor);
  const double omax = static_cast<double>(a.llama3_orig_max_position);
  const double low_freq_wavelen = omax / lo;
  const double high_freq_wavelen = omax / hi;
  const double wave_len = kTwoPi / freq;
  double smooth = 0.0;
  if (lo != hi) smooth = (omax / wave_len - lo) / (hi - lo);
  if (wave_len < high_freq_wavelen) return freq;
  if (wave_len > low_freq_wavelen) return freq / sf;
  return (1.0 - smooth) * freq / sf + smooth * freq;
}

// Expand per-token cos|sin [T, half] to per-(token,head) [T*H, half] for a
// device NeoX apply over the flat [T*H, D] view of qs/ks.
void ExpandCosSinPerHead(const float* cos_t, const float* sin_t, int64_t tokens,
                         int64_t heads, int64_t half, std::vector<float>& cos_exp,
                         std::vector<float>& sin_exp) {
  cos_exp.resize(static_cast<size_t>(tokens * heads * half));
  sin_exp.resize(static_cast<size_t>(tokens * heads * half));
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t h = 0; h < heads; ++h) {
      const size_t dst = static_cast<size_t>((t * heads + h) * half);
      const size_t src = static_cast<size_t>(t * half);
      std::memcpy(cos_exp.data() + dst, cos_t + src, static_cast<size_t>(half) * sizeof(float));
      std::memcpy(sin_exp.data() + dst, sin_t + src, static_cast<size_t>(half) * sizeof(float));
    }
  }
}

// Build per-token cos|sin from RopeNeox frequencies (double angles, f32 store).
void BuildCosSinFromPositions(const Tensor& pos, int64_t tokens, int rot, double base,
                              const RopeArgs& args, std::vector<float>& cos_t,
                              std::vector<float>& sin_t) {
  EnsureHost(pos);
  const int64_t half = rot / 2;
  cos_t.resize(static_cast<size_t>(tokens * half));
  sin_t.resize(static_cast<size_t>(tokens * half));
  for (int64_t t = 0; t < tokens; ++t) {
    const int64_t p =
        pos.dtype == DType::kI32 ? pos.Ptr<int32_t>()[t] : pos.Ptr<int64_t>()[t];
    for (int64_t i = 0; i < half; ++i) {
      double freq = std::pow(base, -2.0 * static_cast<double>(i) / static_cast<double>(rot));
      freq = Llama3ScaleFreq(freq, args);
      const double angle = static_cast<double>(p) * freq;
      cos_t[static_cast<size_t>(t * half + i)] = static_cast<float>(std::cos(angle));
      sin_t[static_cast<size_t>(t * half + i)] = static_cast<float>(std::sin(angle));
    }
  }
}


std::atomic<int64_t>& LastTraceBytes() {
  static std::atomic<int64_t> v{0};
  return v;
}
int64_t LastTraceBytesForTest() {
  return LastTraceBytes().load(std::memory_order_relaxed);
}

// W4a wave-3b-1 residency-policy probes — the contract lives in
// tenstorrent_device.h. Each reads its map under its own mutex; a nullptr or
// absent host reads false. Defined OUTSIDE the anonymous namespace (the
// wave-3a hook pattern): a -Werror=unused-function TU would reject an
// anonymous-namespace helper no other file-local code calls.
bool EmbedTableShadowPresentForTest(const void* host) {
  if (host == nullptr) return false;
  std::lock_guard<std::mutex> g(EmbedTableMutex());
  return EmbedTableShadows().find(reinterpret_cast<uintptr_t>(host)) !=
         EmbedTableShadows().end();
}

// ---- Called from TenstorrentBackend::Alloc/Free/Copy (no ttnn in that TU). ----

void RegisterHostBuffer(void* host, size_t bytes) {
  if (host == nullptr) return;
  std::lock_guard<std::mutex> g(SlotMutex());
  if (std::getenv("VT_TT_SLOT_TRACE") != nullptr)
    std::fprintf(stderr, "[TT-SLOT] register %p bytes=%zu\n", host, bytes);
  BufferSlot s;
  s.host = host;
  s.bytes = bytes;
  s.host_current = true;
  s.device_current = false;
  Slots()[reinterpret_cast<uintptr_t>(host)] = std::move(s);
}

void UnregisterHostBuffer(void* host) {
  if (host == nullptr) return;
  size_t bytes = 0;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    if (std::getenv("VT_TT_SLOT_TRACE") != nullptr)
      std::fprintf(stderr, "[TT-SLOT] unregister %p\n", host);
    // Immediate destroy (no drain): be.Free's mid-run caller is the kolibri1
    // memo eviction, whose 7.86 MB shadow frees the very next GEMM
    // allocations reuse, and whose slot's consumers are already complete (the
    // preceding expert's scatter readback drained the queue).
    auto it = Slots().find(reinterpret_cast<uintptr_t>(host));
    if (it != Slots().end()) bytes = it->second.bytes;
    Slots().erase(reinterpret_cast<uintptr_t>(host));
  }
  // The freed address is about to be reused: drop the pointer-keyed
  // weight-view shadows keyed inside it (stale-serve fix). No drain: the
  // queue was already drained past these shadows' consumers.
  DropWeightViewShadowsInRange(host, bytes, /*drain=*/false);
  DropPagedKvShadow(host);
  DropEmbedTableShadow(host);
  DropDecodedWeightShadow(host);
  DropKeepQuantWordShadow(host);
  DropGroupedActShadow(host);
}

void MarkHostWritten(void* host) {
  if (host == nullptr) return;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(host);
    if (s != nullptr) {
      s->host_current = true;
      s->device_current = false;
      s->device = std::nullopt;
      s->conv_transposed = false;
      s->device_reserved = false;  // real bytes now — the upload contract applies
      s->decoded_f32.clear();      // the bytes a decoded twin was built from moved
    }
  }
  // Weight tables may be rewritten in place during load — drop embed cache.
  DropEmbedTableShadow(host);
  // ... and the PACKED word shadow: a weight re-staged in place must not keep
  // serving the pre-rewrite words (same in-place-load hazard as the embed twin).
  DropKeepQuantWordShadow(host);
}

void MarkScratchAcquired(void* host) {
  if (host == nullptr) return;
  size_t bytes = 0;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(host);
    if (s != nullptr) bytes = s->bytes;
    if (s != nullptr) {
      // The state MarkHostWritten registers, plus the W7 reservation: the
      // bytes on BOTH sides belong to the previous tenant. host_current stays
      // true so host reads behave exactly as before (stale bytes served);
      // only the first device stage is gated.
      s->host_current = true;
      s->device_current = false;
      s->device = std::nullopt;
      s->conv_transposed = false;
      s->device_reserved = true;
      s->decoded_f32.clear();  // a new tenant: the previous twin is garbage
    }
  }
  // Same drop MarkHostWritten performed for every caller — a pool block must
  // never serve a stale embed-table staging either.
  DropEmbedTableShadow(host);
  // The re-handed address keeps its bytes: drop the pointer-keyed
  // weight-view shadows keyed inside it (stale-serve fix). A pool re-hand
  // is not a drain point, so the queue is drained first.
  DropWeightViewShadowsInRange(host, bytes, /*drain=*/true);
}

// W20 (the drafter-ON NaN bisect's decisive instrument): the READ-ONLY
// trusted dual-read of one tensor's committed device shadow. Two independent
// to_vector passes must agree byte-for-byte; unlike TrustDump this touches
// NO slot state (no EnsureHostBytes — host_current stays false), so the
// consumer's serve path after this read is exactly what it would have been
// and a commit-side read is comparable against a serve-side read of the
// same slot. Prints [TRUST-SLOT] with the shadow's DRAM address.
void DebugSlotTrustRead(const Tensor& t, const char* tag) {
  ttnn::Tensor dev;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(t.data);
    if (s == nullptr || !s->device_current || !s->device.has_value()) {
      std::fprintf(stderr, "[TRUST-SLOT] %s noslot\n", tag);
      std::fflush(stderr);
      return;
    }
    dev = *s->device;
  }
  std::vector<float> a = dev.to_vector<float>();
  std::vector<float> b = dev.to_vector<float>();
  const bool agree = (a == b);
  double acc = 0.0;
  uint64_t nan = 0, inf = 0, zero = 0;
  for (float f : a) {
    if (std::isnan(f)) {
      ++nan;
      continue;
    }
    if (std::isinf(f)) {
      ++inf;
      continue;
    }
    if (f == 0.0f) {
      ++zero;
      continue;
    }
    acc += f > 0.0f ? f : -f;
  }
  const auto ls = dev.logical_shape();
  std::fprintf(stderr,
               "[TRUST-SLOT] %s agree=%d n=%zu asum=%.6g nan=%llu inf=%llu "
               "zero=%llu shape=%ux%u dt=%d addr=%llx\n",
               tag, agree ? 1 : 0, a.size(), acc,
               static_cast<unsigned long long>(nan),
               static_cast<unsigned long long>(inf),
               static_cast<unsigned long long>(zero),
               static_cast<unsigned>(ls.rank() > 0 ? ls[0] : 0),
               static_cast<unsigned>(ls.rank() > 1 ? ls[1] : 0),
               static_cast<int>(dev.dtype()),
               static_cast<unsigned long long>(dev.mesh_buffer().address()));
  std::fflush(stderr);
}

// W20c: the COLD BFP8 staging path, exposed for the focused test. Runs the
// exact EnsureBfp8WeightDevice body (from_span + device typecast + cache
// install) — the caller passes a FRESH host tensor per call (a new pointer =
// a cache miss = a cold staging per call), which is the engine's
// once-per-weight lifecycle whose unsynced temporary drop is the suspected
// reuse hazard.
void Bfp8StageForTest(const Tensor& t) {
  (void)EnsureBfp8WeightDevice(t, SharedMeshDevice());
}

// TRUSTED dump (BACKEND-TENSTORRENT-QWEN35 W2c measurement reset): whole
// tensors only, typed header, DUAL-READ verified. Two independent
// Synchronize+Copy passes must agree byte-for-byte or the file records
// verified=0 (a mismatch means residency state changed under us and the
// payload must not be trusted). File layout: magic 'TDMP', dtype u32,
// rank u32, dims[4] u32, numel u64, verified u8, payload.
void TrustDump(Queue& q, const char* dir, const char* name, const Tensor& t) {
  static std::atomic<uint64_t> seq{0};
  // Defense-in-depth refresh (review finding F2, #1715): Backend::Copy below
  // already runs EnsureHostBytes on the source before its memcpy, so this
  // entry call is redundant today; it is kept explicit because TrustDump's
  // contract ("the payload reflects current truth") must not depend on a
  // copy-path implementation detail elsewhere.
  EnsureHostBytes(t.data);
  const size_t bytes = static_cast<size_t>(t.Numel()) * vt::SizeOf(t.dtype);
  std::vector<uint8_t> a(bytes), b(bytes);
  Backend& tb = GetBackend(DeviceType::kTENSTORRENT);
  tb.Synchronize(q);
  tb.Copy(q, a.data(), t.data, bytes);
  tb.Synchronize(q);
  tb.Copy(q, b.data(), t.data, bytes);
  tb.Synchronize(q);
  const bool verified = (a == b);
  uint32_t dims[4] = {0, 0, 0, 0};
  for (int i = 0; i < t.rank && i < 4; ++i)
    dims[i] = static_cast<uint32_t>(t.shape[i]);
  char hdr[48];
  const uint32_t magic = 0x504D4454;  // 'TDMP'
  const uint32_t dt = static_cast<uint32_t>(t.dtype);
  const uint32_t rk = static_cast<uint32_t>(t.rank);
  const uint64_t numel = static_cast<uint64_t>(t.Numel());
  const uint8_t ver = verified ? 1 : 0;
  std::memcpy(hdr, &magic, 4);
  std::memcpy(hdr + 4, &dt, 4);
  std::memcpy(hdr + 8, &rk, 4);
  std::memcpy(hdr + 12, dims, 16);
  std::memcpy(hdr + 28, &numel, 8);
  std::memcpy(hdr + 36, &ver, 1);
  const uint64_t sid = seq.fetch_add(1, std::memory_order_relaxed);
  std::FILE* f = std::fopen(
      (std::string(dir) + "/" + std::to_string(sid) + "_" + name + ".tdmp").c_str(),
      "wb");
  if (f != nullptr) {
    std::fwrite(hdr, 1, 40, f);
    if (verified) std::fwrite(a.data(), 1, bytes, f);
    std::fclose(f);
  }
}


std::vector<float> DebugDeviceReadbackF32(Queue& q, const Tensor& t) {
  (void)q;
  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev = EnsureDevice2D(t, device);
  std::vector<float> v = dev.to_vector<float>();
  return v;
}

// VT_TT_GDN_SPEC_DEBUG W7: the slot state + the resident buffer's DRAM
// address for one host pointer — the aliasing probe. Two live tensors whose
// device buffers report the SAME address are one buffer twice, and any
// zero-fill / scatter into either corrupts both. Read under the slot mutex.
DebugSlotState DebugSlotStateOf(const Tensor& t) {
  DebugSlotState s;
  std::lock_guard<std::mutex> g(SlotMutex());
  BufferSlot* slot = FindSlot(t.data);
  if (slot == nullptr) return s;
  s.tracked = true;
  s.dev_rows = slot->dev_rows;
  s.dev_cols = slot->dev_cols;
  s.bytes = slot->bytes;
  s.host_current = slot->host_current;
  s.device_current = slot->device_current;
  s.reserved = slot->device_reserved;
  if (slot->device.has_value()) {
    s.dev_dtype = static_cast<int>(slot->device->dtype());
    s.dev_buf_addr = slot->device->mesh_buffer().address();
  }
  return s;
}

void EnsureHostBytes(void* host) {
  if (host == nullptr) return;
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
    std::fprintf(stderr, "[TT-TRACE] EnsureHostBytes DURING CAPTURE\n");
  ttnn::Tensor dev;
  size_t bytes = 0;
  void* base = nullptr;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(host);
    if (s == nullptr || s->host_current) return;
    VT_CHECK(s->device_current && s->device.has_value(),
             "tenstorrent: EnsureHostBytes with no current device data");
    dev = *s->device;
    bytes = s->bytes;
    base = s->host;
  }
  // TT-27B-STEP-DECOMPOSE (VT_TT_STEP_PHASES): to_vector is THE blocking
  // sync point on this backend (no queue-synchronize primitive exists), so
  // the phase clock brackets it — a read that lands after a replay launch
  // reports the step's completion wait. Zero cost when the knob is unset.
  vt::tenstorrent::StepPhaseReadBegin();
  std::vector<float> result = dev.to_vector<float>();
  vt::tenstorrent::StepPhaseReadEnd(static_cast<int64_t>(bytes));
  const size_t n = result.size();
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(host);
    if (s == nullptr || s->host_current) return;
    if (s->conv_transposed) {
      // Time-major shadow -> oracle [slots, C, sl] byte order.
      const uint32_t slots = s->conv_slots, Cc = s->conv_c, sl = s->conv_sl;
      const uint32_t R = slots * Cc;
      const int64_t numel = static_cast<int64_t>(slots) * Cc * sl;
      if (bytes >= static_cast<size_t>(numel) * sizeof(float)) {
        auto* dst = static_cast<float*>(base);
        for (int64_t i = 0; i < numel; ++i) {
          const int64_t j = i % sl, rc = i / sl;
          dst[i] = result[static_cast<size_t>(j * R + rc)];
        }
      } else if (bytes >= static_cast<size_t>(numel) * sizeof(uint16_t)) {
        auto* dst = static_cast<uint16_t*>(base);
        for (int64_t i = 0; i < numel; ++i) {
          const int64_t j = i % sl, rc = i / sl;
          dst[i] = F32ToBF16(result[static_cast<size_t>(j * R + rc)]);
        }
      } else {
        VT_CHECK(false, "tenstorrent: EnsureHostBytes host buffer too small");
      }
      s->host_current = true;
      return;
    }
    // Device results are f32 via to_vector. The HOST write width is the
    // SHADOW's dtype — the format the content is actually in — never the
    // slot's registered capacity. FLINT-TT-DENSE-MLP-STAGING slot-serve fix:
    // the #1922 best-fit lend hands a DBuf a block UP TO 2x its request (a
    // [5,2048] bf16 activation in a 40960-B class), so a capacity test
    // `bytes >= n*4` fired on an ordinary bf16 slot and the download wrote
    // n*4 f32 bytes into a buffer the bf16 reader then consumed word-halved —
    // the recycled-out-block poison whose first-token band moved 2.683e-1 <->
    // 7.224e-1 with functionally neutral DBuf-lifetime edits (every such edit
    // shifts WHICH requests borrow). The shadow's dtype is authoritative: an
    // f32 shadow writes f32, a bf16 shadow writes bf16, whatever the capacity.
    // The conv-transposed arm above keeps its own layout contract.
    //
    // ISSUE-LOCAL-01M7FSHPRTFND4Q75M5MNBAX3W: the f32-shadow branch must still
    // fall back to the bf16-rounded write when the slot's registered capacity
    // is bf16-sized — the GDN ssm cache shadow is ALWAYS f32
    // (EnsureGdnCacheDevice) while a production bf16 mamba_ssm cache
    // registers n*2 bytes, and tenstorrent_gdn.cpp:410 documents the
    // f32->bf16 rounding on the way out as existing. The #1922 rule survives:
    // the f32 write still requires n*4, so a sub-f32 buffer never receives
    // f32 bytes — it receives the stored bf16 truth (the shadow's f32 values
    // ARE the bf16-rounded cache widened; rounding them back is exact).
    if (dev.dtype() == ttnn::DataType::FLOAT32 &&
        bytes >= n * sizeof(float)) {
      std::memcpy(base, result.data(), n * sizeof(float));
    } else if (bytes >= n * sizeof(uint16_t)) {
      auto* dst = static_cast<uint16_t*>(base);
      for (size_t i = 0; i < n; ++i) dst[i] = F32ToBF16(result[i]);
    } else {
      VT_CHECK(false, "tenstorrent: EnsureHostBytes host buffer too small for "
                      "the shadow");
    }
    s->host_current = true;
  }
}

// ITEM 5: persistent zero tensors, created OUTSIDE capture (ttnn::zeros
// host-fills + to_device()s = an enqueue_write, illegal during trace capture).
// EnsureDevice2D primes the cache during the eager warmup so the captured
// res.Zero finds its entry and replays a warm device->device ttnn::copy.

// HOST-FREE-FORWARD R2: device->device copy when capturing, so Backend::Copy
// does not to_vector inside the captured region. Both dst and src must carry a
// current device shadow of equal byte size; dst's shadow becomes a copy of src.
// The byte volume a shadow's LOGICAL shape holds, or 0 for a dtype this
// contract does not cover (conservative: the D2D copy then declines and the
// host path runs).
static size_t ShadowLogicalBytes(const ttnn::Tensor& t) {
  const auto dt = t.dtype();
  size_t esz = 0;
  if (dt == ttnn::DataType::FLOAT32)
    esz = 4;
  else if (dt == ttnn::DataType::BFLOAT16)
    esz = 2;
  if (esz == 0) return 0;
  uint64_t vol = 1;
  const auto ds = t.logical_shape();
  for (uint32_t i = 0; i < ds.rank(); ++i) vol *= ds[i];
  return static_cast<size_t>(vol) * esz;
}

 bool CopyDeviceDeviceIfCapture(void* dst, const void* src, size_t bytes) {
  // Run the device->device copy when EITHER capturing OR in host-free-decode
  // mode (the env opt-in). The latter is essential so the EAGER warmup step
  // (which the decode-graph framework runs BEFORE capture) also exercises
  // ttnn::empty+ttnn::copy, compiling those programs into the cache so the
  // subsequent capture doesn't hit "Cannot load new binaries during trace
  // capture." Read LIVE, not cached in a static: the inertness-guard case in
  // test_tenstorrent_backend unsets the env mid-process and must observe the
  // decline, and a suite run under an ambient flag must not pin the armed
  // behavior for cases that unset it.
  const bool host_free = HostFreeDecodeEnabled();
  if (!tt_capture_active() && !host_free) return false;
  static bool once = [&] {
    // Enable program cache once on the first host-free path use — ttnn trace
    // requires every captured op to be program-cache-warm.
    MeshDevice& device = SharedMeshDevice();
    device.enable_program_cache();
    return true;
  }();
  (void)once;
  ttnn::Tensor src_dev;
  size_t copy_bytes = 0;
  std::optional<ttnn::Tensor> dst_shadow;
  uint32_t dst_rows = 0, dst_cols = 0;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(const_cast<void*>(src));
    BufferSlot* d = FindSlot(dst);
    if (s == nullptr || !s->device_current || !s->device.has_value()) return false;
    if (d == nullptr) return false;
    // ISSUE-LOCAL-01M4JK8PT8NF9TQ7M06VS51JJH: the destination must be the
    // slot's BASE. FindSlot resolves an interior pointer to the base slot, so
    // a row-granular staging copy (the kolibri1 expert gather/scatter loops
    // copy single [1,h] rows into `base + row*rb`) used to install a
    // whole-slot device shadow for one row at a foreign offset, leave the
    // slot's host bytes stale, and clobber the recorded geometry — the next
    // EnsureDevice2D then refreshed the whole buffer from the last row's
    // shadow. The eager resident lane below already guards `d->host == dst`;
    // the capture lane is the same contract.
    if (d->host != dst) return false;
    // The Copy contract is `bytes`, NOT slot capacity. The registered
    // s->bytes / d->bytes are the HOST blocks' pool capacities, and the
    // best-fit lend (#1922) hands a DBuf a block from a LARGER size class:
    // Qwen3-4B #1625 capture staged s.hidden ([1,2560] bf16 = 5120 B) in a
    // 10240-B block lent from the prefill K/V class while the working copy
    // landed on an exactly-5120-B block. Capacity equality declined, the
    // host-path fallthrough issued a D2H read mid-capture, and tt-metal
    // TT_FATALs ("Reads are not supported during trace capture"). The content
    // contract is the SRC SHADOW's logical volume — the tensor the clone
    // reproduces — which must hold exactly the bytes this Copy names.
    if (ShadowLogicalBytes(*s->device) != bytes) return false;
    src_dev = *s->device;
    copy_bytes = bytes;
    // QWEN38-DFLASH2-STAGE-B (the aux-tap seam): when the destination slot
    // ALREADY holds a device-current shadow of equal logical numel and dtype,
    // the copy below must go INTO that shadow instead of installing a fresh
    // SRC-shaped clone — a [1, H] tap clone written into a [S, H*taps] aux slot
    // must not clobber the slot's recorded dev_rows/dev_cols, because the
    // captured trace bakes its reads at the recorded geometry. Byte size is
    // already proven equal above; the shape match is checked on the logical
    // volume. The no-shadow destination keeps today's src-shaped-install path
    // (#2294, #1625).
    if (d->device_current && d->device.has_value()) {
      dst_shadow = *d->device;
      dst_rows = d->dev_rows;
      dst_cols = d->dev_cols;
    }
  }
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr) {
    void* bt[8];
    const int nbt = ::backtrace(bt, 8);
    char** sym = ::backtrace_symbols(bt, nbt);
    std::fprintf(stderr,
                 "[TT-TRACE] device->device copy (capture-safe) dst=%p src=%p "
                 "bytes=%zu frames=%d\n",
                 dst, src, copy_bytes, nbt);
    for (int i = 1; sym != nullptr && i < nbt; ++i)
      std::fprintf(stderr, "[TT-TRACE]   bt[%d]=%p %s\n", i, bt[i], sym[i]);
    std::fflush(stderr);
    std::free(sym);
  }
  MeshDevice& device = SharedMeshDevice();
  // QWEN38-DFLASH2-STAGE-B: the geometry-preserving arm. The destination slot
  // holds a device-current shadow whose logical volume equals the source's
  // (bytes equal above; dtype equal here), so reshape the SOURCE shadow view to
  // the destination shadow's logical shape (no data movement) and ttnn::copy
  // INTO the existing destination tensor. d->device / dev_rows / dev_cols are
  // untouched — the record keeps naming the served geometry. When the reshape
  // declines the shadow's layout at this pin, fall back to allocating a
  // destination-shaped tensor, copying into it, and installing it with the
  // RECORDED geometry preserved (never the source's).
  uint64_t src_vol = 1;
  {
    const auto ss = src_dev.logical_shape();
    for (uint32_t i = 0; i < ss.rank(); ++i) src_vol *= ss[i];
  }
  const bool dst_usable = dst_shadow.has_value() &&
                          dst_shadow->dtype() == src_dev.dtype() &&
                          dst_rows * static_cast<uint64_t>(dst_cols) == src_vol;
  if (dst_usable) {
    bool reshaped = false;
    ttnn::Tensor src_view;
    try {
      src_view = CaptureSafeReshape(src_dev, ttnn::Shape({dst_rows, dst_cols}));
      reshaped = true;
    } catch (const std::exception&) {
      reshaped = false;
    } catch (...) {
      reshaped = false;
    }
    if (reshaped) {
      ttnn::copy(src_view, *dst_shadow);  // in place: the shadow's storage
      StagingAvoidedDeviceCopy().fetch_add(1, std::memory_order_relaxed);
      return true;
    }
    // Fallback arm: fresh DESTINATION-shaped tensor, recorded geometry kept.
    ttnn::Tensor cloned = ttnn::empty(
        ttnn::Shape({static_cast<uint32_t>(dst_rows),
                     static_cast<uint32_t>(dst_cols)}),
        src_dev.dtype(), src_dev.layout(), &device, src_dev.memory_config());
    cloned = ttnn::copy(src_dev, cloned);
    {
      std::lock_guard<std::mutex> g(SlotMutex());
      BufferSlot* d = FindSlot(dst);
      if (d == nullptr) return false;
      d->device = std::move(cloned);
      d->dev_rows = dst_rows;  // the RECORDED geometry, not the source's
      d->dev_cols = dst_cols;
      d->device_current = true;
      d->host_current = false;
      d->device_reserved = false;
    }
    StagingAvoidedDeviceCopy().fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  // Allocate a destination device tensor matching src's shape/dtype/layout,
  // then copy. No host readback.
  ttnn::Tensor cloned = ttnn::empty(src_dev.logical_shape(), src_dev.dtype(),
                                    src_dev.layout(), &device,
                                    src_dev.memory_config());
  cloned = ttnn::copy(src_dev, cloned);
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* d = FindSlot(dst);
    if (d == nullptr) return false;
    // The shadow just installed is SRC-shaped, and equal byte size does not
    // mean equal geometry: the record must name the served geometry, or a
    // later stage at dst's recorded exact geometry would hit the fast path
    // and be handed a wrongly-shaped tensor. The capture lane mirrors the
    // eager device-resident arm (#2294).
    const auto ds = src_dev.logical_shape();
    d->device = std::move(cloned);
    d->dev_rows = static_cast<uint32_t>(ds[0]);
    d->dev_cols = static_cast<uint32_t>(ds[1]);
    d->device_current = true;
    d->host_current = false;
    d->device_reserved = false;  // real bytes installed — reservation spent
  }
  StagingAvoidedDeviceCopy().fetch_add(1, std::memory_order_relaxed);
  return true;
}

// HOST-FREE-FORWARD R3: on-device fill (for DBuf::Zero -> Backend::Memset)
// when host-free decode is active, so no host write happens inside capture.
// Reinterprets the buffer as a 2D [rows, cols] f32 tensor matching the
// existing device shadow's numel (zeros is the only value the forward uses).
bool MemsetDeviceIfCapture(void* p, int value, size_t bytes) {
  // Live read for the same reason as CopyDeviceDeviceIfCapture above.
  const bool host_free = HostFreeDecodeEnabled();
  if (!tt_capture_active() && !host_free) return false;
  if (value != 0) return false;  // only zero-fill is handled on-device
  // Need an existing shadow to know shape/dtype; or allocate from the slot.
  std::optional<ttnn::Tensor> dev;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(p);
    if (s != nullptr && s->device_current && s->device.has_value()) {
      dev = *s->device;
    }
  }
  std::optional<ttnn::Tensor> fresh;
  if (!dev.has_value()) {
    // HOST-FREE-FORWARD R4 (#1105): a brand-new buffer (registered at Alloc,
    // no device tensor yet) still takes the device lane. res.Zero at the top
    // of the captured layer region must leave the slot device-resident, or
    // the first EnsureDevice2D(*residual) restages from the recycled slot's
    // persistent buffer — an enqueue_write, which trace capture fatals on
    // (fd_mesh_command_queue.cpp:760).
    // bf16-only, the same polarity as the W7 reservation arm: the geometry
    // is derived from the registered byte size, which is dtype-unambiguous
    // only for 2-byte elements.
    // PASS-UNIFIED (site 2 of this issue): the install below
    // used to be gated on capture, with eager priming the zero and returning
    // false (host memset + MarkHostWritten). That left the slot in a
    // different state per pass: eager ended with no device shadow (the
    // consumer's stage defined its geometry), capture ended with a [1, cols]
    // bf16 shadow. The 27B bench then hit the same-numel arm of
    // EnsureDevice2D mid-capture with a reshape spec the eager pass never ran
    // ([1,10240] -> [2,5120], the residual kRmsNorm consumes) —
    // ReshapeViewTiledProgramFactory created its program mid-trace and died
    // on its to_device write. W4 doctrine: warm in eager what capture
    // replays — one install in BOTH passes, so the eager consumer runs the
    // same-numel reshape and the capture replays it as a program-cache hit.
    // The dtype guess is the one the capture lane already made; zeros are
    // zeros in every dtype, and the eager lane additionally memsets the host
    // bytes so the host contract (Memset leaves zeros at p) still holds.
    MeshDevice& device_fresh = SharedMeshDevice();
    device_fresh.enable_program_cache();
    uint32_t cols = 0;
    {
      std::lock_guard<std::mutex> g(SlotMutex());
      BufferSlot* s = FindSlot(p);
      if (s == nullptr) return false;  // untracked buffer: host memset
      // The MEMSET's byte count names the geometry, not the slot's
      // registered capacity: the #1922 best-fit lend hands a DBuf a block
      // from a larger class (Qwen3-4B #1625: a fresh [1,2560] bf16 res got
      // a 10240-B block), and cols derived from capacity staged a
      // [1,5120] zero whose key no warm step primed — a zero-cache miss
      // VT_CHECK-fails mid-capture. Requested bytes are the contract, the
      // same shadow-volume rule the D2D copy lane above now applies.
      if (bytes == 0 || (bytes % 2) != 0) return false;
      cols = static_cast<uint32_t>(bytes / 2);
      if (s->persistent.has_value() && s->persist_rows == 1 &&
          s->persist_cols == cols) {
        // Recycled staging: zero the persistent buffer IN PLACE — the device
        // address stays stable across steps, which is what lets the captured
        // zero-copy replay against the same buffer.
        fresh = *s->persistent;
      }
    }
    bool capture = tt_capture_active();
    // EAGER retention bound: installing a persistent {1, cols} shadow for
    // EVERY fresh-slot memset eagerly retained multi-MB buffers at weights
    // load (the 27B warmup memsets 3-8 MB slots) and OOMed DRAM — the device
    // runs within ~70 MB of full, and a retained 120 KB class × 48 slots ate
    // the margin a 268 MB ttnn::where needed. Inside the capture the install
    // is the point (the write is banned, the buffer is scratch); eagerly it
    // only needs to WARM what capture replays, so keep the install to the
    // captured residual/scratch class (the 27B site-2 buffer is 20480 B) and
    // let larger slots keep the pre-fix host fallback.
    bool scratch_scale = bytes <= (size_t{1} << 16);
    if (capture || scratch_scale) {
      if (!fresh.has_value()) {
        fresh = ttnn::empty(ttnn::Shape({1u, cols}), ttnn::DataType::BFLOAT16,
                            ttnn::Layout::TILE, &device_fresh,
                            ttnn::MemoryConfig{});
        std::lock_guard<std::mutex> g(SlotMutex());
        if (BufferSlot* s = FindSlot(p)) {
          // W5 semantics: the allocation becomes the slot's persistent
          // buffer, so the next zero reuses the same device address.
          s->persistent = fresh;
          s->persist_rows = 1;
          s->persist_cols = cols;
        }
      }
      ttnn::Tensor zero_src = ZeroCacheGet(*fresh, device_fresh);
      if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr)
        std::fprintf(stderr,
                     "[TT-TRACE] device zero-fill (fresh slot %p cols=%u cap=%d)\n",
                     p, cols, (int)capture);
      ttnn::Tensor z = ttnn::copy(zero_src, *fresh);
      (void)z;
      {
        std::lock_guard<std::mutex> g(SlotMutex());
        BufferSlot* s = FindSlot(p);
        if (s == nullptr) return false;
        s->device = *fresh;
        s->dev_rows = 1;
        s->dev_cols = cols;
        s->device_current = true;
        s->host_current = false;
        s->conv_transposed = false;
        s->device_reserved = false;  // real zeros installed — reservation spent
      }
      if (!capture) {
        // Eager host contract: Memset leaves zeros at p for direct host
        // readers, and host_current=true records that honestly (the capture
        // lane keeps host_current=false — inside the trace nothing reads the
        // host, and the device lane is the truth).
        std::memset(p, 0, bytes);
        std::lock_guard<std::mutex> g(SlotMutex());
        if (BufferSlot* s = FindSlot(p)) s->host_current = true;
      }
      return true;
    }
    // Large eager fresh-slot memset: prime the zero-cache spec and warm the
    // copy program with a throwaway buffer (no retention), then keep the
    // host fallback exactly as before this issue's fix.
    if (bytes > 0 && (bytes % 2) == 0) {
      auto shape = ttnn::Shape({1u, cols});
      ZeroCachePrime(shape, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE,
                     device_fresh);
      ttnn::Tensor zero_src = ZeroCacheGet(shape, ttnn::DataType::BFLOAT16,
                                           ttnn::Layout::TILE, device_fresh);
      ttnn::Tensor tmp = ttnn::empty(shape, ttnn::DataType::BFLOAT16,
                                     ttnn::Layout::TILE, &device_fresh,
                                     ttnn::MemoryConfig{});
      ttnn::copy(zero_src, tmp);
    }
    std::memset(p, 0, bytes);
    return false;
  }
  MeshDevice& device = SharedMeshDevice();
  const ttnn::Tensor& shadow = *dev;
  // ITEM 5: ttnn::zeros/full is NOT capture-safe — full_impl host-fills and
  // to_device()s (creation.cpp:52-71), i.e. an enqueue_write that ttnn trace
  // fatals on. The plugin pattern instead: keep PERSISTENT zero tensors
  // (created outside capture, at warmup) and ttnn::copy one onto the target —
  // a device->device program that is captured/replayed like any other warm op.
  ttnn::Tensor zero_src = ZeroCacheGet(shadow, device);
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr)
    std::fprintf(stderr, "[TT-TRACE] device zero-fill (capture-safe)\n");
  // Copy the persistent zero onto the shadow IN PLACE (keeps the shadow's
  // device address stable — the whole point of persistent buffers).
  ttnn::Tensor z = ttnn::copy(zero_src, shadow);
  (void)z;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(p);
    if (s == nullptr) return false;
    s->device_current = true;
    s->host_current = false;
    s->device_reserved = false;  // real zeros installed — reservation spent
  }
  return true;
}

// BACKEND-TENSTORRENT-QWEN35 W7 (#2282): the EAGER zero-fill. Outside capture
// (the capture lane is MemsetDeviceIfCapture above), a FULL-slot memset(0) of
// a device-resident slot fills the shadow on-device and KEEPS it: the caller
// still memsets the host bytes, so both sides hold zeros and the next device
// read serves the shadow instead of restaging the zeros. Zero is the only
// value handled — memset writes byte patterns, and only the all-zero pattern
// is a valid value in every dtype the shadows use.
bool MemsetDeviceFill(void* p, int value, size_t bytes) {
  if (value != 0) return false;
  if (tt_capture_active()) return false;  // capture-unsafe refusals keep semantics
  std::optional<ttnn::Tensor> dev;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(p);
    if (s == nullptr || !s->device_current || !s->device.has_value()) return false;
    if (s->bytes != bytes) return false;  // a partial memset keeps the host path
    dev = *s->device;
  }
  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor zero_src = ZeroCacheGet(*dev, device);
  // In place into the slot's owning shadow — shared TensorAttributes carry the
  // write, the shadow's device address stays stable.
  ttnn::Tensor z = ttnn::copy(zero_src, *dev);
  (void)z;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(p);
    if (s == nullptr) return false;
    s->device_current = true;  // shadow KEPT; the caller zeroes the host bytes
    s->host_current = true;
    s->device_reserved = false;  // real zeros installed — reservation spent
  }
  StagingAvoidedMemset().fetch_add(1, std::memory_order_relaxed);
  return true;
}

// BACKEND-TENSTORRENT-QWEN35 W7 (#2282): the EAGER device->device copy.
// Outside capture (the capture lane is CopyDeviceDeviceIfCapture above), a
// copy whose SOURCE shadow is current and whose destination already owns a
// persistent buffer goes device->device: the host path would download the
// source, memcpy, drop the destination's shadow, and re-upload the same bytes
// on the next device read. A destination WITHOUT a persistent buffer is a
// host reader's buffer (d2h readback, dump) and keeps the host path. Base
// pointers only: FindSlot resolves interior views to the base slot, and a
// sub-range copy is not served by a whole-shadow copy.
bool CopyDeviceDeviceIfResident(void* dst, const void* src, size_t bytes) {
  if (tt_capture_active()) return false;
  ttnn::Tensor src_dev;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(const_cast<void*>(src));
    BufferSlot* d = FindSlot(dst);
    if (s == nullptr || !s->device_current || !s->device.has_value()) return false;
    if (d == nullptr || s->host != src || d->host != dst) return false;
    // Same shadow-volume contract as the capture lane above: slot bytes are
    // HOST BLOCK CAPACITY (the #1922 best-fit lend pads it), not the content
    // the shadow holds. The clone must reproduce exactly `bytes`.
    if (d->bytes < bytes) return false;
    if (ShadowLogicalBytes(*s->device) != bytes) return false;
    if (!d->persistent.has_value()) return false;
    src_dev = *s->device;
  }
  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor cloned = ttnn::empty(src_dev.logical_shape(), src_dev.dtype(),
                                    src_dev.layout(), &device,
                                    src_dev.memory_config());
  cloned = ttnn::copy(src_dev, cloned);
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* d = FindSlot(dst);
    if (d == nullptr) return false;
    // The shadow just installed is SRC-shaped, and equal byte size does not
    // mean equal geometry: the record must name the served geometry, or a
    // later stage at dst's recorded exact geometry would hit the fast path
    // and be handed a wrongly-shaped tensor.
    const auto ds = src_dev.logical_shape();
    d->device = std::move(cloned);
    d->dev_rows = static_cast<uint32_t>(ds[0]);
    d->dev_cols = static_cast<uint32_t>(ds[1]);
    d->device_current = true;
    d->host_current = false;
    d->device_reserved = false;  // real bytes installed — reservation spent
  }
  StagingAvoidedDeviceCopy().fetch_add(1, std::memory_order_relaxed);
  return true;
}


// ITEM 5 (rope): driver-side warm hook. The decode-graph driver calls this
// for the step's (padded) positions BEFORE BeginCapture — the exact
// SizeSlot::Refresh slot in qwen3.cpp — so the persistent cos/sin tensors
// are populated outside capture and the captured rope cache-HITs on content.
// hq/hk select the expanded layouts to warm; base/args must match RopeNeox.
void WarmRopeCosSin(const int32_t* positions, int64_t tokens, int64_t hq,
                    int64_t hk, int64_t rot, double base) {
  if (!HostFreeDecodeEnabled()) return;
  MeshDevice& device = SharedMeshDevice();
  std::vector<float> cos_t, sin_t;
  Tensor pos = Tensor::Contiguous(const_cast<int32_t*>(positions), DType::kI32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {tokens});
  const RopeArgs no_scale{};  // plain rope only on the warm path
  BuildCosSinFromPositions(pos, tokens, rot, base, no_scale, cos_t, sin_t);
  // Byte-exact with what the captured rope reads: the per-step cos|sin CACHE
  // stores f32-built values into a BF16 tensor (RopeCosSinCacheKernel's
  // StoreElemF32 rounds), and the rope-side gather reads them back. Round the
  // warm content through the same bf16 round-trip so the content-HIT
  // comparison is exact.
  for (auto& v : cos_t) v = BF16ToF32(F32ToBF16(v));
  for (auto& v : sin_t) v = BF16ToF32(F32ToBF16(v));
  auto warm_one = [&](int64_t heads) {
    std::vector<float> ce, se;
    ExpandCosSinPerHead(cos_t.data(), sin_t.data(), tokens, heads, rot / 2, ce, se);
    const uint32_t thu = static_cast<uint32_t>(tokens * heads);
    const uint32_t halfu = static_cast<uint32_t>(rot / 2);
    std::lock_guard<std::mutex> g(RopeCSMutex());
    auto& c = RopeCSCache();
    const std::string k = RopeCSKey(thu, halfu);
    auto it = c.find(k);
    if (it == c.end()) {
      RopeCSEntry e;
      e.cos = UploadRows(ce.data(), thu, halfu, device);
      e.sin = UploadRows(se.data(), thu, halfu, device);
      e.cos_host = ce;
      c[k] = std::move(e);
    } else if (it->second.cos_host != ce) {
      // In-place CONTENT refresh of the SAME device tensors: a captured rope
      // op reads the address recorded at capture time, so replacing the
      // tensors here would leave every replay reading the capture-step
      // cos/sin (stale positions). The host tensors are built with the
      // identical bf16 TILE spec so copy_to_device writes byte-matching
      // data. Legal here: the driver calls this outside capture.
      // VT_TT_NO_ROPE_REFRESH: stall bisection only — skip the per-step H2D
      // copies AFTER the first capture (stale cos/sin on replays, numerically
      // wrong, mechanics test only).
      if (ReplayRegimeBisectSkip("VT_TT_NO_ROPE_REFRESH")) return;
      ttnn::Tensor cos_h = ttnn::Tensor::from_vector<float>(
          ce, TileSpecOf(thu, halfu), nullptr);
      ttnn::Tensor sin_h = ttnn::Tensor::from_vector<float>(
          se, TileSpecOf(thu, halfu), nullptr);
      ttnn::copy_to_device(cos_h, it->second.cos);
      ttnn::copy_to_device(sin_h, it->second.sin);
      it->second.cos_host = ce;
    }
  };
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr)
    std::fprintf(stderr, "[TT-TRACE] WarmRopeCosSin tokens=%lld hq=%lld hk=%lld"
                 " rot=%lld first_pos=%d cos_first=%f\n",
                 (long long)tokens, (long long)hq, (long long)hk,
                 (long long)rot, (int)positions[0],
                 cos_t.empty() ? -1.0f : cos_t.front());
  warm_one(hq);
  warm_one(hk);
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr) {
    std::lock_guard<std::mutex> g(RopeCSMutex());
    for (auto& [k, e] : RopeCSCache())
      std::fprintf(stderr, "[TT-TRACE] warm stored key=%s first=%f n=%zu\n",
                   k.c_str(), e.cos_host.empty() ? -1.0f : e.cos_host.front(),
                   e.cos_host.size());
  }
}

// kAttnQkNormRopeGate's per-step cos|sin table: the dense decode-graph driver
// calls this EVERY step (capture + replay), outside capture, with the same
// positions vector the in-region RopeCosSinCacheKernel refill reads, so the
// captured fused preamble serves a table matching this step (WarmRopeCosSin's
// populate-outside/content-HIT-inside pattern; the SizeSlot::Refresh shape).
// Byte-exactness: RopeCosSinCacheKernel stores plain f32 (no bf16 round-trip
// needed — the DBuf is kF32), and BuildCosSinFromPositions carries the same
// double-pow + Llama3ScaleFreq math the kernel inlines.
void WarmAttnCosSin(const int32_t* positions, int64_t tokens, int64_t rot,
                      double base) {
  if (!HostFreeDecodeEnabled()) return;
  if (rot <= 0 || (rot % 2) != 0 || tokens < 1) return;
  Tensor pos = Tensor::Contiguous(const_cast<int32_t*>(positions), DType::kI32,
                                    Device{DeviceType::kTENSTORRENT, 0}, {tokens});
  std::vector<float> cos_t, sin_t;
  BuildCosSinFromPositions(pos, tokens, static_cast<int>(rot), base, RopeArgs{},
                             cos_t, sin_t);
  const int64_t half = rot / 2;
  std::vector<float> table(static_cast<size_t>(tokens) * rot);
  for (int64_t i = 0; i < tokens; ++i) {
    for (int64_t j = 0; j < half; ++j) {
      table[static_cast<size_t>(i) * rot + j] =
          cos_t[static_cast<size_t>(i) * half + j];
      table[static_cast<size_t>(i) * rot + half + j] =
          sin_t[static_cast<size_t>(i) * half + j];
    }
  }
  const uint32_t tu = static_cast<uint32_t>(tokens);
  const uint32_t rotu = static_cast<uint32_t>(rot);
  const std::string dbg_key = AttnCSKey(tu, rotu);
  std::lock_guard<std::mutex> g(AttnCSMutex());
  auto& c = AttnCSCache();
  const std::string k = dbg_key;
  auto it = c.find(k);
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr)
    std::fprintf(stderr,
                 "[TT-TRACE] WarmAttnCosSin tokens=%lld rot=%lld key=%s "
                 "found=%d first=%f\n",
                 (long long)tokens, (long long)rot, k.c_str(),
                 it != c.end() ? 1 : 0,
                 table.empty() ? -1.0f : table.front());
  if (it == c.end()) {
    AttnCSEntry e;
    e.cs_host = table;
    e.cs = UploadTensor(std::move(table), ttnn::Shape({tu, rotu}),
                          ttnn::DataType::FLOAT32, ttnn::Layout::TILE,
                          SharedMeshDevice());
    c[k] = std::move(e);
  } else if (it->second.cs_host != table) {
    // In-place content refresh of the SAME device tensor: a captured op reads
    // the address recorded at capture time, so replacing the tensor would
    // strand every replay on the capture-step positions. Legal here — the
    // driver calls this outside capture.
    // Same f32 TILE spec the entry was uploaded with (TileSpecOf is the BF16
    // rope-cache spec — a dtype mismatch here is a TT_FATAL in copy_to_device).
    ttnn::Tensor h = ttnn::Tensor::from_vector<float>(
        table,
        SpecOf(tt::tt_metal::Shape({tu, rotu}), ttnn::DataType::FLOAT32,
               ttnn::Layout::TILE),
        nullptr);
    ttnn::copy_to_device(h, it->second.cs);
    it->second.cs_host = std::move(table);
    if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr)
      std::fprintf(stderr, "[TT-TRACE] WarmAttnCosSin REFRESHED key=%s\n",
                   k.c_str());
  }
}

// Serveability query for the transposed conv-state shadow: mirrors the
// EnsureConvStateTransposed fast path READ-ONLY (no download, no upload), so
// the decode driver can gate capture/replay on it outside capture. A
// prefill-bearing step's ssm/cache role transition (GdnStateGather) clears
// the shadow and replaces the slot's device tensor; decode must then run the
// step eagerly — which rebuilds the shadow — before any graph may capture or
// replay against the buffer again.
bool ConvShadowServeable(const void* conv_state_data, int64_t slots,
                         int64_t conv_dim, int64_t state_len) {
  std::lock_guard<std::mutex> g(SlotMutex());
  BufferSlot* s = FindSlot(const_cast<void*>(conv_state_data));
  if (s == nullptr) return false;
  const uint32_t uslots = static_cast<uint32_t>(slots);
  const uint32_t uc = static_cast<uint32_t>(conv_dim);
  const uint32_t usl = static_cast<uint32_t>(state_len);
  return s->device_current && s->device.has_value() && s->conv_transposed &&
         s->conv_slots == uslots && s->conv_c == uc && s->conv_sl == usl &&
         s->device->dtype() == ttnn::DataType::FLOAT32 &&
         s->device->layout() == ttnn::Layout::TILE &&
         s->device->logical_shape()[0] == usl + 1 &&
         s->device->logical_shape()[1] == uslots * uc;
}

// ---- BACKEND-TENSTORRENT-QWEN35 W4 (#2107): staging counters ----
// Readers for the tenstorrent_device.h API; the increment sites live with the
// staging paths in the anonymous namespace above.
StagingStats GetStagingStats() {
  StagingStats s;
  s.uploads_bulk_bf16 = StagingBulkUploads().load(std::memory_order_relaxed);
  s.staged_bulk_bf16_bytes = StagingBulkBytes().load(std::memory_order_relaxed);
  s.staged_f32_elems = StagingF32Elems().load(std::memory_order_relaxed);
  s.uploads_persistent_bf16 =
      StagingPersistentWrites().load(std::memory_order_relaxed);
  s.uploads_persistent_allocs =
      StagingPersistentAllocs().load(std::memory_order_relaxed);
  s.staged_persistent_bf16_bytes =
      StagingPersistentBytes().load(std::memory_order_relaxed);
  s.stages_avoided_reservation =
      StagingAvoidedReservation().load(std::memory_order_relaxed);
  s.stages_avoided_device_memset =
      StagingAvoidedMemset().load(std::memory_order_relaxed);
  s.stages_avoided_device_copy =
      StagingAvoidedDeviceCopy().load(std::memory_order_relaxed);
  return s;
}

void ResetStagingStats() {
  StagingBulkUploads().store(0, std::memory_order_relaxed);
  StagingBulkBytes().store(0, std::memory_order_relaxed);
  StagingF32Elems().store(0, std::memory_order_relaxed);
  StagingPersistentWrites().store(0, std::memory_order_relaxed);
  StagingPersistentAllocs().store(0, std::memory_order_relaxed);
  StagingPersistentBytes().store(0, std::memory_order_relaxed);
  StagingAvoidedReservation().store(0, std::memory_order_relaxed);
  StagingAvoidedMemset().store(0, std::memory_order_relaxed);
  StagingAvoidedDeviceCopy().store(0, std::memory_order_relaxed);
}


// ---- QWEN38-DFLASH2-STAGE-B: the GDN two-buffer commit-or-restore ----------
// The captured spec verify trace bakes content-keyed state gathers, so a
// rejected step's out-of-place commit invalidates the next replay's baked
// read address. STAGE clones each live GDN state slot's device shadow into a
// side tensor (device-side, no host round-trip); RESTORE reinstalls the side
// copies over the live slots with the recorded geometry preserved; COMMIT
// (the accept arm) just drops them. A declined restore (slot evicted,
// geometry changed, shadow lost) returns a short count and the driver takes
// the gdn_idx_changed full-re-gather reset lane.

namespace {

struct GdnStateShadowSet {
  struct Entry {
    void* host = nullptr;
    std::optional<ttnn::Tensor> shadow;  // the pre-step clone
    uint32_t rows = 0, cols = 0;
  };
  std::vector<Entry> ssm;
  std::vector<Entry> conv;
};

GdnStateShadowSet& GdnShadows() {
  static GdnStateShadowSet* g = new GdnStateShadowSet();  // never destroyed (#1486)
  return *g;
}

}  // namespace

int StageGdnStateShadow(const void* const* ssm_hosts,
                        const void* const* conv_hosts, int count) {
  MeshDevice& device = SharedMeshDevice();
  GdnStateShadowSet& g = GdnShadows();
  g.ssm.clear();
  g.conv.clear();
  int staged = 0;
  {
    std::lock_guard<std::mutex> lock(SlotMutex());
    for (int i = 0; i < count; ++i) {
      bool pair = true;
      for (int which = 0; which < 2; ++which) {
        const void* host = which == 0 ? ssm_hosts[i] : conv_hosts[i];
        if (host == nullptr) continue;
        BufferSlot* s = FindSlot(const_cast<void*>(host));
        if (s == nullptr || !s->device_current || !s->device.has_value()) {
          pair = false;  // no live shadow — the eager re-gather covers this slot
          continue;
        }
        GdnStateShadowSet::Entry e;
        e.host = const_cast<void*>(host);
        e.rows = s->dev_rows;
        e.cols = s->dev_cols;
        e.shadow = ttnn::empty(s->device->logical_shape(), s->device->dtype(),
                               s->device->layout(), &device,
                               s->device->memory_config());
        *e.shadow = ttnn::copy(*s->device, *e.shadow);
        (which == 0 ? g.ssm : g.conv).push_back(std::move(e));
      }
      if (pair) ++staged;
    }
  }
  return staged;
}

int RestoreGdnStateShadow() {
  GdnStateShadowSet& g = GdnShadows();
  MeshDevice& device = SharedMeshDevice();
  int restored = 0;
  bool declined = false;
  {
    std::lock_guard<std::mutex> lock(SlotMutex());
    for (int which = 0; which < 2; ++which) {
      const auto& entries = which == 0 ? g.ssm : g.conv;
      for (const auto& e : entries) {
        BufferSlot* s = FindSlot(e.host);
        if (s == nullptr || !s->device_current || !s->device.has_value() ||
            s->dev_rows != e.rows || s->dev_cols != e.cols ||
            s->device->dtype() != e.shadow->dtype() ||
            s->device->logical_shape() != e.shadow->logical_shape()) {
          declined = true;  // the reset lane must take this slot
          continue;
        }
        // Install a fresh clone of the staged pre-step bytes at the slot's
        // RECORDED geometry (same shape/dtype/layout — the guards above
        // proved it). In-place ttnn::copy over a live shadow segfaulted at
        // this pin (the same hazard that moved the D2D copy to the fallback
        // arm), so the restored tensor is a fresh clone installed over the
        // slot rather than a copy into the live storage.
        ttnn::Tensor cloned =
            ttnn::empty(e.shadow->logical_shape(), e.shadow->dtype(),
                        e.shadow->layout(), &device, e.shadow->memory_config());
        cloned = ttnn::copy(*e.shadow, cloned);
        s->device = std::move(cloned);
        // The host master holds the REJECTED step's commit (the forward's
        // commit downloaded it); the restored device tensor is the truth, so
        // the slot must read back through a download, never the host master.
        s->host_current = false;
        ++restored;
      }
    }
  }
  return declined ? -1 : restored;
}

void FreeGdnStateShadow() {
  GdnStateShadowSet& g = GdnShadows();
  g.ssm.clear();
  g.conv.clear();
}

bool GdnStateShadowStaged() {
  GdnStateShadowSet& g = GdnShadows();
  return !g.ssm.empty() || !g.conv.empty();
}

std::optional<ttnn::Tensor> CachedDecodedF32(void* host, uintptr_t view,
                                            uint32_t rows, uint32_t cols,
                                            DType enc) {
  std::lock_guard<std::mutex> g(SlotMutex());
  BufferSlot* s = FindSlot(host);
  if (s == nullptr) return std::nullopt;
  for (const BufferSlot::DecodedF32View& v : s->decoded_f32)
    if (v.view == view && v.rows == rows && v.cols == cols && v.enc == enc)
      return v.device;
  return std::nullopt;
}

void StoreDecodedF32(void* host, uintptr_t view, uint32_t rows, uint32_t cols,
                     DType enc, ttnn::Tensor device) {
  std::lock_guard<std::mutex> g(SlotMutex());
  BufferSlot* s = FindSlot(host);
  if (s == nullptr) return;
  for (BufferSlot::DecodedF32View& v : s->decoded_f32) {
    if (v.view == view && v.rows == rows && v.cols == cols && v.enc == enc) {
      v.device = std::move(device);
      return;
    }
  }
  s->decoded_f32.push_back(BufferSlot::DecodedF32View{
      view, rows, cols, enc, std::move(device)});
}

int64_t HcDecodedF32ViewsForTest() {
  std::lock_guard<std::mutex> g(SlotMutex());
  int64_t n = 0;
  for (const auto& kv : Slots())
    n += static_cast<int64_t>(kv.second.decoded_f32.size());
  return n;
}

}  // namespace vt::tenstorrent
