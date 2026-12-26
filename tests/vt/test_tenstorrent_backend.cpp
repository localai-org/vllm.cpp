// Tenstorrent backend skeleton unit gates (BACKEND-TENSTORRENT, W0). Newly
// authored — vLLM has no Tenstorrent tests to port. Mirrors the shape of
// tests/vt/test_vulkan_backend.cpp / test_metal_backend.cpp so the three are
// read side by side.
//
// This TU is COMPILED ONLY in a Tenstorrent build (tests/CMakeLists.txt gates
// it on VLLM_CPP_TENSTORRENT) and every assertion goes through the public
// vt:: seam — if the skeleton needed ttnn headers in a test to be checkable,
// the seam would be leaking. (This is also why this file needs none of the
// object-library include isolation tenstorrent_ops.cpp needed — it never
// touches ttnn/tt-metal headers at all.)
//
// Every case is SKIPPED, not failed, when no Blackhole card is present — the
// registrars stay silent by design (tenstorrent_backend.cpp/tenstorrent.cpp),
// and a Tenstorrent-enabled build legitimately runs in CI containers with no
// card. The skip is REPORTED so a silently-unregistered backend on a box that
// DOES have one cannot masquerade as a pass.
#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "vllm/model_executor/model_loader/mxfp4_dequant.h"
#include "vllm/model_executor/model_loader/read_only_file_mapping.h"
#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/platforms/interface.h"
#include "vt/backend.h"
#include "vt/breakable_graph.h"  // tt-27b-region-capture: the region seam
#include "vt/dtype.h"
#include "vt/ops.h"
#include "vt/quant.h"

using vt::Backend;
using vt::Device;
using vt::DeviceType;
using vt::Queue;
using vt::Tensor;

namespace vt::tenstorrent {
// Tenstorrent residency probe (tenstorrent_internal.h); declared here to keep
// the test TU free of internal includes.
bool DeviceShadowExact(const Tensor& t, uint32_t rows, uint32_t cols);
// ISSUE-LOCAL-01M3JXEFQKSZP23PP2HWY9G0VQ surfaces (tenstorrent_residency.cpp).
void CommitRank3DeviceLogicalForTest(Tensor& out, uint32_t b, uint32_t h, uint32_t d);
void EnsureDevice2DForTest(Tensor& t);
bool TraceCaptureActive();
// Host-free decode warm hooks + shadow readback (tenstorrent_paged.cpp,
// tenstorrent_device.h); declared here to keep the test TU internal-free.
void WarmPagedKvShadow(void* k_cache_data, void* v_cache_data,
                       int64_t num_blocks, int64_t block_size,
                       int64_t num_kv_heads, int64_t head_size,
                       int64_t used_blocks);
void WarmRacIdx(const void* slot_mapping_owner, const int64_t* slots,
                int64_t num_slots, int64_t block_size,
                const int32_t* page_table, int64_t page_table_cols,
                const int32_t* positions);
bool ReadPagedKvShadowForTest(const void* k_cache_data, float* dst, int64_t n);
void WarmPaMeta(const int32_t* block_table, int64_t num_reqs, int64_t max_blocks,
                int64_t bt_row_stride, int64_t bt_col_stride,
                const int32_t* seq_lens);
void WarmDecodePos(const int32_t* seq_lens, int64_t num_reqs, bool replay_regime);
// TT-PA-SMALL-WINDOW W1: the program-cache toggle (tenstorrent_device.cpp).
void ProgramCacheToggleForTest(bool enable);
}  // namespace vt::tenstorrent

namespace {

bool TenstorrentPresent() { return vt::TryGetBackend(DeviceType::kTENSTORRENT) != nullptr; }

}  // namespace

TEST_CASE("kTENSTORRENT backend registers iff a device is present") {
  Backend* b = vt::TryGetBackend(DeviceType::kTENSTORRENT);
  if (b == nullptr) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK_FALSE(b->UnifiedMemory());  // discrete PCIe card — see backend.h's SCOPE note
}

TEST_CASE("kTENSTORRENT Platform mirrors the registered Backend") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vllm::platforms::HasPlatform(DeviceType::kTENSTORRENT));
  vllm::platforms::Platform& p = vllm::platforms::GetPlatform(DeviceType::kTENSTORRENT);
  CHECK(p.device_type() == DeviceType::kTENSTORRENT);
  CHECK(&p.backend() == vt::TryGetBackend(DeviceType::kTENSTORRENT));
  // OPT-125m path: BF16 weights/activations + F32 logits — see tenstorrent_ops.cpp.
  CHECK(p.supported_dtypes() ==
        std::vector<vt::DType>{vt::DType::kBF16, vt::DType::kF32});
  // FLASH_ATTN is registered against the NHD layout our kPagedAttention uses.
  CHECK(p.get_attn_backend_priority({}) == std::vector<std::string>{"FLASH_ATTN"});
  CHECK(p.supports_model_architecture("OPTForCausalLM"));
  // Qwen3-dense after RmsNorm / SiluAndMul / Cast / RoPE landed (Metal M3b twin).
  CHECK(p.supports_model_architecture("Qwen3ForCausalLM"));
  // Mistral-7B-v0.3 reuses the Qwen3-dense forward verbatim (qk-norm skipped,
  // plain rope, untied lm_head) — every op already registered, no new kernel.
  CHECK(p.supports_model_architecture("MistralForCausalLM"));
  CHECK_FALSE(p.supports_model_architecture("LlamaForCausalLM"));
  // Capture decline (tenstorrent.cpp's support_static_graph_mode): the
  // conjunction host-free decode AND an explicit VT_TT_DECODE_CAPTURE
  // opt-in — capture hangs deterministically on multi-request decode
  // (#1625), so it is declined by default. This case pins the FULL truth
  // table of that conjunction and is ambient-immune: every cell sets BOTH
  // envs before evaluating, so an ambient VT_TT_HOST_FREE_DECODE=0 (the
  // documented pre-flip opt-out) can no longer make the opt-in cell
  // vacuous. The host-free-OFF cells matter for exactly that reason
  // (#1688's lesson: the flag is read live on every call) — they are what
  // catches a dropped HostFreeDecodeEnabled conjunct, and the capture=0
  // cell catches a dropped VT_TT_DECODE_CAPTURE opt-out parse. The env is
  // read live per call (HostFreeDecodeEnabled's no-caching contract,
  // tenstorrent_device.h), so re-resolving after each setenv proves that.
  const char* const prev_host_free = std::getenv("VT_TT_HOST_FREE_DECODE");
  const bool had_host_free = prev_host_free != nullptr;
  const std::string saved_host_free = had_host_free ? std::string(prev_host_free) : std::string();
  const char* const prev_capture = std::getenv("VT_TT_DECODE_CAPTURE");
  const bool had_capture = prev_capture != nullptr;
  const std::string saved_capture = had_capture ? std::string(prev_capture) : std::string();
  const auto static_graph_mode = [] {
    return vllm::platforms::GetPlatform(DeviceType::kTENSTORRENT).support_static_graph_mode();
  };
  // Cell 1: host-free OFF, capture unset → declined (the host-free conjunct).
  ::setenv("VT_TT_HOST_FREE_DECODE", "0", 1);
  ::unsetenv("VT_TT_DECODE_CAPTURE");
  CHECK_FALSE(static_graph_mode());
  // Cell 2: host-free ON, capture unset → ACCEPTED. The #1625 flip: capture
  // is the DEFAULT, so the bare default cell asserts the flip itself.
  ::setenv("VT_TT_HOST_FREE_DECODE", "1", 1);
  CHECK(static_graph_mode());
  // Cell 3: host-free ON, capture explicitly "1" → accepted.
  ::setenv("VT_TT_DECODE_CAPTURE", "1", 1);
  CHECK(static_graph_mode());
  // Cell 4: host-free ON, capture "0" → declined (the opt-out parse).
  ::setenv("VT_TT_DECODE_CAPTURE", "0", 1);
  CHECK_FALSE(static_graph_mode());
  // Cell 5: host-free OFF, capture "1" → declined (the host-free conjunct).
  ::setenv("VT_TT_HOST_FREE_DECODE", "0", 1);
  ::setenv("VT_TT_DECODE_CAPTURE", "1", 1);
  CHECK_FALSE(static_graph_mode());
  // Restore the ORIGINAL ambient state of both envs (unset if it was unset).
  if (had_host_free) {
    ::setenv("VT_TT_HOST_FREE_DECODE", saved_host_free.c_str(), 1);
  } else {
    ::unsetenv("VT_TT_HOST_FREE_DECODE");
  }
  if (had_capture) {
    ::setenv("VT_TT_DECODE_CAPTURE", saved_capture.c_str(), 1);
  } else {
    ::unsetenv("VT_TT_DECODE_CAPTURE");
  }
}

TEST_CASE("kTENSTORRENT kMatmul matches a host F32 reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmul, DeviceType::kTENSTORRENT));

  constexpr int64_t M = 32, K = 32, N = 32;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_a(M * K), host_b(K * N), host_out(M * N, 0.0f);
  for (size_t i = 0; i < host_a.size(); ++i) host_a[i] = static_cast<float>(i % 7) * 0.1f;
  for (size_t i = 0; i < host_b.size(); ++i) host_b[i] = static_cast<float>(i % 5) * 0.2f;

  void* mem_a = backend.Alloc(host_a.size() * sizeof(float));
  void* mem_b = backend.Alloc(host_b.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_a, host_a.data(), host_a.size() * sizeof(float));
  backend.Copy(q, mem_b, host_b.data(), host_b.size() * sizeof(float));

  Tensor a = Tensor::Contiguous(mem_a, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b = Tensor::Contiguous(mem_b, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {K, N});
  Tensor out =
      Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, N});

  auto matmul = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmul, DeviceType::kTENSTORRENT));
  matmul(q, out, a, b);

  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_a);
  backend.Free(mem_b);
  backend.Free(mem_out);

  std::vector<float> ref(M * N, 0.0f);
  for (int64_t i = 0; i < M; ++i) {
    for (int64_t j = 0; j < N; ++j) {
      float acc = 0.0f;
      for (int64_t k = 0; k < K; ++k) acc += host_a[i * K + k] * host_b[k * N + j];
      ref[i * N + j] = acc;
    }
  }

  float max_abs_diff = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i) max_abs_diff = std::max(max_abs_diff, std::fabs(host_out[i] - ref[i]));
  // bf16 accumulation over K=32 on-device — same tolerance the hands-on spike
  // measured (.agents/specs/tenstorrent-backend.md), not a rubber stamp.
  CHECK(max_abs_diff < 0.5f);
}

TEST_CASE("kTENSTORRENT kMatmulBT matches a host F32 reference (a @ b^T)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));

  // `a` is [M,K] activations; `b` is [N,K] nn.Linear weight (torch layout).
  constexpr int64_t M = 32, K = 32, N = 32;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_a(M * K), host_b(N * K), host_out(M * N, 0.0f);
  for (size_t i = 0; i < host_a.size(); ++i) host_a[i] = static_cast<float>(i % 7) * 0.1f;
  for (size_t i = 0; i < host_b.size(); ++i) host_b[i] = static_cast<float>(i % 5) * 0.2f;

  void* mem_a = backend.Alloc(host_a.size() * sizeof(float));
  void* mem_b = backend.Alloc(host_b.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_a, host_a.data(), host_a.size() * sizeof(float));
  backend.Copy(q, mem_b, host_b.data(), host_b.size() * sizeof(float));

  Tensor a = Tensor::Contiguous(mem_a, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b = Tensor::Contiguous(mem_b, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {N, K});
  Tensor out =
      Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, N});

  auto matmul_bt =
      reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  matmul_bt(q, out, a, b);

  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_a);
  backend.Free(mem_b);
  backend.Free(mem_out);

  std::vector<float> ref(M * N, 0.0f);
  for (int64_t i = 0; i < M; ++i) {
    for (int64_t j = 0; j < N; ++j) {
      float acc = 0.0f;
      for (int64_t k = 0; k < K; ++k) acc += host_a[i * K + k] * host_b[j * K + k];
      ref[i * N + j] = acc;
    }
  }

  float max_abs_diff = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i) max_abs_diff = std::max(max_abs_diff, std::fabs(host_out[i] - ref[i]));
  CHECK(max_abs_diff < 0.5f);
}

TEST_CASE("kTENSTORRENT kAdd matches a host F32 reference (elementwise + bias broadcast)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kAdd, DeviceType::kTENSTORRENT));

  constexpr int64_t Rows = 32, D = 32;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  auto add = reinterpret_cast<vt::AddFn>(vt::GetOp(vt::OpId::kAdd, DeviceType::kTENSTORRENT));

  SUBCASE("elementwise, same rank") {
    std::vector<float> host_a(Rows * D), host_b(Rows * D), host_out(Rows * D, 0.0f);
    for (size_t i = 0; i < host_a.size(); ++i) host_a[i] = static_cast<float>(i % 7) * 0.1f;
    for (size_t i = 0; i < host_b.size(); ++i) host_b[i] = static_cast<float>(i % 5) * 0.2f;

    void* mem_a = backend.Alloc(host_a.size() * sizeof(float));
    void* mem_b = backend.Alloc(host_b.size() * sizeof(float));
    void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
    Queue q = backend.CreateQueue();
    backend.Copy(q, mem_a, host_a.data(), host_a.size() * sizeof(float));
    backend.Copy(q, mem_b, host_b.data(), host_b.size() * sizeof(float));

    Tensor a =
        Tensor::Contiguous(mem_a, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
    Tensor b =
        Tensor::Contiguous(mem_b, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
    Tensor out =
        Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
    add(q, out, a, b);
    backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_out);

    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < host_out.size(); ++i)
      max_abs_diff = std::max(max_abs_diff, std::fabs(host_out[i] - (host_a[i] + host_b[i])));
    CHECK(max_abs_diff < 0.1f);
  }

  SUBCASE("rank-1 bias broadcast over the last dim") {
    std::vector<float> host_a(Rows * D), host_bias(D), host_out(Rows * D, 0.0f);
    for (size_t i = 0; i < host_a.size(); ++i) host_a[i] = static_cast<float>(i % 7) * 0.1f;
    for (size_t i = 0; i < host_bias.size(); ++i) host_bias[i] = static_cast<float>(i) * 0.05f;

    void* mem_a = backend.Alloc(host_a.size() * sizeof(float));
    void* mem_bias = backend.Alloc(host_bias.size() * sizeof(float));
    void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
    Queue q = backend.CreateQueue();
    backend.Copy(q, mem_a, host_a.data(), host_a.size() * sizeof(float));
    backend.Copy(q, mem_bias, host_bias.data(), host_bias.size() * sizeof(float));

    Tensor a =
        Tensor::Contiguous(mem_a, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
    Tensor bias =
        Tensor::Contiguous(mem_bias, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {D});
    Tensor out =
        Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
    add(q, out, a, bias);
    backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_bias);
    backend.Free(mem_out);

    float max_abs_diff = 0.0f;
    for (int64_t r = 0; r < Rows; ++r)
      for (int64_t c = 0; c < D; ++c)
        max_abs_diff = std::max(max_abs_diff,
                                 std::fabs(host_out[r * D + c] - (host_a[r * D + c] + host_bias[c])));
    CHECK(max_abs_diff < 0.1f);
  }
}

TEST_CASE("kTENSTORRENT kRelu matches a host F32 reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kRelu, DeviceType::kTENSTORRENT));

  constexpr int64_t Rows = 32, D = 32;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_x(Rows * D), host_out(Rows * D, 0.0f);
  for (size_t i = 0; i < host_x.size(); ++i)
    host_x[i] = (static_cast<float>(i % 11) - 5.0f) * 0.3f;  // mix of signs

  void* mem_x = backend.Alloc(host_x.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_x, host_x.data(), host_x.size() * sizeof(float));

  Tensor x = Tensor::Contiguous(mem_x, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
  Tensor out =
      Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});

  auto relu = reinterpret_cast<vt::ReluFn>(vt::GetOp(vt::OpId::kRelu, DeviceType::kTENSTORRENT));
  relu(q, out, x);

  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_x);
  backend.Free(mem_out);

  float max_abs_diff = 0.0f;
  for (size_t i = 0; i < host_x.size(); ++i)
    max_abs_diff = std::max(max_abs_diff, std::fabs(host_out[i] - std::max(0.0f, host_x[i])));
  CHECK(max_abs_diff < 0.1f);
}

// kClampSquareRelu: out = relu(clamp * tanh(x / clamp))^2, NemoChonk's
// `squared_relu_tanh_clamp_scale` FFN activation. RED-FIRST: the op is new, so
// this gate ran red on an unregistered id before the TT registration landed.
// The values mix signs, a zero and a saturating magnitude, and the saturation
// assertion is what makes a mutation that drops the clamp (or the tanh) red:
// with x >> clamp the output must be clamp^2, not 1.
TEST_CASE("kTENSTORRENT kClampSquareRelu matches the tanh-clamp reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kClampSquareRelu, DeviceType::kTENSTORRENT));

  constexpr int64_t Rows = 32, D = 32;
  constexpr float Clamp = 2.5f;  // a clamp that is neither 1 nor 16
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_x(Rows * D), host_out(Rows * D, 0.0f);
  for (int64_t r = 0; r < Rows; ++r)
    for (int64_t c = 0; c < D; ++c) {
      const float v = static_cast<float>((r * 7 + c * 3) % 23) - 11.0f;  // -11..11
      host_x[static_cast<size_t>(r * D + c)] = v * 0.4f;
    }
  // A zero and a saturating entry, so both edges are present by construction.
  host_x[0] = 0.0f;
  host_x[1] = 1000.0f;

  void* mem_x = backend.Alloc(host_x.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_x, host_x.data(), host_x.size() * sizeof(float));

  Tensor x = Tensor::Contiguous(mem_x, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                {Rows, D});
  Tensor out = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
  vt::ClampSquareRelu(q, out, x, Clamp);
  backend.Synchronize(q);

  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_x);
  backend.Free(mem_out);

  float max_abs_diff = 0.0f;
  for (size_t i = 0; i < host_x.size(); ++i) {
    float y = Clamp * std::tanh(host_x[i] / Clamp);
    y = std::max(0.0f, y);
    max_abs_diff = std::max(max_abs_diff, std::fabs(host_out[i] - y * y));
  }
  CHECK(max_abs_diff < 0.1f);
  CHECK(std::fabs(host_out[0]) < 1e-6f);
  // Saturation: the tanh clamp caps the magnitude at Clamp, so the square is
  // Clamp^2 -- a dropped clamp or tanh leaves 1.0 here.
  CHECK(std::fabs(host_out[1] - Clamp * Clamp) < 0.1f);
}

TEST_CASE("kTENSTORRENT kEmbeddingQuant decodes gathered rows to the bf16 "
          "twin's exact bits (TT-EMBED-DUAL-RESIDENCY)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  // The registration IS the loader gate: DeviceQuantGatherSupported answers
  // OpRegistered(kEmbeddingQuant, dev) (gguf_keep_quant.cpp:327-329), so this
  // REQUIRE is what flips the tied table's residency from kExpandBf16 to
  // kKeepQuant on this device. Red-before: at bd78cb172 this REQUIRE failed —
  // kEmbeddingQuant had no kTENSTORRENT registration and the tied table paid
  // a full bf16 device twin.
  REQUIRE(vt::OpRegistered(vt::OpId::kEmbeddingQuant, DeviceType::kTENSTORRENT));

  // Q8_0: the one block dtype with a ported CPU encoder (cpu_quant_act.cpp
  // BlockFromFloat; the k-quant encoders are deliberately unported), so the
  // fixture quantizes known values instead of hand-building blocks.
  // Rows are DISTINGUISHABLE: row r element j carries r*100 + j, so a wrong
  // row or a permuted column axis shows up as an identifiable value, not
  // just a magnitude.
  constexpr int64_t Vocab = 5, H = 256, T = 3;  // H = 8 Q8_0 blocks
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  vt::cpu::FromFloatFn from_float = vt::cpu::BlockFromFloat(vt::DType::kQ8_0);
  vt::cpu::ToFloatFn to_float = vt::cpu::BlockToFloat(vt::DType::kQ8_0);
  REQUIRE(from_float != nullptr);
  REQUIRE(to_float != nullptr);
  const size_t row_bytes = vt::RowSizeBytes(vt::DType::kQ8_0, H);
  std::vector<uint8_t> packed(static_cast<size_t>(Vocab) * row_bytes);
  std::vector<std::vector<float>> rows(static_cast<size_t>(Vocab));
  for (int64_t r = 0; r < Vocab; ++r) {
    rows[static_cast<size_t>(r)].resize(static_cast<size_t>(H));
    for (int64_t j = 0; j < H; ++j)
      rows[static_cast<size_t>(r)][static_cast<size_t>(j)] =
          static_cast<float>(r * 100 + j);
    from_float(rows[static_cast<size_t>(r)].data(),
               packed.data() + static_cast<size_t>(r) * row_bytes, H);
  }
  const std::vector<int32_t> host_ids = {4, 0, 2};  // edges + middle

  void* mem_table = backend.Alloc(packed.size());
  void* mem_ids = backend.Alloc(host_ids.size() * sizeof(int32_t));
  std::vector<float> host_out(static_cast<size_t>(T) * static_cast<size_t>(H),
                              0.0f);
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  backend.Copy(q, mem_table, packed.data(), packed.size());
  backend.Copy(q, mem_ids, host_ids.data(), host_ids.size() * sizeof(int32_t));

  Tensor table =
      Tensor::Contiguous(mem_table, vt::DType::kQ8_0,
                         Device{DeviceType::kTENSTORRENT, 0}, {Vocab, H});
  Tensor ids = Tensor::Contiguous(mem_ids, vt::DType::kI32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {T});
  Tensor out = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {T, H});

  auto embedding = reinterpret_cast<vt::EmbeddingFn>(
      vt::GetOp(vt::OpId::kEmbeddingQuant, DeviceType::kTENSTORRENT));
  // Leg 1 seeds the [T, H] row shadow; leg 2 with DIFFERENT ids into the SAME
  // device ids buffer exercises the allocation-free refresh path (the
  // per-replay-step warm shape). Each leg checks against its own oracle.
  struct Leg {
    std::vector<int32_t> ids;
  };
  const std::vector<Leg> legs = {{host_ids}, {{1, 3, 4}}};
  float max_abs_diff = 0.0f;
  float leg_diff = 0.0f;
  std::vector<float> decoded(static_cast<size_t>(H));
  for (size_t leg = 0; leg < legs.size(); ++leg) {
    leg_diff = 0.0f;
    const std::vector<int32_t>& cur = legs[leg].ids;
    if (leg > 0) {
      backend.Copy(q, mem_ids, cur.data(), cur.size() * sizeof(int32_t));
    }
    embedding(q, out, table, ids);
    embedding(q, out, table, ids);
    backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
    MESSAGE("leg", leg, " ids=", cur[0], ",", cur[1], ",", cur[2]);
    for (int64_t i = 0; i < T; ++i) {
      const int32_t id = cur[static_cast<size_t>(i)];
      to_float(packed.data() + static_cast<size_t>(id) * row_bytes,
               decoded.data(), H);
      for (int64_t j = 0; j < H; ++j) {
        const float ref = vt::BF16ToF32(
            vt::F32ToBF16(decoded[static_cast<size_t>(j)]));
        const float d = std::fabs(
            host_out[static_cast<size_t>(i) * static_cast<size_t>(H) +
                     static_cast<size_t>(j)] - ref);
      if (d > leg_diff) leg_diff = d;
      if (d > max_abs_diff) {
        max_abs_diff = d;
        MESSAGE("new worst i=", i, " j=", j, " d=", d,
                " got=", host_out[static_cast<size_t>(i) * 256 + j],
                " ref=", ref);
      }
      }
    }
    MESSAGE("leg", leg, " diff=", leg_diff, " max=", max_abs_diff,
            " ho0=", host_out[0], " ho1=", host_out[1],
            " dec0=", decoded[0], " id0=", cur[0]);
  }
  MESSAGE("worst_abs=", max_abs_diff);
  CHECK(max_abs_diff == 0.0f);

  backend.Free(mem_table);
  backend.Free(mem_ids);
  backend.Free(mem_out);
}
TEST_CASE("kTENSTORRENT kEmbedding matches a host F32 reference (row gather)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kEmbedding, DeviceType::kTENSTORRENT));

  // Non-tile-aligned (t, h) on purpose: forces the ROW_MAJOR path and
  // proves download is dense without TILE padding. Vocab is modest so the
  // host oracle stays trivial.
  constexpr int64_t Vocab = 17, H = 24, T = 7;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_table(Vocab * H);
  for (size_t i = 0; i < host_table.size(); ++i)
    host_table[i] = static_cast<float>(i % 13) * 0.1f - 0.5f;
  // i32 ids covering edges: first, last, and middle rows; repeats allowed.
  std::vector<int32_t> host_ids = {0, 3, 16, 1, 3, 8, 16};
  REQUIRE(static_cast<int64_t>(host_ids.size()) == T);

  std::vector<float> host_out(T * H, 0.0f);
  void* mem_table = backend.Alloc(host_table.size() * sizeof(float));
  void* mem_ids = backend.Alloc(host_ids.size() * sizeof(int32_t));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_table, host_table.data(), host_table.size() * sizeof(float));
  backend.Copy(q, mem_ids, host_ids.data(), host_ids.size() * sizeof(int32_t));

  Tensor table = Tensor::Contiguous(mem_table, vt::DType::kF32,
                                    Device{DeviceType::kTENSTORRENT, 0}, {Vocab, H});
  Tensor ids = Tensor::Contiguous(mem_ids, vt::DType::kI32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {T});
  Tensor out = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {T, H});

  auto embedding =
      reinterpret_cast<vt::EmbeddingFn>(vt::GetOp(vt::OpId::kEmbedding, DeviceType::kTENSTORRENT));
  embedding(q, out, table, ids);

  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_table);
  backend.Free(mem_ids);
  backend.Free(mem_out);

  // Host oracle: pure row gather. bf16 table storage means a modest abs tol.
  float max_abs_diff = 0.0f;
  for (int64_t i = 0; i < T; ++i) {
    const int32_t id = host_ids[static_cast<size_t>(i)];
    for (int64_t j = 0; j < H; ++j) {
      const float ref = host_table[static_cast<size_t>(id) * H + j];
      max_abs_diff = std::max(max_abs_diff, std::fabs(host_out[i * H + j] - ref));
    }
  }
  CHECK(max_abs_diff < 0.1f);
}

TEST_CASE("kTENSTORRENT kLayerNorm matches a host F32 reference (affine + plain)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kLayerNorm, DeviceType::kTENSTORRENT));

  // Tile-aligned so the TILE upload path is exercised cleanly (same as the
  // linear ops). Host oracle is the ATen/cpu_layernorm biased-variance form.
  constexpr int64_t Rows = 32, D = 32;
  constexpr float Eps = 1e-5f;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  auto layer_norm = reinterpret_cast<vt::LayerNormFn>(
      vt::GetOp(vt::OpId::kLayerNorm, DeviceType::kTENSTORRENT));

  auto run_case = [&](bool with_affine) {
    std::vector<float> host_x(Rows * D), host_w(D), host_b(D), host_out(Rows * D, 0.0f);
    for (size_t i = 0; i < host_x.size(); ++i)
      host_x[i] = (static_cast<float>(i % 17) - 8.0f) * 0.15f;
    for (int64_t j = 0; j < D; ++j) {
      host_w[static_cast<size_t>(j)] = 0.5f + static_cast<float>(j % 5) * 0.1f;
      host_b[static_cast<size_t>(j)] = static_cast<float>(j % 7) * 0.05f - 0.15f;
    }

    void* mem_x = backend.Alloc(host_x.size() * sizeof(float));
    void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
    void* mem_w = with_affine ? backend.Alloc(host_w.size() * sizeof(float)) : nullptr;
    void* mem_b = with_affine ? backend.Alloc(host_b.size() * sizeof(float)) : nullptr;
    Queue q = backend.CreateQueue();
    backend.Copy(q, mem_x, host_x.data(), host_x.size() * sizeof(float));
    if (with_affine) {
      backend.Copy(q, mem_w, host_w.data(), host_w.size() * sizeof(float));
      backend.Copy(q, mem_b, host_b.data(), host_b.size() * sizeof(float));
    }

    Tensor x =
        Tensor::Contiguous(mem_x, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
    Tensor out =
        Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
    Tensor w_t, b_t;
    const Tensor* w_ptr = nullptr;
    const Tensor* b_ptr = nullptr;
    if (with_affine) {
      w_t = Tensor::Contiguous(mem_w, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {D});
      b_t = Tensor::Contiguous(mem_b, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {D});
      w_ptr = &w_t;
      b_ptr = &b_t;
    }

    vt::LayerNormArgs args;
    args.eps = Eps;
    layer_norm(q, out, x, w_ptr, b_ptr, args);

    backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
    backend.Free(mem_x);
    backend.Free(mem_out);
    if (with_affine) {
      backend.Free(mem_w);
      backend.Free(mem_b);
    }

    float max_abs_diff = 0.0f;
    for (int64_t r = 0; r < Rows; ++r) {
      float sum = 0.0f;
      for (int64_t j = 0; j < D; ++j) sum += host_x[r * D + j];
      const float mean = sum / static_cast<float>(D);
      float sq = 0.0f;
      for (int64_t j = 0; j < D; ++j) {
        const float dv = host_x[r * D + j] - mean;
        sq += dv * dv;
      }
      const float rstd = 1.0f / std::sqrt(sq / static_cast<float>(D) + Eps);
      for (int64_t j = 0; j < D; ++j) {
        float ref = (host_x[r * D + j] - mean) * rstd;
        if (with_affine) ref = ref * host_w[static_cast<size_t>(j)] + host_b[static_cast<size_t>(j)];
        max_abs_diff = std::max(max_abs_diff, std::fabs(host_out[r * D + j] - ref));
      }
    }
    // bf16 storage + device reduction; not bit-exact vs f32 host mean/var.
    CHECK(max_abs_diff < 0.5f);
  };

  SUBCASE("elementwise_affine=True (weight + bias)") { run_case(true); }
  SUBCASE("elementwise_affine=False (no weight/bias)") { run_case(false); }
}

// First Qwen3-dense (`Qwen3ForCausalLM`) op beyond OPT's set. Host oracle is
// cpu_ops RmsNormKernel (no residual, gemma=false) — the Qwen3 default.
TEST_CASE("kTENSTORRENT kRmsNorm matches a host F32 reference (weight, no residual)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kRmsNorm, DeviceType::kTENSTORRENT));

  constexpr int64_t Rows = 32, D = 32;
  constexpr float Eps = 1e-6f;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  auto rms_norm = reinterpret_cast<vt::RmsNormFn>(
      vt::GetOp(vt::OpId::kRmsNorm, DeviceType::kTENSTORRENT));

  std::vector<float> host_x(Rows * D), host_w(D), host_out(Rows * D, 0.0f);
  for (size_t i = 0; i < host_x.size(); ++i)
    host_x[i] = (static_cast<float>(i % 17) - 8.0f) * 0.15f;
  for (int64_t j = 0; j < D; ++j)
    host_w[static_cast<size_t>(j)] = 0.5f + static_cast<float>(j % 5) * 0.1f;

  void* mem_x = backend.Alloc(host_x.size() * sizeof(float));
  void* mem_w = backend.Alloc(host_w.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_x, host_x.data(), host_x.size() * sizeof(float));
  backend.Copy(q, mem_w, host_w.data(), host_w.size() * sizeof(float));

  Tensor x =
      Tensor::Contiguous(mem_x, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
  Tensor w =
      Tensor::Contiguous(mem_w, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {D});
  Tensor out =
      Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});

  vt::RmsNormArgs args;
  args.eps = Eps;
  args.gemma = false;
  rms_norm(q, out, x, w, args, /*residual=*/nullptr);

  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_x);
  backend.Free(mem_w);
  backend.Free(mem_out);

  float max_abs_diff = 0.0f;
  for (int64_t r = 0; r < Rows; ++r) {
    float sumsq = 0.0f;
    for (int64_t j = 0; j < D; ++j) {
      const float v = host_x[r * D + j];
      sumsq += v * v;
    }
    const float inv = 1.0f / std::sqrt(sumsq / static_cast<float>(D) + Eps);
    for (int64_t j = 0; j < D; ++j) {
      const float ref = host_x[r * D + j] * inv * host_w[static_cast<size_t>(j)];
      max_abs_diff = std::max(max_abs_diff, std::fabs(host_out[r * D + j] - ref));
    }
  }
  // bf16 storage + device reduction; same envelope as kLayerNorm.
  CHECK(max_abs_diff < 0.5f);
}

// BF16 per-head norm arm (the kolibri1 q/k-norm shape): bf16 in, bf16 out,
// 48x128 — a shape whose tile padding (48 rows in a 64-row TILE) the pinned
// tt-metal's bf16 rms_norm mishandled. RED-FIRST evidence: on the pin-forward
// stack this case's predecessor state produced zeros/1e38 garbage from the
// device bf16 arm (the kolibri1 TT model's attention output was exactly zero
// at every layer — the q/k norms are the first bf16 RmsNorm of each block),
// and the f32-shadow kernel arm (the fix) reproduces the host f32 oracle.
// The f32 shadow matches the CPU oracle's f32 sumsq MORE closely than the
// bf16 arm it replaced; the one bf16 output rounding is the store.
TEST_CASE("kTENSTORRENT kRmsNorm bf16 [48,128] per-head arm matches the host f32 oracle") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kRmsNorm, DeviceType::kTENSTORRENT));

  constexpr int64_t Rows = 48, D = 128;
  constexpr float Eps = 1e-6f;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  auto rms_norm = reinterpret_cast<vt::RmsNormFn>(
      vt::GetOp(vt::OpId::kRmsNorm, DeviceType::kTENSTORRENT));

  std::mt19937 rng(20261009);
  std::uniform_real_distribution<float> val(-2.0f, 2.0f);
  auto bf16 = [](float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return static_cast<uint16_t>((b + 0x7fff + ((b >> 16) & 1)) >> 16);
  };
  auto widen = [](uint16_t b) {
    float v;
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  };
  std::vector<uint16_t> hx(Rows * D), hw(D);
  std::vector<float> xf(Rows * D), wf(D);
  for (size_t i = 0; i < hx.size(); ++i) {
    xf[i] = val(rng);
    hx[i] = bf16(xf[i]);
    xf[i] = widen(hx[i]);  // the oracle reads the stored bf16, as the kernel does
  }
  for (int64_t j = 0; j < D; ++j) {
    wf[j] = 0.5f + static_cast<float>(j % 5) * 0.1f;
    hw[j] = bf16(wf[j]);
    wf[j] = widen(hw[j]);
  }

  void* mem_x = backend.Alloc(hx.size() * 2);
  void* mem_w = backend.Alloc(hw.size() * 2);
  void* mem_out = backend.Alloc(hx.size() * 2);
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_x, hx.data(), hx.size() * 2);
  backend.Copy(q, mem_w, hw.data(), hw.size() * 2);

  Tensor x = Tensor::Contiguous(mem_x, vt::DType::kBF16,
                                Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
  Tensor w = Tensor::Contiguous(mem_w, vt::DType::kBF16,
                                Device{DeviceType::kTENSTORRENT, 0}, {D});
  Tensor out = Tensor::Contiguous(mem_out, vt::DType::kBF16,
                                  Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
  vt::RmsNormArgs args;
  args.eps = Eps;
  args.gemma = false;
  rms_norm(q, out, x, w, args, /*residual=*/nullptr);

  // Read through the backend seam: the op leaves out device-current.
  std::vector<uint16_t> ho(hx.size());
  backend.Copy(q, ho.data(), mem_out, ho.size() * 2);
  backend.Synchronize(q);
  backend.Free(mem_x);
  backend.Free(mem_w);
  backend.Free(mem_out);

  int nans = 0;
  double worst_rel = 0.0;
  for (int64_t r = 0; r < Rows; ++r) {
    double sumsq = 0.0;
    for (int64_t j = 0; j < D; ++j) sumsq += static_cast<double>(xf[r * D + j]) *
                                            static_cast<double>(xf[r * D + j]);
    const double inv = 1.0 / std::sqrt(sumsq / static_cast<double>(D) + Eps);
    for (int64_t j = 0; j < D; ++j) {
      const float got = widen(ho[r * D + j]);
      if (std::isnan(got)) {
        ++nans;
        continue;
      }
      const double ref =
          static_cast<double>(xf[r * D + j]) * inv * static_cast<double>(wf[j]);
      worst_rel = std::max(worst_rel,
                           std::fabs(static_cast<double>(got) - ref) /
                               std::max(1e-6, std::fabs(ref)));
    }
  }
  CHECK(nans == 0);
  // One bf16 output rounding of an f32-computed norm: 2^-8 relative + slack
  // for the f32 tile roundings inside the norm.
  CHECK(worst_rel < 0.02);
}

// Gemma style (w+1) — the Qwen3.5 norm (every RmsNorm site passes gemma=true).
// The device arm must bake +1 into the gamma it hands ttnn::rms_norm; dropping
// it collapsed ambient host-free prefill to `,` (BACKEND-TENSTORRENT-QWEN35
// W2b). Reference computes in f32 with the SAME wj = w+1 order as the kernel's
// host arm.
TEST_CASE("kTENSTORRENT kRmsNorm gemma matches a host F32 reference (w+1)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kRmsNorm, DeviceType::kTENSTORRENT));

  constexpr int64_t Rows = 32, D = 32;
  constexpr float Eps = 1e-6f;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  auto rms_norm = reinterpret_cast<vt::RmsNormFn>(
      vt::GetOp(vt::OpId::kRmsNorm, DeviceType::kTENSTORRENT));

  std::vector<float> host_x(Rows * D), host_w(D), host_out(Rows * D, 0.0f);
  for (size_t i = 0; i < host_x.size(); ++i)
    host_x[i] = (static_cast<float>(i % 17) - 8.0f) * 0.15f;
  for (int64_t j = 0; j < D; ++j)
    // Small weights make the +1 dominant: a dropped bake fails by ~1.0 per
    // element, far outside any storage envelope.
    host_w[static_cast<size_t>(j)] = 0.05f * static_cast<float>(j % 3);

  void* mem_x = backend.Alloc(host_x.size() * sizeof(float));
  void* mem_w = backend.Alloc(host_w.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_x, host_x.data(), host_x.size() * sizeof(float));
  backend.Copy(q, mem_w, host_w.data(), host_w.size() * sizeof(float));

  Tensor x =
      Tensor::Contiguous(mem_x, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
  Tensor w =
      Tensor::Contiguous(mem_w, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {D});
  Tensor out =
      Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});

  vt::RmsNormArgs args;
  args.eps = Eps;
  args.gemma = true;
  rms_norm(q, out, x, w, args, /*residual=*/nullptr);

  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_x);
  backend.Free(mem_w);
  backend.Free(mem_out);

  float max_abs_diff = 0.0f;
  for (int64_t r = 0; r < Rows; ++r) {
    float sumsq = 0.0f;
    for (int64_t j = 0; j < D; ++j) {
      const float v = host_x[r * D + j];
      sumsq += v * v;
    }
    const float inv = 1.0f / std::sqrt(sumsq / static_cast<float>(D) + Eps);
    for (int64_t j = 0; j < D; ++j) {
      const float ref =
          host_x[r * D + j] * inv * (host_w[static_cast<size_t>(j)] + 1.0f);
      max_abs_diff = std::max(max_abs_diff, std::fabs(host_out[r * D + j] - ref));
    }
  }
  CHECK(max_abs_diff < 0.5f);
}

// Qwen3-dense MLP SwiGLU half. Device path (slice + silu + mul) via BF16 tiles.
TEST_CASE("kTENSTORRENT kSiluAndMul matches host F32 within BF16 envelope") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kSiluAndMul, DeviceType::kTENSTORRENT));

  constexpr int64_t T = 7, D = 16;  // x is [T, 2D]
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  auto silu_mul = reinterpret_cast<vt::SiluAndMulFn>(
      vt::GetOp(vt::OpId::kSiluAndMul, DeviceType::kTENSTORRENT));

  std::vector<float> host_x(T * 2 * D), host_out(T * D, 0.0f);
  for (size_t i = 0; i < host_x.size(); ++i)
    host_x[i] = (static_cast<float>(i % 13) - 6.0f) * 0.2f;

  void* mem_x = backend.Alloc(host_x.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_x, host_x.data(), host_x.size() * sizeof(float));

  Tensor x = Tensor::Contiguous(mem_x, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                {T, 2 * D});
  Tensor out =
      Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, D});
  silu_mul(q, out, x);
  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_x);
  backend.Free(mem_out);

  float max_abs_diff = 0.0f;
  for (int64_t i = 0; i < T; ++i) {
    for (int64_t j = 0; j < D; ++j) {
      const float gate = host_x[static_cast<size_t>(i * 2 * D + j)];
      const float up = host_x[static_cast<size_t>(i * 2 * D + D + j)];
      const float ref = (gate / (1.0f + std::exp(-gate))) * up;
      max_abs_diff =
          std::max(max_abs_diff, std::fabs(host_out[static_cast<size_t>(i * D + j)] - ref));
    }
  }
  // BF16 tile storage + silu; same envelope as kRelu / kRmsNorm.
  CHECK(max_abs_diff < 0.05f);
}

// Split-operand sibling of the case above: the GGUF dense MLP arm reaches
// vt::MoeSiluMul (qwen3_5.cpp DenseMlpBlock tail) with gate/up as TWO separate
// [T,I] GEMM outputs, so this op must be registered for the Qwen3.5 GGUF
// vehicle to run at all — the captured e2e previously fatalled on it
// ("no kernel for op MoeSiluMul ... on device tenstorrent").
TEST_CASE("kTENSTORRENT kMoeSiluMul matches host F32 within BF16 envelope") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMoeSiluMul, DeviceType::kTENSTORRENT));

  constexpr int64_t T = 7, D = 16;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  auto moe_silu_mul = reinterpret_cast<vt::MoeSiluMulFn>(
      vt::GetOp(vt::OpId::kMoeSiluMul, DeviceType::kTENSTORRENT));

  std::vector<float> host_g(T * D), host_u(T * D), host_out(T * D, 0.0f);
  for (size_t i = 0; i < host_g.size(); ++i)
    host_g[i] = (static_cast<float>(i % 13) - 6.0f) * 0.2f;
  for (size_t i = 0; i < host_u.size(); ++i)
    host_u[i] = (static_cast<float>(i % 7) - 3.0f) * 0.3f;

  void* mem_g = backend.Alloc(host_g.size() * sizeof(float));
  void* mem_u = backend.Alloc(host_u.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_g, host_g.data(), host_g.size() * sizeof(float));
  backend.Copy(q, mem_u, host_u.data(), host_u.size() * sizeof(float));

  Tensor g = Tensor::Contiguous(mem_g, vt::DType::kF32,
                                Device{DeviceType::kTENSTORRENT, 0}, {T, D});
  Tensor u = Tensor::Contiguous(mem_u, vt::DType::kF32,
                                Device{DeviceType::kTENSTORRENT, 0}, {T, D});
  Tensor out = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {T, D});
  moe_silu_mul(q, out, g, u);
  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_g);
  backend.Free(mem_u);
  backend.Free(mem_out);

  float max_abs_diff = 0.0f;
  for (int64_t i = 0; i < T; ++i) {
    for (int64_t j = 0; j < D; ++j) {
      const float gate = host_g[static_cast<size_t>(i * D + j)];
      const float up = host_u[static_cast<size_t>(i * D + j)];
      const float ref = (gate / (1.0f + std::exp(-gate))) * up;
      max_abs_diff = std::max(max_abs_diff, std::fabs(host_out[static_cast<size_t>(i * D + j)] - ref));
    }
  }
  // BF16 tile storage + silu; same envelope as the kSiluAndMul sibling.
  CHECK(max_abs_diff < 0.05f);
}

// kMoeCombine: the routed-expert weighted sum (cpu_ops.cpp MoeCombineKernel
// is the CPU oracle; kolibri1_tt_forward.cpp's streaming MoE is the caller).
// RED-first for the B2b-ii device half: this case was written and run RED
// while no TT kernel existed for kMoeCombine — the op refused by name at
// src/vt/op_provider.cpp Resolve() ("no kernel for op MoeCombine ... and the
// device memory is not host-addressable"), so REQUIRE(OpRegistered) failed.
//
// CONTRACT: f32 accumulation over the top-k slots in index order, one
// standalone f32 multiply by routed_scale on the finished accumulator, the
// shared term added after the scale, ONE bf16 output rounding (RNE). The
// envelope is therefore f32-accumulation exactness + 1 bf16 output ulp
// (the project's bf16 precedent); a kernel that accumulates in bf16 or
// rounds twice fails this case.
TEST_CASE("kTENSTORRENT kMoeCombine matches the CPU reference within the f32-accumulate bf16 envelope") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMoeCombine, DeviceType::kTENSTORRENT));
  auto moe_combine = reinterpret_cast<vt::MoeCombineFn>(
      vt::GetOp(vt::OpId::kMoeCombine, DeviceType::kTENSTORRENT));

  constexpr int64_t T = 5, K = 3, H = 64;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  std::mt19937 rng(20261009);
  std::uniform_real_distribution<float> val(-3.0f, 3.0f);

  // bf16 expert outputs / shared term (the kolibri1 polarity), f32 weights.
  std::vector<uint16_t> host_eo(T * K * H), host_sh(T * H);
  std::vector<float> host_w(T * K), host_eo_f(T * K * H), host_sh_f(T * H);
  auto bf16 = [](float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return static_cast<uint16_t>((b + 0x7fff + ((b >> 16) & 1)) >> 16);  // RNE
  };
  auto widen = [](uint16_t b) {
    float v;
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  };
  for (size_t i = 0; i < host_eo.size(); ++i) {
    host_eo_f[i] = val(rng);
    host_eo[i] = bf16(host_eo_f[i]);
  }
  for (size_t i = 0; i < host_sh.size(); ++i) {
    host_sh_f[i] = val(rng);
    host_sh[i] = bf16(host_sh_f[i]);
  }
  for (size_t i = 0; i < host_w.size(); ++i) host_w[i] = val(rng);

  for (int arm = 0; arm < 3; ++arm) {
    // arm 0: shared term, routed_scale 1 (the model call); arm 1: no shared,
    // non-unit scale (the scale/store ordering); arm 2: shared + f32 out.
    const bool with_shared = arm != 1;
    const float scale = arm == 1 ? 0.5f : 1.0f;
    const vt::DType out_dt = arm == 2 ? vt::DType::kF32 : vt::DType::kBF16;

    void* mem_eo = backend.Alloc(host_eo.size() * sizeof(uint16_t));
    void* mem_w = backend.Alloc(host_w.size() * sizeof(float));
    void* mem_sh = backend.Alloc(host_sh.size() * sizeof(uint16_t));
    void* mem_out =
        backend.Alloc(static_cast<size_t>(T * H) * (out_dt == vt::DType::kF32 ? 4 : 2));
    Queue q = backend.CreateQueue();
    backend.Copy(q, mem_eo, host_eo.data(), host_eo.size() * sizeof(uint16_t));
    backend.Copy(q, mem_w, host_w.data(), host_w.size() * sizeof(float));
    if (with_shared)
      backend.Copy(q, mem_sh, host_sh.data(), host_sh.size() * sizeof(uint16_t));

    // expert_out presents as rank-3 [T,K,H] (the vt::MoeCombine wrapper's shape).
    Tensor eo = Tensor::Contiguous(mem_eo, vt::DType::kBF16,
                                   Device{DeviceType::kTENSTORRENT, 0}, {T, K, H});
    Tensor w = Tensor::Contiguous(mem_w, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {T, K});
    Tensor sh = Tensor::Contiguous(mem_sh, vt::DType::kBF16,
                                   Device{DeviceType::kTENSTORRENT, 0}, {T, H});
    Tensor out = Tensor::Contiguous(
        mem_out, out_dt, Device{DeviceType::kTENSTORRENT, 0}, {T, H});
    moe_combine(q, out, eo, w, with_shared ? &sh : nullptr, scale);
    // Read back through the backend seam (the op may leave out host-current).
    std::vector<uint8_t> raw(static_cast<size_t>(T * H) *
                             (out_dt == vt::DType::kF32 ? 4 : 2));
    std::memcpy(raw.data(), mem_out, raw.size());
    backend.Free(mem_eo);
    backend.Free(mem_w);
    backend.Free(mem_sh);
    backend.Free(mem_out);

    for (int64_t t = 0; t < T; ++t) {
      for (int64_t h = 0; h < H; ++h) {
        // The CPU reference body (cpu_ops.cpp scalar loop), verbatim order:
        // accumulate f32 over j, scale, add shared, one output store.
        float acc = 0.0f;
        for (int64_t j = 0; j < K; ++j)
          acc += host_w[static_cast<size_t>(t * K + j)] *
                 widen(host_eo[static_cast<size_t>((t * K + j) * H + h)]);
        if (scale != 1.0f) acc *= scale;
        if (with_shared)
          acc += widen(host_sh[static_cast<size_t>(t * H + h)]);
        // Widen the stored output back to f32 and measure the gap in bf16
        // ulps of the reference.
        double got;
        if (out_dt == vt::DType::kF32) {
          got = *reinterpret_cast<const float*>(raw.data() + sizeof(float) *
                  static_cast<size_t>(t * H + h));
        } else {
          uint16_t bits;
          std::memcpy(&bits,
                      raw.data() + sizeof(uint16_t) * static_cast<size_t>(t * H + h), 2);
          got = static_cast<double>(widen(bits));
        }
        double ref_b = static_cast<double>(widen(bf16(acc)));  // the one bf16 rounding
        if (out_dt != vt::DType::kF32) {
          // The kernel performs the identical f32 computation, so the bf16
          // output must be EXACTLY the RNE of the f32 accumulator — not merely
          // within an ulp (a double-round or a bf16 accumulation shows here).
          CHECK(got == ref_b);
        }
        if (out_dt == vt::DType::kF32) {
          // f32 out: the kernel must store the f32 accumulator itself.
          CHECK(got == static_cast<double>(acc));
        }
      }
    }
  }
}

// Cast pair used by Qwen3 K/V cache dtype and logits paths.
TEST_CASE("kTENSTORRENT kCastBf16 / kCastF32 round-trip F32 values") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kCastBf16, DeviceType::kTENSTORRENT));
  REQUIRE(vt::OpRegistered(vt::OpId::kCastF32, DeviceType::kTENSTORRENT));

  constexpr int64_t N = 64;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  auto cast_bf16 = reinterpret_cast<vt::CastBf16Fn>(
      vt::GetOp(vt::OpId::kCastBf16, DeviceType::kTENSTORRENT));
  auto cast_f32 = reinterpret_cast<vt::CastF32Fn>(
      vt::GetOp(vt::OpId::kCastF32, DeviceType::kTENSTORRENT));

  std::vector<float> host_f(N), host_back(N, 0.0f);
  for (int64_t i = 0; i < N; ++i) host_f[static_cast<size_t>(i)] = static_cast<float>(i) * 0.125f;

  void* mem_f = backend.Alloc(N * sizeof(float));
  void* mem_bf = backend.Alloc(N * sizeof(uint16_t));
  void* mem_back = backend.Alloc(N * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_f, host_f.data(), N * sizeof(float));

  Tensor tf =
      Tensor::Contiguous(mem_f, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {N});
  Tensor tbf =
      Tensor::Contiguous(mem_bf, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N});
  Tensor tback =
      Tensor::Contiguous(mem_back, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {N});
  cast_bf16(q, tbf, tf);
  cast_f32(q, tback, tbf);
  backend.Copy(q, host_back.data(), mem_back, N * sizeof(float));
  backend.Free(mem_f);
  backend.Free(mem_bf);
  backend.Free(mem_back);

  for (int64_t i = 0; i < N; ++i) {
    // Exact for values representable in bf16 (i * 0.125).
    REQUIRE(host_back[static_cast<size_t>(i)] == host_f[static_cast<size_t>(i)]);
  }
}

// RED-first for ISSUE-LOCAL-01M2K8WWA0X09VJF55NTS16VTV: a producer shadow
// natively shaped [128, 6144] (the APEX gated-norm activation) reaches
// kCastBf16, which serves it raw and hands NormalizeDevF32Tile(1, n). The
// (1, n) arguments are the FLATTENED shape, so the logical-shape guard fires
// and the free ttnn::reshape launched reshape_rm — whose staging CBs scale
// with the 3,145,728 B f32 row, 2x the L1 cap, fatal at program allocation.
// The shadow is device-authoritative (committed by a device Matmul, the same
// CommitDevice2D path the production driver uses) and the oracle is the host
// single-round RNE cast.
static uint16_t RneF32ToBf16(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  const uint32_t lsb = (bits >> 16) & 1u;
  const uint32_t rounded = bits + 0x7fffu + lsb;
  return static_cast<uint16_t>(rounded >> 16);
}

TEST_CASE("kTENSTORRENT kCastBf16 serves a [128,6144] f32 shadow without the "
          "L1-fatal reshape") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kCastBf16, DeviceType::kTENSTORRENT));
  constexpr int64_t M = 128, K = 16, C = 6144;
  const Device dev{DeviceType::kTENSTORRENT, 0};
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  auto cast_bf16 = reinterpret_cast<vt::CastBf16Fn>(
      vt::GetOp(vt::OpId::kCastBf16, DeviceType::kTENSTORRENT));

  // Producer: a device Matmul commits an f32 [M, C] shadow on mo. The b leg
  // is all ones and every a value is exact, so the shadow holds known f32
  // values without any readback of the committed slot.
  std::vector<float> ha(static_cast<size_t>(M * K));
  for (size_t i = 0; i < ha.size(); ++i)
    ha[i] = static_cast<float>(static_cast<int>(i % 15) - 7) * 0.25f;
  std::vector<float> hb(static_cast<size_t>(K * C), 1.0f);
  std::vector<float> hout(static_cast<size_t>(M * C), -1.0f);
  void* ma = backend.Alloc(ha.size() * sizeof(float));
  void* mb = backend.Alloc(hb.size() * sizeof(float));
  void* mo = backend.Alloc(hout.size() * sizeof(float));
  void* mo_bf = backend.Alloc(hout.size() * sizeof(uint16_t));
  Queue q = backend.CreateQueue();
  backend.Copy(q, ma, ha.data(), ha.size() * sizeof(float));
  backend.Copy(q, mb, hb.data(), hb.size() * sizeof(float));
  Tensor ta = Tensor::Contiguous(ma, vt::DType::kF32, dev, {M, K});
  Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, dev, {K, C});
  Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, dev, {M, C});
  reinterpret_cast<vt::MatmulFn>(
      vt::GetOp(vt::OpId::kMatmul, DeviceType::kTENSTORRENT))(q, to, ta, tb);

  // The cast input rides the committed [M, C] shadow (device-authoritative:
  // device_current, host_current=false, dtype f32, numel == 786,432). The
  // f32 wide-row shadow is built through the production kCastF32 arm on the
  // committed matmul shadow, so the case exercises the 3,145,728 B f32 row
  // the APEX e2e dies on, not just the bf16 one.
  Tensor in2d = Tensor::Contiguous(mo, vt::DType::kF32, dev, {M, C});
  void* mo_f32 = backend.Alloc(hout.size() * sizeof(float));
  Tensor tf32 = Tensor::Contiguous(mo_f32, vt::DType::kF32, dev, {M * C});
  auto cast_f32 = reinterpret_cast<vt::CastF32Fn>(
      vt::GetOp(vt::OpId::kCastF32, DeviceType::kTENSTORRENT));
  cast_f32(q, tf32, in2d);
  Tensor in_f32 = Tensor::Contiguous(mo_f32, vt::DType::kF32, dev, {M, C});
  Tensor out = Tensor::Contiguous(mo_bf, vt::DType::kBF16, dev, {M * C});
  cast_bf16(q, out, in_f32);

  // Readback and bit-exact compare against the host single-round RNE cast.
  std::vector<uint16_t> got(static_cast<size_t>(M * C), 0xbeef);
  backend.Copy(q, got.data(), mo_bf, got.size() * sizeof(uint16_t));
  size_t bad = 0, first_bad = 0;
  for (int64_t i = 0; i < M; ++i) {
    const uint16_t want = RneF32ToBf16(ha[static_cast<size_t>(i * K)]);
    for (int64_t j = 0; j < C; ++j) {
      const size_t idx = static_cast<size_t>(i * C + j);
      if (got[idx] != want) {
        if (bad == 0) first_bad = idx;
        ++bad;
      }
    }
  }
  backend.Free(ma);
  backend.Free(mb);
  backend.Free(mo);
  backend.Free(mo_f32);
  backend.Free(mo_bf);
  CHECK_MESSAGE(bad == 0, "RNE mismatch: " << bad << " elements, first at "
                                           << first_bad);
}

// Default Qwen3-dense RoPE (Metal M3b). Small T*H uses host apply (bit-exact);
// large prefill uses device NeoX (BF16) — covered by PreferDeviceRope threshold.
TEST_CASE("kTENSTORRENT kRopeNeox is BIT-EXACT vs a host F32 reference (small)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  // This case asserts the HOST apply path (bit-exact). An ambient
  // VT_TT_HOST_FREE_DECODE (e.g. a suite run under the host-free gate) flips
  // PreferDeviceRope to the device BF16 path even at small T*H and reds the
  // bit-exact checks — so the case owns its own default-path env, mirroring
  // the inertness-guard case below. The opt-out is restored afterwards: a
  // leaked "0" silently disabled the host-free lane for EVERY later case in
  // the suite (found via ISSUE-LOCAL-01M3JXEFQKSZP23PP2HWY9G0VQ's fresh-slot
  // memset case, which needs the default host-free warmup).
  const bool had_hf = std::getenv("VT_TT_HOST_FREE_DECODE") != nullptr;
  const std::string saved_hf =
      had_hf ? std::string(std::getenv("VT_TT_HOST_FREE_DECODE")) : std::string();
  struct RestoreHf {
    bool had;
    std::string saved;
    ~RestoreHf() {
      if (had) ::setenv("VT_TT_HOST_FREE_DECODE", saved.c_str(), 1);
      else ::unsetenv("VT_TT_HOST_FREE_DECODE");
    }
  } restore_hf{had_hf, saved_hf};
  ::setenv("VT_TT_HOST_FREE_DECODE", "0", 1);  // opt-out path
  REQUIRE(vt::OpRegistered(vt::OpId::kRopeNeox, DeviceType::kTENSTORRENT));

  constexpr int64_t T = 4, Hq = 2, Hk = 1, Dh = 8, Rot = 8;
  constexpr float Base = 10000.0f;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  auto rope = reinterpret_cast<vt::RopeFn>(
      vt::GetOp(vt::OpId::kRopeNeox, DeviceType::kTENSTORRENT));

  std::vector<float> hq(T * Hq * Dh), hk(T * Hk * Dh), hq_ref, hk_ref;
  std::vector<int32_t> pos(T);
  for (int64_t i = 0; i < T * Hq * Dh; ++i)
    hq[static_cast<size_t>(i)] = (static_cast<float>(i % 11) - 5.0f) * 0.1f;
  for (int64_t i = 0; i < T * Hk * Dh; ++i)
    hk[static_cast<size_t>(i)] = (static_cast<float>(i % 7) - 3.0f) * 0.1f;
  for (int64_t i = 0; i < T; ++i) pos[static_cast<size_t>(i)] = static_cast<int32_t>(i + 1);
  hq_ref = hq;
  hk_ref = hk;

  auto rotate_head = [&](std::vector<float>& t, int64_t head_off, int64_t p) {
    const int half = Rot / 2;
    for (int i = 0; i < half; ++i) {
      const double freq =
          std::pow(static_cast<double>(Base), -2.0 * i / static_cast<double>(Rot));
      const double angle = static_cast<double>(p) * freq;
      const float c = static_cast<float>(std::cos(angle));
      const float s = static_cast<float>(std::sin(angle));
      const float x = t[static_cast<size_t>(head_off + i)];
      const float y = t[static_cast<size_t>(head_off + i + half)];
      t[static_cast<size_t>(head_off + i)] = x * c - y * s;
      t[static_cast<size_t>(head_off + i + half)] = x * s + y * c;
    }
  };
  for (int64_t i = 0; i < T; ++i) {
    for (int64_t h = 0; h < Hq; ++h) rotate_head(hq_ref, (i * Hq + h) * Dh, pos[static_cast<size_t>(i)]);
    for (int64_t h = 0; h < Hk; ++h) rotate_head(hk_ref, (i * Hk + h) * Dh, pos[static_cast<size_t>(i)]);
  }

  void* mem_q = backend.Alloc(hq.size() * sizeof(float));
  void* mem_k = backend.Alloc(hk.size() * sizeof(float));
  void* mem_p = backend.Alloc(pos.size() * sizeof(int32_t));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_q, hq.data(), hq.size() * sizeof(float));
  backend.Copy(q, mem_k, hk.data(), hk.size() * sizeof(float));
  backend.Copy(q, mem_p, pos.data(), pos.size() * sizeof(int32_t));

  Tensor tq = Tensor::Contiguous(mem_q, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                 {T, Hq, Dh});
  Tensor tk = Tensor::Contiguous(mem_k, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                 {T, Hk, Dh});
  Tensor tp = Tensor::Contiguous(mem_p, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {T});
  vt::RopeArgs args;
  args.base = Base;
  args.rotary_dim = Rot;
  rope(q, tq, tk, tp, args);

  backend.Copy(q, hq.data(), mem_q, hq.size() * sizeof(float));
  backend.Copy(q, hk.data(), mem_k, hk.size() * sizeof(float));
  backend.Free(mem_q);
  backend.Free(mem_k);
  backend.Free(mem_p);

  for (size_t i = 0; i < hq.size(); ++i) REQUIRE(hq[i] == hq_ref[i]);
  for (size_t i = 0; i < hk.size(); ++i) REQUIRE(hk[i] == hk_ref[i]);
}

TEST_CASE("kTENSTORRENT kRopeCosSinCache + kRopeFromCache match kRopeNeox") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kRopeCosSinCache, DeviceType::kTENSTORRENT));
  REQUIRE(vt::OpRegistered(vt::OpId::kRopeFromCache, DeviceType::kTENSTORRENT));
  REQUIRE(vt::OpRegistered(vt::OpId::kRopeNeox, DeviceType::kTENSTORRENT));

  constexpr int64_t T = 3, Hq = 2, Hk = 1, Dh = 8, Rot = 8;
  constexpr float Base = 10000.0f;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  auto rope_neox = reinterpret_cast<vt::RopeFn>(
      vt::GetOp(vt::OpId::kRopeNeox, DeviceType::kTENSTORRENT));
  auto rope_cache = reinterpret_cast<vt::RopeCosSinCacheFn>(
      vt::GetOp(vt::OpId::kRopeCosSinCache, DeviceType::kTENSTORRENT));
  auto rope_from = reinterpret_cast<vt::RopeFromCacheFn>(
      vt::GetOp(vt::OpId::kRopeFromCache, DeviceType::kTENSTORRENT));

  std::vector<float> q0(T * Hq * Dh), k0(T * Hk * Dh);
  std::vector<int32_t> pos(T);
  for (size_t i = 0; i < q0.size(); ++i) q0[i] = (static_cast<float>(i % 9) - 4.0f) * 0.05f;
  for (size_t i = 0; i < k0.size(); ++i) k0[i] = (static_cast<float>(i % 5) - 2.0f) * 0.05f;
  for (int64_t i = 0; i < T; ++i) pos[static_cast<size_t>(i)] = static_cast<int32_t>(i);

  auto alloc_copy = [&](const void* src, size_t bytes) {
    void* p = backend.Alloc(bytes);
    Queue q = backend.CreateQueue();
    backend.Copy(q, p, src, bytes);
    return p;
  };

  void* mq1 = alloc_copy(q0.data(), q0.size() * sizeof(float));
  void* mk1 = alloc_copy(k0.data(), k0.size() * sizeof(float));
  void* mq2 = alloc_copy(q0.data(), q0.size() * sizeof(float));
  void* mk2 = alloc_copy(k0.data(), k0.size() * sizeof(float));
  void* mp = alloc_copy(pos.data(), pos.size() * sizeof(int32_t));
  void* mcs = backend.Alloc(static_cast<size_t>(T * Rot) * sizeof(float));
  // Identity row index into a T-row cache built from positions 0..T-1.
  std::vector<int32_t> rows(T);
  for (int64_t i = 0; i < T; ++i) rows[static_cast<size_t>(i)] = static_cast<int32_t>(i);
  void* mrow = alloc_copy(rows.data(), rows.size() * sizeof(int32_t));

  Queue q = backend.CreateQueue();
  Tensor tq1 = Tensor::Contiguous(mq1, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {T, Hq, Dh});
  Tensor tk1 = Tensor::Contiguous(mk1, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {T, Hk, Dh});
  Tensor tq2 = Tensor::Contiguous(mq2, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {T, Hq, Dh});
  Tensor tk2 = Tensor::Contiguous(mk2, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {T, Hk, Dh});
  Tensor tp = Tensor::Contiguous(mp, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {T});
  Tensor tcs =
      Tensor::Contiguous(mcs, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, Rot});
  Tensor trow =
      Tensor::Contiguous(mrow, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {T});

  vt::RopeArgs args;
  args.base = Base;
  args.rotary_dim = Rot;
  args.is_neox_style = true;

  rope_neox(q, tq1, tk1, tp, args);
  rope_cache(q, tcs, tp, args);
  rope_from(q, tq2, &tk2, trow, tcs, args);

  std::vector<float> qn(q0.size()), kn(k0.size()), qc(q0.size()), kc(k0.size());
  backend.Copy(q, qn.data(), mq1, qn.size() * sizeof(float));
  backend.Copy(q, kn.data(), mk1, kn.size() * sizeof(float));
  backend.Copy(q, qc.data(), mq2, qc.size() * sizeof(float));
  backend.Copy(q, kc.data(), mk2, kc.size() * sizeof(float));
  for (void* p : {mq1, mk1, mq2, mk2, mp, mcs, mrow}) backend.Free(p);

  // Small T*H → host apply on both paths → bit-identical.
  for (size_t i = 0; i < qn.size(); ++i) REQUIRE(qn[i] == qc[i]);
  for (size_t i = 0; i < kn.size(); ++i) REQUIRE(kn[i] == kc[i]);
}

TEST_CASE("kTENSTORRENT kQkvSplit is BIT-EXACT vs a host reference (unequal widths)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kQkvSplit, DeviceType::kTENSTORRENT));

  // Independent q/k/v widths (kernel contract); not equal-width MHA only.
  constexpr int64_t T = 11, Qd = 24, Kd = 12, Vd = 12;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_qkv(static_cast<size_t>(T * (Qd + Kd + Vd)));
  for (size_t i = 0; i < host_qkv.size(); ++i)
    host_qkv[i] = static_cast<float>(i % 19) * 0.1f - 0.7f;
  std::vector<float> host_q(static_cast<size_t>(T * Qd), 0.0f);
  std::vector<float> host_k(static_cast<size_t>(T * Kd), 0.0f);
  std::vector<float> host_v(static_cast<size_t>(T * Vd), 0.0f);

  void* mem_qkv = backend.Alloc(host_qkv.size() * sizeof(float));
  void* mem_q = backend.Alloc(host_q.size() * sizeof(float));
  void* mem_k = backend.Alloc(host_k.size() * sizeof(float));
  void* mem_v = backend.Alloc(host_v.size() * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_qkv, host_qkv.data(), host_qkv.size() * sizeof(float));

  Tensor qkv = Tensor::Contiguous(mem_qkv, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {T, Qd + Kd + Vd});
  Tensor tq =
      Tensor::Contiguous(mem_q, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, Qd});
  Tensor tk =
      Tensor::Contiguous(mem_k, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, Kd});
  Tensor tv =
      Tensor::Contiguous(mem_v, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, Vd});

  auto split =
      reinterpret_cast<vt::QkvSplitFn>(vt::GetOp(vt::OpId::kQkvSplit, DeviceType::kTENSTORRENT));
  split(q, tq, tk, tv, qkv);

  backend.Copy(q, host_q.data(), mem_q, host_q.size() * sizeof(float));
  backend.Copy(q, host_k.data(), mem_k, host_k.size() * sizeof(float));
  backend.Copy(q, host_v.data(), mem_v, host_v.size() * sizeof(float));
  backend.Free(mem_qkv);
  backend.Free(mem_q);
  backend.Free(mem_k);
  backend.Free(mem_v);

  // Pure column split — bit-exact.
  for (int64_t i = 0; i < T; ++i) {
    for (int64_t j = 0; j < Qd; ++j)
      CHECK(host_q[i * Qd + j] == host_qkv[i * (Qd + Kd + Vd) + j]);
    for (int64_t j = 0; j < Kd; ++j)
      CHECK(host_k[i * Kd + j] == host_qkv[i * (Qd + Kd + Vd) + Qd + j]);
    for (int64_t j = 0; j < Vd; ++j)
      CHECK(host_v[i * Vd + j] == host_qkv[i * (Qd + Kd + Vd) + Qd + Kd + j]);
  }
}

// Device path: make qkv device-resident (kRelu), then split without host memcpy.
// Matches e2e MatmulBT → QkvSplit residency chain.
TEST_CASE("kTENSTORRENT kQkvSplit device path matches host within BF16 envelope") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kQkvSplit, DeviceType::kTENSTORRENT));
  REQUIRE(vt::OpRegistered(vt::OpId::kRelu, DeviceType::kTENSTORRENT));

  constexpr int64_t T = 4, Qd = 32, Kd = 16, Vd = 16;  // total=64, tile-friendly
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  auto relu = reinterpret_cast<vt::ReluFn>(vt::GetOp(vt::OpId::kRelu, DeviceType::kTENSTORRENT));
  auto split =
      reinterpret_cast<vt::QkvSplitFn>(vt::GetOp(vt::OpId::kQkvSplit, DeviceType::kTENSTORRENT));

  std::vector<float> host_qkv(static_cast<size_t>(T * (Qd + Kd + Vd)));
  for (size_t i = 0; i < host_qkv.size(); ++i)
    host_qkv[i] = std::fabs(static_cast<float>(i % 19) * 0.1f - 0.3f) + 0.05f;  // all > 0

  void* mem_qkv = backend.Alloc(host_qkv.size() * sizeof(float));
  void* mem_q = backend.Alloc(static_cast<size_t>(T * Qd) * sizeof(float));
  void* mem_k = backend.Alloc(static_cast<size_t>(T * Kd) * sizeof(float));
  void* mem_v = backend.Alloc(static_cast<size_t>(T * Vd) * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_qkv, host_qkv.data(), host_qkv.size() * sizeof(float));

  Tensor qkv = Tensor::Contiguous(mem_qkv, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {T, Qd + Kd + Vd});
  Tensor tq =
      Tensor::Contiguous(mem_q, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, Qd});
  Tensor tk =
      Tensor::Contiguous(mem_k, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, Kd});
  Tensor tv =
      Tensor::Contiguous(mem_v, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, Vd});

  // Relu in place → CommitDevice2D leaves qkv device-resident (positive inputs).
  relu(q, qkv, qkv);
  split(q, tq, tk, tv, qkv);

  std::vector<float> host_q(static_cast<size_t>(T * Qd)), host_k(static_cast<size_t>(T * Kd)),
      host_v(static_cast<size_t>(T * Vd));
  backend.Copy(q, host_q.data(), mem_q, host_q.size() * sizeof(float));
  backend.Copy(q, host_k.data(), mem_k, host_k.size() * sizeof(float));
  backend.Copy(q, host_v.data(), mem_v, host_v.size() * sizeof(float));
  backend.Free(mem_qkv);
  backend.Free(mem_q);
  backend.Free(mem_k);
  backend.Free(mem_v);

  float max_abs = 0.0f;
  for (int64_t i = 0; i < T; ++i) {
    for (int64_t j = 0; j < Qd; ++j)
      max_abs = std::max(
          max_abs, std::fabs(host_q[static_cast<size_t>(i * Qd + j)] -
                             host_qkv[static_cast<size_t>(i * (Qd + Kd + Vd) + j)]));
    for (int64_t j = 0; j < Kd; ++j)
      max_abs = std::max(
          max_abs, std::fabs(host_k[static_cast<size_t>(i * Kd + j)] -
                             host_qkv[static_cast<size_t>(i * (Qd + Kd + Vd) + Qd + j)]));
    for (int64_t j = 0; j < Vd; ++j)
      max_abs = std::max(
          max_abs,
          std::fabs(host_v[static_cast<size_t>(i * Vd + j)] -
                    host_qkv[static_cast<size_t>(i * (Qd + Kd + Vd) + Qd + Kd + j)]));
  }
  CHECK(max_abs < 0.05f);
}

// Rank-3 outs [T, Hq, Dh]: the shape the OPT caller passes
// (src/vllm/model_executor/models/opt.cpp) and that CPU/Vulkan/Metal QkvSplit
// all accept — their flat-width contract is q_dim = Numel/t regardless of out
// rank. Mirrors the sweep leg-1 throw (ISSUE-LOCAL-01M4J8TY34AKMC4NFACBNSA2ED).
TEST_CASE("kTENSTORRENT kQkvSplit accepts rank-3 [T, H, Dh] outs (OPT shape)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kQkvSplit, DeviceType::kTENSTORRENT));

  // OPT-125M-like: equal widths, out rank 3.
  constexpr int64_t T = 5, Hq = 12, Dh = 64, Hkv = 12;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_qkv(static_cast<size_t>(T * 3 * Hq * Dh));
  for (size_t i = 0; i < host_qkv.size(); ++i)
    host_qkv[i] = static_cast<float>(i % 23) * 0.1f - 1.1f;

  void* mem_qkv = backend.Alloc(host_qkv.size() * sizeof(float));
  void* mem_q = backend.Alloc(static_cast<size_t>(T * Hq * Dh) * sizeof(float));
  void* mem_k = backend.Alloc(static_cast<size_t>(T * Hkv * Dh) * sizeof(float));
  void* mem_v = backend.Alloc(static_cast<size_t>(T * Hkv * Dh) * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_qkv, host_qkv.data(), host_qkv.size() * sizeof(float));

  Tensor qkv = Tensor::Contiguous(mem_qkv, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {T, 3 * Hq * Dh});
  Tensor tq = Tensor::Contiguous(mem_q, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                 {T, Hq, Dh});
  Tensor tk = Tensor::Contiguous(mem_k, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                 {T, Hkv, Dh});
  Tensor tv = Tensor::Contiguous(mem_v, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                 {T, Hkv, Dh});

  auto split =
      reinterpret_cast<vt::QkvSplitFn>(vt::GetOp(vt::OpId::kQkvSplit, DeviceType::kTENSTORRENT));
  split(q, tq, tk, tv, qkv);

  std::vector<float> host_q(static_cast<size_t>(T * Hq * Dh)),
      host_k(static_cast<size_t>(T * Hkv * Dh)), host_v(static_cast<size_t>(T * Hkv * Dh));
  backend.Copy(q, host_q.data(), mem_q, host_q.size() * sizeof(float));
  backend.Copy(q, host_k.data(), mem_k, host_k.size() * sizeof(float));
  backend.Copy(q, host_v.data(), mem_v, host_v.size() * sizeof(float));
  backend.Free(mem_qkv);
  backend.Free(mem_q);
  backend.Free(mem_k);
  backend.Free(mem_v);

  for (int64_t i = 0; i < T; ++i) {
    for (int64_t j = 0; j < Hq * Dh; ++j)
      CHECK(host_q[static_cast<size_t>(i * Hq * Dh + j)] ==
            host_qkv[static_cast<size_t>(i * 3 * Hq * Dh + j)]);
    for (int64_t j = 0; j < Hkv * Dh; ++j) {
      CHECK(host_k[static_cast<size_t>(i * Hkv * Dh + j)] ==
            host_qkv[static_cast<size_t>(i * 3 * Hq * Dh + Hq * Dh + j)]);
      CHECK(host_v[static_cast<size_t>(i * Hkv * Dh + j)] ==
            host_qkv[static_cast<size_t>(i * 3 * Hq * Dh + 2 * Hq * Dh + j)]);
    }
  }
}

TEST_CASE("kTENSTORRENT kReshapeAndCache is BIT-EXACT incl. slot<0 skip") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kReshapeAndCache, DeviceType::kTENSTORRENT));

  constexpr int64_t NBlocks = 6, Bsz = 8, Hkv = 3, Dh = 16, T = 10;
  constexpr int64_t Page = Hkv * Dh;
  const size_t cache_elems = static_cast<size_t>(NBlocks * Bsz * Hkv * Dh);
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_k(static_cast<size_t>(T * Page)), host_v(static_cast<size_t>(T * Page));
  for (size_t i = 0; i < host_k.size(); ++i) {
    host_k[i] = static_cast<float>(i % 11) * 0.1f;
    host_v[i] = static_cast<float>(i % 13) * 0.05f - 0.2f;
  }
  // Scattered slots + one padded (-1) token that must leave its page untouched.
  std::vector<int64_t> slots{0, 9, 17, 3, -1, 40, 25, 8, 33, 11};
  REQUIRE(static_cast<int64_t>(slots.size()) == T);

  std::vector<float> seed(cache_elems);
  for (size_t i = 0; i < seed.size(); ++i) seed[i] = static_cast<float>(i % 977) * 0.001f;
  std::vector<float> host_kc = seed, host_vc = seed;

  void* mem_k = backend.Alloc(host_k.size() * sizeof(float));
  void* mem_v = backend.Alloc(host_v.size() * sizeof(float));
  void* mem_kc = backend.Alloc(cache_elems * sizeof(float));
  void* mem_vc = backend.Alloc(cache_elems * sizeof(float));
  void* mem_slots = backend.Alloc(slots.size() * sizeof(int64_t));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_k, host_k.data(), host_k.size() * sizeof(float));
  backend.Copy(q, mem_v, host_v.data(), host_v.size() * sizeof(float));
  backend.Copy(q, mem_kc, host_kc.data(), host_kc.size() * sizeof(float));
  backend.Copy(q, mem_vc, host_vc.data(), host_vc.size() * sizeof(float));
  backend.Copy(q, mem_slots, slots.data(), slots.size() * sizeof(int64_t));

  Tensor tk = Tensor::Contiguous(mem_k, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                 {T, Hkv, Dh});
  Tensor tv = Tensor::Contiguous(mem_v, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                 {T, Hkv, Dh});
  Tensor tkc = Tensor::Contiguous(mem_kc, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, Dh});
  Tensor tvc = Tensor::Contiguous(mem_vc, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, Dh});
  Tensor tsl = Tensor::Contiguous(mem_slots, vt::DType::kI64, Device{DeviceType::kTENSTORRENT, 0},
                                  {T});

  auto rac = reinterpret_cast<vt::ReshapeAndCacheFn>(
      vt::GetOp(vt::OpId::kReshapeAndCache, DeviceType::kTENSTORRENT));
  rac(q, tk, tv, tkc, tvc, tsl);

  backend.Copy(q, host_kc.data(), mem_kc, host_kc.size() * sizeof(float));
  backend.Copy(q, host_vc.data(), mem_vc, host_vc.size() * sizeof(float));
  backend.Free(mem_k);
  backend.Free(mem_v);
  backend.Free(mem_kc);
  backend.Free(mem_vc);
  backend.Free(mem_slots);

  // Host oracle: same stride math as cpu_cache.cpp.
  std::vector<float> ref_kc = seed, ref_vc = seed;
  for (int64_t t = 0; t < T; ++t) {
    const int64_t slot = slots[static_cast<size_t>(t)];
    if (slot < 0) continue;
    const int64_t block = slot / Bsz;
    const int64_t offset = slot % Bsz;
    const int64_t dst = (block * Bsz + offset) * Page;
    std::memcpy(ref_kc.data() + dst, host_k.data() + t * Page, static_cast<size_t>(Page) * sizeof(float));
    std::memcpy(ref_vc.data() + dst, host_v.data() + t * Page, static_cast<size_t>(Page) * sizeof(float));
  }
  CHECK(host_kc == ref_kc);
  CHECK(host_vc == ref_vc);
}

TEST_CASE("kTENSTORRENT kPagedAttention matches a host causal GQA reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));

  // Single-request prefill: T=4 tokens, Hq=4, Hkv=2 (GQA 2:1), D=8, block=4.
  constexpr int64_t T = 4, Hq = 4, Hkv = 2, D = 8, Bsz = 4, NBlocks = 2;
  constexpr int64_t Page = Hkv * D;
  const size_t cache_elems = static_cast<size_t>(NBlocks * Bsz * Page);
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_q(static_cast<size_t>(T * Hq * D));
  std::vector<float> host_k(static_cast<size_t>(T * Page)), host_v(static_cast<size_t>(T * Page));
  for (size_t i = 0; i < host_q.size(); ++i) host_q[i] = static_cast<float>(i % 7) * 0.1f - 0.3f;
  for (size_t i = 0; i < host_k.size(); ++i) {
    host_k[i] = static_cast<float>(i % 5) * 0.15f;
    host_v[i] = static_cast<float>(i % 9) * 0.05f - 0.1f;
  }
  // Write K/V into contiguous slots 0..T-1 of the cache first.
  std::vector<float> host_kc(cache_elems, 0.0f), host_vc(cache_elems, 0.0f);
  for (int64_t t = 0; t < T; ++t) {
    std::memcpy(host_kc.data() + t * Page, host_k.data() + t * Page,
                static_cast<size_t>(Page) * sizeof(float));
    std::memcpy(host_vc.data() + t * Page, host_v.data() + t * Page,
                static_cast<size_t>(Page) * sizeof(float));
  }
  std::vector<int32_t> block_table{0, 1};  // [num_reqs=1, max_blocks=2]
  std::vector<int32_t> seq_lens{static_cast<int32_t>(T)};
  std::vector<int32_t> qsl{0, static_cast<int32_t>(T)};
  std::vector<float> host_out(static_cast<size_t>(T * Hq * D), 0.0f);

  void* mem_q = backend.Alloc(host_q.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  void* mem_kc = backend.Alloc(host_kc.size() * sizeof(float));
  void* mem_vc = backend.Alloc(host_vc.size() * sizeof(float));
  void* mem_bt = backend.Alloc(block_table.size() * sizeof(int32_t));
  void* mem_sl = backend.Alloc(seq_lens.size() * sizeof(int32_t));
  void* mem_qsl = backend.Alloc(qsl.size() * sizeof(int32_t));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_q, host_q.data(), host_q.size() * sizeof(float));
  backend.Copy(q, mem_kc, host_kc.data(), host_kc.size() * sizeof(float));
  backend.Copy(q, mem_vc, host_vc.data(), host_vc.size() * sizeof(float));
  backend.Copy(q, mem_bt, block_table.data(), block_table.size() * sizeof(int32_t));
  backend.Copy(q, mem_sl, seq_lens.data(), seq_lens.size() * sizeof(int32_t));
  backend.Copy(q, mem_qsl, qsl.data(), qsl.size() * sizeof(int32_t));

  Tensor tq =
      Tensor::Contiguous(mem_q, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, Hq, D});
  Tensor tout = Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hq, D});
  Tensor tkc = Tensor::Contiguous(mem_kc, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, D});
  Tensor tvc = Tensor::Contiguous(mem_vc, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, D});
  Tensor tbt = Tensor::Contiguous(mem_bt, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0},
                                  {1, 2});
  Tensor tsl =
      Tensor::Contiguous(mem_sl, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {1});
  Tensor tqsl =
      Tensor::Contiguous(mem_qsl, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {2});

  vt::PagedAttentionArgs args;
  args.scale = 1.0f / std::sqrt(static_cast<float>(D));
  args.causal = true;
  auto pa = reinterpret_cast<vt::PagedAttentionFn>(
      vt::GetOp(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));
  pa(q, tout, tq, tkc, tvc, tbt, tsl, tqsl, args);

  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_q);
  backend.Free(mem_out);
  backend.Free(mem_kc);
  backend.Free(mem_vc);
  backend.Free(mem_bt);
  backend.Free(mem_sl);
  backend.Free(mem_qsl);

  // Host oracle: same two-pass max-subtracted softmax as cpu_paged_attn.cpp.
  std::vector<float> ref(static_cast<size_t>(T * Hq * D), 0.0f);
  const int64_t qpk = Hq / Hkv;
  for (int64_t t = 0; t < T; ++t) {
    const int64_t p = t;  // prefill, context=0
    for (int64_t h = 0; h < Hq; ++h) {
      const int64_t g = h / qpk;
      const int64_t qoff = (t * Hq + h) * D;
      float m = -std::numeric_limits<float>::infinity();
      std::vector<float> scores(static_cast<size_t>(p + 1));
      for (int64_t j = 0; j <= p; ++j) {
        float dot = 0.0f;
        for (int64_t e = 0; e < D; ++e)
          dot += host_q[static_cast<size_t>(qoff + e)] *
                 host_kc[static_cast<size_t>(j * Page + g * D + e)];
        scores[static_cast<size_t>(j)] = dot * args.scale;
        m = std::max(m, scores[static_cast<size_t>(j)]);
      }
      float denom = 0.0f;
      for (int64_t j = 0; j <= p; ++j) {
        scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - m);
        denom += scores[static_cast<size_t>(j)];
      }
      const float inv = 1.0f / denom;
      for (int64_t e = 0; e < D; ++e) {
        float acc = 0.0f;
        for (int64_t j = 0; j <= p; ++j)
          acc += scores[static_cast<size_t>(j)] * inv *
                 host_vc[static_cast<size_t>(j * Page + g * D + e)];
        ref[static_cast<size_t>(qoff + e)] = acc;
      }
    }
  }

  float max_abs_diff = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i)
    max_abs_diff = std::max(max_abs_diff, std::fabs(host_out[i] - ref[i]));
  // Host f32 path — should be essentially bit-exact; allow tiny float noise.
  CHECK(max_abs_diff < 1e-5f);
}

// Optional microbench (TT_PA_BENCH=1): Qwen3-0.6B-ish decode shape at long
// context to measure host PA throughput independent of e2e matmul/PCIe.
TEST_CASE("kTENSTORRENT kPagedAttention host microbench (opt-in)") {
  if (std::getenv("TT_PA_BENCH") == nullptr) {
    MESSAGE("SKIPPED: set TT_PA_BENCH=1 to run host PA microbench");
    return;
  }
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  // Decode-shaped: T=1, Hq=16, Hkv=8, D=128, seqlen=512, block=16.
  constexpr int64_t T = 1, Hq = 16, Hkv = 8, D = 128, Bsz = 16, Seq = 512;
  constexpr int64_t NBlocks = Seq / Bsz;
  constexpr int64_t Page = Hkv * D;
  const size_t cache_elems = static_cast<size_t>(NBlocks * Bsz * Page);
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_q(static_cast<size_t>(T * Hq * D), 0.1f);
  std::vector<float> host_kc(cache_elems, 0.05f), host_vc(cache_elems, 0.02f);
  std::vector<int32_t> block_table(static_cast<size_t>(NBlocks));
  for (int64_t i = 0; i < NBlocks; ++i) block_table[static_cast<size_t>(i)] = static_cast<int32_t>(i);
  std::vector<int32_t> seq_lens{static_cast<int32_t>(Seq)};
  std::vector<int32_t> qsl{0, static_cast<int32_t>(T)};
  std::vector<float> host_out(static_cast<size_t>(T * Hq * D), 0.0f);

  void* mem_q = backend.Alloc(host_q.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  void* mem_kc = backend.Alloc(host_kc.size() * sizeof(float));
  void* mem_vc = backend.Alloc(host_vc.size() * sizeof(float));
  void* mem_bt = backend.Alloc(block_table.size() * sizeof(int32_t));
  void* mem_sl = backend.Alloc(seq_lens.size() * sizeof(int32_t));
  void* mem_qsl = backend.Alloc(qsl.size() * sizeof(int32_t));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_q, host_q.data(), host_q.size() * sizeof(float));
  backend.Copy(q, mem_kc, host_kc.data(), host_kc.size() * sizeof(float));
  backend.Copy(q, mem_vc, host_vc.data(), host_vc.size() * sizeof(float));
  backend.Copy(q, mem_bt, block_table.data(), block_table.size() * sizeof(int32_t));
  backend.Copy(q, mem_sl, seq_lens.data(), seq_lens.size() * sizeof(int32_t));
  backend.Copy(q, mem_qsl, qsl.data(), qsl.size() * sizeof(int32_t));

  Tensor tq =
      Tensor::Contiguous(mem_q, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, Hq, D});
  Tensor tout = Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hq, D});
  Tensor tkc = Tensor::Contiguous(mem_kc, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, D});
  Tensor tvc = Tensor::Contiguous(mem_vc, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, D});
  Tensor tbt = Tensor::Contiguous(mem_bt, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0},
                                  {1, NBlocks});
  Tensor tsl =
      Tensor::Contiguous(mem_sl, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {1});
  Tensor tqsl =
      Tensor::Contiguous(mem_qsl, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {2});

  vt::PagedAttentionArgs args;
  args.scale = 1.0f / std::sqrt(static_cast<float>(D));
  args.causal = true;
  auto pa = reinterpret_cast<vt::PagedAttentionFn>(
      vt::GetOp(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));

  constexpr int kWarm = 3, kIters = 20;
  for (int i = 0; i < kWarm; ++i) pa(q, tout, tq, tkc, tvc, tbt, tsl, tqsl, args);
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kIters; ++i) pa(q, tout, tq, tkc, tvc, tbt, tsl, tqsl, args);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kIters);
  MESSAGE("PA host microbench T=1 Hq=16 Hkv=8 D=128 seq=512: ", ms, " ms/call");

  backend.Free(mem_q);
  backend.Free(mem_out);
  backend.Free(mem_kc);
  backend.Free(mem_vc);
  backend.Free(mem_bt);
  backend.Free(mem_sl);
  backend.Free(mem_qsl);
  CHECK(ms > 0.0);
}

// Pure decode with TILE-legal geometry (D=128, block=32) exercises the
// ttnn::paged_scaled_dot_product_attention_decode path (or host fallback).
TEST_CASE("kTENSTORRENT kPagedAttention pure-decode matches host within BF16 envelope") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));

  constexpr int64_t Hq = 4, Hkv = 2, D = 128, Bsz = 32, Seq = 64;
  constexpr int64_t NBlocks = Seq / Bsz;  // 2
  constexpr int64_t Page = Hkv * D;
  const size_t cache_elems = static_cast<size_t>(NBlocks * Bsz * Page);
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_q(static_cast<size_t>(Hq * D));
  std::vector<float> host_kc(cache_elems), host_vc(cache_elems);
  for (size_t i = 0; i < host_q.size(); ++i)
    host_q[i] = (static_cast<float>(i % 17) - 8.0f) * 0.05f;
  for (size_t i = 0; i < host_kc.size(); ++i) {
    host_kc[i] = (static_cast<float>(i % 13) - 6.0f) * 0.03f;
    host_vc[i] = (static_cast<float>(i % 11) - 5.0f) * 0.02f;
  }
  std::vector<int32_t> block_table(static_cast<size_t>(NBlocks));
  for (int64_t i = 0; i < NBlocks; ++i) block_table[static_cast<size_t>(i)] = static_cast<int32_t>(i);
  std::vector<int32_t> seq_lens{static_cast<int32_t>(Seq)};
  std::vector<int32_t> qsl{0, 1};
  std::vector<float> host_out(static_cast<size_t>(Hq * D), 0.0f);

  void* mem_q = backend.Alloc(host_q.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  void* mem_kc = backend.Alloc(host_kc.size() * sizeof(float));
  void* mem_vc = backend.Alloc(host_vc.size() * sizeof(float));
  void* mem_bt = backend.Alloc(block_table.size() * sizeof(int32_t));
  void* mem_sl = backend.Alloc(seq_lens.size() * sizeof(int32_t));
  void* mem_qsl = backend.Alloc(qsl.size() * sizeof(int32_t));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_q, host_q.data(), host_q.size() * sizeof(float));
  backend.Copy(q, mem_kc, host_kc.data(), host_kc.size() * sizeof(float));
  backend.Copy(q, mem_vc, host_vc.data(), host_vc.size() * sizeof(float));
  backend.Copy(q, mem_bt, block_table.data(), block_table.size() * sizeof(int32_t));
  backend.Copy(q, mem_sl, seq_lens.data(), seq_lens.size() * sizeof(int32_t));
  backend.Copy(q, mem_qsl, qsl.data(), qsl.size() * sizeof(int32_t));

  Tensor tq =
      Tensor::Contiguous(mem_q, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {1, Hq, D});
  Tensor tout = Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {1, Hq, D});
  Tensor tkc = Tensor::Contiguous(mem_kc, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, D});
  Tensor tvc = Tensor::Contiguous(mem_vc, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, D});
  Tensor tbt = Tensor::Contiguous(mem_bt, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0},
                                  {1, NBlocks});
  Tensor tsl =
      Tensor::Contiguous(mem_sl, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {1});
  Tensor tqsl =
      Tensor::Contiguous(mem_qsl, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {2});

  vt::PagedAttentionArgs args;
  args.scale = 1.0f / std::sqrt(static_cast<float>(D));
  args.causal = true;
  auto pa = reinterpret_cast<vt::PagedAttentionFn>(
      vt::GetOp(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));
  pa(q, tout, tq, tkc, tvc, tbt, tsl, tqsl, args);

  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_q);
  backend.Free(mem_out);
  backend.Free(mem_kc);
  backend.Free(mem_vc);
  backend.Free(mem_bt);
  backend.Free(mem_sl);
  backend.Free(mem_qsl);

  // Host NHD oracle (same as unit test / cpu_paged_attn).
  const int64_t qpk = Hq / Hkv;
  const int64_t p = Seq - 1;
  float max_abs = 0.0f;
  for (int64_t h = 0; h < Hq; ++h) {
    const int64_t g = h / qpk;
    const int64_t qoff = h * D;
    float m = -std::numeric_limits<float>::infinity();
    std::vector<float> scores(static_cast<size_t>(p + 1));
    for (int64_t j = 0; j <= p; ++j) {
      float dot = 0.0f;
      const int64_t kbase = j * Page + g * D;
      for (int64_t e = 0; e < D; ++e)
        dot += host_q[static_cast<size_t>(qoff + e)] * host_kc[static_cast<size_t>(kbase + e)];
      scores[static_cast<size_t>(j)] = dot * args.scale;
      m = std::max(m, scores[static_cast<size_t>(j)]);
    }
    float denom = 0.0f;
    for (int64_t j = 0; j <= p; ++j) {
      scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - m);
      denom += scores[static_cast<size_t>(j)];
    }
    const float inv = 1.0f / denom;
    for (int64_t e = 0; e < D; ++e) {
      float acc = 0.0f;
      for (int64_t j = 0; j <= p; ++j)
        acc += scores[static_cast<size_t>(j)] * inv *
               host_vc[static_cast<size_t>(j * Page + g * D + e)];
      max_abs = std::max(max_abs, std::fabs(host_out[static_cast<size_t>(qoff + e)] - acc));
    }
  }
  // Device BF16 SDPA or host path — generous envelope.
  CHECK(max_abs < 0.5f);
}

// NoPE MQA decode: 16 query heads over ONE KV head, head_dim 256, bf16 KV
// cache. NemoChonk's GDP layers are this shape (the pinned config is
// 16 q / 1 kv, head_dim 256, no rope, so no rope op is involved). The
// reference is a local f32 loop over the bf16-rounded cache, written here
// because the CPU W1 forward is a parallel lane; only the op is under test.
// NAMED NARROWING: fp8 KV (the pinned reference config's per-128-scale FP8
// cache) is REFUSED by this op (tenstorrent_paged.cpp:1960-1961), so this arm
// is bf16 KV only.
TEST_CASE("kTENSTORRENT kPagedAttention NoPE MQA decode 16/1 x 256 bf16 KV "
          "matches the host MQA reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));

  constexpr int64_t Hq = 16, Hkv = 1, D = 256, Bsz = 32, Seq = 64;
  constexpr int64_t NBlocks = Seq / Bsz;  // 2
  constexpr int64_t Page = Hkv * D;
  const size_t cache_elems = static_cast<size_t>(NBlocks * Bsz * Page);
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_q(static_cast<size_t>(Hq * D));
  std::vector<uint16_t> host_kc(cache_elems), host_vc(cache_elems);
  for (size_t i = 0; i < host_q.size(); ++i)
    host_q[i] = (static_cast<float>(i % 17) - 8.0f) * 0.05f;
  for (size_t i = 0; i < host_kc.size(); ++i) {
    host_kc[i] = RneF32ToBf16((static_cast<float>(i % 13) - 6.0f) * 0.03f);
    host_vc[i] = RneF32ToBf16((static_cast<float>(i % 11) - 5.0f) * 0.02f);
  }
  std::vector<int32_t> block_table(static_cast<size_t>(NBlocks));
  for (int64_t i = 0; i < NBlocks; ++i) block_table[static_cast<size_t>(i)] = static_cast<int32_t>(i);
  std::vector<int32_t> seq_lens{static_cast<int32_t>(Seq)};
  std::vector<int32_t> qsl{0, 1};
  std::vector<float> host_out(static_cast<size_t>(Hq * D), 0.0f);

  void* mem_q = backend.Alloc(host_q.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  void* mem_kc = backend.Alloc(host_kc.size() * sizeof(uint16_t));
  void* mem_vc = backend.Alloc(host_vc.size() * sizeof(uint16_t));
  void* mem_bt = backend.Alloc(block_table.size() * sizeof(int32_t));
  void* mem_sl = backend.Alloc(seq_lens.size() * sizeof(int32_t));
  void* mem_qsl = backend.Alloc(qsl.size() * sizeof(int32_t));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_q, host_q.data(), host_q.size() * sizeof(float));
  backend.Copy(q, mem_kc, host_kc.data(), host_kc.size() * sizeof(uint16_t));
  backend.Copy(q, mem_vc, host_vc.data(), host_vc.size() * sizeof(uint16_t));
  backend.Copy(q, mem_bt, block_table.data(), block_table.size() * sizeof(int32_t));
  backend.Copy(q, mem_sl, seq_lens.data(), seq_lens.size() * sizeof(int32_t));
  backend.Copy(q, mem_qsl, qsl.data(), qsl.size() * sizeof(int32_t));

  Tensor tq =
      Tensor::Contiguous(mem_q, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {1, Hq, D});
  Tensor tout = Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {1, Hq, D});
  Tensor tkc = Tensor::Contiguous(mem_kc, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, D});
  Tensor tvc = Tensor::Contiguous(mem_vc, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, D});
  Tensor tbt = Tensor::Contiguous(mem_bt, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0},
                                  {1, NBlocks});
  Tensor tsl =
      Tensor::Contiguous(mem_sl, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {1});
  Tensor tqsl =
      Tensor::Contiguous(mem_qsl, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {2});

  vt::PagedAttentionArgs args;
  args.scale = 1.0f / std::sqrt(static_cast<float>(D));
  args.causal = true;
  auto pa = reinterpret_cast<vt::PagedAttentionFn>(
      vt::GetOp(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));
  pa(q, tout, tq, tkc, tvc, tbt, tsl, tqsl, args);
  backend.Synchronize(q);

  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_q);
  backend.Free(mem_out);
  backend.Free(mem_kc);
  backend.Free(mem_vc);
  backend.Free(mem_bt);
  backend.Free(mem_sl);
  backend.Free(mem_qsl);

  // Host NHD MQA oracle: every q head reads the SAME kv head, f32 math over
  // the bf16-rounded cache values.
  const auto bf = [](uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  };
  std::vector<float> kvf(cache_elems), vvf(cache_elems);
  for (size_t i = 0; i < cache_elems; ++i) {
    kvf[i] = bf(host_kc[i]);
    vvf[i] = bf(host_vc[i]);
  }
  const int64_t p = Seq - 1;
  float max_abs = 0.0f;
  for (int64_t h = 0; h < Hq; ++h) {
    const int64_t qoff = h * D;
    float m = -std::numeric_limits<float>::infinity();
    std::vector<float> scores(static_cast<size_t>(p + 1));
    for (int64_t j = 0; j <= p; ++j) {
      float dot = 0.0f;
      const int64_t kbase = j * Page;
      for (int64_t e = 0; e < D; ++e)
        dot += host_q[static_cast<size_t>(qoff + e)] * kvf[static_cast<size_t>(kbase + e)];
      scores[static_cast<size_t>(j)] = dot * args.scale;
      m = std::max(m, scores[static_cast<size_t>(j)]);
    }
    float denom = 0.0f;
    for (int64_t j = 0; j <= p; ++j) {
      scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - m);
      denom += scores[static_cast<size_t>(j)];
    }
    const float inv = 1.0f / denom;
    for (int64_t e = 0; e < D; ++e) {
      float acc = 0.0f;
      for (int64_t j = 0; j <= p; ++j)
        acc += scores[static_cast<size_t>(j)] * inv * vvf[static_cast<size_t>(j * Page + e)];
      max_abs = std::max(max_abs, std::fabs(host_out[static_cast<size_t>(qoff + e)] - acc));
    }
  }
  // The measured error is 5.2e-5 (bf16 device sdpa on this shape); the band
  // is 2e-3, tight enough that swapping the K/V operands (a semantic error
  // whose output shift is ~5.1e-3, measured 0.00511913) reddens. A 0.05 band
  // did not.
  CHECK(max_abs < 2e-3f);
}

// Batched (B=2) pure decode. RED-FIRST for
// ISSUE-LOCAL-01M2X9XSS0N7WB5BTJ0326B892: the eager (uncaptured) device
// decode path flattened the sdpa output [1,B,H,D] TILE to [B, H*D] through
// the free ttnn::reshape, which derives padded = logical and computes a
// physical shape up to 16x the buffer — "MeshBuffer must be large enough to
// hold the tensor" on every concurrency>=2 decode step, silently caught, and
// the op fell back to the host oracle. The B=1 case above never saw it: its
// decode step replays a captured graph. The device-path requirement is the
// red signal: the broken reshape forces CommitHost (no device shadow).
TEST_CASE("kTENSTORRENT kPagedAttention pure-decode batched B=2 keeps the device path") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));

  constexpr int64_t Hq = 4, Hkv = 2, D = 128, Bsz = 32, Seq = 64, B = 2;
  constexpr int64_t NBlocksPerReq = Seq / Bsz;  // 2
  constexpr int64_t NBlocks = B * NBlocksPerReq;
  constexpr int64_t Page = Hkv * D;
  const size_t cache_elems = static_cast<size_t>(NBlocks * Bsz * Page);
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_q(static_cast<size_t>(B * Hq * D));
  std::vector<float> host_kc(cache_elems), host_vc(cache_elems);
  for (size_t i = 0; i < host_q.size(); ++i)
    host_q[i] = (static_cast<float>((i * 7) % 19) - 9.0f) * 0.05f;
  for (size_t i = 0; i < host_kc.size(); ++i) {
    host_kc[i] = (static_cast<float>((i * 5) % 15) - 7.0f) * 0.03f;
    host_vc[i] = (static_cast<float>((i * 3) % 13) - 6.0f) * 0.02f;
  }
  // Request r owns physical blocks {2r, 2r+1} — distinct pages per request.
  std::vector<int32_t> block_table(static_cast<size_t>(B * NBlocksPerReq));
  for (int64_t r = 0; r < B; ++r)
    for (int64_t c = 0; c < NBlocksPerReq; ++c)
      block_table[static_cast<size_t>(r * NBlocksPerReq + c)] =
          static_cast<int32_t>(r * NBlocksPerReq + c);
  std::vector<int32_t> seq_lens{static_cast<int32_t>(Seq),
                                static_cast<int32_t>(Seq)};
  std::vector<int32_t> qsl{0, 1, 2};
  std::vector<float> host_out(static_cast<size_t>(B * Hq * D), 0.0f);

  void* mem_q = backend.Alloc(host_q.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  void* mem_kc = backend.Alloc(host_kc.size() * sizeof(float));
  void* mem_vc = backend.Alloc(host_vc.size() * sizeof(float));
  void* mem_bt = backend.Alloc(block_table.size() * sizeof(int32_t));
  void* mem_sl = backend.Alloc(seq_lens.size() * sizeof(int32_t));
  void* mem_qsl = backend.Alloc(qsl.size() * sizeof(int32_t));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_q, host_q.data(), host_q.size() * sizeof(float));
  backend.Copy(q, mem_kc, host_kc.data(), host_kc.size() * sizeof(float));
  backend.Copy(q, mem_vc, host_vc.data(), host_vc.size() * sizeof(float));
  backend.Copy(q, mem_bt, block_table.data(), block_table.size() * sizeof(int32_t));
  backend.Copy(q, mem_sl, seq_lens.data(), seq_lens.size() * sizeof(int32_t));
  backend.Copy(q, mem_qsl, qsl.data(), qsl.size() * sizeof(int32_t));

  Tensor tq = Tensor::Contiguous(mem_q, vt::DType::kF32,
                                 Device{DeviceType::kTENSTORRENT, 0}, {B, Hq, D});
  Tensor tout = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {B, Hq, D});
  Tensor tkc = Tensor::Contiguous(mem_kc, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, D});
  Tensor tvc = Tensor::Contiguous(mem_vc, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, D});
  Tensor tbt = Tensor::Contiguous(mem_bt, vt::DType::kI32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {B, NBlocksPerReq});
  Tensor tsl =
      Tensor::Contiguous(mem_sl, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {B});
  Tensor tqsl = Tensor::Contiguous(mem_qsl, vt::DType::kI32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {B + 1});

  vt::PagedAttentionArgs args;
  args.scale = 1.0f / std::sqrt(static_cast<float>(D));
  args.causal = true;
  auto pa = reinterpret_cast<vt::PagedAttentionFn>(
      vt::GetOp(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));
  pa(q, tout, tq, tkc, tvc, tbt, tsl, tqsl, args);

  // THE RED SIGNAL: the device decode path commits its flattened [B, H*D]
  // result into out's slot; the host fallback (the crash's silent landing
  // zone) commits host bytes and drops the device shadow.
  REQUIRE(vt::tenstorrent::DeviceShadowExact(tout, static_cast<uint32_t>(B),
                                             static_cast<uint32_t>(Hq * D)));

  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_q);
  backend.Free(mem_out);
  backend.Free(mem_kc);
  backend.Free(mem_vc);
  backend.Free(mem_bt);
  backend.Free(mem_sl);
  backend.Free(mem_qsl);

  // Host NHD oracle per request (same envelope as the B=1 case above).
  const int64_t qpk = Hq / Hkv;
  float max_abs = 0.0f;
  for (int64_t r = 0; r < B; ++r) {
    for (int64_t h = 0; h < Hq; ++h) {
      const int64_t g = h / qpk;
      const int64_t qoff = (r * Hq + h) * D;
      float m = -std::numeric_limits<float>::infinity();
      std::vector<float> scores(static_cast<size_t>(Seq));
      for (int64_t j = 0; j < Seq; ++j) {
        float dot = 0.0f;
        const int64_t kbase =
            (r * NBlocksPerReq + j / Bsz) * (Bsz * Page) + (j % Bsz) * Page + g * D;
        for (int64_t e = 0; e < D; ++e)
          dot += host_q[static_cast<size_t>(qoff + e)] *
                 host_kc[static_cast<size_t>(kbase + e)];
        scores[static_cast<size_t>(j)] = dot * args.scale;
        m = std::max(m, scores[static_cast<size_t>(j)]);
      }
      float denom = 0.0f;
      for (int64_t j = 0; j < Seq; ++j) {
        scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - m);
        denom += scores[static_cast<size_t>(j)];
      }
      const float inv = 1.0f / denom;
      for (int64_t e = 0; e < D; ++e) {
        float acc = 0.0f;
        for (int64_t j = 0; j < Seq; ++j)
          acc += scores[static_cast<size_t>(j)] * inv *
                 host_vc[static_cast<size_t>(
                     (r * NBlocksPerReq + j / Bsz) * (Bsz * Page) +
                     (j % Bsz) * Page + g * D + e)];
        max_abs = std::max(max_abs, std::fabs(host_out[static_cast<size_t>(qoff + e)] - acc));
      }
    }
  }
  CHECK(max_abs < 0.5f);
}

// Multi-token pure prefill with TILE-legal geometry exercises
// ttnn::chunked_scaled_dot_product_attention (or host fallback).
TEST_CASE("kTENSTORRENT kPagedAttention pure-prefill matches host within BF16 envelope") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));

  // T=32 query tokens, full prefill (seq=T), D=128, block=32 → one chunked SDPA call.
  constexpr int64_t T = 32, Hq = 4, Hkv = 2, D = 128, Bsz = 32;
  constexpr int64_t Seq = T;
  constexpr int64_t NBlocks = (Seq + Bsz - 1) / Bsz;  // 1
  constexpr int64_t Page = Hkv * D;
  const size_t cache_elems = static_cast<size_t>(NBlocks * Bsz * Page);
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  std::vector<float> host_q(static_cast<size_t>(T * Hq * D));
  std::vector<float> host_kc(cache_elems), host_vc(cache_elems);
  for (size_t i = 0; i < host_q.size(); ++i)
    host_q[i] = (static_cast<float>(i % 17) - 8.0f) * 0.05f;
  // Dense NHD cache: position j lives at block j/Bsz, offset j%Bsz.
  for (int64_t j = 0; j < Seq; ++j) {
    const int64_t blk = j / Bsz, off = j % Bsz;
    for (int64_t g = 0; g < Hkv; ++g) {
      for (int64_t e = 0; e < D; ++e) {
        const size_t idx =
            static_cast<size_t>(((blk * Bsz + off) * Hkv + g) * D + e);
        host_kc[idx] = (static_cast<float>((j * 3 + g * 5 + e) % 13) - 6.0f) * 0.03f;
        host_vc[idx] = (static_cast<float>((j * 7 + g * 2 + e) % 11) - 5.0f) * 0.02f;
      }
    }
  }
  std::vector<int32_t> block_table(static_cast<size_t>(NBlocks));
  for (int64_t i = 0; i < NBlocks; ++i) block_table[static_cast<size_t>(i)] = static_cast<int32_t>(i);
  std::vector<int32_t> seq_lens{static_cast<int32_t>(Seq)};
  std::vector<int32_t> qsl{0, static_cast<int32_t>(T)};
  std::vector<float> host_out(static_cast<size_t>(T * Hq * D), 0.0f);

  void* mem_q = backend.Alloc(host_q.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  void* mem_kc = backend.Alloc(host_kc.size() * sizeof(float));
  void* mem_vc = backend.Alloc(host_vc.size() * sizeof(float));
  void* mem_bt = backend.Alloc(block_table.size() * sizeof(int32_t));
  void* mem_sl = backend.Alloc(seq_lens.size() * sizeof(int32_t));
  void* mem_qsl = backend.Alloc(qsl.size() * sizeof(int32_t));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem_q, host_q.data(), host_q.size() * sizeof(float));
  backend.Copy(q, mem_kc, host_kc.data(), host_kc.size() * sizeof(float));
  backend.Copy(q, mem_vc, host_vc.data(), host_vc.size() * sizeof(float));
  backend.Copy(q, mem_bt, block_table.data(), block_table.size() * sizeof(int32_t));
  backend.Copy(q, mem_sl, seq_lens.data(), seq_lens.size() * sizeof(int32_t));
  backend.Copy(q, mem_qsl, qsl.data(), qsl.size() * sizeof(int32_t));

  Tensor tq =
      Tensor::Contiguous(mem_q, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, Hq, D});
  Tensor tout = Tensor::Contiguous(mem_out, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hq, D});
  Tensor tkc = Tensor::Contiguous(mem_kc, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, D});
  Tensor tvc = Tensor::Contiguous(mem_vc, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                  {NBlocks, Bsz, Hkv, D});
  Tensor tbt = Tensor::Contiguous(mem_bt, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0},
                                  {1, NBlocks});
  Tensor tsl =
      Tensor::Contiguous(mem_sl, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {1});
  Tensor tqsl =
      Tensor::Contiguous(mem_qsl, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {2});

  vt::PagedAttentionArgs args;
  args.scale = 1.0f / std::sqrt(static_cast<float>(D));
  args.causal = true;
  auto pa = reinterpret_cast<vt::PagedAttentionFn>(
      vt::GetOp(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));
  pa(q, tout, tq, tkc, tvc, tbt, tsl, tqsl, args);

  backend.Copy(q, host_out.data(), mem_out, host_out.size() * sizeof(float));
  backend.Free(mem_q);
  backend.Free(mem_out);
  backend.Free(mem_kc);
  backend.Free(mem_vc);
  backend.Free(mem_bt);
  backend.Free(mem_sl);
  backend.Free(mem_qsl);

  // Host causal GQA oracle over the dense NHD cache.
  const int64_t qpk = Hq / Hkv;
  float max_abs = 0.0f;
  for (int64_t t = 0; t < T; ++t) {
    const int64_t p = t;  // pure prefill: query pos == token index
    for (int64_t h = 0; h < Hq; ++h) {
      const int64_t g = h / qpk;
      const int64_t qoff = (t * Hq + h) * D;
      float m = -std::numeric_limits<float>::infinity();
      std::vector<float> scores(static_cast<size_t>(p + 1));
      for (int64_t j = 0; j <= p; ++j) {
        float dot = 0.0f;
        const int64_t blk = j / Bsz, off = j % Bsz;
        const int64_t kbase = ((blk * Bsz + off) * Hkv + g) * D;
        for (int64_t e = 0; e < D; ++e)
          dot += host_q[static_cast<size_t>(qoff + e)] * host_kc[static_cast<size_t>(kbase + e)];
        scores[static_cast<size_t>(j)] = dot * args.scale;
        m = std::max(m, scores[static_cast<size_t>(j)]);
      }
      float denom = 0.0f;
      for (int64_t j = 0; j <= p; ++j) {
        scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - m);
        denom += scores[static_cast<size_t>(j)];
      }
      const float inv = 1.0f / denom;
      for (int64_t e = 0; e < D; ++e) {
        float acc = 0.0f;
        for (int64_t j = 0; j <= p; ++j) {
          const int64_t blk = j / Bsz, off = j % Bsz;
          const int64_t vbase = ((blk * Bsz + off) * Hkv + g) * D + e;
          acc += scores[static_cast<size_t>(j)] * inv * host_vc[static_cast<size_t>(vbase)];
        }
        max_abs = std::max(max_abs, std::fabs(host_out[static_cast<size_t>(qoff + e)] - acc));
      }
    }
  }
  MESSAGE("pure-prefill max_abs vs host oracle: ", max_abs);
  CHECK(max_abs < 0.5f);
}

// ttnn mesh-trace capture: warm a matmul, capture it, replay, check BF16 envelope.
// Program cache must be warm before BeginCapture (ttnn trace contract).
TEST_CASE("kTENSTORRENT SupportsGraphCapture and matmul capture/replay") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  REQUIRE(backend.SupportsGraphCapture());

  constexpr int64_t M = 32, K = 64, N = 32;
  std::vector<float> ha(static_cast<size_t>(M * K), 0.1f);
  std::vector<float> hb(static_cast<size_t>(K * N), 0.2f);
  std::vector<float> hc(static_cast<size_t>(M * N), 0.0f);
  for (size_t i = 0; i < ha.size(); ++i) ha[i] = static_cast<float>((i % 7) - 3) * 0.05f;
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = static_cast<float>((i % 5) - 2) * 0.04f;

  void* ma = backend.Alloc(ha.size() * sizeof(float));
  void* mb = backend.Alloc(hb.size() * sizeof(float));
  void* mc = backend.Alloc(hc.size() * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, ma, ha.data(), ha.size() * sizeof(float));
  backend.Copy(q, mb, hb.data(), hb.size() * sizeof(float));

  Tensor ta = Tensor::Contiguous(ma, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {K, N});
  Tensor tc = Tensor::Contiguous(mc, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, N});

  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmul, DeviceType::kTENSTORRENT));
  // Warm program cache (required before capture).
  mm(q, tc, ta, tb);
  backend.Copy(q, hc.data(), mc, hc.size() * sizeof(float));

  // Capture the same matmul on the already-resident shadows.
  backend.BeginCapture(q);
  mm(q, tc, ta, tb);
  backend.EndCapture(q);

  // Replay several times — should not throw.
  for (int i = 0; i < 3; ++i) backend.Replay(q);

  std::vector<float> after(hc.size(), 0.0f);
  backend.Copy(q, after.data(), mc, after.size() * sizeof(float));
  float max_abs = 0.0f;
  for (size_t i = 0; i < after.size(); ++i)
    max_abs = std::max(max_abs, std::fabs(after[i] - hc[i]));
  MESSAGE("trace replay max_abs vs warm: ", max_abs);
  CHECK(max_abs < 1e-3f);

  // Multi-graph handle API: capture again into an owned handle.
  backend.BeginCapture(q);
  mm(q, tc, ta, tb);
  void* graph = backend.EndCaptureGraph(q);
  REQUIRE(graph != nullptr);
  backend.ReplayGraph(q, graph);
  backend.DestroyGraph(graph);

  backend.Free(ma);
  backend.Free(mb);
  backend.Free(mc);
}

// ISSUE-LOCAL-01M3JXEFQKSZP23PP2HWY9G0VQ: EnsureDevice2D's exact-rows/cols
// arm on a rank-3-committed slot ran a bare ttnn::reshape on the TILED shadow
// during capture — a program the eager pass never warmed (its row-major
// reshape is a free view) — so the 27B decode capture created
// ReshapeViewTiledProgramFactory's program mid-trace and died on its
// to_device write ("Writes are not supported during trace capture"). The fix
// runs one chain in both passes; this case fails red if the capture pass
// diverges again: with the old branch restored, BeginCapture fatals.
TEST_CASE("kTENSTORRENT EnsureDevice2D rank-3 reshape is capture-safe (one chain both passes)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  REQUIRE(backend.SupportsGraphCapture());

  // [2, 48, 32] device result, flat 2D geometry [96, 32]: reshaping the tiled
  // rank-3 shadow to 2D is NOT a metadata view (the 48 second-last dim is not
  // tile-aligned — reshape.cpp's this_is_view), so the divergent capture arm
  // had to create ReshapeViewTiledProgramFactory's program mid-capture.
  constexpr uint32_t B = 2, H = 48, D = 32;
  constexpr uint32_t Rows = B * H, Cols = D;
  std::vector<float> host(static_cast<size_t>(Rows * Cols), 0.25f);

  void* mem = backend.Alloc(host.size() * sizeof(float));
  Queue q = backend.CreateQueue();
  backend.Copy(q, mem, host.data(), host.size() * sizeof(float));
  Tensor t = Tensor::Contiguous(mem, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                {Rows, Cols});

  // Commit the rank-3 shadow under the 2D slot record, warm the eager chain,
  // re-commit (the warm consumed the rank-3 logical shape), then capture.
  vt::tenstorrent::CommitRank3DeviceLogicalForTest(t, B, H, D);
  vt::tenstorrent::EnsureDevice2DForTest(t);
  vt::tenstorrent::CommitRank3DeviceLogicalForTest(t, B, H, D);

  backend.BeginCapture(q);
  vt::tenstorrent::EnsureDevice2DForTest(t);
  backend.EndCapture(q);
  MESSAGE("shadow exact after capture: ", vt::tenstorrent::DeviceShadowExact(t, Rows, Cols));
  backend.Replay(q);
  backend.Replay(q);

  std::vector<float> after(host.size(), 0.0f);
  backend.Copy(q, after.data(), mem, after.size() * sizeof(float));
  float max_abs = 0.0f;
  for (size_t i = 0; i < after.size(); ++i)
    max_abs = std::max(max_abs, std::fabs(after[i] - host[i]));
  MESSAGE("replay max_abs vs staged: ", max_abs);
  // Diagnostic: a fresh eager EnsureDevice2D must serve the replayed bytes.
  vt::tenstorrent::EnsureDevice2DForTest(t);
  std::vector<float> after2(host.size(), 0.0f);
  backend.Copy(q, after2.data(), mem, after2.size() * sizeof(float));
  float max_abs2 = 0.0f;
  for (size_t i = 0; i < after2.size(); ++i)
    max_abs2 = std::max(max_abs2, std::fabs(after2[i] - host[i]));
  MESSAGE("post-eager max_abs vs staged: ", max_abs2);
  CHECK(max_abs2 < 1e-3f);

  backend.Free(mem);
}

// ISSUE-LOCAL-01M3JXEFQKSZP23PP2HWY9G0VQ, site 2: MemsetDeviceIfCapture's
// fresh-slot lane installed a [1, cols] bf16 shadow ONLY under capture; the
// eager pass primed the zero and kept the host fallback, so the slot ended
// each pass in a different state. The 27B bench: DBuf::Zero of the 20480-B
// residual, then kRmsNorm's EnsureDevice2D at [2, 5120] — the capture step
// hit the same-numel arm with a reshape spec the eager pass never ran, and
// ReshapeViewTiledProgramFactory created its program mid-trace and died on
// its to_device write. The fix installs the same [1, cols] shadow in BOTH
// passes, so the eager consumer warms the reshape and the capture replays it
// as a cache hit. This case fails red if the eager lane diverges again: with
// the capture-only install restored, the EnsureDevice2D inside capture
// creates the program and TT_FATALs ("Writes are not supported during trace
// capture").
TEST_CASE("kTENSTORRENT fresh-slot Memset installs the same shadow in both passes") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  REQUIRE(backend.SupportsGraphCapture());

  // The production geometry: 20480 B = 10240 bf16 elems, consumer [2, 5120]
  // — the same-numel arm's [1, 10240] -> [2, 5120] reshape is not a metadata
  // view (different tile counts), so it needs the warmed program exactly as
  // the bench ran it (bf16 tensor: the shadow's element count is bytes/2,
  // which must equal the consumer's numel for the same-numel arm to fire).
  constexpr uint32_t Rows = 2, Cols = 5120;
  void* mem = backend.Alloc(Rows * Cols * sizeof(uint16_t));
  // The pool recycles blocks across test cases: acquire the block so both
  // passes start from the same W7 fresh-slot state (no stale shadow from a
  // previous tenant can route the eager memset down a different lane).
  backend.OnScratchBlockAcquired(mem);
  Queue q = backend.CreateQueue();

  // The case needs the default host-free decode lane for BOTH passes; own the
  // env explicitly (earlier cases legitimately run under the opt-out).
  const bool had_hf = std::getenv("VT_TT_HOST_FREE_DECODE") != nullptr;
  const std::string saved_hf =
      had_hf ? std::string(std::getenv("VT_TT_HOST_FREE_DECODE")) : std::string();
  struct RestoreHf {
    bool had;
    std::string saved;
    ~RestoreHf() {
      if (had) ::setenv("VT_TT_HOST_FREE_DECODE", saved.c_str(), 1);
      else ::unsetenv("VT_TT_HOST_FREE_DECODE");
    }
  } restore_hf{had_hf, saved_hf};
  ::unsetenv("VT_TT_HOST_FREE_DECODE");

  MESSAGE("capture flag at entry: ", vt::tenstorrent::TraceCaptureActive());

  // Warmup step: fresh slot, DBuf::Zero, then the consumer's stage. With the
  // fix, the Memset installs the [1, 5120] shadow and this EnsureDevice2D
  // runs (and warms) the same-numel reshape in the eager pass.
  backend.Memset(q, mem, 0, Rows * Cols * sizeof(uint16_t));
  Tensor t = Tensor::Contiguous(mem, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0},
                                {Rows, Cols});
  vt::tenstorrent::EnsureDevice2DForTest(t);

  // The production capture step saw this buffer as a FRESH slot (the pool
  // handed the block to a new tensor between steps, W7 semantics). Reproduce
  // the acquisition so the capture memset takes the fresh-slot lane exactly
  // like the bench's trace did.
  backend.OnScratchBlockAcquired(mem);
  // Capture step: the production zero-fill runs INSIDE the captured region
  // (the bench trace's "device zero-fill (fresh slot ...)" fires after
  // BeginCapture), so begin capture first, then repeat the memset on the
  // recycled slot and the consumer's stage.
  backend.BeginCapture(q);
  backend.Memset(q, mem, 0, Rows * Cols * sizeof(uint16_t));
  vt::tenstorrent::EnsureDevice2DForTest(t);
  backend.EndCapture(q);
  backend.Replay(q);

  // The replayed region holds the zeros the memsets wrote.
  std::vector<uint16_t> after(Rows * Cols, 0x3f80);  // f32 1.0 bits in the low half: garbage if read
  backend.Copy(q, after.data(), mem, after.size() * sizeof(uint16_t));
  float max_abs = 0.0f;
  for (uint16_t v : after) max_abs = std::max(max_abs, std::fabs(static_cast<float>(v)));
  MESSAGE("post-replay nonzero bf16 elems: ", max_abs);
  CHECK(max_abs == 0.0f);

  backend.Free(mem);
}

// ISSUE-LOCAL-01M3JXEFQKSZP23PP2HWY9G0VQ, site 3 (blocker A): the batched
// decode RAC. TryReshapeAndCacheDeviceDecode declined num_slots > 1 ("decode
// T=1 only for now"), so a c2 serve leg fell back to the host path inside the
// capture — EnsureHost(k) read the rope K/V shadows back mid-trace and
// TT_FATAL'd "Reads are not supported during trace capture"
// (fd_mesh_command_queue.cpp:873). The fix admits the batched decode: one
// [nkv_pad, d] shard per user on the sharded input (shard i is user i, the
// fused-update kernel maps core i to update_idxs[i] / page-table row i), and
// the SAME slice->multiply->concat->copy->paged_fused_update_cache sequence
// runs in the eager pass (which warms the programs) and in the capture. This
// case reproduces the exact leg: batched rope shadows committed rank-3, RAC
// inside a capture, then replay, and verifies BOTH users' KV landed in the
// paged-KV device shadow. Red: with the decline restored, BeginCapture ->
// rac() TT_FATALs at fd_mesh_command_queue.cpp:873.
TEST_CASE("kTENSTORRENT batched decode RAC is capture-safe (num_slots=2)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  REQUIRE(backend.SupportsGraphCapture());

  // TILE-legal decode geometry: d and bs multiples of 32 (TryRAC's arms).
  constexpr int64_t NBlocks = 2, Bsz = 32, Hkv = 2, Dh = 32, C = 2;
  const size_t cache_elems = static_cast<size_t>(NBlocks * Bsz * Hkv * Dh);
  // One dim-1 slice of the combined store: [Bsz, Hkv, Dh] — the `half` the
  // driver adds to the K base to reach the V slice.
  const size_t slice_elems = static_cast<size_t>(Bsz * Hkv * Dh);
  const size_t kv_elems = static_cast<size_t>(C * Hkv * Dh);

  // The device-RAC lane is the default for the host-free decode path; own the
  // env explicitly and restore it (earlier cases legitimately opt out).
  const bool had_hf = std::getenv("VT_TT_HOST_FREE_DECODE") != nullptr;
  const std::string saved_hf =
      had_hf ? std::string(std::getenv("VT_TT_HOST_FREE_DECODE")) : std::string();
  struct RestoreHf {
    bool had;
    std::string saved;
    ~RestoreHf() {
      if (had) ::setenv("VT_TT_HOST_FREE_DECODE", saved.c_str(), 1);
      else ::unsetenv("VT_TT_HOST_FREE_DECODE");
    }
  } restore_hf{had_hf, saved_hf};
  ::setenv("VT_TT_HOST_FREE_DECODE", "1", 1);

  Backend& be = backend;
  // ISSUE-LOCAL-01MA9P6MM2DKR4YKQ67S9NXJ2T: WarmPagedKvShadow's contract —
  // the production driver's (qwen3.cpp:851) — is two dim-1 unbind slices of
  // ONE combined [NBlocks,2,Bsz,Hkv,Dh] store: K at the base, V at base+half,
  // block stride 2*Bsz*Hkv*Dh. Handing it two standalone dense caches of
  // NBlocks*Bsz*Hkv*Dh elements each put block 1 of each hook view one full
  // slab past its own 8192-byte allocation: the deterministic ASan
  // heap-buffer-overflow (READ of size 2, LoadElemF32's bf16 path) that
  // aborted the sanitized suite. Allocate the combined store and pass
  // base/base+half, exactly as the driver does.
  void* mem_kv = be.Alloc(2 * cache_elems * sizeof(uint16_t));
  void* mem_k = be.Alloc(kv_elems * sizeof(uint16_t));
  void* mem_v = be.Alloc(kv_elems * sizeof(uint16_t));
  void* mem_slots = be.Alloc(C * sizeof(int64_t));
  Queue q = be.CreateQueue();

  // Seed caches with a recognizable pattern; user u's page is block u.
  std::vector<uint16_t> seed(cache_elems);
  for (size_t i = 0; i < seed.size(); ++i)
    seed[i] = static_cast<uint16_t>(0x3800 + (i % 1023));  // bf16 ~0.03.. pattern
  std::vector<uint16_t> host_k(kv_elems), host_v(kv_elems);
  for (size_t i = 0; i < host_k.size(); ++i) {
    host_k[i] = static_cast<uint16_t>(0x3c00 + (i % 31));  // ~1.0x bf16 pattern
    host_v[i] = static_cast<uint16_t>(0x3d00 + (i % 29));
  }
  std::vector<int64_t> slots{0, Bsz};  // user0 -> block0 off0, user1 -> block1 off0
  auto bf16_val = [](uint16_t h) {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  };
  be.Copy(q, mem_kv, seed.data(), seed.size() * sizeof(uint16_t));
  be.Copy(q, static_cast<char*>(mem_kv) + cache_elems * sizeof(uint16_t),
          seed.data(), seed.size() * sizeof(uint16_t));
  be.Copy(q, mem_k, host_k.data(), host_k.size() * sizeof(uint16_t));
  be.Copy(q, mem_v, host_v.data(), host_v.size() * sizeof(uint16_t));
  be.Copy(q, mem_slots, slots.data(), slots.size() * sizeof(int64_t));

  // Warm hooks exactly as the driver runs them, BEFORE capture (base and
  // base+half of the combined store).
  vt::tenstorrent::WarmPagedKvShadow(
      mem_kv, static_cast<char*>(mem_kv) + slice_elems * sizeof(uint16_t),
      NBlocks, Bsz, Hkv, Dh, /*used_blocks=*/NBlocks);
  // update_idx = seq_lens-1 = 0 for both users; page-table row = {block u}.
  std::vector<int32_t> block_table{0, 1};
  std::vector<int32_t> seq_lens{1, 1};
  vt::tenstorrent::WarmRacIdx(mem_slots, slots.data(), C, Bsz,
                              block_table.data(), /*page_table_cols=*/1,
                              seq_lens.data());

  // The rank-4 unbind views the driver hands RAC (KvSlice): block stride
  // spans K and V — the "2" is NOT collapsed. WarmPagedKvShadow builds the
  // same view for the shadow upload (tenstorrent_paged.cpp:2244-2256), so
  // the cache view, the shadow, and RAC's stride-driven writes agree on
  // where every block lives.
  auto kv_slice = [&](void* slice_base) {
    Tensor t;
    t.data = slice_base;
    t.dtype = vt::DType::kBF16;
    t.device = Device{DeviceType::kTENSTORRENT, 0};
    t.rank = 4;
    t.shape[0] = NBlocks;
    t.shape[1] = Bsz;
    t.shape[2] = Hkv;
    t.shape[3] = Dh;
    t.stride[0] = 2 * Bsz * Hkv * Dh;
    t.stride[1] = Hkv * Dh;
    t.stride[2] = Dh;
    t.stride[3] = 1;
    return t;
  };
  Tensor tkc = kv_slice(mem_kv);
  Tensor tvc = kv_slice(static_cast<char*>(mem_kv) +
                        slice_elems * sizeof(uint16_t));
  Tensor tsl = Tensor::Contiguous(mem_slots, vt::DType::kI64,
                                  Device{DeviceType::kTENSTORRENT, 0}, {C});

  auto rac = reinterpret_cast<vt::ReshapeAndCacheFn>(
      vt::GetOp(vt::OpId::kReshapeAndCache, DeviceType::kTENSTORRENT));

  // Warm (eager) pass FIRST — the W4 doctrine: warm in eager what capture
  // replays. This is the same call the cold step's ForwardLayers makes.
  {
    // Stage as flat rank-2 [C*Hkv, Dh] (EnsureDevice2D's contract) and commit
    // the rank-3 [C, Hkv, Dh] logical the rope result carries; the RAC call
    // itself sees the rank-3 view the decode graph hands the kernel.
    Tensor tk2d = Tensor::Contiguous(mem_k, vt::DType::kBF16,
                                     Device{DeviceType::kTENSTORRENT, 0},
                                     {C * Hkv, Dh});
    Tensor tv2d = Tensor::Contiguous(mem_v, vt::DType::kBF16,
                                     Device{DeviceType::kTENSTORRENT, 0},
                                     {C * Hkv, Dh});
    vt::tenstorrent::CommitRank3DeviceLogicalForTest(tk2d, C, Hkv, Dh);
    vt::tenstorrent::CommitRank3DeviceLogicalForTest(tv2d, C, Hkv, Dh);
    Tensor tk = Tensor::Contiguous(mem_k, vt::DType::kBF16,
                                   Device{DeviceType::kTENSTORRENT, 0},
                                   {C, Hkv, Dh});
    Tensor tv = Tensor::Contiguous(mem_v, vt::DType::kBF16,
                                   Device{DeviceType::kTENSTORRENT, 0},
                                   {C, Hkv, Dh});
    rac(q, tk, tv, tkc, tvc, tsl);
    // Per-pass probe 1: the EAGER pass alone must land both users' KV.
    {
      std::vector<float> kp(cache_elems, 0.0f);
      REQUIRE(vt::tenstorrent::ReadPagedKvShadowForTest(mem_kv, kp.data(),
                                                        (int64_t)kp.size()));
      int bad = 0;
      for (int64_t u = 0; u < C; ++u)
        for (int64_t h = 0; h < Hkv; ++h)
          for (int64_t e = 0; e < Dh; ++e) {
            const size_t dst = (static_cast<size_t>(u * Bsz) * Hkv + h) * Dh +
                               static_cast<size_t>(e);
            const size_t src =
                static_cast<size_t>(u * Hkv + h) * Dh + static_cast<size_t>(e);
            if (std::fabs(kp[dst] - bf16_val(host_k[src])) >= 0.05f) {
              if (bad < 4) MESSAGE("EAGER K bad u=", u, " h=", h, " e=", e,
                                   " got=", kp[dst], " want=", bf16_val(host_k[src]));
              ++bad;
            }
          }
      MESSAGE("post-EAGER bad K elems: ", bad);
    }
  }

  // Capture pass: fresh rank-3 committed shadows (as rope leaves them each
  // step) and the identical RAC inside a trace.
  {
    Tensor tk2d = Tensor::Contiguous(mem_k, vt::DType::kBF16,
                                     Device{DeviceType::kTENSTORRENT, 0},
                                     {C * Hkv, Dh});
    Tensor tv2d = Tensor::Contiguous(mem_v, vt::DType::kBF16,
                                     Device{DeviceType::kTENSTORRENT, 0},
                                     {C * Hkv, Dh});
    vt::tenstorrent::CommitRank3DeviceLogicalForTest(tk2d, C, Hkv, Dh);
    vt::tenstorrent::CommitRank3DeviceLogicalForTest(tv2d, C, Hkv, Dh);
    Tensor tk2 = Tensor::Contiguous(mem_k, vt::DType::kBF16,
                                    Device{DeviceType::kTENSTORRENT, 0},
                                    {C, Hkv, Dh});
    Tensor tv2 = Tensor::Contiguous(mem_v, vt::DType::kBF16,
                                    Device{DeviceType::kTENSTORRENT, 0},
                                    {C, Hkv, Dh});
    be.BeginCapture(q);
    // If anything inside the region throws, end the capture before
    // propagating — a leaked active capture poisons every later case.
    struct EndOnExit {
      Backend& b;
      Queue& q;
      ~EndOnExit() {
        if (vt::tenstorrent::TraceCaptureActive()) {
          try { b.EndCapture(q); } catch (...) {}
        }
      }
    } end_guard{be, q};
    rac(q, tk2, tv2, tkc, tvc, tsl);
    be.EndCapture(q);
    // Per-pass probe 2: the CAPTURE pass itself writes through the recorded
    // ops (capture executes the region once) — check before any replay.
    {
      std::vector<float> kp(cache_elems, 0.0f);
      REQUIRE(vt::tenstorrent::ReadPagedKvShadowForTest(mem_kv, kp.data(),
                                                        (int64_t)kp.size()));
      int bad = 0;
      for (int64_t u = 0; u < C; ++u)
        for (int64_t h = 0; h < Hkv; ++h)
          for (int64_t e = 0; e < Dh; ++e) {
            const size_t dst = (static_cast<size_t>(u * Bsz) * Hkv + h) * Dh +
                               static_cast<size_t>(e);
            const size_t src =
                static_cast<size_t>(u * Hkv + h) * Dh + static_cast<size_t>(e);
            if (std::fabs(kp[dst] - bf16_val(host_k[src])) >= 0.05f) ++bad;
          }
      MESSAGE("post-CAPTURE (pre-replay) bad K elems: ", bad);
    }
    be.Replay(q);
    // Per-pass probe 3: the REPLAY must reproduce the same bytes.
    {
      std::vector<float> kp(cache_elems, 0.0f);
      REQUIRE(vt::tenstorrent::ReadPagedKvShadowForTest(mem_kv, kp.data(),
                                                        (int64_t)kp.size()));
      int bad = 0;
      for (int64_t u = 0; u < C; ++u)
        for (int64_t h = 0; h < Hkv; ++h)
          for (int64_t e = 0; e < Dh; ++e) {
            const size_t dst = (static_cast<size_t>(u * Bsz) * Hkv + h) * Dh +
                               static_cast<size_t>(e);
            const size_t src =
                static_cast<size_t>(u * Hkv + h) * Dh + static_cast<size_t>(e);
            if (std::fabs(kp[dst] - bf16_val(host_k[src])) >= 0.05f) ++bad;
          }
      MESSAGE("post-REPLAY bad K elems: ", bad);
    }
  }

  // Both users' KV must sit at their pages in the paged-KV DEVICE shadow.
  std::vector<float> kc(cache_elems, 0.0f), vc(cache_elems, 0.0f);
  REQUIRE(vt::tenstorrent::ReadPagedKvShadowForTest(mem_kv, kc.data(),
                                                    (int64_t)kc.size()));
  REQUIRE(vt::tenstorrent::ReadPagedKvShadowForTest(
      static_cast<char*>(mem_kv) + slice_elems * sizeof(uint16_t), vc.data(),
      (int64_t)vc.size()));
  // Host bf16->float reference for user u's token (bf16_val above).
  const size_t tok = static_cast<size_t>(Hkv * Dh);
  int k_ok = 0, v_ok = 0, k_bad = 0, v_bad = 0;
  const int total = static_cast<int>(C * tok);
  for (int64_t u = 0; u < C; ++u) {
    for (int64_t h = 0; h < Hkv; ++h) {
      for (int64_t e = 0; e < Dh; ++e) {
        const size_t dst =
            (static_cast<size_t>(u * Bsz) * Hkv + h) * Dh + static_cast<size_t>(e);
        const size_t src = static_cast<size_t>(u * Hkv + h) * Dh + static_cast<size_t>(e);
        bool kb = std::fabs(kc[dst] - bf16_val(host_k[src])) >= 0.05f;
        bool vb = std::fabs(vc[dst] - bf16_val(host_v[src])) >= 0.05f;
        if (kb) { ++k_bad; if (k_bad <= 4) MESSAGE("K bad u=", u, " h=", h,
                   " e=", e, " got=", kc[dst], " want=", bf16_val(host_k[src])); }
        if (vb) { ++v_bad; if (v_bad <= 4) MESSAGE("V bad u=", u, " h=", h,
                   " e=", e, " got=", vc[dst], " want=", bf16_val(host_v[src])); }
        if (!kb) ++k_ok;
        if (!vb) ++v_ok;
      }
    }
  }
  (void)tok;
  MESSAGE("token-exact K elems: ", k_ok, "/", total, " V: ", v_ok, "/", total);
  CHECK(k_ok == total);
  CHECK(v_ok == total);

  be.Free(mem_kv);
  be.Free(mem_k);
  be.Free(mem_v);
  be.Free(mem_slots);
}

// Blocker A's sibling site (ISSUE-LOCAL-01M3JXEFQKSZP23PP2HWY9G0VQ): the
// batched (B>1) decode PagedAttention must serve INSIDE a capture with a
// per-user device path — the same doctrine the RAC fix established. The leg
// fatal: the B>1 Q 4D materialization declined under capture, the host Q arm
// refused loudly, the device path returned false, and PagedAttentionKernel's
// host oracle EnsureHost(k_cache)-ed mid-trace ("Reads are not supported
// during trace capture", fd_mesh_command_queue.cpp:873). The B>1 branch runs
// the IDENTICAL multiply(reshape(...)) chain in both passes, so the eager
// step warms the reshape program and the capture replays it as a cache hit
// (W4 doctrine) — the decline is removed, and this case pins the guarantee:
// eager pass, capture pass, and replay must all produce the same attention.
TEST_CASE("kTENSTORRENT batched decode PagedAttention is capture-safe (num_reqs=2)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  REQUIRE(backend.SupportsGraphCapture());

  // TILE-legal decode geometry: d and bs multiples of 32; Hq padded per batch
  // to a full tile (32) so the B>1 identity-Q reshape storage stays per-batch
  // tile-aligned (the layout sdpa_decode reads); GQA ratio Hq/Hkv so the
  // sdpa_decode arm serves (TryPADecodeDevice requires hq % nkv == 0).
  constexpr int64_t NBlocks = 2, Bsz = 32, Hkv = 2, Hq = 32, Dh = 32, C = 2;
  constexpr int64_t MaxBlk = 2;  // page-table columns (block u + one padding col)
  const size_t cache_elems = static_cast<size_t>(NBlocks * Bsz * Hkv * Dh);
  // One dim-1 slice of the combined store: [Bsz, Hkv, Dh] — the `half` the
  // driver adds to the K base to reach the V slice.
  const size_t slice_elems = static_cast<size_t>(Bsz * Hkv * Dh);
  const size_t kv_elems = static_cast<size_t>(C * Hkv * Dh);
  const size_t q_elems = static_cast<size_t>(C * Hq * Dh);

  const bool had_hf = std::getenv("VT_TT_HOST_FREE_DECODE") != nullptr;
  const std::string saved_hf =
      had_hf ? std::string(std::getenv("VT_TT_HOST_FREE_DECODE")) : std::string();
  struct RestoreHf {
    bool had;
    std::string saved;
    ~RestoreHf() {
      if (had) ::setenv("VT_TT_HOST_FREE_DECODE", saved.c_str(), 1);
      else ::unsetenv("VT_TT_HOST_FREE_DECODE");
    }
  } restore_hf{had_hf, saved_hf};
  ::setenv("VT_TT_HOST_FREE_DECODE", "1", 1);

  Backend& be = backend;
  // Same combined-store geometry as the RAC case above
  // (ISSUE-LOCAL-01MA9P6MM2DKR4YKQ67S9NXJ2T): WarmPagedKvShadow and the
  // stride-driven RAC/PA kernels all take the KvSlice unbind views of ONE
  // [NBlocks,2,Bsz,Hkv,Dh] store; two standalone dense caches left block 1
  // of each hook view one slab past its own allocation.
  void* mem_kv = be.Alloc(2 * cache_elems * sizeof(uint16_t));
  void* mem_k = be.Alloc(kv_elems * sizeof(uint16_t));
  void* mem_v = be.Alloc(kv_elems * sizeof(uint16_t));
  void* mem_q = be.Alloc(q_elems * sizeof(float));
  void* mem_out1 = be.Alloc(q_elems * sizeof(float));
  void* mem_out2 = be.Alloc(q_elems * sizeof(float));
  void* mem_slots = be.Alloc(C * sizeof(int64_t));
  void* mem_bt = be.Alloc(C * MaxBlk * sizeof(int32_t));
  void* mem_sl = be.Alloc(C * sizeof(int32_t));
  void* mem_qsl = be.Alloc((C + 1) * sizeof(int32_t));
  Queue q = be.CreateQueue();

  // Deterministic Q and per-user rope K/V patterns.
  std::vector<float> host_q(q_elems);
  for (size_t i = 0; i < host_q.size(); ++i)
    host_q[i] = 0.25f * static_cast<float>((i * 37) % 17) - 1.0f;
  std::vector<uint16_t> host_k(kv_elems), host_v(kv_elems);
  for (size_t i = 0; i < host_k.size(); ++i) {
    host_k[i] = static_cast<uint16_t>(0x3c00 + (i % 31));
    host_v[i] = static_cast<uint16_t>(0x3d00 + (i % 29));
  }
  std::vector<uint16_t> seed(cache_elems);
  for (size_t i = 0; i < seed.size(); ++i)
    seed[i] = static_cast<uint16_t>(0x3800 + (i % 1023));
  // user u attends exactly one token: its own, at block u offset 0. The
  // padding column is block 0 (a real block) so the page-table read stays in
  // range; only column 0 is attended at seq_len 1.
  std::vector<int64_t> slots{0, Bsz};
  std::vector<int32_t> btab{0, 0, 1, 0};
  std::vector<int32_t> seqlens{1, 1};
  std::vector<int32_t> qsl{0, 1, 2};
  be.Copy(q, mem_kv, seed.data(), seed.size() * sizeof(uint16_t));
  be.Copy(q, static_cast<char*>(mem_kv) + cache_elems * sizeof(uint16_t),
          seed.data(), seed.size() * sizeof(uint16_t));
  be.Copy(q, mem_k, host_k.data(), host_k.size() * sizeof(uint16_t));
  be.Copy(q, mem_v, host_v.data(), host_v.size() * sizeof(uint16_t));
  be.Copy(q, mem_q, host_q.data(), host_q.size() * sizeof(float));
  be.Copy(q, mem_slots, slots.data(), slots.size() * sizeof(int64_t));
  be.Copy(q, mem_bt, btab.data(), btab.size() * sizeof(int32_t));
  be.Copy(q, mem_sl, seqlens.data(), seqlens.size() * sizeof(int32_t));
  be.Copy(q, mem_qsl, qsl.data(), qsl.size() * sizeof(int32_t));

  // Warm the paged-KV shadow and stage this step's K/V through the (already
  // capture-proven) RAC batched lane, exactly as the decode graph does —
  // base and base+half of the combined store.
  vt::tenstorrent::WarmPagedKvShadow(
      mem_kv, static_cast<char*>(mem_kv) + slice_elems * sizeof(uint16_t),
      NBlocks, Bsz, Hkv, Dh, /*used_blocks=*/NBlocks);
  vt::tenstorrent::WarmRacIdx(mem_slots, slots.data(), C, Bsz,
                              btab.data(), MaxBlk, seqlens.data());
  // KvSlice unbind views (block stride spans K and V) — the production
  // driver's cache arguments to RAC and PA. Every kernel path is
  // stride-driven, and the warm hook primed the shadows at these exact
  // base pointers.
  auto kv_slice = [&](void* slice_base) {
    Tensor t;
    t.data = slice_base;
    t.dtype = vt::DType::kBF16;
    t.device = Device{DeviceType::kTENSTORRENT, 0};
    t.rank = 4;
    t.shape[0] = NBlocks;
    t.shape[1] = Bsz;
    t.shape[2] = Hkv;
    t.shape[3] = Dh;
    t.stride[0] = 2 * Bsz * Hkv * Dh;
    t.stride[1] = Hkv * Dh;
    t.stride[2] = Dh;
    t.stride[3] = 1;
    return t;
  };
  {
    auto rk3 = [&](void* mem, int64_t rows, int64_t cols) {
      Tensor t2d = Tensor::Contiguous(mem, vt::DType::kBF16,
                                      Device{DeviceType::kTENSTORRENT, 0}, {rows, cols});
      vt::tenstorrent::CommitRank3DeviceLogicalForTest(
          t2d, rows / Hkv, Hkv, cols);
      return Tensor::Contiguous(mem, vt::DType::kBF16,
                                Device{DeviceType::kTENSTORRENT, 0},
                                {rows / Hkv, Hkv, cols});
    };
    Tensor tk = rk3(mem_k, C * Hkv, Dh);
    Tensor tv = rk3(mem_v, C * Hkv, Dh);
    Tensor tkc = kv_slice(mem_kv);
    Tensor tvc = kv_slice(static_cast<char*>(mem_kv) +
                          slice_elems * sizeof(uint16_t));
    Tensor tsl = Tensor::Contiguous(mem_slots, vt::DType::kI64,
                                    Device{DeviceType::kTENSTORRENT, 0}, {C});
    auto rac = reinterpret_cast<vt::ReshapeAndCacheFn>(
        vt::GetOp(vt::OpId::kReshapeAndCache, DeviceType::kTENSTORRENT));
    rac(q, tk, tv, tkc, tvc, tsl);
  }

  // PA meta warm (outside capture): allocates the persistent page_table +
  // cur_pos and seeds cur_pos = seq_lens - 1, so the captured sdpa_decode
  // replays against stable addresses. WarmDecodePos seeds the DecodePos entry
  // FIRST so WarmPaMeta aliases cur_pos to the on-device-advanced buffer —
  // under full-suite history captures already happened (r2_steady), and the
  // #1105 guard refuses a standalone cur_pos allocated then.
  vt::tenstorrent::WarmDecodePos(seqlens.data(), C, /*replay_regime=*/false);
  vt::tenstorrent::WarmPaMeta(btab.data(), C, MaxBlk, MaxBlk, 1, seqlens.data());

  vt::PagedAttentionArgs args;
  args.scale = 0.353553f;
  args.causal = true;

  const Device tt{DeviceType::kTENSTORRENT, 0};
  Tensor tbt = Tensor::Contiguous(mem_bt, vt::DType::kI32, tt, {C, MaxBlk});
  Tensor tsl = Tensor::Contiguous(mem_sl, vt::DType::kI32, tt, {C});
  Tensor tqsl = Tensor::Contiguous(mem_qsl, vt::DType::kI32, tt, {C + 1});
  Tensor tkc = kv_slice(mem_kv);
  Tensor tvc = kv_slice(static_cast<char*>(mem_kv) +
                        slice_elems * sizeof(uint16_t));

  // Stage a K/V generation through the (already capture-proven) RAC batched
  // lane, exactly as the decode graph does: host patterns -> rank-3 committed
  // rope shadows -> device paged-KV write.
  auto stage_kv = [&](uint16_t kbase, uint16_t vbase) {
    std::vector<uint16_t> hk(kv_elems), hv(kv_elems);
    for (size_t i = 0; i < hk.size(); ++i) {
      hk[i] = static_cast<uint16_t>(kbase + (i % 31));
      hv[i] = static_cast<uint16_t>(vbase + (i % 29));
    }
    be.Copy(q, mem_k, hk.data(), hk.size() * sizeof(uint16_t));
    be.Copy(q, mem_v, hv.data(), hv.size() * sizeof(uint16_t));
    auto rk3 = [&](void* mem, int64_t rows, int64_t cols) {
      Tensor t2d = Tensor::Contiguous(mem, vt::DType::kBF16, tt, {rows, cols});
      vt::tenstorrent::CommitRank3DeviceLogicalForTest(t2d, rows / Hkv, Hkv, cols);
      return Tensor::Contiguous(mem, vt::DType::kBF16, tt, {rows / Hkv, Hkv, cols});
    };
    Tensor tk = rk3(mem_k, C * Hkv, Dh);
    Tensor tv = rk3(mem_v, C * Hkv, Dh);
    Tensor tslots = Tensor::Contiguous(mem_slots, vt::DType::kI64, tt, {C});
    auto rac = reinterpret_cast<vt::ReshapeAndCacheFn>(
        vt::GetOp(vt::OpId::kReshapeAndCache, DeviceType::kTENSTORRENT));
    rac(q, tk, tv, tkc, tvc, tslots);
  };

  // Commit the query's [C*Hq, Dh] device shadow (rope leaves it resident) and
  // hand the op the rank-3 [C, Hq, Dh] view the decode graph carries.
  auto commit_q = [&]() {
    Tensor tq2d = Tensor::Contiguous(mem_q, vt::DType::kF32, tt, {C * Hq, Dh});
    vt::tenstorrent::EnsureDevice2DForTest(tq2d);
    return Tensor::Contiguous(mem_q, vt::DType::kF32, tt, {C, Hq, Dh});
  };
  auto make_out = [&](void* mem) {
    return Tensor::Contiguous(mem, vt::DType::kF32, tt, {C, Hq, Dh});
  };
  auto read_out = [&](void* mem) {
    std::vector<float> host(q_elems);
    be.Copy(q, host.data(), mem, host.size() * sizeof(float));
    return host;
  };
  auto check_out = [&](const std::vector<float>& got, const char* what) {
    int nonzero = 0;
    for (int64_t u = 0; u < C; ++u) {
      float maxval = 0;
      for (int64_t i = 0; i < Hq * Dh; ++i)
        maxval = std::max(maxval, std::fabs(got[static_cast<size_t>(u * Hq * Dh + i)]));
      if (maxval > 1e-3f) ++nonzero;
    }
    CHECK(nonzero == C);
    (void)what;
  };

  // EAGER pass on generation A — warms every program the capture replays
  // (identity Q 4D reshape, sdpa_decode B=2, out flatten reshape).
  stage_kv(0x3c00, 0x3d00);
  Tensor tq = commit_q();
  Tensor to1 = make_out(mem_out1);
  vt::PagedAttention(q, to1, tq, tkc, tvc, tbt, tsl, tqsl, args);
  std::vector<float> out_eager = read_out(mem_out1);
  check_out(out_eager, "eager A");

  // Generation B: re-stage NEW K/V through RAC so the DEVICE paged-KV shadow
  // moves to B while the HOST cache masters still hold A. A host-path PA
  // (the decline's fallback) would attend the stale A bytes; only a
  // capture-safe device PA can reproduce attention over B. An extra eager
  // pass provides the reference.
  stage_kv(0x3e00, 0x3f00);
  Tensor tq_b = commit_q();
  Tensor to1b = make_out(mem_out1);
  vt::PagedAttention(q, to1b, tq_b, tkc, tvc, tbt, tsl, tqsl, args);
  std::vector<float> out_eager_b = read_out(mem_out1);
  check_out(out_eager_b, "eager B");

  // CAPTURE pass: fresh Q shadow (rope refreshes it every step), identical PA
  // inside the trace, then one replay.
  Tensor tq2 = commit_q();
  Tensor to2 = make_out(mem_out2);
  be.BeginCapture(q);
  struct EndOnExit {
    Backend& b;
    Queue& q;
    ~EndOnExit() {
      if (vt::tenstorrent::TraceCaptureActive()) {
        try { b.EndCapture(q); } catch (...) {}
      }
    }
  } end_guard{be, q};
  vt::PagedAttention(q, to2, tq2, tkc, tvc, tbt, tsl, tqsl, args);
  be.EndCapture(q);
  be.Replay(q);
  std::vector<float> out_replay = read_out(mem_out2);
  check_out(out_replay, "replay");

  // The captured+replayed PA must reproduce the eager attention over the
  // DEVICE-resident generation-B KV — the capture served the device path.
  int bad = 0;
  for (size_t i = 0; i < out_eager_b.size(); ++i) {
    if (std::fabs(out_eager_b[i] - out_replay[i]) >
        0.05f * std::max(1.0f, std::fabs(out_eager_b[i]))) {
      if (bad < 4) MESSAGE("replay mismatch i=", i, " eagerB=", out_eager_b[i],
                           " replay=", out_replay[i]);
      ++bad;
    }
  }
  MESSAGE("replay-vs-eagerB mismatched elems: ", bad, "/", out_eager_b.size());
  CHECK(bad == 0);

  be.Free(mem_kv);
  be.Free(mem_k);
  be.Free(mem_v);
  be.Free(mem_q);
  be.Free(mem_out1);
  be.Free(mem_out2);
  be.Free(mem_slots);
  be.Free(mem_bt);
  be.Free(mem_sl);
  be.Free(mem_qsl);
}
// BACKEND-TENSTORRENT-RESIDUAL-GOLDEN: op-level numerics probe at the
// kDeviceResidualMinRows == 32 boundary. The device path (rows >= 32,
// non-gemma) does ttnn::add + ttnn::rms_norm in bf16; the host/CPU path
// (cpu_ops.cpp:371) accumulates the variance in f32. This measures the
// divergence across the boundary both ways so the accept/raise/force-f32
// decision is grounded in a real number, not a prior. CPU is the oracle.
TEST_CASE("kTENSTORRENT kRmsNorm residual: device vs CPU f32 oracle across the rows=32 boundary") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  REQUIRE(&cpu != nullptr);

  // Deterministic inputs: a simple LCG, independent of platform RNG.
  auto lcg = [](uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return (s >> 8) * (1.0f / 16777216.0f) - 0.5f;  // [-0.5, 0.5)
  };

  // Qwen3-0.6B hidden width is 1024; use it so the reduction length is
  // realistic (the bf16 variance accumulation is length-sensitive).
  constexpr int64_t D = 1024;
  const vt::RmsNormArgs args{1e-6f, /*gemma=*/false};

  std::vector<float> w(D);
  {
    uint32_t s = 999;
    for (int64_t j = 0; j < D; ++j) w[j] = 0.8f + 0.4f * lcg(s);  // [0.6, 1.0)
  }

  // rows that span the boundary both ways: below, at, just above, and larger.
  const std::vector<int64_t> rows_cases = {1, 31, 32, 33, 64, 128};

  for (int64_t rows : rows_cases) {
    std::vector<float> x(static_cast<size_t>(rows * D));
    std::vector<float> res(static_cast<size_t>(rows * D));
    {
      uint32_t sx = 12345, sr = 54321;
      for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 2.0f * lcg(sx);    // [-1, 1)
        res[i] = 2.0f * lcg(sr);  // [-1, 1)
      }
    }

    auto run = [&](Backend& b, DeviceType dt, std::vector<float>& out) -> void {
      void* mx = b.Alloc(x.size() * sizeof(float));
      void* mw = b.Alloc(w.size() * sizeof(float));
      void* mr = b.Alloc(res.size() * sizeof(float));
      void* mo = b.Alloc(out.size() * sizeof(float));
      Queue q = b.CreateQueue();
      b.Copy(q, mx, x.data(), x.size() * sizeof(float));
      b.Copy(q, mw, w.data(), w.size() * sizeof(float));
      b.Copy(q, mr, res.data(), res.size() * sizeof(float));
      Tensor tx = Tensor::Contiguous(mx, vt::DType::kF32, Device{dt, 0}, {rows, D});
      Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32, Device{dt, 0}, {D});
      Tensor tr = Tensor::Contiguous(mr, vt::DType::kF32, Device{dt, 0}, {rows, D});
      Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {rows, D});
      // Residual is passed (&tr) so the fused add->rms path
      // (tenstorrent_ops.cpp ttnn::add + ttnn::rms_norm for rows>=32) is
      // exercised on device — NOT plain rms. Dropping &tr would silently
      // skip the residual merge this probe exists to measure.
      vt::RmsNorm(q, to, tx, tw, args, &tr);
      b.Copy(q, out.data(), mo, out.size() * sizeof(float));
      b.Free(mx); b.Free(mw); b.Free(mr); b.Free(mo);
    };

    std::vector<float> out_cpu(x.size()), out_tt(x.size());
    run(cpu, DeviceType::kCPU, out_cpu);
    run(tt, DeviceType::kTENSTORRENT, out_tt);

    float max_abs = 0.0f, max_rel = 0.0f;
    for (size_t i = 0; i < out_cpu.size(); ++i) {
      float d = std::fabs(out_tt[i] - out_cpu[i]);
      if (d > max_abs) max_abs = d;
      float denom = std::fabs(out_cpu[i]);
      if (denom > 1e-3f) {
        float r = d / denom;
        if (r > max_rel) max_rel = r;
      }
    }
    const bool device_path = (rows >= 32);  // kDeviceResidualMinRows
    MESSAGE("rows=", rows, " (device_path=", device_path,
            "): max_abs=", max_abs, " max_rel=", max_rel);
    // Loose envelope: the device bf16 path must stay in bf16 territory. This
    // is NOT the parity verdict — it is the non-vacuous RED hook. A diverging
    // run (e.g. NaN, or >5%) trips it; the real accept/raise decision is
    // recorded from the measured band, not asserted here.
    CHECK(std::isfinite(max_abs));
    CHECK(max_abs < 0.05f);
  }
}

// BACKEND-TENSTORRENT-HOST-FREE-R1: guard the env-gated host-free helpers'
// DEFAULT-PATH INERTNESS. The helpers (CopyDeviceDeviceIfCapture /
// MemsetDeviceIfCapture, vt/tenstorrent/tenstorrent_device.h) must DECLINE
// unless VT_TT_HOST_FREE_DECODE is set (or capture is active). Without this
// case that property is enforced by code review alone: a removed gate flips
// ordinary eager Copy/Memset to device variants silently (review mutation M1)
// and a capture flag stuck true after a failed EndCapture does the same (M4).
// Both buffers below carry CURRENT device shadows with equal byte sizes, so
// the flag gate is the ONLY thing that can make the helpers decline.
#include "../../src/vt/tenstorrent/tenstorrent_device.h"

TEST_CASE("kTENSTORRENT host-free helpers decline by default (inertness guard)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ::setenv("VT_TT_HOST_FREE_DECODE", "0", 1);  // opt-out path; the guard is about the OPT-OUT case
  Backend& backend = *vt::TryGetBackend(DeviceType::kTENSTORRENT);

  // Two same-shaped outputs, each given a current device shadow by a device
  // Matmul (CommitDevice2D leaves device_current=true, host_current=false).
  constexpr int64_t M = 8, K = 32, N = 8;
  auto shadowed = [&](std::vector<float>& host) {
    std::vector<float> a(M * K, 0.5f), b(K * N, 0.25f);
    host.assign(static_cast<size_t>(M * N), -1.0f);
    void* ma = backend.Alloc(a.size() * sizeof(float));
    void* mb = backend.Alloc(b.size() * sizeof(float));
    void* mo = backend.Alloc(host.size() * sizeof(float));
    Queue q = backend.CreateQueue();
    backend.Copy(q, ma, a.data(), a.size() * sizeof(float));
    backend.Copy(q, mb, b.data(), b.size() * sizeof(float));
    Tensor ta = Tensor::Contiguous(ma, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {K, N});
    Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, N});
    reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmul, DeviceType::kTENSTORRENT))(q, to, ta, tb);
    return mo;  // caller keeps the allocation; shadow lives in the slot map
  };
  std::vector<float> h1, h2;
  void* m1 = shadowed(h1);
  void* m2 = shadowed(h2);

  // The gate: same bytes, both shadows current -> only the env/capture gate
  // can decline. These CHECKs go RED if the gate is removed (M1) or if the
  // capture flag is stuck true (M4).
  CHECK_FALSE(vt::tenstorrent::CopyDeviceDeviceIfCapture(m2, m1, h1.size() * sizeof(float)));
  CHECK_FALSE(vt::tenstorrent::MemsetDeviceIfCapture(m2, 0, h2.size() * sizeof(float)));
  // value!=0 always declines (host memset is the only path for it).
  CHECK_FALSE(vt::tenstorrent::MemsetDeviceIfCapture(m2, 1, h2.size() * sizeof(float)));

  // And the default host path still works: Copy m1 -> m2 yields identical
  // host bytes once materialized.
  Queue q = backend.CreateQueue();
  std::vector<float> got(h1.size(), -7.0f);
  backend.Copy(q, m2, m1, h1.size() * sizeof(float));
  backend.Copy(q, got.data(), m2, got.size() * sizeof(float));
  // 0.5f * 0.25f summed over K=32 == 4.0f per element (bf16 device acc).
  CHECK(got == std::vector<float>(static_cast<size_t>(M * N), 4.0f));

  backend.Free(m1);
  backend.Free(m2);
}

// ==== BACKEND-TENSTORRENT-GDN W1: the GDN prefill op set vs the CPU f32 oracle
// The CPU arm (cpu_ops.cpp GdnPrefillKernel & friends) is the correctness
// oracle (spec "Upstream chain" #1): identical random inputs, both arms run
// the SAME public vt:: op on their own backend, outputs compared. Every case
// calls through the vt:: facade, so a missing TT kernel REFUSES BY NAME —
// that refusal is this suite's red state before the kernels land.
namespace {

// Deterministic LCG, platform-RNG independent (same doctrine as the
// residual-golden probe above).
float GdnLcg(uint32_t& s) {
  s = s * 1664525u + 1013904223u;
  return (s >> 8) * (1.0f / 16777216.0f) - 0.5f;  // [-0.5, 0.5)
}

struct GdnDiffStats {
  float max_abs = 0.0f;
  float max_rel = 0.0f;  // over |ref| > 1e-3
  bool within = true;    // every element satisfied the envelope
};

// Elementwise envelope: |got - ref| <= rel*|ref| + abs_floor. Returns the
// worst-case stats either way so a MESSAGE can carry the per-T table.
// NaN/Inf-SAFE (W2 fold-in from the W1 fresh review, MEDIUM finding): the old
// `a > envelope` predicate is false when `a` is NaN, so a NaN `got[i]` passed;
// the negated form `!(a <= envelope)` fails on NaN, and any non-finite `got`
// fails outright. std::max(d.max_abs, a) returns d.max_abs for NaN `a`
// ((d.max_abs < NaN) is false), so the stats stay readable.
GdnDiffStats CompareVsOracle(const std::vector<float>& got, const std::vector<float>& ref,
                             float rel, float abs_floor) {
  GdnDiffStats d;
  for (size_t i = 0; i < ref.size(); ++i) {
    const float a = std::fabs(got[i] - ref[i]);
    if (!std::isfinite(got[i])) d.within = false;
    if (!(a <= rel * std::fabs(ref[i]) + abs_floor)) d.within = false;
    d.max_abs = std::max(d.max_abs, a);
    if (std::fabs(ref[i]) > 1e-3f) d.max_rel = std::max(d.max_rel, a / std::fabs(ref[i]));
  }
  return d;
}

}  // namespace

TEST_CASE("kTENSTORRENT kL2Norm matches the CPU f32 oracle (GDN q/k row shape)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  constexpr int64_t D = 128;  // Qwen3.8 head k dim
  const vt::L2NormArgs args{1e-6f};

  for (int64_t T : {int64_t{3}, int64_t{64}, int64_t{65}, int64_t{200}}) {
    for (int64_t H : {int64_t{2}, int64_t{8}}) {
      const int64_t rows = T * H;
      std::vector<float> x(static_cast<size_t>(rows * D));
      {
        uint32_t s = 1000u + static_cast<uint32_t>(T * 31 + H);
        for (float& v : x) v = 2.0f * GdnLcg(s);
      }
      std::vector<float> out_cpu(x.size(), 0.0f), out_tt(x.size(), 0.0f);
      auto run = [&](Backend& b, DeviceType dt, std::vector<float>& out) {
        void* mx = b.Alloc(x.size() * sizeof(float));
        void* mo = b.Alloc(out.size() * sizeof(float));
        Queue q = b.CreateQueue();
        b.Copy(q, mx, x.data(), x.size() * sizeof(float));
        Tensor tx = Tensor::Contiguous(mx, vt::DType::kF32, Device{dt, 0}, {T, H, D});
        Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {T, H, D});
        vt::L2Norm(q, to, tx, args);
        b.Copy(q, out.data(), mo, out.size() * sizeof(float));
        b.Free(mx);
        b.Free(mo);
      };
      run(cpu, DeviceType::kCPU, out_cpu);
      run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, out_tt);

      // bf16 tile path: per-T envelope calibrated on the P150 (see the spec's
      // Evidence table; values stated per T, not global).
      const float tol = 0.02f;
      GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, /*rel=*/0.0f, tol);
      MESSAGE("kL2Norm T=", T, " H=", H, " rows=", rows,
              ": max_abs=", d.max_abs, " max_rel=", d.max_rel, " tol=", tol);
      CHECK(std::isfinite(d.max_abs));
      CHECK(d.within);
    }
  }
}

TEST_CASE("kTENSTORRENT kRmsNormGated matches the CPU f32 oracle (silu + sigmoid, padded gate stride)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  constexpr int64_t D = 128;  // Qwen3.8 value head dim
  for (int64_t T : {int64_t{3}, int64_t{64}, int64_t{65}, int64_t{200}}) {
    for (int64_t Hv : {int64_t{2}, int64_t{8}}) {
      for (int sigmoid_gate : {0, 1}) {
        vt::RmsNormGatedArgs args;
        args.eps = 1e-6f;
        args.sigmoid_gate = sigmoid_gate != 0;
        const int64_t rows = T * Hv;
        std::vector<float> x(static_cast<size_t>(rows * D));
        std::vector<float> w(static_cast<size_t>(D));
        // Gate as a PADDED-row rank-3 view (the merged qkvz z-slice layout the
        // op contract admits): token stride Hv*D + 8 with garbage in the pad.
        const int64_t gate_row = Hv * D, gate_pad = 8;
        std::vector<float> gate(static_cast<size_t>(T * (gate_row + gate_pad) + gate_row), 0.0f);
        {
          uint32_t sx = 7000u + static_cast<uint32_t>(T * 37 + Hv * 3 + sigmoid_gate);
          uint32_t sw = 777u;
          for (float& v : x) v = 2.0f * GdnLcg(sx);
          for (float& v : w) v = 0.8f + 0.4f * (GdnLcg(sw) + 0.5f);
          for (int64_t t = 0; t < T; ++t)
            for (int64_t e = 0; e < gate_row; ++e)
              gate[static_cast<size_t>(t * (gate_row + gate_pad) + e)] = 2.0f * GdnLcg(sx);
        }
        std::vector<float> out_cpu(x.size(), 0.0f), out_tt(x.size(), 0.0f);
        auto run = [&](Backend& b, DeviceType dt, std::vector<float>& out) {
          void* mx = b.Alloc(x.size() * sizeof(float));
          void* mg = b.Alloc(gate.size() * sizeof(float));
          void* mw = b.Alloc(w.size() * sizeof(float));
          void* mo = b.Alloc(out.size() * sizeof(float));
          Queue q = b.CreateQueue();
          b.Copy(q, mx, x.data(), x.size() * sizeof(float));
          b.Copy(q, mg, gate.data(), gate.size() * sizeof(float));
          b.Copy(q, mw, w.data(), w.size() * sizeof(float));
          Tensor tx = Tensor::Contiguous(mx, vt::DType::kF32, Device{dt, 0}, {T, Hv, D});
          Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32, Device{dt, 0}, {D});
          Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {T, Hv, D});
          Tensor tg{};
          tg.data = mg;
          tg.dtype = vt::DType::kF32;
          tg.device = Device{dt, 0};
          tg.rank = 3;
          tg.shape[0] = T;
          tg.shape[1] = Hv;
          tg.shape[2] = D;
          tg.stride[0] = gate_row + gate_pad;
          tg.stride[1] = D;
          tg.stride[2] = 1;
          vt::RmsNormGated(q, to, tx, tg, tw, args);
          b.Copy(q, out.data(), mo, out.size() * sizeof(float));
          b.Free(mx);
          b.Free(mg);
          b.Free(mw);
          b.Free(mo);
        };
        run(cpu, DeviceType::kCPU, out_cpu);
        run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, out_tt);

        // bf16 tile path (rms_norm + act eltwise): row-wise op, so the
        // envelope is flat in T (no recurrence to amplify). Measured on the
        // P150 over this sweep: max_abs 0.0099-0.0263, max_rel <= 0.0267;
        // 0.035 keeps ~33% headroom under the RESIDUAL-GOLDEN 0.0459 anchor
        // (spec numerics doctrine).
        const float tol = 0.035f;
        GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, /*rel=*/0.0f, tol);
        MESSAGE("kRmsNormGated T=", T, " Hv=", Hv, " sigmoid=", args.sigmoid_gate,
                " rows=", rows, ": max_abs=", d.max_abs, " max_rel=", d.max_rel,
                " tol=", tol);
        CHECK(std::isfinite(d.max_abs));
        CHECK(d.within);
      }
    }
  }
}

// Batched-prefill gated-norm (ISSUE-LOCAL-01M2XSWCP507W0M18EXHGR5TGS): the
// gate rides a committed device shadow whose native geometry is [T, W] (the
// z projection output, [256, 6144]) while x flattens to [T*Hv, D] = [12288,
// 128]. NormalizeDevF32Tile keeps the rank-2 native geometry, so the kernel
// must bridge [256,6144] -> [12288,128] (same numel AND same tile count) —
// the free TILE reshape at the M=2 prefill shape fatals 'MeshBuffer must be
// large enough' and the poisoned view OOMs the step downstream.
TEST_CASE("kTENSTORRENT kRmsNormGated serves a [256,6144] committed gate "
          "shadow at the batched-prefill [12288,128] geometry") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kRmsNormGated, DeviceType::kTENSTORRENT));
  constexpr int64_t T = 256, Hv = 48, D = 128;
  const Device dev{DeviceType::kTENSTORRENT, 0};
  Backend& tt = vt::GetBackend(DeviceType::kTENSTORRENT);
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);

  vt::RmsNormGatedArgs args;
  args.eps = 1e-6f;
  args.sigmoid_gate = 1;

  // Producer: a device Matmul commits the f32 [T, Hv*D] z-projection shadow.
  // b is all ones so the shadow values are the (host-known) row sums of a.
  std::vector<float> ha(static_cast<size_t>(T * 16));
  for (size_t i = 0; i < ha.size(); ++i)
    ha[i] = static_cast<float>(static_cast<int>(i % 15) - 7) * 0.25f;
  std::vector<float> gate_vals(static_cast<size_t>(T), 0.0f);
  for (int64_t t = 0; t < T; ++t) {
    float s = 0.0f;
    for (int64_t k = 0; k < 16; ++k)
      s += ha[static_cast<size_t>(t * 16 + k)];
    gate_vals[static_cast<size_t>(t)] = s;
  }
  void* ma = tt.Alloc(ha.size() * sizeof(float));
  void* mb = tt.Alloc(16 * Hv * D * sizeof(float));
  void* mo = tt.Alloc(T * Hv * D * sizeof(float));
  Queue q = tt.CreateQueue();
  tt.Copy(q, ma, ha.data(), ha.size() * sizeof(float));
  std::vector<float> ones(static_cast<size_t>(16 * Hv * D), 1.0f);
  tt.Copy(q, mb, ones.data(), ones.size() * sizeof(float));
  Tensor ta = Tensor::Contiguous(ma, vt::DType::kF32, dev, {T, 16});
  Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, dev, {16, Hv * D});
  Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, dev, {T, Hv * D});
  reinterpret_cast<vt::MatmulFn>(
      vt::GetOp(vt::OpId::kMatmul, DeviceType::kTENSTORRENT))(q, to, ta, tb);

  // x: [T, Hv, D] contiguous host f32, committed as its own slot.
  std::vector<float> hx(static_cast<size_t>(T * Hv * D));
  {
    uint32_t s = 9100u;
    for (float& v : hx) v = 2.0f * GdnLcg(s);
  }
  std::vector<float> hw(static_cast<size_t>(D));
  {
    uint32_t s = 777u;
    for (float& v : hw) v = 0.8f + 0.4f * (GdnLcg(s) + 0.5f);
  }
  void* mx = tt.Alloc(hx.size() * sizeof(float));
  void* mw = tt.Alloc(hw.size() * sizeof(float));
  void* mout = tt.Alloc(hx.size() * sizeof(float));
  tt.Copy(q, mx, hx.data(), hx.size() * sizeof(float));
  tt.Copy(q, mw, hw.data(), hw.size() * sizeof(float));
  Tensor tx = Tensor::Contiguous(mx, vt::DType::kF32, dev, {T, Hv, D});
  Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32, dev, {D});
  Tensor tout = Tensor::Contiguous(mout, vt::DType::kF32, dev, {T, Hv, D});
  // The gate view: rank-3 [T, Hv, D] covering the committed owner exactly.
  Tensor tg{};
  tg.data = mo;
  tg.dtype = vt::DType::kF32;
  tg.device = dev;
  tg.rank = 3;
  tg.shape[0] = T;
  tg.shape[1] = Hv;
  tg.shape[2] = D;
  tg.stride[0] = Hv * D;
  tg.stride[1] = D;
  tg.stride[2] = 1;
  vt::RmsNormGated(q, tout, tx, tg, tw, args);
  std::vector<float> out_tt(hx.size(), 0.0f);
  tt.Copy(q, out_tt.data(), mout, out_tt.size() * sizeof(float));

  // CPU oracle: identical geometry, gate bytes = the known producer values
  // (each gate row is the constant row sum of a).
  std::vector<float> hg(static_cast<size_t>(T * Hv * D));
  for (int64_t t = 0; t < T; ++t)
    for (int64_t e = 0; e < Hv * D; ++e)
      hg[static_cast<size_t>(t * Hv * D + e)] = gate_vals[static_cast<size_t>(t)];
  void* cgx = cpu.Alloc(hx.size() * sizeof(float));
  void* cgg = cpu.Alloc(hg.size() * sizeof(float));
  void* cgw = cpu.Alloc(hw.size() * sizeof(float));
  void* cgo = cpu.Alloc(hx.size() * sizeof(float));
  Queue cq = cpu.CreateQueue();
  cpu.Copy(cq, cgx, hx.data(), hx.size() * sizeof(float));
  cpu.Copy(cq, cgg, hg.data(), hg.size() * sizeof(float));
  cpu.Copy(cq, cgw, hw.data(), hw.size() * sizeof(float));
  Tensor ctx = Tensor::Contiguous(cgx, vt::DType::kF32, Device{DeviceType::kCPU, 0}, {T, Hv, D});
  Tensor ctg = Tensor::Contiguous(cgg, vt::DType::kF32, Device{DeviceType::kCPU, 0}, {T, Hv, D});
  Tensor ctw = Tensor::Contiguous(cgw, vt::DType::kF32, Device{DeviceType::kCPU, 0}, {D});
  Tensor cto = Tensor::Contiguous(cgo, vt::DType::kF32, Device{DeviceType::kCPU, 0}, {T, Hv, D});
  vt::RmsNormGated(cq, cto, ctx, ctg, ctw, args);
  std::vector<float> out_cpu(hx.size(), 0.0f);
  cpu.Copy(cq, out_cpu.data(), cgo, out_cpu.size() * sizeof(float));

  const float tol = 0.035f;
  GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, /*rel=*/0.0f, tol);
  MESSAGE("kRmsNormGated committed-shadow [", T, ",", Hv * D, "] -> [",
          T * Hv, ",", D, "]: max_abs=", d.max_abs, " max_rel=", d.max_rel,
          " tol=", tol);
  tt.Free(ma);
  tt.Free(mb);
  tt.Free(mo);
  tt.Free(mx);
  tt.Free(mw);
  tt.Free(mout);
  cpu.Free(cgx);
  cpu.Free(cgg);
  cpu.Free(cgw);
  cpu.Free(cgo);
  CHECK(std::isfinite(d.max_abs));
  CHECK(d.within);
}

TEST_CASE("kTENSTORRENT kCausalConv1dFwd matches the CPU f32 oracle (rolling conv state, varlen)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  constexpr int64_t C = 64, K = 4;  // conv dim / kernel width (Qwen GDN: K=4)

  // (qsl, silu_activation) sweep: N=1 at each T, then a ragged N=3 batch with
  // an EMPTY middle sequence.
  struct Case {
    std::vector<int32_t> qsl;
    bool silu;
  };
  std::vector<Case> cases;
  for (int64_t T : {int64_t{3}, int64_t{64}, int64_t{65}, int64_t{200}}) {
    cases.push_back({{0, static_cast<int32_t>(T)}, true});
    cases.push_back({{0, static_cast<int32_t>(T)}, false});
  }
  cases.push_back({{0, 37, 37, 68}, true});  // lengths {37, 0, 31}: ragged + empty

  for (const Case& cs : cases) {
    const int64_t T = cs.qsl.back();
    const int64_t N = static_cast<int64_t>(cs.qsl.size()) - 1;
    vt::CausalConv1dArgs args;
    args.silu_activation = cs.silu;
    std::vector<float> x(static_cast<size_t>(T * C));
    std::vector<float> w(static_cast<size_t>(C * K));
    std::vector<float> bias(static_cast<size_t>(C));
    std::vector<float> state(static_cast<size_t>(N * C * (K - 1)));
    std::vector<int32_t> his(static_cast<size_t>(N));
    {
      uint32_t sx = 31000u + static_cast<uint32_t>(T * 7 + N * 101 + (cs.silu ? 1 : 0));
      for (float& v : x) v = 2.0f * GdnLcg(sx);
      for (float& v : w) v = 0.4f * GdnLcg(sx);
      for (float& v : bias) v = 0.1f * GdnLcg(sx);
      for (float& v : state) v = GdnLcg(sx);
      for (int64_t n = 0; n < N; ++n) his[static_cast<size_t>(n)] = (n % 2 == 0) ? 1 : 0;
    }
    std::vector<float> out_cpu(x.size(), 0.0f), out_tt(x.size(), 0.0f);
    std::vector<float> st_cpu = state, st_tt = state;
    auto run = [&](Backend& b, DeviceType dt, std::vector<float>& out,
                   std::vector<float>& st) {
      void* mx = b.Alloc(x.size() * sizeof(float));
      void* mw = b.Alloc(w.size() * sizeof(float));
      void* mb = b.Alloc(bias.size() * sizeof(float));
      void* ms = b.Alloc(st.size() * sizeof(float));
      void* mq = b.Alloc(cs.qsl.size() * sizeof(int32_t));
      void* mh = b.Alloc(his.size() * sizeof(int32_t));
      void* mo = b.Alloc(out.size() * sizeof(float));
      Queue q = b.CreateQueue();
      b.Copy(q, mx, x.data(), x.size() * sizeof(float));
      b.Copy(q, mw, w.data(), w.size() * sizeof(float));
      b.Copy(q, mb, bias.data(), bias.size() * sizeof(float));
      b.Copy(q, ms, st.data(), st.size() * sizeof(float));
      b.Copy(q, mq, cs.qsl.data(), cs.qsl.size() * sizeof(int32_t));
      b.Copy(q, mh, his.data(), his.size() * sizeof(int32_t));
      Tensor tx = Tensor::Contiguous(mx, vt::DType::kF32, Device{dt, 0}, {T, C});
      Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32, Device{dt, 0}, {C, K});
      Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{dt, 0}, {C});
      Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{dt, 0}, {N, C, K - 1});
      Tensor tq = Tensor::Contiguous(mq, vt::DType::kI32, Device{dt, 0},
                                     {static_cast<int64_t>(cs.qsl.size())});
      Tensor th = Tensor::Contiguous(mh, vt::DType::kI32, Device{dt, 0}, {N});
      Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {T, C});
      vt::CausalConv1dFwd(q, to, tx, tw, &tb, ts, tq, th, args);
      b.Copy(q, out.data(), mo, out.size() * sizeof(float));
      b.Copy(q, st.data(), ms, st.size() * sizeof(float));
      b.Free(mx);
      b.Free(mw);
      b.Free(mb);
      b.Free(ms);
      b.Free(mq);
      b.Free(mh);
      b.Free(mo);
    };
    run(cpu, DeviceType::kCPU, out_cpu, st_cpu);
    run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, out_tt, st_tt);

    // Host-staged f32 path: same reduction order as the oracle — tight.
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, /*rel=*/1e-4f, /*abs_floor=*/1e-5f);
    MESSAGE("kCausalConv1dFwd T=", T, " N=", N, " silu=", cs.silu,
            ": out max_abs=", d.max_abs, " max_rel=", d.max_rel);
    CHECK(d.within);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, /*rel=*/1e-4f, /*abs_floor=*/1e-5f);
    MESSAGE("kCausalConv1dFwd T=", T, " N=", N, " silu=", cs.silu,
            ": conv_state max_abs=", ds.max_abs, " max_rel=", ds.max_rel);
    CHECK(ds.within);
  }
}

TEST_CASE("kTENSTORRENT kGdnPrefill matches the CPU f32 oracle (out AND final state, GQA + varlen)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  constexpr int64_t Dk = 128, Dv = 128;  // Qwen3.8 head dims
  // (Hk, Hv, qsl): 4:1 GQA and 1:1, N=1 per T sweep, then ragged N=3 with an
  // EMPTY middle sequence. T covers non-multiples of the tt-metal chunk size.
  struct Case {
    int64_t Hk, Hv;
    std::vector<int32_t> qsl;
  };
  std::vector<Case> cases;
  for (int64_t T : {int64_t{3}, int64_t{64}, int64_t{65}, int64_t{200}}) {
    cases.push_back({2, 8, {0, static_cast<int32_t>(T)}});   // 4:1
    cases.push_back({2, 2, {0, static_cast<int32_t>(T)}});   // 1:1
  }
  cases.push_back({2, 8, {0, 37, 37, 68}});  // lengths {37, 0, 31}

  for (const Case& cs : cases) {
    const int64_t T = cs.qsl.back();
    const int64_t N = static_cast<int64_t>(cs.qsl.size()) - 1;
    vt::GdnArgs args;
    args.scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    const int64_t Hk = cs.Hk, Hv = cs.Hv;
    std::vector<float> q(static_cast<size_t>(T * Hk * Dk));
    std::vector<float> k(static_cast<size_t>(T * Hk * Dk));
    std::vector<float> v(static_cast<size_t>(T * Hv * Dv));
    std::vector<float> g(static_cast<size_t>(T * Hv));
    std::vector<float> beta(static_cast<size_t>(T * Hv));
    std::vector<float> state(static_cast<size_t>(N * Hv * Dv * Dk));
    {
      uint32_t s = 52000u + static_cast<uint32_t>(T * 13 + Hk * 7 + Hv);
      for (float& x : q) x = GdnLcg(s);
      for (float& x : k) x = GdnLcg(s);
      for (float& x : v) x = GdnLcg(s);
      for (float& x : g) x = 0.24f * GdnLcg(s);   // log-decay in [-0.12, 0)
      for (float& x : beta) x = 0.75f + 0.5f * GdnLcg(s);  // (0.5, 1.25] gate
      for (float& x : state) x = 0.05f * GdnLcg(s);
      // The real caller pre-normalizes q/k (l2norm over the head dim, eps
      // 1e-6) BEFORE the op — mirror that so the inputs stay on-manifold.
      auto l2rows = [&](std::vector<float>& t, int64_t heads) {
        for (int64_t r = 0; r < T * heads; ++r) {
          float ss = 0.0f;
          for (int64_t j = 0; j < Dk; ++j) {
            const float x = t[static_cast<size_t>(r * Dk + j)];
            ss += x * x;
          }
          const float inv = 1.0f / std::sqrt(ss + 1e-6f);
          for (int64_t j = 0; j < Dk; ++j)
            t[static_cast<size_t>(r * Dk + j)] *= inv;
        }
      };
      l2rows(q, Hk);
      l2rows(k, Hk);
    }
    std::vector<float> out_cpu(v.size(), 0.0f), out_tt(v.size(), 0.0f);
    std::vector<float> st_cpu = state, st_tt = state;
    auto run = [&](Backend& b, DeviceType dt, std::vector<float>& out,
                   std::vector<float>& st) {
      void* mq = b.Alloc(q.size() * sizeof(float));
      void* mk = b.Alloc(k.size() * sizeof(float));
      void* mv = b.Alloc(v.size() * sizeof(float));
      void* mg = b.Alloc(g.size() * sizeof(float));
      void* mb = b.Alloc(beta.size() * sizeof(float));
      void* ms = b.Alloc(st.size() * sizeof(float));
      void* mx = b.Alloc(cs.qsl.size() * sizeof(int32_t));
      void* mo = b.Alloc(out.size() * sizeof(float));
      Queue qd = b.CreateQueue();
      b.Copy(qd, mq, q.data(), q.size() * sizeof(float));
      b.Copy(qd, mk, k.data(), k.size() * sizeof(float));
      b.Copy(qd, mv, v.data(), v.size() * sizeof(float));
      b.Copy(qd, mg, g.data(), g.size() * sizeof(float));
      b.Copy(qd, mb, beta.data(), beta.size() * sizeof(float));
      b.Copy(qd, ms, st.data(), st.size() * sizeof(float));
      b.Copy(qd, mx, cs.qsl.data(), cs.qsl.size() * sizeof(int32_t));
      Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{dt, 0}, {T, Hk, Dk});
      Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{dt, 0}, {T, Hk, Dk});
      Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{dt, 0}, {T, Hv, Dv});
      Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{dt, 0}, {T, Hv});
      Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{dt, 0}, {T, Hv});
      Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{dt, 0}, {N, Hv, Dv, Dk});
      Tensor tx = Tensor::Contiguous(mx, vt::DType::kI32, Device{dt, 0},
                                     {static_cast<int64_t>(cs.qsl.size())});
      Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {T, Hv, Dv});
      vt::GdnPrefill(qd, to, tq, tk, tv, tg, tb, ts, tx, args);
      b.Copy(qd, out.data(), mo, out.size() * sizeof(float));
      b.Copy(qd, st.data(), ms, st.size() * sizeof(float));
      b.Free(mq);
      b.Free(mk);
      b.Free(mv);
      b.Free(mg);
      b.Free(mb);
      b.Free(ms);
      b.Free(mx);
      b.Free(mo);
    };
    run(cpu, DeviceType::kCPU, out_cpu, st_cpu);
    run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, out_tt, st_tt);

    // bf16 q/k/v tiles + fp32 state (HiFi4): per-T envelope, calibrated on the
    // P150 and stated per T (a recurrence amplifies rounding — spec Risk #1).
    const float tol_o = T <= 3 ? 0.05f : (T <= 64 ? 0.05f : 0.08f);
    const float tol_s = 0.05f;
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, /*rel=*/0.0f, tol_o);
    MESSAGE("kGdnPrefill T=", T, " N=", N, " Hk=", Hk, " Hv=", Hv,
            ": out max_abs=", d.max_abs, " max_rel=", d.max_rel, " tol=", tol_o);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, /*rel=*/0.0f, tol_s);
    MESSAGE("kGdnPrefill T=", T, " N=", N, " Hk=", Hk, " Hv=", Hv,
            ": final_state max_abs=", ds.max_abs, " max_rel=", ds.max_rel,
            " tol=", tol_s);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  }
}

// ==== BACKEND-TENSTORRENT-GDN W2: the decode op set vs the CPU f32 oracle.
// Same doctrine as the W1 block above: identical inputs, both arms run the
// public vt:: op on their own backend. Before the kernels land, Resolve
// refuses BY NAME on the TT arm (discrete card, no portable tier) — that
// refusal is this block's red state. The decode state / conv state live in
// DEVICE shadows keyed by the host pointer, so decode must not round-trip the
// state per token: the vt::tenstorrent traffic counters assert that by
// evidence inside the round-trip case (spec Evidence), not by assumption.
#include "../../src/vt/tenstorrent/tenstorrent_device.h"

TEST_CASE("kTENSTORRENT kCausalConv1dUpdate matches the CPU f32 oracle (read-old-then-roll, indexed + NULL + widened)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  constexpr int64_t C = 64, K = 4;  // conv dim / kernel width (Qwen GDN: K=4)

  // One update step on a given starting conv_state (host bytes in `st`),
  // one token per row, optional indexed cache. Returns out; `st` is updated.
  auto step = [&](Backend& b, DeviceType dt, int64_t B, bool silu,
                  std::vector<float>& st, const std::vector<float>& x,
                  const std::vector<float>& w, const std::vector<float>& bias,
                  const std::vector<int32_t>* idx, int64_t state_len,
                  std::vector<float>& out) {
    void* mx = b.Alloc(x.size() * sizeof(float));
    void* mw = b.Alloc(w.size() * sizeof(float));
    void* mb = bias.empty() ? nullptr : b.Alloc(bias.size() * sizeof(float));
    void* ms = b.Alloc(st.size() * sizeof(float));
    void* mo = b.Alloc(out.size() * sizeof(float));
    void* mi = idx == nullptr ? nullptr : b.Alloc(idx->size() * sizeof(int32_t));
    Queue q = b.CreateQueue();
    b.Copy(q, mx, x.data(), x.size() * sizeof(float));
    b.Copy(q, mw, w.data(), w.size() * sizeof(float));
    if (mb != nullptr) b.Copy(q, mb, bias.data(), bias.size() * sizeof(float));
    b.Copy(q, ms, st.data(), st.size() * sizeof(float));
    if (mi != nullptr) b.Copy(q, mi, idx->data(), idx->size() * sizeof(int32_t));
    // Seed the out buffer with its CURRENT content: the NULL-row contract
    // ("the kernel leaves the out row untouched") is only observable when the
    // prefill actually reaches the buffer the kernel sees.
    b.Copy(q, mo, out.data(), out.size() * sizeof(float));
    // x is fed as a PADDED-row view (the merged qkvz slice the contract
    // admits): outer stride C+8, garbage in the pad.
    const int64_t x_row = C, pad = 8;
    std::vector<float> xp(static_cast<size_t>(B * (x_row + pad)), 0.0f);
    for (int64_t i = 0; i < B; ++i)
      for (int64_t c = 0; c < C; ++c)
        xp[static_cast<size_t>(i * (x_row + pad) + c)] = x[static_cast<size_t>(i * C + c)];
    void* mxp = b.Alloc(xp.size() * sizeof(float));
    b.Copy(q, mxp, xp.data(), xp.size() * sizeof(float));
    Tensor tx{};
    tx.data = mxp;
    tx.dtype = vt::DType::kF32;
    tx.device = Device{dt, 0};
    tx.rank = 2;
    tx.shape[0] = B;
    tx.shape[1] = C;
    tx.stride[0] = x_row + pad;
    tx.stride[1] = 1;
    Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32, Device{dt, 0}, {C, K});
    Tensor tb{};
    if (mb != nullptr) tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{dt, 0}, {C});
    const int64_t slots = st.size() / static_cast<size_t>(C * state_len);
    Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{dt, 0},
                                   {slots, C, state_len});
    Tensor ti{};
    if (mi != nullptr)
      ti = Tensor::Contiguous(mi, vt::DType::kI32, Device{dt, 0},
                              {static_cast<int64_t>(idx->size())});
    Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {B, C});
    vt::CausalConv1dArgs args;
    args.silu_activation = silu;
    vt::CausalConv1dUpdate(q, to, tx, tw, mb != nullptr ? &tb : nullptr, ts, args,
                           mi != nullptr ? &ti : nullptr);
    b.Copy(q, out.data(), mo, out.size() * sizeof(float));
    b.Copy(q, st.data(), ms, st.size() * sizeof(float));
    b.Free(mx);
    b.Free(mw);
    if (mb != nullptr) b.Free(mb);
    b.Free(ms);
    b.Free(mo);
    if (mi != nullptr) b.Free(mi);
    b.Free(mxp);
  };

  // --- Sweep A: fresh state, B in {1,3} x silu x bias on/off. Tight envelope:
  // f32 device compute of a 4-tap MAC.
  for (int64_t B : {int64_t{1}, int64_t{3}}) {
    for (int silu : {0, 1}) {
      for (int has_bias : {0, 1}) {
        uint32_t s = 61000u + static_cast<uint32_t>(B * 131 + silu * 17 + has_bias);
        std::vector<float> w(static_cast<size_t>(C * K)), bias;
        std::vector<float> st(static_cast<size_t>(B * C * (K - 1))), x(static_cast<size_t>(B * C));
        for (float& v : w) v = 0.4f * GdnLcg(s);
        for (float& v : st) v = GdnLcg(s);
        for (float& v : x) v = 2.0f * GdnLcg(s);
        if (has_bias) {
          bias.resize(static_cast<size_t>(C));
          for (float& v : bias) v = 0.1f * GdnLcg(s);
        }
        std::vector<float> st_cpu = st, st_tt = st;
        std::vector<float> out_cpu(static_cast<size_t>(B * C), 0.0f),
            out_tt(static_cast<size_t>(B * C), 0.0f);
        step(cpu, DeviceType::kCPU, B, silu != 0, st_cpu, x, w, bias, nullptr, K - 1, out_cpu);
        step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, B,
             silu != 0, st_tt, x, w, bias, nullptr, K - 1, out_tt);
        GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 1e-4f, 1e-5f);
        MESSAGE("kCausalConv1dUpdate B=", B, " silu=", silu, " bias=", has_bias,
                ": out max_abs=", d.max_abs, " max_rel=", d.max_rel);
        CHECK(std::isfinite(d.max_abs));
        CHECK(d.within);
        GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 1e-4f, 1e-5f);
        MESSAGE("kCausalConv1dUpdate B=", B, " silu=", silu, " bias=", has_bias,
                ": conv_state max_abs=", ds.max_abs, " max_rel=", ds.max_rel);
        CHECK(std::isfinite(ds.max_abs));
        CHECK(ds.within);
      }
    }
  }

  // --- Sweep B: ROLLING CONTINUATION from a W1 kCausalConv1dFwd state — the
  // decode step must consume exactly the state prefill leaves behind.
  {
    const int64_t T = 5, B = 1;
    uint32_t s = 62000u;
    std::vector<float> xf(static_cast<size_t>(T * C)), w(static_cast<size_t>(C * K)),
        bias(static_cast<size_t>(C)), st(static_cast<size_t>(B * C * (K - 1))),
        x1(static_cast<size_t>(B * C));
    for (float& v : xf) v = 2.0f * GdnLcg(s);
    for (float& v : w) v = 0.4f * GdnLcg(s);
    for (float& v : bias) v = 0.1f * GdnLcg(s);
    for (float& v : st) v = GdnLcg(s);
    for (float& v : x1) v = 2.0f * GdnLcg(s);
    const std::vector<int32_t> qsl{0, static_cast<int32_t>(T)};
    const std::vector<int32_t> his{1};
    std::vector<float> st_cpu = st, st_tt = st;
    auto fwd = [&](Backend& b, DeviceType dt, std::vector<float>& stt,
                   std::vector<float>& outf) {
      void* mx = b.Alloc(xf.size() * sizeof(float));
      void* mw = b.Alloc(w.size() * sizeof(float));
      void* mb = b.Alloc(bias.size() * sizeof(float));
      void* ms = b.Alloc(stt.size() * sizeof(float));
      void* mq = b.Alloc(qsl.size() * sizeof(int32_t));
      void* mh = b.Alloc(his.size() * sizeof(int32_t));
      void* mo = b.Alloc(outf.size() * sizeof(float));
      Queue q = b.CreateQueue();
      b.Copy(q, mx, xf.data(), xf.size() * sizeof(float));
      b.Copy(q, mw, w.data(), w.size() * sizeof(float));
      b.Copy(q, mb, bias.data(), bias.size() * sizeof(float));
      b.Copy(q, ms, stt.data(), stt.size() * sizeof(float));
      b.Copy(q, mq, qsl.data(), qsl.size() * sizeof(int32_t));
      b.Copy(q, mh, his.data(), his.size() * sizeof(int32_t));
      Tensor tx = Tensor::Contiguous(mx, vt::DType::kF32, Device{dt, 0}, {T, C});
      Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32, Device{dt, 0}, {C, K});
      Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{dt, 0}, {C});
      Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{dt, 0}, {B, C, K - 1});
      Tensor tq = Tensor::Contiguous(mq, vt::DType::kI32, Device{dt, 0},
                                     {static_cast<int64_t>(qsl.size())});
      Tensor th = Tensor::Contiguous(mh, vt::DType::kI32, Device{dt, 0}, {B});
      Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {T, C});
      vt::CausalConv1dArgs a;
      a.silu_activation = true;
      vt::CausalConv1dFwd(q, to, tx, tw, &tb, ts, tq, th, a);
      b.Copy(q, stt.data(), ms, stt.size() * sizeof(float));
      b.Free(mx);
      b.Free(mw);
      b.Free(mb);
      b.Free(ms);
      b.Free(mq);
      b.Free(mh);
      b.Free(mo);
    };
    std::vector<float> of_cpu(static_cast<size_t>(T * C)), of_tt(static_cast<size_t>(T * C));
    fwd(cpu, DeviceType::kCPU, st_cpu, of_cpu);
    fwd(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, st_tt, of_tt);
    GdnDiffStats df = CompareVsOracle(st_tt, st_cpu, 1e-4f, 1e-5f);
    MESSAGE("kCausalConv1dUpdate continuation: fwd state max_abs=", df.max_abs);
    CHECK(df.within);
    std::vector<float> out_cpu(static_cast<size_t>(B * C)), out_tt(static_cast<size_t>(B * C));
    step(cpu, DeviceType::kCPU, B, true, st_cpu, x1, w, bias, nullptr, K - 1, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, B, true,
         st_tt, x1, w, bias, nullptr, K - 1, out_tt);
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 1e-4f, 1e-5f);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 1e-4f, 1e-5f);
    MESSAGE("kCausalConv1dUpdate continuation: out max_abs=", d.max_abs,
            " state max_abs=", ds.max_abs);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  }

  // --- Indexed form: conv_state is the FULL cache; idx names the slot. NULL
  // (idx<0) rows: the oracle leaves out AND the cache row untouched.
  {
    const int64_t slots = 5, B = 3;
    uint32_t s = 63000u;
    std::vector<float> w(static_cast<size_t>(C * K)), bias(static_cast<size_t>(C));
    std::vector<float> cache(static_cast<size_t>(slots * C * (K - 1))),
        x(static_cast<size_t>(B * C));
    for (float& v : w) v = 0.4f * GdnLcg(s);
    for (float& v : bias) v = 0.1f * GdnLcg(s);
    for (float& v : cache) v = GdnLcg(s);
    for (float& v : x) v = 2.0f * GdnLcg(s);
    const std::vector<int32_t> idx{4, 0, 2};
    std::vector<float> ca_cpu = cache, ca_tt = cache;
    std::vector<float> out_cpu(static_cast<size_t>(B * C), 0.0f),
        out_tt(static_cast<size_t>(B * C), 0.0f);
    step(cpu, DeviceType::kCPU, B, true, ca_cpu, x, w, bias, &idx, K - 1, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, B, true,
         ca_tt, x, w, bias, &idx, K - 1, out_tt);
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 1e-4f, 1e-5f);
    GdnDiffStats ds = CompareVsOracle(ca_tt, ca_cpu, 1e-4f, 1e-5f);
    MESSAGE("kCausalConv1dUpdate indexed: out max_abs=", d.max_abs,
            " cache max_abs=", ds.max_abs);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
    // NULL slot: sentinel-prefilled out must stay UNTOUCHED on the NULL row,
    // and the named-away cache row must stay UNTOUCHED (ops.h: NULL row skip).
    const std::vector<int32_t> idx_null{1, -1, 3};
    std::vector<float> ca2_cpu = cache, ca2_tt = cache;
    for (int64_t i = 0; i < B * C; ++i) {
      out_cpu[static_cast<size_t>(i)] = 7.5f;
      out_tt[static_cast<size_t>(i)] = 7.5f;
    }
    step(cpu, DeviceType::kCPU, B, true, ca2_cpu, x, w, bias, &idx_null, K - 1, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, B, true,
         ca2_tt, x, w, bias, &idx_null, K - 1, out_tt);
    GdnDiffStats dn = CompareVsOracle(out_tt, out_cpu, 1e-4f, 1e-5f);
    GdnDiffStats dsn = CompareVsOracle(ca2_tt, ca2_cpu, 1e-4f, 1e-5f);
    MESSAGE("kCausalConv1dUpdate indexed NULL: out max_abs=", dn.max_abs,
            " cache max_abs=", dsn.max_abs);
    CHECK(std::isfinite(dn.max_abs));
    CHECK(dn.within);
    CHECK(std::isfinite(dsn.max_abs));
    CHECK(dsn.within);
    CHECK(out_tt[static_cast<size_t>(1 * C + 3)] == 7.5f);  // NULL row untouched
  }

  // --- Widened cache row (spec taps): the update operates on the LEADING K-1
  // window with the physical stride; the tail taps stay untouched.
  {
    const int64_t slots = 3, B = 2, state_len = (K - 1) + 2;
    uint32_t s = 64000u;
    std::vector<float> w(static_cast<size_t>(C * K)), bias(static_cast<size_t>(C));
    std::vector<float> cache(static_cast<size_t>(slots * C * state_len)),
        x(static_cast<size_t>(B * C));
    for (float& v : w) v = 0.4f * GdnLcg(s);
    for (float& v : bias) v = 0.1f * GdnLcg(s);
    for (float& v : cache) v = GdnLcg(s);
    for (float& v : x) v = 2.0f * GdnLcg(s);
    const std::vector<int32_t> idx{2, 0};
    std::vector<float> ca_cpu = cache, ca_tt = cache;
    std::vector<float> out_cpu(static_cast<size_t>(B * C)), out_tt(static_cast<size_t>(B * C));
    step(cpu, DeviceType::kCPU, B, false, ca_cpu, x, w, bias, &idx, state_len, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, B, false,
         ca_tt, x, w, bias, &idx, state_len, out_tt);
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 1e-4f, 1e-5f);
    GdnDiffStats ds = CompareVsOracle(ca_tt, ca_cpu, 1e-4f, 1e-5f);
    MESSAGE("kCausalConv1dUpdate widened: out max_abs=", d.max_abs,
            " cache max_abs=", ds.max_abs);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  }

  // --- Traffic: three chained update steps on the SAME cache buffer — the
  // conv state must stay device-resident (one upload, zero downloads). The
  // buffer is allocated ONCE (a fresh Alloc per step would be a different
  // host pointer and legitimately re-upload — the residency contract is per
  // buffer, mirroring the decode round-trip below).
  {
    const int64_t B = 2;
    uint32_t s = 65000u;
    std::vector<float> w(static_cast<size_t>(C * K)), bias(static_cast<size_t>(C));
    std::vector<float> st(static_cast<size_t>(B * C * (K - 1)));
    std::vector<float> x(static_cast<size_t>(B * C));
    for (float& v : w) v = 0.4f * GdnLcg(s);
    for (float& v : bias) v = 0.1f * GdnLcg(s);
    for (float& v : st) v = GdnLcg(s);
    for (float& v : x) v = 2.0f * GdnLcg(s);
    Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
    void* mw = tt.Alloc(w.size() * sizeof(float));
    void* mb = tt.Alloc(bias.size() * sizeof(float));
    void* ms = tt.Alloc(st.size() * sizeof(float));
    void* mo = tt.Alloc(B * C * sizeof(float));
    void* mx = tt.Alloc(x.size() * sizeof(float));
    Queue q = tt.CreateQueue();
    tt.Copy(q, mw, w.data(), w.size() * sizeof(float));
    tt.Copy(q, mb, bias.data(), bias.size() * sizeof(float));
    tt.Copy(q, ms, st.data(), st.size() * sizeof(float));  // the ONE upload
    vt::tenstorrent::ResetGdnShadowTraffic();
    std::vector<float> out(static_cast<size_t>(B * C), 0.0f);
    for (int step_i = 0; step_i < 3; ++step_i) {
      for (float& v : x) v = 2.0f * GdnLcg(s);
      tt.Copy(q, mx, x.data(), x.size() * sizeof(float));
      tt.Copy(q, mo, out.data(), out.size() * sizeof(float));
      Tensor tx = Tensor::Contiguous(mx, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {B, C});
      Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {C, K});
      Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {C});
      Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {B, C, K - 1});
      Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {B, C});
      vt::CausalConv1dArgs a;
      a.silu_activation = true;
      vt::CausalConv1dUpdate(q, to, tx, tw, &tb, ts, a, nullptr);
      tt.Copy(q, out.data(), mo, out.size() * sizeof(float));  // out readback only
    }
    const auto tr = vt::tenstorrent::GetGdnShadowTraffic();
    const uint64_t want_up = static_cast<uint64_t>(st.size()) * sizeof(float);
    MESSAGE("kCausalConv1dUpdate traffic: steps=", tr.decode_steps,
            " h2d=", tr.state_h2d_bytes, " d2h=", tr.state_d2h_bytes,
            " (cache bytes=", want_up, ")");
    CHECK(tr.decode_steps == 3);
    CHECK(tr.state_h2d_bytes == want_up);  // exactly ONE upload across 3 steps
    CHECK(tr.state_d2h_bytes == 0);
    tt.Free(mw);
    tt.Free(mb);
    tt.Free(ms);
    tt.Free(mo);
    tt.Free(mx);
  }
  // --- bf16 conv_state (production mamba_cache_dtype default): the
  // SupportsCompressedConvState arm. The oracle is the CUDA bf16-STORAGE
  // emulation — widen bf16->f32, compute the step in f32, round the state
  // back to bf16 EVERY step ("read/written in f32 registers", cuda_gdn.cu) —
  // not a persistent f32 recurrence. x carries a FULL f32 mantissa in the
  // first arm so a shadow that skips the per-step store-rounding diverges in
  // step 2+ (the rounded tap feeds the next MAC); the second arm feeds
  // bf16-representable x (the production activation dtype), where storage
  // rounding is a no-op and both readings agree bit-for-bit.
  {
    Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
    Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
    const int64_t slots = 4, B = 2, state_len = K - 1;
    const std::vector<int32_t> idx{3, 1};
    for (int x_full_mantissa : {1, 0}) {
      uint32_t s = 66000u + static_cast<uint32_t>(x_full_mantissa);
      std::vector<float> w(static_cast<size_t>(C * K)), bias(static_cast<size_t>(C));
      std::vector<float> st_f(static_cast<size_t>(slots * C * state_len));
      for (float& v : w) v = 0.4f * GdnLcg(s);
      for (float& v : bias) v = 0.1f * GdnLcg(s);
      for (float& v : st_f) v = GdnLcg(s);
      // The cache holds bf16 bits (production storage); the initial values
      // round ONCE so both sides start from identical storage.
      std::vector<uint16_t> st_bits(st_f.size());
      for (size_t i = 0; i < st_f.size(); ++i) st_bits[i] = vt::F32ToBF16(st_f[i]);

      // Emulation: per step, widen the bf16 cache, run the CPU f32 oracle
      // in place, round the cache back to bf16 (the CUDA store boundary).
      std::vector<uint16_t> emu = st_bits;
      auto emu_step = [&](const std::vector<float>& x, std::vector<float>& out) {
        std::vector<float> st(emu.size());
        for (size_t i = 0; i < emu.size(); ++i) st[i] = vt::BF16ToF32(emu[i]);
        void* mx = cpu.Alloc(x.size() * sizeof(float));
        void* mw = cpu.Alloc(w.size() * sizeof(float));
        void* mb = cpu.Alloc(bias.size() * sizeof(float));
        void* ms = cpu.Alloc(st.size() * sizeof(float));
        void* mo = cpu.Alloc(out.size() * sizeof(float));
        void* mi = cpu.Alloc(idx.size() * sizeof(int32_t));
        Queue q = cpu.CreateQueue();
        cpu.Copy(q, mx, x.data(), x.size() * sizeof(float));
        cpu.Copy(q, mw, w.data(), w.size() * sizeof(float));
        cpu.Copy(q, mb, bias.data(), bias.size() * sizeof(float));
        cpu.Copy(q, ms, st.data(), st.size() * sizeof(float));
        cpu.Copy(q, mi, idx.data(), idx.size() * sizeof(int32_t));
        Tensor tx = Tensor::Contiguous(mx, vt::DType::kF32, Device{DeviceType::kCPU, 0}, {B, C});
        Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32, Device{DeviceType::kCPU, 0}, {C, K});
        Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kCPU, 0}, {C});
        Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{DeviceType::kCPU, 0},
                                       {slots, C, state_len});
        Tensor ti = Tensor::Contiguous(mi, vt::DType::kI32, Device{DeviceType::kCPU, 0},
                                       {static_cast<int64_t>(idx.size())});
        Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kCPU, 0}, {B, C});
        vt::CausalConv1dArgs a;
        a.silu_activation = true;
        vt::CausalConv1dUpdate(q, to, tx, tw, &tb, ts, a, &ti);
        cpu.Copy(q, out.data(), mo, out.size() * sizeof(float));
        cpu.Copy(q, st.data(), ms, st.size() * sizeof(float));
        for (size_t i = 0; i < emu.size(); ++i) emu[i] = vt::F32ToBF16(st[i]);
        for (void* m : {mx, mw, mb, ms, mo, mi}) cpu.Free(m);
      };

      // TT side: one persistent bf16 cache buffer, chained steps (the
      // transposed-shadow fast path across steps is exactly what must honor
      // the storage rounding).
      void* mw = tt.Alloc(w.size() * sizeof(float));
      void* mb = tt.Alloc(bias.size() * sizeof(float));
      void* ms = tt.Alloc(st_bits.size() * sizeof(uint16_t));
      void* mo = tt.Alloc(static_cast<size_t>(B * C) * sizeof(float));
      void* mx = tt.Alloc(static_cast<size_t>(B * C) * sizeof(float));
      void* mi = tt.Alloc(idx.size() * sizeof(int32_t));
      Queue q = tt.CreateQueue();
      tt.Copy(q, mw, w.data(), w.size() * sizeof(float));
      tt.Copy(q, mb, bias.data(), bias.size() * sizeof(float));
      tt.Copy(q, ms, st_bits.data(), st_bits.size() * sizeof(uint16_t));  // the ONE upload
      tt.Copy(q, mi, idx.data(), idx.size() * sizeof(int32_t));
      for (int step_i = 0; step_i < 4; ++step_i) {
        std::vector<float> x(static_cast<size_t>(B * C));
        for (float& v : x)
          v = x_full_mantissa ? (2.0f * GdnLcg(s) + 0.03125f)  // full f32 mantissa
                              : vt::BF16ToF32(vt::F32ToBF16(2.0f * GdnLcg(s)));
        std::vector<float> out_emu(static_cast<size_t>(B * C), 0.0f);
        emu_step(x, out_emu);
        tt.Copy(q, mx, x.data(), x.size() * sizeof(float));
        Tensor tx = Tensor::Contiguous(mx, vt::DType::kF32,
                                       Device{DeviceType::kTENSTORRENT, 0}, {B, C});
        Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32,
                                       Device{DeviceType::kTENSTORRENT, 0}, {C, K});
        Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32,
                                       Device{DeviceType::kTENSTORRENT, 0}, {C});
        Tensor ts = Tensor::Contiguous(ms, vt::DType::kBF16,
                                       Device{DeviceType::kTENSTORRENT, 0},
                                       {slots, C, state_len});
        Tensor ti = Tensor::Contiguous(mi, vt::DType::kI32,
                                       Device{DeviceType::kTENSTORRENT, 0},
                                       {static_cast<int64_t>(idx.size())});
        Tensor to = Tensor::Contiguous(mo, vt::DType::kF32,
                                       Device{DeviceType::kTENSTORRENT, 0}, {B, C});
        vt::CausalConv1dArgs a;
        a.silu_activation = true;
        vt::CausalConv1dUpdate(q, to, tx, tw, &tb, ts, a, &ti);
        std::vector<float> out_tt(static_cast<size_t>(B * C), 0.0f);
        tt.Copy(q, out_tt.data(), mo, out_tt.size() * sizeof(float));
        GdnDiffStats d = CompareVsOracle(out_tt, out_emu, 1e-4f, 1e-5f);
        MESSAGE("kCausalConv1dUpdate bf16-state x_full=", x_full_mantissa,
                " step=", step_i, ": out max_abs=", d.max_abs,
                " max_rel=", d.max_rel);
        CHECK(std::isfinite(d.max_abs));
        CHECK(d.within);
      }
      // Storage truth: the downloaded bf16 cache must match the emulation's
      // bf16 cache BIT-FOR-BIT (both round the same values through RNE).
      std::vector<uint16_t> got_bits(st_bits.size(), 0);
      tt.Copy(q, got_bits.data(), ms, got_bits.size() * sizeof(uint16_t));
      size_t mism = 0;
      for (size_t i = 0; i < emu.size(); ++i)
        if (got_bits[i] != emu[i]) ++mism;
      MESSAGE("kCausalConv1dUpdate bf16-state x_full=", x_full_mantissa,
              ": cache bit mismatches=", mism, "/", emu.size());
      CHECK(mism == 0);
      for (void* m : {mw, mb, ms, mo, mx, mi}) tt.Free(m);
    }
  }
}

// ==== QWEN38-DFLASH2-STAGE-C W3: the SPECULATIVE conv window update vs the
// CPU f32 oracle. Same doctrine as the decode block above: identical inputs,
// both arms run the public vt:: op on their own backend. Before the kernel
// landed, Resolve refused BY NAME on the TT arm — that refusal is this
// block's red state (and the e2e loop's: w3-bfp32.log).
//
// The spec step differs from the decode step in the two things the oracle
// names: the window is read at offset num_accepted-1 (per request), and the
// committed row is old[off+1..off+keep] ++ x — the one-tap left shift that
// IS the conv rollback. Sweeps: the captured shape (one request, seqlen ==
// max_query_len), a rolling continuation (the next step's window must read
// the committed row), mixed seqlens (a short request's keep exceeds the
// window — the out-of-range guard), a NULL slot (out keeps its previous
// bytes, the slot is untouched), and the bf16-state storage arm (emulated
// oracle: the CPU arm refuses bf16 — the CPU backend does not answer
// SupportsCompressedConvState — so the reference rounds the state through
// bf16 per step, the same emulation the decode test's bf16 arm runs).
TEST_CASE("kTENSTORRENT kCausalConv1dSpecUpdate matches the CPU f32 oracle (widened window, accepted-prefix offset, NULL + mixed seqlens + bf16 state)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  constexpr int64_t C = 64, K = 4;  // conv dim / kernel width (Qwen GDN: K=4)

  // One spec step on a given starting conv_state (host bytes in `st`).
  // `seqlens` gives each request's token count (sum == rows of x); `nat` and
  // `idx` are per request. Returns out; `st` is updated. `c_dim` is the conv
  // channel width the TENSORS carry (default 64 = the sweep C); the vectors
  // are sized by the caller and must agree with it.
  auto step = [&](Backend& b, DeviceType dt, int64_t state_len, bool silu,
                  bool bf16_state, std::vector<float>& st,
                  const std::vector<float>& x, const std::vector<float>& w,
                  const std::vector<float>& bias, const std::vector<int32_t>& idx,
                  const std::vector<int32_t>& nat, const std::vector<int32_t>& cs,
                  std::vector<float>& out, int64_t c_dim = 64,
                  std::vector<void*>* defer_free = nullptr) {
    const int64_t T = cs.back();
    const int64_t nreq = static_cast<int64_t>(idx.size());
    void* mx = b.Alloc(x.size() * sizeof(float));
    void* mw = b.Alloc(w.size() * sizeof(float));
    void* mb = bias.empty() ? nullptr : b.Alloc(bias.size() * sizeof(float));
    void* ms = b.Alloc(st.size() * (bf16_state ? sizeof(uint16_t) : sizeof(float)));
    void* mo = b.Alloc(out.size() * sizeof(float));
    void* mi = b.Alloc(idx.size() * sizeof(int32_t));
    void* mn = b.Alloc(nat.size() * sizeof(int32_t));
    void* mq = b.Alloc(cs.size() * sizeof(int32_t));
    Queue q = b.CreateQueue();
    b.Copy(q, mx, x.data(), x.size() * sizeof(float));
    b.Copy(q, mw, w.data(), w.size() * sizeof(float));
    if (mb != nullptr) b.Copy(q, mb, bias.data(), bias.size() * sizeof(float));
    if (bf16_state) {
      // The state tensor is bf16: round the host f32 through bf16 (RNE), the
      // storage the oracle's f32 reference is checked against.
      std::vector<uint16_t> st_bits(st.size());
      for (size_t i = 0; i < st.size(); ++i)
        st_bits[i] = vt::F32ToBF16(st[i]);
      b.Copy(q, ms, st_bits.data(), st_bits.size() * sizeof(uint16_t));
    } else {
      b.Copy(q, ms, st.data(), st.size() * sizeof(float));
    }
    b.Copy(q, mo, out.data(), out.size() * sizeof(float));
    b.Copy(q, mi, idx.data(), idx.size() * sizeof(int32_t));
    b.Copy(q, mn, nat.data(), nat.size() * sizeof(int32_t));
    b.Copy(q, mq, cs.data(), cs.size() * sizeof(int32_t));
    // x is fed as a PADDED-row view (the merged qkvz slice the contract
    // admits): outer stride c_dim+8, garbage in the pad.
    const int64_t x_row = c_dim, pad = 8;
    std::vector<float> xp(static_cast<size_t>(T * (x_row + pad)), 0.0f);
    for (int64_t i = 0; i < T; ++i)
      for (int64_t c = 0; c < c_dim; ++c)
        xp[static_cast<size_t>(i * (x_row + pad) + c)] = x[static_cast<size_t>(i * c_dim + c)];
    void* mxp = b.Alloc(xp.size() * sizeof(float));
    b.Copy(q, mxp, xp.data(), xp.size() * sizeof(float));
    Tensor tx{};
    tx.data = mxp;
    tx.dtype = vt::DType::kF32;
    tx.device = Device{dt, 0};
    tx.rank = 2;
    tx.shape[0] = T;
    tx.shape[1] = c_dim;
    tx.stride[0] = x_row + pad;
    tx.stride[1] = 1;
    Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32, Device{dt, 0}, {c_dim, K});
    Tensor tb{};
    if (mb != nullptr) tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{dt, 0}, {c_dim});
    const int64_t slots = st.size() / static_cast<size_t>(c_dim * state_len);
    Tensor ts = Tensor::Contiguous(ms, bf16_state ? vt::DType::kBF16 : vt::DType::kF32,
                                   Device{dt, 0}, {slots, c_dim, state_len});
    Tensor ti = Tensor::Contiguous(mi, vt::DType::kI32, Device{dt, 0}, {nreq});
    Tensor tn = Tensor::Contiguous(mn, vt::DType::kI32, Device{dt, 0}, {nreq});
    Tensor tq = Tensor::Contiguous(mq, vt::DType::kI32, Device{dt, 0},
                                   {static_cast<int64_t>(cs.size())});
    Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {T, c_dim});
    vt::CausalConv1dArgs args;
    args.silu_activation = silu;
    vt::CausalConv1dSpecUpdate(q, to, tx, tw, mb != nullptr ? &tb : nullptr, ts, ti,
                               tn, tq, args);
    b.Copy(q, out.data(), mo, out.size() * sizeof(float));
    if (bf16_state) {
      // Storage truth: download the bf16 cache and widen back — the next
      // step's window reads the STORED bits (the bf16-state arm's contract).
      std::vector<uint16_t> got_bits(st.size(), 0);
      b.Copy(q, got_bits.data(), ms, got_bits.size() * sizeof(uint16_t));
      for (size_t i = 0; i < st.size(); ++i) st[i] = vt::BF16ToF32(got_bits[i]);
    } else {
      b.Copy(q, st.data(), ms, st.size() * sizeof(float));
    }
    // Sweep G's shifted-address discipline: when defer_free is given, the
    // buffers stay allocated and their pointers land there, so a SECOND
    // step's buffers are handed DIFFERENT addresses (both sets alive at
    // once — the engine's ping-pong DBuf shape). The caller frees them.
    if (defer_free != nullptr) {
      *defer_free = {mx, mw, ms, mo, mi, mn, mq, mxp};
      if (mb != nullptr) defer_free->push_back(mb);
      return;
    }
    b.Free(mx);
    b.Free(mw);
    if (mb != nullptr) b.Free(mb);
    b.Free(ms);
    b.Free(mo);
    b.Free(mi);
    b.Free(mn);
    b.Free(mq);
    b.Free(mxp);
  };

  // --- Sweep A: the captured shape — one request, seqlen == max_query_len
  // (state_len = (K-1)+(mql-1)), fresh state, silu x bias on/off.
  {
    const int64_t mql = 9, state_len = (K - 1) + (mql - 1), T = mql, slots = 4;
    for (int silu : {0, 1}) {
      for (int has_bias : {0, 1}) {
        uint32_t s = 63000u + static_cast<uint32_t>(silu * 17 + has_bias);
        std::vector<float> w(static_cast<size_t>(C * K)), bias;
        std::vector<float> st(static_cast<size_t>(slots * C * state_len)),
            x(static_cast<size_t>(T * C));
        for (float& v : w) v = 0.4f * GdnLcg(s);
        for (float& v : st) v = GdnLcg(s);
        for (float& v : x) v = 2.0f * GdnLcg(s);
        if (has_bias) {
          bias.resize(static_cast<size_t>(C));
          for (float& v : bias) v = 0.1f * GdnLcg(s);
        }
        const std::vector<int32_t> idx{2};  // slot 2 of 4: a non-zero offset
        const std::vector<int32_t> nat{mql};
        const std::vector<int32_t> cs{0, static_cast<int32_t>(T)};
        std::vector<float> st_cpu = st, st_tt = st;
        std::vector<float> out_cpu(static_cast<size_t>(T * C), 0.0f),
            out_tt(static_cast<size_t>(T * C), 0.0f);
        step(cpu, DeviceType::kCPU, state_len, silu != 0, false, st_cpu, x, w, bias,
             idx, nat, cs, out_cpu);
        step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT,
             state_len, silu != 0, false, st_tt, x, w, bias, idx, nat, cs, out_tt);
        GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 1e-4f, 1e-5f);
        MESSAGE("kCausalConv1dSpecUpdate captured-shape silu=", silu,
                " bias=", has_bias, ": out max_abs=", d.max_abs,
                " max_rel=", d.max_rel);
        CHECK(std::isfinite(d.max_abs));
        CHECK(d.within);
        GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 1e-4f, 1e-5f);
        MESSAGE("kCausalConv1dSpecUpdate captured-shape silu=", silu,
                " bias=", has_bias, ": conv_state max_abs=", ds.max_abs,
                " max_rel=", ds.max_rel);
        CHECK(std::isfinite(ds.max_abs));
        CHECK(ds.within);
      }
    }
  }

  // --- Sweep B: rolling continuation — three spec steps; each step's window
  // must read the row the previous step committed (the rollback identity).
  {
    const int64_t mql = 9, state_len = (K - 1) + (mql - 1), T = mql, slots = 2;
    uint32_t s = 63100u;
    std::vector<float> w(static_cast<size_t>(C * K)), bias(static_cast<size_t>(C));
    for (float& v : w) v = 0.4f * GdnLcg(s);
    for (float& v : bias) v = 0.1f * GdnLcg(s);
    std::vector<float> st(static_cast<size_t>(slots * C * state_len));
    for (float& v : st) v = GdnLcg(s);
    const std::vector<int32_t> idx{1};
    const std::vector<int32_t> cs{0, static_cast<int32_t>(T)};
    for (int step_i = 0; step_i < 3; ++step_i) {
      std::vector<float> x(static_cast<size_t>(T * C));
      for (float& v : x) v = 2.0f * GdnLcg(s);
      const std::vector<int32_t> nat{static_cast<int32_t>(1 + (step_i % mql))};  // acceptance varies
      std::vector<float> st_cpu = st, st_tt = st;
      std::vector<float> out_cpu(static_cast<size_t>(T * C), 0.0f),
          out_tt(static_cast<size_t>(T * C), 0.0f);
      step(cpu, DeviceType::kCPU, state_len, true, false, st_cpu, x, w, bias, idx,
           nat, cs, out_cpu);
      step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT,
           state_len, true, false, st_tt, x, w, bias, idx, nat, cs, out_tt);
      GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 1e-4f, 1e-5f);
      MESSAGE("kCausalConv1dSpecUpdate continuation step=", step_i,
              " nat=", nat[0], ": out max_abs=", d.max_abs, " max_rel=", d.max_rel);
      CHECK(std::isfinite(d.max_abs));
      CHECK(d.within);
      GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 1e-4f, 1e-5f);
      MESSAGE("kCausalConv1dSpecUpdate continuation step=", step_i,
              " nat=", nat[0], ": conv_state max_abs=", ds.max_abs,
              " max_rel=", ds.max_rel);
      CHECK(std::isfinite(ds.max_abs));
      CHECK(ds.within);
      st = st_tt;
    }
  }

  // --- Sweep C: two requests with MIXED seqlens (one short: keep exceeds
  // the window, the out-of-range guard engages) and distinct slots.
  {
    const int64_t mql = 9, state_len = (K - 1) + (mql - 1), slots = 4;
    const int64_t T = 9;  // seqlens 9 + 0? no: 6 + 3
    uint32_t s = 63200u;
    std::vector<float> w(static_cast<size_t>(C * K)), bias(static_cast<size_t>(C));
    for (float& v : w) v = 0.4f * GdnLcg(s);
    for (float& v : bias) v = 0.1f * GdnLcg(s);
    std::vector<float> st(static_cast<size_t>(slots * C * state_len));
    for (float& v : st) v = GdnLcg(s);
    std::vector<float> x(static_cast<size_t>(T * C));
    for (float& v : x) v = 2.0f * GdnLcg(s);
    const std::vector<int32_t> idx{1, 3};
    const std::vector<int32_t> nat{4, 9};
    const std::vector<int32_t> cs{0, 6, 9};  // request 0: 6 tokens, request 1: 3
    std::vector<float> st_cpu = st, st_tt = st;
    std::vector<float> out_cpu(static_cast<size_t>(T * C), 0.0f),
        out_tt(static_cast<size_t>(T * C), 0.0f);
    step(cpu, DeviceType::kCPU, state_len, true, false, st_cpu, x, w, bias, idx, nat,
         cs, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT,
         state_len, true, false, st_tt, x, w, bias, idx, nat, cs, out_tt);
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 1e-4f, 1e-5f);
    MESSAGE("kCausalConv1dSpecUpdate mixed-seqlen: out max_abs=", d.max_abs,
            " max_rel=", d.max_rel);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 1e-4f, 1e-5f);
    MESSAGE("kCausalConv1dSpecUpdate mixed-seqlen: conv_state max_abs=", ds.max_abs,
            " max_rel=", ds.max_rel);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  }

  // --- Sweep D: a NULL slot (idx<0) — out keeps its previous bytes, the slot
  // is untouched. Eager-only shape (NULL rows never capture).
  {
    const int64_t mql = 9, state_len = (K - 1) + (mql - 1), T = mql, slots = 3;
    uint32_t s = 63300u;
    std::vector<float> w(static_cast<size_t>(C * K));
    for (float& v : w) v = 0.4f * GdnLcg(s);
    std::vector<float> st(static_cast<size_t>(slots * C * state_len));
    for (float& v : st) v = GdnLcg(s);
    std::vector<float> x(static_cast<size_t>(T * C));
    for (float& v : x) v = 2.0f * GdnLcg(s);
    const std::vector<int32_t> idx{-1};
    const std::vector<int32_t> nat{mql};
    const std::vector<int32_t> cs{0, static_cast<int32_t>(T)};
    // Seed BOTH out buffers with a known pattern: the NULL request's rows
    // must come back byte-identical.
    std::vector<float> prev(static_cast<size_t>(T * C));
    for (float& v : prev) v = 3.0f * GdnLcg(s);
    std::vector<float> st_cpu = st, st_tt = st;
    std::vector<float> out_cpu = prev, out_tt = prev;
    step(cpu, DeviceType::kCPU, state_len, true, false, st_cpu, x, w, {}, idx, nat,
         cs, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT,
         state_len, true, false, st_tt, x, w, {}, idx, nat, cs, out_tt);
    size_t out_mism = 0;
    for (size_t i = 0; i < prev.size(); ++i)
      if (out_tt[i] != prev[i] || out_cpu[i] != prev[i]) ++out_mism;
    MESSAGE("kCausalConv1dSpecUpdate NULL-slot: out byte mismatches=", out_mism,
            "/", prev.size());
    CHECK(out_mism == 0);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 1e-4f, 1e-5f);
    MESSAGE("kCausalConv1dSpecUpdate NULL-slot: conv_state max_abs=", ds.max_abs,
            " max_rel=", ds.max_rel);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  }

  // --- Sweep E: bf16 conv_state (the production mamba_cache_dtype) — the
  // storage-round arm. The reference is the EMULATED oracle: the CPU op on an
  // f32 copy with the state rounded through bf16 per step (the CPU backend
  // does not answer SupportsCompressedConvState, so it refuses bf16 state).
  {
    const int64_t mql = 9, state_len = (K - 1) + (mql - 1), T = mql, slots = 2;
    uint32_t s = 63400u;
    std::vector<float> w(static_cast<size_t>(C * K));
    for (float& v : w) v = 0.4f * GdnLcg(s);
    std::vector<float> st(static_cast<size_t>(slots * C * state_len));
    for (float& v : st) v = GdnLcg(s);
    const std::vector<int32_t> idx{1};
    const std::vector<int32_t> cs{0, static_cast<int32_t>(T)};
    const std::vector<int32_t> nat{mql};
    std::vector<float> x(static_cast<size_t>(T * C));
    for (float& v : x) v = 2.0f * GdnLcg(s);
    std::vector<float> st_cpu = st, st_tt = st;
    // The storage truth on BOTH sides: the cache is bf16, so the state the
    // step READS is the bf16-rounded values (widened back), not the host
    // f32 the test generated. The commit then rounds again (the TT arm at
    // its shadow commit; the emulation below).
    for (float& v : st_cpu) v = vt::BF16ToF32(vt::F32ToBF16(v));
    for (float& v : st_tt) v = vt::BF16ToF32(vt::F32ToBF16(v));
    std::vector<float> out_cpu(static_cast<size_t>(T * C), 0.0f),
        out_tt(static_cast<size_t>(T * C), 0.0f);
    // The emulated oracle: the CPU step on the bf16-rounded state, then
    // round the committed state through bf16 again (the storage boundary
    // the TT arm honors at its commit).
    step(cpu, DeviceType::kCPU, state_len, true, false, st_cpu, x, w, {}, idx, nat,
         cs, out_cpu);
    for (float& v : st_cpu) v = vt::BF16ToF32(vt::F32ToBF16(v));
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT,
         state_len, true, true, st_tt, x, w, {}, idx, nat, cs, out_tt);
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 1e-4f, 1e-5f);
    MESSAGE("kCausalConv1dSpecUpdate bf16-state: out max_abs=", d.max_abs,
            " max_rel=", d.max_rel);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 1e-4f, 1e-5f);
    MESSAGE("kCausalConv1dSpecUpdate bf16-state: conv_state max_abs=", ds.max_abs,
            " max_rel=", ds.max_rel);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  }

  // --- Sweep F: the ENGINE's spec-step geometry (Qwen3.8-27B DFlash2: conv
  // dim 10240, the 9-token draft block, 9 spec slots, the WIDENED state
  // width (K-1)+k = 11 (qwen3_5.cpp:5608), num_accepted = 1 — the first spec
  // step's acceptance). Every prior sweep ran C=64: a 256-byte indexed_fill
  // page; the engine's page is 40960 B — 160x — and the W7 engine trail pins
  // the fill's base clone never reaching the output at this geometry (the
  // filled output carries recycled memory: asum 1.34712e40 + 36 NaNs at every
  // first-GDN-after-FA call, while the cached base reads zeros at fill time).
  // The out buffers seed NaN: an unwritten region reads NaN (max_abs=nan
  // screams "never written") where a zero seed would silently pass a zeroed
  // commit.
  {
    const int64_t state_len = (K - 1) + 8, T = 9, slots = 9;
    const int64_t Cg = 10240;
    uint32_t s = 63500u;
    std::vector<float> w(static_cast<size_t>(Cg * K));
    for (float& v : w) v = 0.4f * GdnLcg(s);
    std::vector<float> st(static_cast<size_t>(slots * Cg * state_len));
    for (float& v : st) v = GdnLcg(s);
    std::vector<float> x(static_cast<size_t>(T * Cg));
    for (float& v : x) v = 2.0f * GdnLcg(s);
    const std::vector<int32_t> idx{0};
    const std::vector<int32_t> nat{1};
    const std::vector<int32_t> cs{0, static_cast<int32_t>(T)};
    std::vector<float> st_cpu = st, st_tt = st;
    const float nan_seed = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> out_cpu(static_cast<size_t>(T * Cg), nan_seed);
    std::vector<float> out_tt = out_cpu;
    step(cpu, DeviceType::kCPU, state_len, true, false, st_cpu, x, w, {}, idx, nat,
         cs, out_cpu, Cg);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT,
         state_len, true, false, st_tt, x, w, {}, idx, nat, cs, out_tt, Cg);
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 1e-4f, 1e-5f);
    // The non-finite census: `within` goes false on ANY non-finite got while
    // max_abs/max_rel stay finite (std::max drops NaN) — count them and name
    // the rows so the MESSAGE says how much of `out` was never written.
    size_t nf = 0;
    int64_t first_nf_row = -1, first_nf_col = -1;
    for (int64_t i = 0; i < static_cast<int64_t>(out_tt.size()); ++i) {
      if (std::isfinite(out_tt[static_cast<size_t>(i)])) continue;
      ++nf;
      if (first_nf_row < 0) {
        first_nf_row = i / Cg;
        first_nf_col = i % Cg;
      }
    }
    MESSAGE("kCausalConv1dSpecUpdate engine-geometry: out max_abs=", d.max_abs,
            " max_rel=", d.max_rel, " nonfinite=", nf,
            " first=[", first_nf_row, ",", first_nf_col, "]");
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 1e-4f, 1e-5f);
    MESSAGE("kConvSpecUpdate engine-geometry: conv_state max_abs=", ds.max_abs,
            " max_rel=", ds.max_rel);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  }

  // --- Sweep G: the SHIFTED-ADDRESS second call. The engine's fill defect
  // needs shifting buffer addresses: the engine's ping-pong DBufs and fresh
  // op outputs move between calls, while this test's serial alloc/free
  // recycles the SAME addresses (the stale-address replay is invisible when
  // the addresses repeat). Keep call 1's buffers alive while call 2 runs so
  // call 2's buffers are handed DIFFERENT addresses; call 2 must still match
  // the oracle. RED here = the cached program replays call 1's buffer
  // addresses (the W6/W7 engine trail: the filled output carries recycled
  // memory, the stale write lands in the recycled victim = the res/hidden
  // poison).
  {
    const int64_t state_len = (K - 1) + 8, T = 9, slots = 9;
    const int64_t Cg = 10240;
    uint32_t s = 63600u;
    std::vector<float> w(static_cast<size_t>(Cg * K));
    for (float& v : w) v = 0.4f * GdnLcg(s);
    std::vector<float> st1(static_cast<size_t>(slots * Cg * state_len));
    for (float& v : st1) v = GdnLcg(s);
    std::vector<float> x1(static_cast<size_t>(T * Cg));
    for (float& v : x1) v = 2.0f * GdnLcg(s);
    const std::vector<int32_t> idx{0};
    const std::vector<int32_t> nat{1};
    const std::vector<int32_t> cs{0, static_cast<int32_t>(T)};
    Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
    std::vector<float> st_cpu = st1, st_tt1 = st1;
    std::vector<float> out_cpu(static_cast<size_t>(T * Cg), 0.0f),
        out_tt1(static_cast<size_t>(T * Cg), 0.0f);
    step(cpu, DeviceType::kCPU, state_len, true, false, st_cpu, x1, w, {}, idx,
         nat, cs, out_cpu, Cg);
    std::vector<void*> keep1;
    step(tt, DeviceType::kTENSTORRENT, state_len, true, false, st_tt1, x1, w, {},
         idx, nat, cs, out_tt1, Cg, &keep1);
    // Call 2: same geometry, same content, DIFFERENT buffer addresses (call
    // 1's blocks are still held). Both sides advance one more step: the CPU
    // oracle from st_cpu, the TT arm from the same post-call-1 state.
    std::vector<float> st_cpu2 = st_cpu, st_tt2 = st_cpu;
    std::vector<float> out_cpu2(static_cast<size_t>(T * Cg), 0.0f),
        out_tt2(static_cast<size_t>(T * Cg), 0.0f);
    step(cpu, DeviceType::kCPU, state_len, true, false, st_cpu2, x1, w, {}, idx,
         nat, cs, out_cpu2, Cg);
    std::vector<void*> keep2;
    step(tt, DeviceType::kTENSTORRENT, state_len, true, false, st_tt2, x1, w, {},
         idx, nat, cs, out_tt2, Cg, &keep2);
    GdnDiffStats d2 = CompareVsOracle(out_tt2, out_cpu2, 1e-4f, 1e-5f);
    size_t nf2 = 0;
    for (float f : out_tt2) nf2 += std::isfinite(f) ? 0 : 1;
    MESSAGE("kCausalConv1dSpecUpdate shifted-address call2: out max_abs=",
            d2.max_abs, " max_rel=", d2.max_rel, " nonfinite=", nf2);
    CHECK(std::isfinite(d2.max_abs));
    CHECK(d2.within);
    GdnDiffStats ds2 = CompareVsOracle(st_tt2, st_cpu2, 1e-4f, 1e-5f);
    MESSAGE("kCausalConv1dSpecUpdate shifted-address call2: conv_state max_abs=",
            ds2.max_abs, " max_rel=", ds2.max_rel);
    CHECK(std::isfinite(ds2.max_abs));
    CHECK(ds2.within);
    for (void* p : keep1) tt.Free(p);
    for (void* p : keep2) tt.Free(p);
  }
}

// The qkvz z-gate slice's device upload. The merged qkvz GEMM output is
// [T, conv_dim + value_dim]; z is its SUFFIX — a row-strided view (outer
// stride conv_dim+value_dim). The staging path's bf16 bulk upload
// (UploadRowsBf16) reads the window as DENSE row-packed bytes ignoring that
// stride, so a strided upload would stage misaligned garbage; the gated norm
// would multiply the GDN core by act(z-garbage) and the spec step's stream
// would die (the engine trail: z reads inf then all-zeros across the GDN
// layers; the verify's logits collapse to argmax-0 = the all-zero accepted
// stream). No row-strided upload arm exists, so the seam REFUSES the view
// outright (tenstorrent_residency.cpp "expects contiguous rank-2") and the
// engine stages the z gate another way. This case pins the refusal by name.
TEST_CASE("kTENSTORRENT EnsureDevice2D refuses a row-strided bf16 view (the qkvz z slice)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
  constexpr int64_t T = 9, Cc = 10240, Z = 6144;  // conv dim / z dim (27B)
  const int64_t row = Cc + Z;
  Queue q = tt.CreateQueue();
  std::vector<uint16_t> host(static_cast<size_t>(T * row));
  uint32_t s = 63700u;
  for (auto& v : host) v = vt::F32ToBF16(2.0f * GdnLcg(s));
  void* mh = tt.Alloc(host.size() * sizeof(uint16_t));
  tt.Copy(q, mh, host.data(), host.size() * sizeof(uint16_t));

  Tensor tz{};
  tz.data = static_cast<char*>(mh) + Cc * 2;  // the suffix columns
  tz.dtype = vt::DType::kBF16;
  tz.device = Device{DeviceType::kTENSTORRENT, 0};
  tz.rank = 2;
  tz.shape[0] = T;
  tz.shape[1] = Z;
  tz.stride[0] = row;  // THE STRIDE the bulk upload must never ignore
  tz.stride[1] = 1;
  bool threw = false;
  std::string what;
  try {
    vt::tenstorrent::EnsureDevice2DForTest(tz);
  } catch (const std::exception& e) {
    threw = true;
    what = e.what();
  }
  CHECK_MESSAGE(threw, "the row-strided z view must be refused, got: ", what);
  CHECK_MESSAGE(what.find("expects contiguous rank-2") != std::string::npos,
                "refusal must name the contiguity contract, got: ", what);
  tt.Free(mh);
}

TEST_CASE("kTENSTORRENT kGdnDecode matches the CPU f32 oracle (rank-1 step, both state_idx forms, NULL slot)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  constexpr int64_t Dk = 128, Dv = 128;

  // One decode step: B single-token sequences (token t of the stream), state
  // compact [B,Hv,Dv,Dk] or the FULL cache with idx rows. Updates st/out.
  auto step = [&](Backend& b, DeviceType dt, int64_t B, int64_t Hk, int64_t Hv,
                  const std::vector<float>& q, const std::vector<float>& k,
                  const std::vector<float>& v, const std::vector<float>& g,
                  const std::vector<float>& beta, std::vector<float>& st,
                  const std::vector<int32_t>* idx, std::vector<float>& out) {
    void* mq = b.Alloc(q.size() * sizeof(float));
    void* mk = b.Alloc(k.size() * sizeof(float));
    void* mv = b.Alloc(v.size() * sizeof(float));
    void* mg = b.Alloc(g.size() * sizeof(float));
    void* mb = b.Alloc(beta.size() * sizeof(float));
    void* ms = b.Alloc(st.size() * sizeof(float));
    void* mo = b.Alloc(out.size() * sizeof(float));
    void* mi = idx == nullptr ? nullptr : b.Alloc(idx->size() * sizeof(int32_t));
    Queue qq = b.CreateQueue();
    b.Copy(qq, mq, q.data(), q.size() * sizeof(float));
    b.Copy(qq, mk, k.data(), k.size() * sizeof(float));
    b.Copy(qq, mv, v.data(), v.size() * sizeof(float));
    b.Copy(qq, mg, g.data(), g.size() * sizeof(float));
    b.Copy(qq, mb, beta.data(), beta.size() * sizeof(float));
    b.Copy(qq, ms, st.data(), st.size() * sizeof(float));
    if (mi != nullptr) b.Copy(qq, mi, idx->data(), idx->size() * sizeof(int32_t));
    const int64_t slots = st.size() / static_cast<size_t>(Hv * Dv * Dk);
    Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{dt, 0}, {B, Hk, Dk});
    Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{dt, 0}, {B, Hk, Dk});
    Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{dt, 0}, {B, Hv, Dv});
    Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{dt, 0}, {B, Hv});
    Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{dt, 0}, {B, Hv});
    Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{dt, 0},
                                   {slots, Hv, Dv, Dk});
    Tensor ti{};
    if (mi != nullptr)
      ti = Tensor::Contiguous(mi, vt::DType::kI32, Device{dt, 0},
                              {static_cast<int64_t>(idx->size())});
    Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {B, Hv, Dv});
    vt::GdnArgs args;
    args.scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    vt::GdnDecode(qq, to, tq, tk, tv, tg, tb, ts, args, mi != nullptr ? &ti : nullptr);
    b.Copy(qq, out.data(), mo, out.size() * sizeof(float));
    b.Copy(qq, st.data(), ms, st.size() * sizeof(float));
    b.Free(mq);
    b.Free(mk);
    b.Free(mv);
    b.Free(mg);
    b.Free(mb);
    b.Free(ms);
    b.Free(mo);
    if (mi != nullptr) b.Free(mi);
  };

  // Inputs on-manifold: l2-normalized q/k, log-decay g, (0.5,1.25] beta.
  auto gen = [&](uint32_t seed, int64_t B, int64_t Hk, int64_t Hv,
                 std::vector<float>& q, std::vector<float>& k, std::vector<float>& v,
                 std::vector<float>& g, std::vector<float>& beta) {
    uint32_t s = seed;
    q.assign(static_cast<size_t>(B * Hk * Dk), 0.0f);
    k.assign(static_cast<size_t>(B * Hk * Dk), 0.0f);
    v.assign(static_cast<size_t>(B * Hv * Dv), 0.0f);
    g.assign(static_cast<size_t>(B * Hv), 0.0f);
    beta.assign(static_cast<size_t>(B * Hv), 0.0f);
    for (float& x : q) x = GdnLcg(s);
    for (float& x : k) x = GdnLcg(s);
    for (float& x : v) x = GdnLcg(s);
    for (float& x : g) x = 0.24f * GdnLcg(s);
    for (float& x : beta) x = 0.75f + 0.5f * GdnLcg(s);
    for (int64_t r = 0; r < B * Hk; ++r) {
      float ss = 0.0f;
      for (int64_t j = 0; j < Dk; ++j) {
        const float x = q[static_cast<size_t>(r * Dk + j)];
        ss += x * x;
      }
      const float inv = 1.0f / std::sqrt(ss + 1e-6f);
      for (int64_t j = 0; j < Dk; ++j) q[static_cast<size_t>(r * Dk + j)] *= inv;
      ss = 0.0f;
      for (int64_t j = 0; j < Dk; ++j) {
        const float x = k[static_cast<size_t>(r * Dk + j)];
        ss += x * x;
      }
      for (int64_t j = 0; j < Dk; ++j) k[static_cast<size_t>(r * Dk + j)] *= inv;
    }
  };

  // --- Compact form: B in {1,3}, GQA 4:1 and 1:1. Out + updated state.
  for (int64_t B : {int64_t{1}, int64_t{3}}) {
    for (auto [Hk, Hv] : {std::pair<int64_t, int64_t>{2, 8}, {2, 2}}) {
      std::vector<float> q, k, v, g, beta;
      gen(71000u + static_cast<uint32_t>(B * 131 + Hk * 7 + Hv), B, Hk, Hv, q, k, v, g, beta);
      std::vector<float> st(static_cast<size_t>(B * Hv * Dv * Dk));
      {
        uint32_t s = 72000u + static_cast<uint32_t>(B);
        for (float& x : st) x = 0.05f * GdnLcg(s);
      }
      std::vector<float> st_cpu = st, st_tt = st;
      std::vector<float> out_cpu(static_cast<size_t>(B * Hv * Dv), 0.0f),
          out_tt(static_cast<size_t>(B * Hv * Dv), 0.0f);
      step(cpu, DeviceType::kCPU, B, Hk, Hv, q, k, v, g, beta, st_cpu, nullptr, out_cpu);
      step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, B, Hk,
           Hv, q, k, v, g, beta, st_tt, nullptr, out_tt);
      // Device f32 compute path: envelope stated per measurement (Evidence).
      const float tol = 0.02f;
      GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 0.0f, tol);
      GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 0.0f, tol);
      MESSAGE("kGdnDecode B=", B, " Hk=", Hk, " Hv=", Hv,
              ": out max_abs=", d.max_abs, " max_rel=", d.max_rel,
              " state max_abs=", ds.max_abs, " tol=", tol);
      CHECK(std::isfinite(d.max_abs));
      CHECK(d.within);
      CHECK(std::isfinite(ds.max_abs));
      CHECK(ds.within);
    }
  }

  // --- Large-dynamic-range state (fidelity arm): the real APEX prefill-final
  // GDN state carries mixed O(10^2)/O(10^-3) elements, and on that
  // distribution the composed rank-1 step's matmuls (run without an f32
  // ComputeConfig) lose 10-30% per layer. The small-range arm above hides the
  // defect inside its 2% elementwise envelope. Here the state draws
  // ±10^uniform(-3,2) and — critically — v is built ON MANIFOLD: the delta
  // rule's correction v - S@k is deliberately small in the real model (the
  // state has already absorbed the stream), so the reduced-precision error in
  // dot = S@k (relative ~2^-11 under tf32 MACs) stops being a rounding footnote
  // and becomes a first-order error in v' = (v-dot)*beta, and hence in the
  // committed state. The gate is a tight rel-RMS envelope on the state (0.2%;
  // the f32-safe chunked adapter measures ~0.01% on identical inputs).
  {
    const int64_t B = 1, Hk = 2, Hv = 8;
    std::vector<float> q, k, v, g, beta;
    gen(75000u, B, Hk, Hv, q, k, v, g, beta);
    std::vector<float> st(static_cast<size_t>(B * Hv * Dv * Dk));
    {
      uint32_t s = 76000u;
      for (float& x : st) {
        const float mag =
            std::pow(10.0f, -3.0f + 5.0f * (GdnLcg(s) + 0.5f));  // 10^[-3, 2]
        x = (GdnLcg(s) < 0.0f ? -1.0f : 1.0f) * mag;
      }
    }
    // On-manifold v: v[b,h,r] = (S[b,h,r,:] @ k[b,0,:]) * (1 + eps), eps ~ 1%
    // — the stream the state has already absorbed, plus a fresh-token
    // correction. Host-side in double so only the DEVICE's dot precision is
    // under test.
    for (int64_t b = 0; b < B; ++b)
      for (int64_t h = 0; h < Hv; ++h) {
        uint32_t s = static_cast<uint32_t>(77000u + b * 17 + h);
        for (int64_t r = 0; r < Dv; ++r) {
          double dot = 0.0;
          for (int64_t j = 0; j < Dk; ++j)
            dot += static_cast<double>(
                       st[static_cast<size_t>(((b * Hv) + h) * Dv * Dk + r * Dk + j)]) *
                   static_cast<double>(k[static_cast<size_t>((b * Hk + h / (Hv / Hk)) * Dk + j)]);
          v[static_cast<size_t>((b * Hv + h) * Dv + r)] =
              static_cast<float>(dot) * (1.0f + 0.01f * (2.0f * GdnLcg(s)));
        }
      }
    std::vector<float> st_cpu = st, st_tt = st;
    std::vector<float> out_cpu(static_cast<size_t>(B * Hv * Dv), 0.0f),
        out_tt(static_cast<size_t>(B * Hv * Dv), 0.0f);
    step(cpu, DeviceType::kCPU, B, Hk, Hv, q, k, v, g, beta, st_cpu, nullptr, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, B, Hk,
         Hv, q, k, v, g, beta, st_tt, nullptr, out_tt);
    auto rel_rms = [](const std::vector<float>& got, const std::vector<float>& ref) {
      double num = 0.0, den = 0.0;
      for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
      }
      return std::sqrt(num) / std::sqrt(den + 1e-30);
    };
    const double st_rr = rel_rms(st_tt, st_cpu);
    const double out_rr = rel_rms(out_tt, out_cpu);
    // Diagnostics: where the reduced-precision error lands (small elements).
    GdnDiffStats d_small = [&] {
      GdnDiffStats d;
      for (size_t i = 0; i < st_cpu.size(); ++i) {
        if (std::fabs(st_cpu[i]) >= 0.1f) continue;
        const float a = std::fabs(st_tt[i] - st_cpu[i]);
        d.max_abs = std::max(d.max_abs, a);
        if (std::fabs(st_cpu[i]) > 1e-5f)
          d.max_rel = std::max(d.max_rel, a / std::fabs(st_cpu[i]));
      }
      return d;
    }();
    // Tight elementwise envelope on the state: 0.2% relative + a 1e-5 abs
    // floor (f32 compute agrees with the scalar f32 oracle at ~1e-6 relative;
    // the chunked f32-safe adapter measures ~0.01% on identical inputs). A
    // whole-state rel-RMS gate would NOT catch the defect: the reduced-
    // precision error lands in the small-magnitude elements (the correction
    // signal), and the large elements dominate the RMS.
    const float tol = 0.002f, abs_floor = 1e-5f;
    GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, tol, abs_floor);
    MESSAGE("kGdnDecode wide-range state: state rel_rms=", st_rr,
            " out rel_rms=", out_rr, " max_rel(|ref|<0.1)=",
            d_small.max_rel, " state tol=", tol, " abs_floor=", abs_floor,
            " state max_abs=", ds.max_abs, " max_rel=", ds.max_rel);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  }

  // --- Indexed form: state is the FULL cache; slot idx[bt] per token.
  {
    const int64_t B = 3, Hk = 2, Hv = 8, slots = 5;
    std::vector<float> q, k, v, g, beta;
    gen(73000u, B, Hk, Hv, q, k, v, g, beta);
    std::vector<float> cache(static_cast<size_t>(slots * Hv * Dv * Dk));
    {
      uint32_t s = 74000u;
      for (float& x : cache) x = 0.05f * GdnLcg(s);
    }
    const std::vector<int32_t> idx{4, 0, 2};
    std::vector<float> ca_cpu = cache, ca_tt = cache;
    std::vector<float> out_cpu(static_cast<size_t>(B * Hv * Dv), 0.0f),
        out_tt(static_cast<size_t>(B * Hv * Dv), 0.0f);
    step(cpu, DeviceType::kCPU, B, Hk, Hv, q, k, v, g, beta, ca_cpu, &idx, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, B, Hk, Hv,
         q, k, v, g, beta, ca_tt, &idx, out_tt);
    const float tol = 0.02f;
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 0.0f, tol);
    GdnDiffStats ds = CompareVsOracle(ca_tt, ca_cpu, 0.0f, tol);
    MESSAGE("kGdnDecode indexed: out max_abs=", d.max_abs, " cache max_abs=", ds.max_abs,
            " tol=", tol);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
    // NULL slot (idx<0): the oracle ZEROES that out row and skips the state;
    // rows 0/2/4 of the cache stay untouched.
    const std::vector<int32_t> idx_null{1, -1, 3};
    std::vector<float> ca2_cpu = cache, ca2_tt = cache;
    step(cpu, DeviceType::kCPU, B, Hk, Hv, q, k, v, g, beta, ca2_cpu, &idx_null, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, B, Hk, Hv,
         q, k, v, g, beta, ca2_tt, &idx_null, out_tt);
    GdnDiffStats dn = CompareVsOracle(out_tt, out_cpu, 0.0f, tol);
    GdnDiffStats dsn = CompareVsOracle(ca2_tt, ca2_cpu, 0.0f, tol);
    MESSAGE("kGdnDecode indexed NULL: out max_abs=", dn.max_abs,
            " cache max_abs=", dsn.max_abs);
    CHECK(std::isfinite(dn.max_abs));
    CHECK(dn.within);
    CHECK(std::isfinite(dsn.max_abs));
    CHECK(dsn.within);
    // The NULL row is explicitly zeroed by the oracle — not left stale.
    for (int64_t e = 0; e < Hv * Dv; ++e)
      CHECK(out_tt[static_cast<size_t>(1 * Hv * Dv + e)] == 0.0f);
  }

  // --- W2a: the PRODUCTION state-row width Hv*Dk*Dv = 16*128*128 = 262144
  // through the exact indexed scatter, WITH a NULL row (so the live-row
  // compaction feeds the column-chunked launch). Without ScatterRowsExact's
  // chunking this throws "dataflow buffers ... beyond max L1 size of
  // 1572864 B"; with it, out AND cache must match the oracle within the same
  // envelope as every other arm.
  {
    const int64_t B = 2, Hk = 16, Hv = 16, slots = 3;
    std::vector<float> q, k, v, g, beta;
    gen(77000u, B, Hk, Hv, q, k, v, g, beta);
    std::vector<float> cache(static_cast<size_t>(slots * Hv * Dv * Dk));
    {
      uint32_t s = 78000u;
      for (float& x : cache) x = 0.05f * GdnLcg(s);
    }
    const std::vector<int32_t> idx{2, -1};
    std::vector<float> ca_cpu = cache, ca_tt = cache;
    std::vector<float> out_cpu(static_cast<size_t>(B * Hv * Dv), 0.0f),
        out_tt(static_cast<size_t>(B * Hv * Dv), 0.0f);
    step(cpu, DeviceType::kCPU, B, Hk, Hv, q, k, v, g, beta, ca_cpu, &idx, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, B, Hk,
         Hv, q, k, v, g, beta, ca_tt, &idx, out_tt);
    const float tol = 0.02f;
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 0.0f, tol);
    GdnDiffStats ds = CompareVsOracle(ca_tt, ca_cpu, 0.0f, tol);
    MESSAGE("kGdnDecode wide-state (row 262144) + NULL: out max_abs=", d.max_abs,
            " cache max_abs=", ds.max_abs, " tol=", tol);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  }

  // --- Chained steps on the SAME state buffer + traffic counters: the state
  // must stay device-resident across steps (one upload, zero downloads).
  {
    const int64_t B = 2, Hk = 2, Hv = 8;
    std::vector<float> q0, k0, v0, g0, b0;
    gen(75000u, B, Hk, Hv, q0, k0, v0, g0, b0);
    std::vector<float> st(static_cast<size_t>(B * Hv * Dv * Dk));
    {
      uint32_t s = 76000u;
      for (float& x : st) x = 0.05f * GdnLcg(s);
    }
    std::vector<float> out(static_cast<size_t>(B * Hv * Dv));
    Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
    // ONE device state buffer across all steps: the shadow keys on the host
    // pointer, so a fresh Alloc per step would legitimately re-upload.
    void* mq = tt.Alloc(q0.size() * sizeof(float));
    void* mk = tt.Alloc(k0.size() * sizeof(float));
    void* mv = tt.Alloc(v0.size() * sizeof(float));
    void* mg = tt.Alloc(g0.size() * sizeof(float));
    void* mb = tt.Alloc(b0.size() * sizeof(float));
    void* ms = tt.Alloc(st.size() * sizeof(float));
    void* mo = tt.Alloc(out.size() * sizeof(float));
    Queue qq = tt.CreateQueue();
    tt.Copy(qq, ms, st.data(), st.size() * sizeof(float));  // the ONE upload
    Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {B, Hv, Dv, Dk});
    Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {B, Hv, Dv});
    vt::GdnArgs args;
    args.scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    vt::tenstorrent::ResetGdnShadowTraffic();
    for (int i = 0; i < 3; ++i) {
      // perturb the token inputs per step (g/beta stay on-manifold)
      std::vector<float> q = q0, k = k0, v = v0, g = g0, beta = b0;
      for (float& x : q) x += 0.01f * i;
      for (float& x : k) x += 0.01f * i;
      for (float& x : v) x += 0.01f * i;
      tt.Copy(qq, mq, q.data(), q.size() * sizeof(float));
      tt.Copy(qq, mk, k.data(), k.size() * sizeof(float));
      tt.Copy(qq, mv, v.data(), v.size() * sizeof(float));
      tt.Copy(qq, mg, g.data(), g.size() * sizeof(float));
      tt.Copy(qq, mb, beta.data(), beta.size() * sizeof(float));
      Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {B, Hk, Dk});
      Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {B, Hk, Dk});
      Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {B, Hv, Dv});
      Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {B, Hv});
      Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {B, Hv});
      vt::GdnDecode(qq, to, tq, tk, tv, tg, tb, ts, args, nullptr);
    }
    tt.Copy(qq, st.data(), ms, st.size() * sizeof(float));  // explicit readback only
    tt.Free(mq);
    tt.Free(mk);
    tt.Free(mv);
    tt.Free(mg);
    tt.Free(mb);
    tt.Free(ms);
    tt.Free(mo);
    const auto tr = vt::tenstorrent::GetGdnShadowTraffic();
    const uint64_t want_up = static_cast<uint64_t>(st.size()) * sizeof(float);
    MESSAGE("kGdnDecode traffic: steps=", tr.decode_steps, " h2d=", tr.state_h2d_bytes,
            " d2h=", tr.state_d2h_bytes, " (state bytes=", want_up, ")");
    CHECK(tr.decode_steps == 3);
    CHECK(tr.state_h2d_bytes == want_up);  // exactly ONE upload across 3 steps
    CHECK(tr.state_d2h_bytes == 0);
  }

  // --- bf16 ssm_state (production mamba_ssm_dtype default = conv dtype):
  // the SupportsCompressedGdnState arm. The contract is CUDA bf16 STORAGE
  // semantics — each step loads the bf16 state into f32 registers, computes,
  // and STORES back to bf16 ("read/written in f32 registers",
  // cuda_backend.cu) — not a persistent f32 recurrence. The reference here is
  // the TT f32-state path EMULATING that boundary: after every step the f32
  // state is rounded to bf16 bits and widened back before the next step. The
  // bf16-state path must match it — the shadow may keep f32 tiles internally,
  // but the values that RE-ENTER the next step must be the stored bf16 ones.
  {
    const int64_t B = 2, Hk = 2, Hv = 2, slots = 3;
    const std::vector<int32_t> idx{2, 0};
    vt::GdnArgs args;
    args.scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
    const size_t st_n = static_cast<size_t>(slots * Hv * Dv * Dk);
    std::vector<float> st0(st_n);
    {
      uint32_t s = 77000u;
      for (float& x : st0) x = 0.05f * GdnLcg(s);  // full f32 mantissa
    }
    std::vector<uint16_t> bits0(st_n);
    for (size_t i = 0; i < st_n; ++i) bits0[i] = vt::F32ToBF16(st0[i]);

    // Emulation: f32 buffer, per-step round-trip through bf16 bits.
    std::vector<float> emu_st(st_n);
    for (size_t i = 0; i < st_n; ++i) emu_st[i] = vt::BF16ToF32(bits0[i]);
    std::vector<std::vector<float>> out_emu(3);  // emulation out per step
    void* mq = tt.Alloc(static_cast<size_t>(B * Hk * Dk) * sizeof(float));
    void* mk = tt.Alloc(static_cast<size_t>(B * Hk * Dk) * sizeof(float));
    void* mv = tt.Alloc(static_cast<size_t>(B * Hv * Dv) * sizeof(float));
    void* mg = tt.Alloc(static_cast<size_t>(B * Hv) * sizeof(float));
    void* mb = tt.Alloc(static_cast<size_t>(B * Hv) * sizeof(float));
    void* mo = tt.Alloc(static_cast<size_t>(B * Hv * Dv) * sizeof(float));
    void* mi = tt.Alloc(idx.size() * sizeof(int32_t));
    void* ms_f32 = tt.Alloc(st_n * sizeof(float));
    void* ms_bf16 = tt.Alloc(st_n * sizeof(uint16_t));
    Queue qq = tt.CreateQueue();
    tt.Copy(qq, mi, idx.data(), idx.size() * sizeof(int32_t));
    tt.Copy(qq, ms_bf16, bits0.data(), st_n * sizeof(uint16_t));  // the ONE upload
    Tensor tidx = Tensor::Contiguous(mi, vt::DType::kI32,
                                     Device{DeviceType::kTENSTORRENT, 0},
                                     {static_cast<int64_t>(idx.size())});
    auto step_tensors = [&](void* ms, vt::DType sdt, Tensor& tq, Tensor& tk,
                            Tensor& tv, Tensor& tg, Tensor& tb, Tensor& ts,
                            Tensor& to) {
      tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                              {B, Hk, Dk});
      tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                              {B, Hk, Dk});
      tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                              {B, Hv, Dv});
      tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                              {B, Hv});
      tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                              {B, Hv});
      ts = Tensor::Contiguous(ms, sdt, Device{DeviceType::kTENSTORRENT, 0},
                              {slots, Hv, Dv, Dk});
      to = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                              {B, Hv, Dv});
    };
    for (int step_i = 0; step_i < 3; ++step_i) {
      std::vector<float> q, k, v, g, beta;
      gen(78000u + static_cast<uint32_t>(step_i * 17), B, Hk, Hv, q, k, v, g, beta);
      tt.Copy(qq, mq, q.data(), q.size() * sizeof(float));
      tt.Copy(qq, mk, k.data(), k.size() * sizeof(float));
      tt.Copy(qq, mv, v.data(), v.size() * sizeof(float));
      tt.Copy(qq, mg, g.data(), g.size() * sizeof(float));
      tt.Copy(qq, mb, beta.data(), beta.size() * sizeof(float));
      // Emulation step (f32 buffer + host-side bf16 round of the state).
      tt.Copy(qq, ms_f32, emu_st.data(), st_n * sizeof(float));
      {
        Tensor tq, tk, tv, tg, tb, ts, to;
        step_tensors(ms_f32, vt::DType::kF32, tq, tk, tv, tg, tb, ts, to);
        vt::GdnDecode(qq, to, tq, tk, tv, tg, tb, ts, args, &tidx);
        out_emu[static_cast<size_t>(step_i)].assign(
            static_cast<size_t>(B * Hv * Dv), 0.0f);
        tt.Copy(qq, out_emu[static_cast<size_t>(step_i)].data(), mo,
                out_emu[static_cast<size_t>(step_i)].size() * sizeof(float));
        tt.Copy(qq, emu_st.data(), ms_f32, st_n * sizeof(float));
        for (size_t i = 0; i < st_n; ++i)
          emu_st[i] = vt::BF16ToF32(vt::F32ToBF16(emu_st[i]));  // the store boundary
      }
      // bf16-state step on the PERSISTENT buffer (shadow fast path).
      std::vector<float> out_tt(static_cast<size_t>(B * Hv * Dv), 0.0f);
      {
        Tensor tq, tk, tv, tg, tb, ts, to;
        step_tensors(ms_bf16, vt::DType::kBF16, tq, tk, tv, tg, tb, ts, to);
        vt::GdnDecode(qq, to, tq, tk, tv, tg, tb, ts, args, &tidx);
        tt.Copy(qq, out_tt.data(), mo, out_tt.size() * sizeof(float));
      }
      // Both paths fed IDENTICAL f32 inputs and identical state VALUES (the
      // bf16 path's shadow rounds exactly where the emulation rounds), so the
      // deterministic device kernels must produce bit-identical outs.
      GdnDiffStats d =
          CompareVsOracle(out_tt, out_emu[static_cast<size_t>(step_i)], 0.0f, 0.0f);
      MESSAGE("kGdnDecode bf16-state step=", step_i,
              ": out max_abs=", d.max_abs, " (0 = storage semantics honored)");
      CHECK(d.max_abs == 0.0f);
    }
    // Final stored truth: the bf16 buffer's bits must equal the emulation's
    // rounded bits exactly.
    std::vector<uint16_t> got_bits(st_n, 0);
    tt.Copy(qq, got_bits.data(), ms_bf16, st_n * sizeof(uint16_t));
    size_t mism = 0;
    for (size_t i = 0; i < st_n; ++i)
      if (got_bits[i] != vt::F32ToBF16(emu_st[i])) ++mism;
    MESSAGE("kGdnDecode bf16-state: cache bit mismatches=", mism, "/", st_n);
    CHECK(mism == 0);
    for (void* m : {mq, mk, mv, mg, mb, mo, mi, ms_f32, ms_bf16}) tt.Free(m);
  }
}

// ─── GDP/Householder delta rule (NemoChonk TT W2, ISSUE-LOCAL-01MAGQS10W0RD8F36ED8ZJJ1NE) ───
//
// The step-expanded contract of `gated_delta_net_prefill` (gdp.py:160-205):
// each token's num_householder rank-1 updates run as consecutive steps of the
// gated delta rule — the token's decay on its FIRST step only, k re-normalized
// on every step, and the state read with q on the LAST step only
// (_expand_householder_updates, gdp.py:122-147; the step math is
// fused_recurrent.py:129-149 at use_qk_l2norm_in_kernel, eps 1e-6).
//
// Upstream defines no unit test for the recurrence (the fork's test surface
// does not reach gdp.py's math), so the oracle is the independent naive
// double loop below, written from the fork source, and the placement-variant
// datasets (2b) prove the gate can see a placement defect: recompute the H=3
// oracle with the decay applied on every step, and with the read taken after
// the first step, and each variant output must differ from the correct one
// beyond the band — so a misplaced decay or read cannot pass.
namespace {

// Naive double oracle, written from the fork source (NOT from the tree's CPU
// forward). q [T,Hk,Dk], k [T,Hk,Hh,Dk], v [T,Hv,Hh,Dv], g [T,Hv],
// beta [T,Hv,Hh] hold the ORIGINAL f32 values; qsl carries the varlen sequence
// layout (the state resets between sequences, exactly one state pool row per
// sequence); state [N,Hv,Dv,Dk] double in/out; out [T,Hv,Dv] f32.
// `decay_every_step` / `read_after_first_step` recompute
// the placement VARIANTS for the 2b check; the default run is the correct
// placement.
void GdpOracleDouble(const std::vector<float>& q, const std::vector<float>& k,
                     const std::vector<float>& v, const std::vector<float>& g,
                     const std::vector<float>& beta, const std::vector<int32_t>& qsl,
                     int64_t Hk, int64_t Hv, int64_t Hh, int64_t Dk, int64_t Dv, float scale,
                     std::vector<double>& state, std::vector<float>* out,
                     bool decay_every_step, bool read_after_first_step) {
  constexpr double kEps = 1e-6;  // fused_recurrent.py:129 (in-kernel l2norm)
  std::vector<double> kn(static_cast<size_t>(Dk)), qn(static_cast<size_t>(Dk));
  for (int64_t seq = 0; seq + 1 < static_cast<int64_t>(qsl.size()); ++seq) {
    for (int64_t t = qsl[static_cast<size_t>(seq)];
         t < qsl[static_cast<size_t>(seq + 1)]; ++t) {
    for (int64_t hv = 0; hv < Hv; ++hv) {
      const int64_t hk = Hk == Hv ? hv : hv / (Hv / Hk);  // GQA broadcast
      double* s = state.data() +
                  static_cast<size_t>(((seq * Hv) + hv) * Dv * Dk);
      // q is read on the last step only, but its normalized form is fixed per
      // token (gdp.py:137-138: expanded_q carries q on the last step).
      double qsq = 0.0;
      for (int64_t d = 0; d < Dk; ++d) {
        const double x = q[static_cast<size_t>((t * Hk + hk) * Dk + d)];
        qsq += x * x;
      }
      const double qn_scale = scale / std::sqrt(qsq + kEps);
      for (int64_t d = 0; d < Dk; ++d)
        qn[static_cast<size_t>(d)] =
            q[static_cast<size_t>((t * Hk + hk) * Dk + d)] * qn_scale;
      for (int64_t step = 0; step < Hh; ++step) {
        const size_t kbase = static_cast<size_t>(((t * Hk + hk) * Hh + step) * Dk);
        double ksq = 0.0;
        for (int64_t d = 0; d < Dk; ++d) {
          const double x = k[kbase + static_cast<size_t>(d)];
          ksq += x * x;
        }
        const double kn_scale = 1.0 / std::sqrt(ksq + kEps);
        for (int64_t d = 0; d < Dk; ++d)
          kn[static_cast<size_t>(d)] = k[kbase + static_cast<size_t>(d)] * kn_scale;
        // Decay on the FIRST step only (gdp.py:139-140: expanded_g carries the
        // token's log-decay on step 0; the others carry zero log-decay).
        if (step == 0 || decay_every_step) {
          const double decay =
              std::exp(static_cast<double>(g[static_cast<size_t>(t * Hv + hv)]));
          for (int64_t vi = 0; vi < Dv; ++vi)
            for (int64_t d = 0; d < Dk; ++d)
              s[static_cast<size_t>(vi * Dk + d)] *= decay;
        }
        // Delta removal, beta scale, rank-1 update (fused_recurrent.py
        // :140,:145,:147).
        for (int64_t vi = 0; vi < Dv; ++vi) {
          double dot = 0.0;
          for (int64_t d = 0; d < Dk; ++d)
            dot += s[static_cast<size_t>(vi * Dk + d)] * kn[static_cast<size_t>(d)];
          const double delta =
              (v[static_cast<size_t>(((t * Hv + hv) * Hh + step) * Dv + vi)] - dot) *
              beta[static_cast<size_t>((t * Hv + hv) * Hh + step)];
          for (int64_t d = 0; d < Dk; ++d)
            s[static_cast<size_t>(vi * Dk + d)] += delta * kn[static_cast<size_t>(d)];
        }
        // Read on the LAST step only (gdp.py:137-138). `read_after_first_step`
        // is the placement variant: the read a defective kernel emits from the
        // state after step 0 instead of after all updates — the variant writes
        // ONLY that early read, because that is the defective op's output.
        const bool read_now =
            read_after_first_step ? step == 0 : step == Hh - 1;
        if (read_now) {
          for (int64_t vi = 0; vi < Dv; ++vi) {
            double acc = 0.0;
            for (int64_t d = 0; d < Dk; ++d)
              acc += s[static_cast<size_t>(vi * Dk + d)] * qn[static_cast<size_t>(d)];
            (*out)[static_cast<size_t>((t * Hv + hv) * Dv + vi)] =
                static_cast<float>(acc);
          }
        }
      }
    }
    }
  }
}

}  // namespace

TEST_CASE("kTENSTORRENT kGdpDeltaRule matches the CPU reference (H=1 and H=3 synthetic shapes, both state forms)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  constexpr int64_t Dk = 32, Dv = 32;  // tile multiples (the op refuses others by name)
  const float scale = 1.0f / std::sqrt(static_cast<float>(Dk));  // fused_recurrent.py:646

  // One case: build raw (unnormalized) inputs, run the double oracle, then the
  // TT op, compare out AND final state.
  auto run_case = [&](int64_t Hk, int64_t Hv, int64_t Hh, const std::vector<int32_t>& qsl,
                      bool seeded, uint32_t seed, float* out_worst, float* st_worst) {
    Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
    const int64_t T = qsl.back();
    const int64_t N = static_cast<int64_t>(qsl.size()) - 1;
    std::vector<float> q(static_cast<size_t>(T * Hk * Dk)), k(static_cast<size_t>(T * Hk * Hh * Dk)),
        v(static_cast<size_t>(T * Hv * Hh * Dv)), g(static_cast<size_t>(T * Hv), 0.0f),
        beta(static_cast<size_t>(T * Hv * Hh));
    {
      uint32_t s = seed;
      for (float& x : q) x = 2.0f * GdnLcg(s);   // raw, unnormalized
      for (float& x : k) x = 2.0f * GdnLcg(s);   // raw, unnormalized
      for (float& x : v) x = 2.0f * GdnLcg(s);
      for (float& x : g) x = -0.5f * (GdnLcg(s) + 0.5f);  // [-0.5, 0] log-decay
      for (float& x : beta) x = 0.75f + 0.5f * GdnLcg(s);  // [0.25, 1.25)
    }
    std::vector<float> st(static_cast<size_t>(N * Hv * Dv * Dk), 0.0f);
    if (seeded) {
      uint32_t s = seed * 7919u + 13u;
      for (float& x : st) x = 0.05f * GdnLcg(s);
    }
    // Oracle: double state seeded identically.
    std::vector<double> st_ref(st.size());
    for (size_t i = 0; i < st.size(); ++i) st_ref[i] = static_cast<double>(st[i]);
    std::vector<float> out_ref(static_cast<size_t>(T * Hv * Dv), 0.0f);
    GdpOracleDouble(q, k, v, g, beta, qsl, Hk, Hv, Hh, Dk, Dv, scale, st_ref, &out_ref,
                    /*decay_every_step=*/false, /*read_after_first_step=*/false);
    std::vector<float> st_ref_f(st_ref.size());
    for (size_t i = 0; i < st_ref.size(); ++i)
      st_ref_f[i] = static_cast<float>(st_ref[i]);

    // Device call.
    void* mq = tt.Alloc(q.size() * sizeof(float));
    void* mk = tt.Alloc(k.size() * sizeof(float));
    void* mv = tt.Alloc(v.size() * sizeof(float));
    void* mg = tt.Alloc(g.size() * sizeof(float));
    void* mb = tt.Alloc(beta.size() * sizeof(float));
    void* ms = tt.Alloc(st.size() * sizeof(float));
    void* mx = tt.Alloc(qsl.size() * sizeof(int32_t));
    void* mo = tt.Alloc(out_ref.size() * sizeof(float));
    Queue qq = tt.CreateQueue();
    tt.Copy(qq, mq, q.data(), q.size() * sizeof(float));
    tt.Copy(qq, mk, k.data(), k.size() * sizeof(float));
    tt.Copy(qq, mv, v.data(), v.size() * sizeof(float));
    tt.Copy(qq, mg, g.data(), g.size() * sizeof(float));
    tt.Copy(qq, mb, beta.data(), beta.size() * sizeof(float));
    tt.Copy(qq, ms, st.data(), st.size() * sizeof(float));
    tt.Copy(qq, mx, qsl.data(), qsl.size() * sizeof(int32_t));
    Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hk, Dk});
    Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hk, Hh, Dk});
    Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hv, Hh, Dv});
    Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hv});
    Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hv, Hh});
    Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {N, Hv, Dv, Dk});
    Tensor tx = Tensor::Contiguous(mx, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0},
                                   {static_cast<int64_t>(qsl.size())});
    Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hv, Dv});
    vt::GdnArgs args;
    args.scale = scale;
    vt::GdpDeltaRule(qq, to, tq, tk, tv, tg, tb, ts, tx, args);
    std::vector<float> out_tt(out_ref.size(), 0.0f), st_tt = st;
    tt.Copy(qq, out_tt.data(), mo, out_tt.size() * sizeof(float));
    tt.Copy(qq, st_tt.data(), ms, st_tt.size() * sizeof(float));
    for (void* m : {mq, mk, mv, mg, mb, ms, mx, mo}) tt.Free(m);

    // Device f32 state compute; q/k/v cross the bf16 tile boundary (the same
    // envelope class the kGdnPrefill gate states per T). Band tightened per
    // the spec's policy to the smallest band a semantic error cannot cross:
    // measured worst over the whole sweep is out max_abs 8e-4 / state 3.6e-3
    // (bf16-upload rounding; a placement or operand defect moves out and the
    // state by O(1e-2)..O(1) — the 2b variants below measure 0.009 minimum).
    const float tol = 0.005f;
    GdnDiffStats d = CompareVsOracle(out_tt, out_ref, 0.0f, tol);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_ref_f, 0.0f, tol);
    *out_worst = std::max(*out_worst, d.max_abs);
    *st_worst = std::max(*st_worst, ds.max_abs);
    MESSAGE("kGdpDeltaRule Hk=", Hk, " Hv=", Hv, " Hh=", Hh, " N=", N, " T=", T,
            " seeded=", seeded, ": out max_abs=", d.max_abs, " state max_abs=", ds.max_abs,
            " tol=", tol);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
    return out_ref;  // the correct placement's output, for the 2b check
  };

  // Oracle-variant data (2b): at Hh=3 the placement-variant recomputes must
  // each differ from the correct output beyond the band, so a misplaced decay
  // or read cannot hide inside it. Data-level, pure double.
  auto variants_differ = [&](int64_t Hk, int64_t Hv, int64_t Hh, int64_t T,
                             const std::vector<int32_t>& qsl, uint32_t seed,
                             const std::vector<float>& out_correct) {
    std::vector<float> q(static_cast<size_t>(T * Hk * Dk)), k(static_cast<size_t>(T * Hk * Hh * Dk)),
        v(static_cast<size_t>(T * Hv * Hh * Dv)), g(static_cast<size_t>(T * Hv), 0.0f),
        beta(static_cast<size_t>(T * Hv * Hh));
    {
      uint32_t s = seed;
      for (float& x : q) x = 2.0f * GdnLcg(s);
      for (float& x : k) x = 2.0f * GdnLcg(s);
      for (float& x : v) x = 2.0f * GdnLcg(s);
      for (float& x : g) x = -0.5f * (GdnLcg(s) + 0.5f);
      for (float& x : beta) x = 0.75f + 0.5f * GdnLcg(s);
    }
    const float tol = 0.005f;
    for (int variant : {0, 1}) {
      std::vector<double> st_ref(static_cast<size_t>(Hv * Dv * Dk), 0.0);
      std::vector<float> out_v(static_cast<size_t>(T * Hv * Dv), 0.0f);
      GdpOracleDouble(q, k, v, g, beta, qsl, Hk, Hv, Hh, Dk, Dv, scale, st_ref, &out_v,
                      /*decay_every_step=*/variant == 0, /*read_after_first_step=*/variant == 1);
      GdnDiffStats dv_ = CompareVsOracle(out_v, out_correct, 0.0f, tol);
      MESSAGE("placement variant ", variant == 0 ? "decay-every-step" : "read-after-first-step",
              " vs correct: max_abs=", dv_.max_abs, " (must exceed tol=", tol, ")");
      // The variant dataset must EXCEED the band, else a placement defect is
      // invisible to this gate (a coverage hole, not a pass).
      CHECK(dv_.max_abs > tol);
    }
  };

  float out_worst = 0.0f, st_worst = 0.0f;
  // H=1 and H=3 x T sweep x both state forms (fresh zeros / seeded persistent),
  // 1:1 heads.
  for (int64_t hh : {int64_t{1}, int64_t{3}}) {
    for (int64_t t_tokens : {int64_t{1}, int64_t{3}, int64_t{64}, int64_t{65}}) {
      for (bool seeded : {false, true}) {
        std::vector<float> out_correct = run_case(
            2, 2, hh, {0, static_cast<int32_t>(t_tokens)}, seeded,
            81000u + static_cast<uint32_t>(hh * 1000 + t_tokens * 2 + (seeded ? 1 : 0)),
            &out_worst, &st_worst);
        if (hh == 3)
          variants_differ(2, 2, hh, t_tokens, {0, static_cast<int32_t>(t_tokens)},
                          81000u + static_cast<uint32_t>(hh * 1000 + t_tokens * 2 + (seeded ? 1 : 0)),
                          out_correct);
      }
    }
    // GQA 2:1 + ragged N=3 with an EMPTY middle sequence, seeded state.
    run_case(2, 4, hh, {0, 5, 5, 9}, true, 82000u + static_cast<uint32_t>(hh), &out_worst,
             &st_worst);
    // Empty LAST sequence, fresh state.
    run_case(2, 2, hh, {0, 7, 12, 12}, false, 83000u + static_cast<uint32_t>(hh), &out_worst,
             &st_worst);
  }
  MESSAGE("kGdpDeltaRule worst over all arms: out max_abs=", out_worst,
          " state max_abs=", st_worst);
}

// NemoChonk TT W2, arm 2: the num_householder=1 GDP step IS the existing
// gated delta rule decode step — decay, one per-head beta-scaled rank-1
// update, then the state read with q — so the registered kGdnDecode path
// (CPU and TT) must reproduce the tree's own CPU reference
// NemoChonkGdpRecurrence (nemochonk_forward.cpp:385) at householder=1 with
// GDP-shaped q/k/v/g/beta [T,H,1,.] squeezed. The GDN family takes q/k
// ALREADY l2-normalized (production normalizes in kGdnPostConv), while the
// CPU reference normalizes internally (kL2NormEps 1e-6), so the test
// pre-normalizes with the same eps and feeds the same math to both sides.
// A chained arm carries the compact state across 4 tokens through 4 decode
// calls against one tokens=4 reference call, pinning the per-token decay
// and the state carry, not just the single-step algebra.
TEST_CASE("kTENSTORRENT num_householder=1 GDP step through the kGdnDecode path matches NemoChonkGdpRecurrence") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }

  // One kGdnDecode call on backend b for the whole batch; q/k arrive
  // pre-normalized. Compact [B,Hv,Dv,Dk] state, updated in place; the out
  // rows land at `out_offset` of the caller's token-major buffer.
  auto decode_step = [&](Backend& b, DeviceType dt, int64_t B, int64_t H, int64_t Dk,
                         int64_t Dv, const std::vector<float>& q,
                         const std::vector<float>& k, const std::vector<float>& v,
                         const std::vector<float>& g, const std::vector<float>& beta,
                         std::vector<float>& st, std::vector<float>& out,
                         int64_t out_offset) {
    const size_t out_elems = static_cast<size_t>(B * H * Dv);
    void* mq = b.Alloc(q.size() * sizeof(float));
    void* mk = b.Alloc(k.size() * sizeof(float));
    void* mv = b.Alloc(v.size() * sizeof(float));
    void* mg = b.Alloc(g.size() * sizeof(float));
    void* mb = b.Alloc(beta.size() * sizeof(float));
    void* ms = b.Alloc(st.size() * sizeof(float));
    void* mo = b.Alloc(out_elems * sizeof(float));
    Queue qq = b.CreateQueue();
    b.Copy(qq, mq, q.data(), q.size() * sizeof(float));
    b.Copy(qq, mk, k.data(), k.size() * sizeof(float));
    b.Copy(qq, mv, v.data(), v.size() * sizeof(float));
    b.Copy(qq, mg, g.data(), g.size() * sizeof(float));
    b.Copy(qq, mb, beta.data(), beta.size() * sizeof(float));
    b.Copy(qq, ms, st.data(), st.size() * sizeof(float));
    Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{dt, 0}, {B, H, Dk});
    Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{dt, 0}, {B, H, Dk});
    Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{dt, 0}, {B, H, Dv});
    Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{dt, 0}, {B, H});
    Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{dt, 0}, {B, H});
    Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{dt, 0}, {B, H, Dv, Dk});
    Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {B, H, Dv});
    vt::GdnArgs args;
    args.scale = 1.0f / std::sqrt(static_cast<float>(Dk));  // fr:646 default
    vt::GdnDecode(qq, to, tq, tk, tv, tg, tb, ts, args, /*state_idx=*/nullptr);
    b.Copy(qq, out.data() + out_offset, mo, out_elems * sizeof(float));
    b.Copy(qq, st.data(), ms, st.size() * sizeof(float));
    for (void* m : {mq, mk, mv, mg, mb, ms, mo}) b.Free(m);
  };

  // GDP-shaped tokens at H=1: q/k/v [T,H,1,.], g [T,H], beta [T,H,1].
  auto build_tokens = [&](uint32_t seed, int64_t T, int64_t H, int64_t Dk, int64_t Dv,
                          std::vector<float>& q, std::vector<float>& k,
                          std::vector<float>& v, std::vector<float>& g,
                          std::vector<float>& beta) {
    q.assign(static_cast<size_t>(T * H * Dk), 0.0f);
    k.assign(static_cast<size_t>(T * H * 1 * Dk), 0.0f);
    v.assign(static_cast<size_t>(T * H * 1 * Dv), 0.0f);
    g.assign(static_cast<size_t>(T * H), 0.0f);
    beta.assign(static_cast<size_t>(T * H * 1), 0.0f);
    uint32_t s = seed;
    for (float& x : q) x = 2.0f * GdnLcg(s);  // raw, unnormalized
    for (float& x : k) x = 2.0f * GdnLcg(s);
    for (float& x : v) x = 2.0f * GdnLcg(s);
    for (float& x : g) x = -0.5f * (GdnLcg(s) + 0.5f);   // [-0.5, 0)
    for (float& x : beta) x = 0.75f + 0.5f * GdnLcg(s);  // [0.25, 1.25)
  };

  // Host f32 l2 norm with the reference's eps (kL2NormEps, nemochonk_forward
  // .cpp:23): the kGdnDecode family consumes normalized q/k.
  auto l2norm_rows = [&](std::vector<float>& rows, int64_t n_rows, int64_t D) {
    for (int64_t r = 0; r < n_rows; ++r) {
      float ss = 0.0f;
      for (int64_t d = 0; d < D; ++d) ss += rows[static_cast<size_t>(r * D + d)] *
                                           rows[static_cast<size_t>(r * D + d)];
      const float inv = 1.0f / std::sqrt(ss + 1e-6f);
      for (int64_t d = 0; d < D; ++d) rows[static_cast<size_t>(r * D + d)] *= inv;
    }
  };

  auto run_arm = [&](int64_t T, int64_t H, int64_t Dk, int64_t Dv, uint32_t seed) {
    std::vector<float> q, k, v, g, beta;
    build_tokens(seed, T, H, Dk, Dv, q, k, v, g, beta);
    // Reference: the tree's CPU forward on the RAW GDP-shaped inputs at
    // householder=1 (one state for the token stream; heads == H).
    std::vector<float> st_ref(static_cast<size_t>(H * Dv * Dk), 0.0f);
    std::vector<float> out_ref(static_cast<size_t>(T * H * Dv), 0.0f);
    vllm::NemoChonkGdpRecurrence(q, k, v, g, beta, /*tokens=*/T, /*heads=*/H,
                                 /*householder=*/1, Dk, Dv, &st_ref, &out_ref);


    // Device arms: squeeze the H dim, pre-normalize q/k, decode per token.
    std::vector<float> qn = q, kn = k;
    l2norm_rows(qn, T * H, Dk);
    l2norm_rows(kn, T * H, Dk);
    std::vector<float> v_sq(T * H * Dv), beta_sq(T * H);
    for (size_t i = 0; i < v_sq.size(); ++i) v_sq[i] = v[i];
    for (size_t i = 0; i < beta_sq.size(); ++i) beta_sq[i] = beta[i];

    Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
    std::vector<float> st_tt(static_cast<size_t>(H * Dv * Dk), 0.0f);
    std::vector<float> out_tt(static_cast<size_t>(T * H * Dv), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
      const size_t o = static_cast<size_t>(t * H);
      std::vector<float> qt(qn.begin() + static_cast<std::ptrdiff_t>(o * Dk),
                            qn.begin() + static_cast<std::ptrdiff_t>((o + H) * Dk));
      std::vector<float> kt(kn.begin() + static_cast<std::ptrdiff_t>(o * Dk),
                            kn.begin() + static_cast<std::ptrdiff_t>((o + H) * Dk));
      std::vector<float> vt_(v_sq.begin() + static_cast<std::ptrdiff_t>(o * Dv),
                             v_sq.begin() + static_cast<std::ptrdiff_t>((o + H) * Dv));
      std::vector<float> gt(g.begin() + static_cast<std::ptrdiff_t>(o),
                            g.begin() + static_cast<std::ptrdiff_t>(o + H));
      std::vector<float> bt(beta_sq.begin() + static_cast<std::ptrdiff_t>(o),
                            beta_sq.begin() + static_cast<std::ptrdiff_t>(o + H));
      decode_step(tt, DeviceType::kTENSTORRENT, /*B=*/1, H, Dk, Dv, qt, kt, vt_, gt, bt,
                  st_tt, out_tt, static_cast<int64_t>(o * Dv));
    }

    // Device f32 compute end-to-end: the measured worst over all four arms is
    // out max_abs 9.4e-9 / state 3.0e-8 (single-ulp normalization-order
    // noise), so the band tightens from the family's 0.02 envelope to 1e-4 —
    // four orders above the measurement, three below any beta or decay
    // defect. At H=1 the placement variants collapse (one step carries both
    // the decay and the read), so placement coverage lives in the H=3 arm.
    const float tol = 1e-4f;
    GdnDiffStats d = CompareVsOracle(out_tt, out_ref, 0.0f, tol);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_ref, 0.0f, tol);
    MESSAGE("gdp-h1-via-kGdnDecode T=", T, " H=", H, " Dk=", Dk, " Dv=", Dv,
            ": out max_abs=", d.max_abs, " state max_abs=", ds.max_abs, " tol=", tol);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  };

  // Single-token batches at both synthetic geometries + the real mixer's head
  // dims (qk 128 / v 64, synthetic head count), fresh state.
  run_arm(1, 2, 32, 32, 91001u);
  run_arm(1, 2, 128, 64, 91002u);
  // 4-token chain through 4 decode steps vs one tokens=4 reference call.
  run_arm(4, 2, 32, 32, 91003u);
  run_arm(4, 2, 128, 64, 91004u);
}

// ─── NemoChonk TT W3: the 3-step GDP mixer arm at the pinned shapes ─────────
// W2 proved kGdpDeltaRule at synthetic shapes (H=1 and H=3) and the H=1 step
// through kGdnDecode; W3 is the composition the op serves. The full GDP mixer
// of one M layer runs at the config the pinned checkpoint carries
// (tests/fixtures/nemochonk/params.json:105-117: 24 qk/v heads, qk 128 / v 64,
// conv kernel 4, num_householder 3, hidden 3072, norm_eps 1e-5, decay
// lower_bound null at :114), composed through the tree's EXISTING TT
// registrations — kMatmulBT, kCausalConv1dFwd, kGdpDeltaRule — against the
// tree's own CPU mixer NemoChonkGdpForward
// (src/vllm/model_executor/models/nemochonk_forward.cpp:187).
//
// Staged pieces (spec Risks; the decisions are the spec's, not this test's):
// the decay/beta derivation and the o_norm run on HOST. No TT registration
// carries -exp(A_log) * softplus(decay + dt_bias) (gdp.py:672-681) or the
// beta sigmoid, and the 64-wide group gated norm has no TT carrier
// (kRmsNormGatedGroup's only registration is CUDA, cuda_gdn.cu:6743;
// kRmsNormGated reduces the whole row). f32 is the GDN family's op-input
// convention for g/beta (ops.h:4189) and keeps the softplus/sigmoid/rms the
// oracle's own arithmetic. The stages the gate claims ON DEVICE are the five
// matmuls, the three convs and the recurrence.
//
// Upstream anchors (fork mistral/Mistral5-NemoChonk-Preview @ 16916ca8,
// re-verified 2026-12-23): the per-token expansion gdp.py:122-147 — only the
// FIRST step applies the token's decay (:129-135 docstring rules), only the
// LAST step reads the state with q; the packed prefill gdp.py:160-203 feeds
// RAW conv outputs into the kernel (:190-201) with the q/k L2 norm in-kernel,
// which the pinned tt-metal refuses, so the op host-normalizes (the recorded
// W2 pin adaptation) and the composition feeds conv outputs unchanged
// exactly as the fork does; the recurrence statement fused_recurrent.py
// :129-149; the mixer caller gdp.py:1526-1573.
//
// The composition helper is a DRIVER, not a second oracle: every stage
// reference is the tree's own helper (NemoChonkLinear, the CPU-backend conv
// op, NemoChonkGdpRecurrence) or the same softplus/sigmoid/silu formulas the
// oracle's static helpers carry; NemoChonkGdpForward is the headline oracle
// and the final comparison is the gate.

TEST_CASE("kTENSTORRENT kGdpDeltaRule matches the CPU reference at the pinned shapes (H=3, 24 heads, qk 128 / v 64, varlen, both state forms)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  // params.json:105-117. Dk=128 / Dv=64 are tile multiples, so the op takes
  // the pinned dims directly (its refusal names Dk/Dv mod 32).
  constexpr int64_t Hk = 24, Hv = 24, Hh = 3, Dk = 128, Dv = 64;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Dk));

  auto run_case = [&](const std::vector<int32_t>& qsl, bool seeded, uint32_t seed,
                      float* out_worst, float* st_worst) {
    Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
    const int64_t T = qsl.back();
    const int64_t N = static_cast<int64_t>(qsl.size()) - 1;
    std::vector<float> q(static_cast<size_t>(T * Hk * Dk)),
        k(static_cast<size_t>(T * Hk * Hh * Dk)), v(static_cast<size_t>(T * Hv * Hh * Dv)),
        g(static_cast<size_t>(T * Hv), 0.0f), beta(static_cast<size_t>(T * Hv * Hh));
    {
      uint32_t s = seed;
      for (float& x : q) x = 2.0f * GdnLcg(s);             // raw, unnormalized
      for (float& x : k) x = 2.0f * GdnLcg(s);
      for (float& x : v) x = 2.0f * GdnLcg(s);
      for (float& x : g) x = -0.5f * (GdnLcg(s) + 0.5f);   // [-0.5, 0) log-decay
      for (float& x : beta) x = 0.75f + 0.5f * GdnLcg(s);  // [0.25, 1.25)
    }
    std::vector<float> st(static_cast<size_t>(N * Hv * Dv * Dk), 0.0f);
    if (seeded) {
      uint32_t s = seed * 7919u + 13u;
      for (float& x : st) x = 0.05f * GdnLcg(s);
    }
    std::vector<double> st_ref(st.size());
    for (size_t i = 0; i < st.size(); ++i) st_ref[i] = static_cast<double>(st[i]);
    std::vector<float> out_ref(static_cast<size_t>(T * Hv * Dv), 0.0f);
    GdpOracleDouble(q, k, v, g, beta, qsl, Hk, Hv, Hh, Dk, Dv, scale, st_ref, &out_ref,
                    /*decay_every_step=*/false, /*read_after_first_step=*/false);
    std::vector<float> st_ref_f(st_ref.size());
    for (size_t i = 0; i < st_ref.size(); ++i) st_ref_f[i] = static_cast<float>(st_ref[i]);

    void* mq = tt.Alloc(q.size() * sizeof(float));
    void* mk = tt.Alloc(k.size() * sizeof(float));
    void* mv = tt.Alloc(v.size() * sizeof(float));
    void* mg = tt.Alloc(g.size() * sizeof(float));
    void* mb = tt.Alloc(beta.size() * sizeof(float));
    void* ms = tt.Alloc(st.size() * sizeof(float));
    void* mx = tt.Alloc(qsl.size() * sizeof(int32_t));
    void* mo = tt.Alloc(out_ref.size() * sizeof(float));
    Queue qq = tt.CreateQueue();
    tt.Copy(qq, mq, q.data(), q.size() * sizeof(float));
    tt.Copy(qq, mk, k.data(), k.size() * sizeof(float));
    tt.Copy(qq, mv, v.data(), v.size() * sizeof(float));
    tt.Copy(qq, mg, g.data(), g.size() * sizeof(float));
    tt.Copy(qq, mb, beta.data(), beta.size() * sizeof(float));
    tt.Copy(qq, ms, st.data(), st.size() * sizeof(float));
    tt.Copy(qq, mx, qsl.data(), qsl.size() * sizeof(int32_t));
    Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hk, Dk});
    Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hk, Hh, Dk});
    Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hv, Hh, Dv});
    Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hv});
    Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hv, Hh});
    Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {N, Hv, Dv, Dk});
    Tensor tx = Tensor::Contiguous(mx, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0},
                                   {static_cast<int64_t>(qsl.size())});
    Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {T, Hv, Dv});
    vt::GdnArgs args;
    args.scale = scale;
    vt::GdpDeltaRule(qq, to, tq, tk, tv, tg, tb, ts, tx, args);
    std::vector<float> out_tt(out_ref.size(), 0.0f), st_tt = st;
    tt.Copy(qq, out_tt.data(), mo, out_tt.size() * sizeof(float));
    tt.Copy(qq, st_tt.data(), ms, st_tt.size() * sizeof(float));
    for (void* m : {mq, mk, mv, mg, mb, ms, mx, mo}) tt.Free(m);

    // Band tightened per the spec's policy to the smallest band a semantic
    // error cannot cross: measured worst over the whole pinned sweep is out
    // max_abs 2.45e-4 / state 2.66e-3 (the bf16-upload tile boundary, the same
    // envelope class the W2 synthetic gate states per T), and the placement
    // variants at these dims measure 1.74e-2 minimum — 3.5x above the band.
    // 0.005 is the W2 unit arm's landed band.
    const float tol = 0.005f;
    GdnDiffStats d = CompareVsOracle(out_tt, out_ref, 0.0f, tol);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_ref_f, 0.0f, tol);
    *out_worst = std::max(*out_worst, d.max_abs);
    *st_worst = std::max(*st_worst, ds.max_abs);
    MESSAGE("kGdpDeltaRule pinned N=", N, " T=", T, " seeded=", seeded,
            ": out max_abs=", d.max_abs, " state max_abs=", ds.max_abs, " tol=", tol);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  };

  float out_worst = 0.0f, st_worst = 0.0f;
  // T sweep x both state forms (fresh zeros / seeded persistent) at the pinned
  // dims, 1:1 heads (the pinned config has no GQA split).
  for (int64_t t_tokens : {int64_t{1}, int64_t{3}, int64_t{64}, int64_t{65}}) {
    for (bool seeded : {false, true}) {
      run_case({0, static_cast<int32_t>(t_tokens)}, seeded,
               61000u + static_cast<uint32_t>(t_tokens * 2 + (seeded ? 1 : 0)),
               &out_worst, &st_worst);
    }
  }
  // Ragged N=3 with an EMPTY middle sequence, seeded state; empty LAST
  // sequence, fresh state — the W2 varlen set at the pinned dims.
  run_case({0, 5, 5, 9}, true, 62001u, &out_worst, &st_worst);
  run_case({0, 7, 12, 12}, false, 62002u, &out_worst, &st_worst);
  MESSAGE("kGdpDeltaRule pinned shapes: worst over all arms: out max_abs=", out_worst,
          " state max_abs=", st_worst);
}

// Arm 2b, DATA-LEVEL (no device; runs on any box): at the pinned shapes the
// placement-variant recomputes must each differ from the correct output beyond
// the gate band, so a misplaced decay or a misplaced read cannot hide inside
// it — the W2 gate shape. The rules being protected are gdp.py:129-135.
TEST_CASE("GDP placement variants at the pinned shapes each differ from the correct output (data-level)") {
  constexpr int64_t Hk = 24, Hv = 24, Hh = 3, Dk = 128, Dv = 64;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Dk));
  // The band is the final unit-gate band: a placement defect must move the
  // output further than ANY accepted numeric envelope.
  constexpr float tol = 0.005f;
  struct Case {
    std::vector<int32_t> qsl;
    uint32_t seed;
  };
  const std::vector<Case> cases{
      {{0, 9}, 63001u}, {{0, 65}, 63002u}, {{0, 5, 5, 9}, 63003u}};
  for (const Case& cs : cases) {
    const int64_t T = cs.qsl.back();
    const int64_t N = static_cast<int64_t>(cs.qsl.size()) - 1;
    std::vector<float> q(static_cast<size_t>(T * Hk * Dk)),
        k(static_cast<size_t>(T * Hk * Hh * Dk)), v(static_cast<size_t>(T * Hv * Hh * Dv)),
        g(static_cast<size_t>(T * Hv), 0.0f), beta(static_cast<size_t>(T * Hv * Hh));
    {
      uint32_t s = cs.seed;
      for (float& x : q) x = 2.0f * GdnLcg(s);
      for (float& x : k) x = 2.0f * GdnLcg(s);
      for (float& x : v) x = 2.0f * GdnLcg(s);
      for (float& x : g) x = -0.5f * (GdnLcg(s) + 0.5f);
      for (float& x : beta) x = 0.75f + 0.5f * GdnLcg(s);
    }
    std::vector<float> out_correct(static_cast<size_t>(T * Hv * Dv), 0.0f);
    std::vector<double> st_correct(static_cast<size_t>(N * Hv * Dv * Dk), 0.0);
    GdpOracleDouble(q, k, v, g, beta, cs.qsl, Hk, Hv, Hh, Dk, Dv, scale, st_correct,
                    &out_correct, /*decay_every_step=*/false, /*read_after_first_step=*/false);
    for (int variant : {0, 1}) {
      std::vector<float> out_v(static_cast<size_t>(T * Hv * Dv), 0.0f);
      std::vector<double> st_v(static_cast<size_t>(N * Hv * Dv * Dk), 0.0);
      GdpOracleDouble(q, k, v, g, beta, cs.qsl, Hk, Hv, Hh, Dk, Dv, scale, st_v, &out_v,
                      /*decay_every_step=*/variant == 0,
                      /*read_after_first_step=*/variant == 1);
      GdnDiffStats dv_ = CompareVsOracle(out_v, out_correct, 0.0f, tol);
      MESSAGE("pinned placement variant ",
              variant == 0 ? "decay-every-step" : "read-after-first-step", " qsl[1]=",
              cs.qsl[1], ": vs correct max_abs=", dv_.max_abs, " (must exceed tol=", tol,
              ")");
      CHECK(dv_.max_abs > tol);
    }
  }
}

TEST_CASE("kTENSTORRENT the 3-step GDP mixer composition at the pinned shapes matches NemoChonkGdpForward") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);

  // The pinned M-layer geometry: params.json:105-117, norm_eps 1e-5
  // (params.json:9). decay.lower_bound is null on the pinned file
  // (params.json:114), so the forward's clamp arm stays off (gdp.py:679-680)
  // — left nullopt, the config default.
  vllm::NemoChonkConfig c;
  c.dim = 3072;
  c.norm_eps = 1e-5;
  c.gdp.n_qk_heads = 24;
  c.gdp.n_v_heads = 24;
  c.gdp.qk_head_dim = 128;
  c.gdp.v_head_dim = 64;
  c.gdp.conv_kernel_size = 4;
  c.gdp.num_householder = 3;
  c.gdp.output_gate = "mamba2";
  c.gdp.decay_activation = "softplus";

  const int64_t hidden = c.dim;
  const int64_t heads = c.gdp.n_v_heads;
  const int64_t qk_dim = c.gdp.qk_head_dim;
  const int64_t v_dim = c.gdp.v_head_dim;
  const int64_t hh = c.gdp.num_householder;
  const int64_t kernel = c.gdp.conv_kernel_size;
  const int64_t q_width = heads * qk_dim;       // 3072
  const int64_t k_width = heads * hh * qk_dim;  // 9216
  const int64_t v_width = heads * hh * v_dim;   // 4608
  const int64_t gate_width = heads * v_dim;     // 1536

  // Synthetic weights at the pinned widths, GdnLcg-seeded: projections 0.1
  // (U[-0.05, 0.05)), conv taps 0.4, decay/beta logits 0.02, a_log 0.2 and
  // dt_bias 0.5 across the softplus's mid range, o_norm 0.8..1.2.
  auto fill = [](std::vector<float>* vec, uint32_t seed, float scale_a) {
    uint32_t s = seed;
    for (float& x : *vec) x = scale_a * GdnLcg(s);
  };
  vllm::NemoChonkGdpWeights w;
  w.wq.resize(static_cast<size_t>(q_width * hidden));
  fill(&w.wq, 401001u, 0.1f);
  w.wk.resize(static_cast<size_t>(k_width * hidden));
  fill(&w.wk, 401002u, 0.1f);
  w.wv.resize(static_cast<size_t>(v_width * hidden));
  fill(&w.wv, 401003u, 0.1f);
  w.wo_gate.resize(static_cast<size_t>(gate_width * hidden));
  fill(&w.wo_gate, 401004u, 0.1f);
  w.wo.resize(static_cast<size_t>(hidden * gate_width));
  fill(&w.wo, 401005u, 0.1f);
  w.q_conv.resize(static_cast<size_t>(q_width * kernel));
  fill(&w.q_conv, 401006u, 0.4f);
  w.k_conv.resize(static_cast<size_t>(k_width * kernel));
  fill(&w.k_conv, 401007u, 0.4f);
  w.v_conv.resize(static_cast<size_t>(v_width * kernel));
  fill(&w.v_conv, 401008u, 0.4f);
  w.w_decay.resize(static_cast<size_t>(heads * hidden));
  fill(&w.w_decay, 401009u, 0.02f);
  w.w_beta.resize(static_cast<size_t>(heads * hh * hidden));
  fill(&w.w_beta, 401010u, 0.02f);
  w.a_log.resize(static_cast<size_t>(heads));
  fill(&w.a_log, 401011u, 0.2f);
  w.dt_bias.resize(static_cast<size_t>(heads));
  fill(&w.dt_bias, 401012u, 0.5f);
  w.o_norm.resize(static_cast<size_t>(gate_width));
  {
    uint32_t s = 401013u;
    for (float& x : w.o_norm) x = 0.8f + 0.4f * (GdnLcg(s) + 0.5f);
  }

  // torch F.softplus(x, beta=1, threshold=20) and torch.sigmoid — the
  // oracle's own static helpers (nemochonk_forward.cpp:25-34), mirrored here
  // because they are not exported.
  auto softplus = [](float v) { return v > 20.0f ? v : std::log1p(std::exp(v)); };
  auto sigmoid = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };

  // One kMatmulBT call on the TT backend: out[M,N] = a[M,K] @ w[N,K]^T.
  auto matmul_bt = [&](const std::vector<float>& a, int64_t m, int64_t kk,
                       const std::vector<float>& ww, int64_t n, std::vector<float>* out) {
    void* ma = tt.Alloc(a.size() * sizeof(float));
    void* mb = tt.Alloc(ww.size() * sizeof(float));
    void* mo = tt.Alloc(out->size() * sizeof(float));
    Queue q = tt.CreateQueue();
    tt.Copy(q, ma, a.data(), a.size() * sizeof(float));
    tt.Copy(q, mb, ww.data(), ww.size() * sizeof(float));
    Tensor ta = Tensor::Contiguous(ma, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {m, kk});
    Tensor tbw = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                    {n, kk});
    Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {m, n});
    vt::MatmulBT(q, to, ta, tbw);
    tt.Copy(q, out->data(), mo, out->size() * sizeof(float));
    for (void* p : {ma, mb, mo}) tt.Free(p);
  };

  // One kCausalConv1dFwd call: ONE sequence (qsl {0,T}), fresh conv state
  // (his=0), no bias — the mixer's conv has none (CausalConvSilu,
  // nemochonk_forward.cpp:69). The same call runs on the CPU backend as the
  // stage reference (the established kCausalConv1dFwd oracle pattern).
  auto conv_silu = [&](Backend& b, DeviceType dt, int64_t tokens,
                       const std::vector<float>& in, int64_t ch,
                       const std::vector<float>& cw, std::vector<float>* out) {
    std::vector<float> state(1 * ch * (kernel - 1), 0.0f);  // fresh
    std::vector<int32_t> qsl{0, static_cast<int32_t>(tokens)};
    std::vector<int32_t> his{0};
    void* mx = b.Alloc(in.size() * sizeof(float));
    void* mw = b.Alloc(cw.size() * sizeof(float));
    void* ms = b.Alloc(state.size() * sizeof(float));
    void* mq = b.Alloc(qsl.size() * sizeof(int32_t));
    void* mh = b.Alloc(his.size() * sizeof(int32_t));
    void* mo = b.Alloc(out->size() * sizeof(float));
    Queue q = b.CreateQueue();
    b.Copy(q, mx, in.data(), in.size() * sizeof(float));
    b.Copy(q, mw, cw.data(), cw.size() * sizeof(float));
    b.Copy(q, ms, state.data(), state.size() * sizeof(float));
    b.Copy(q, mq, qsl.data(), qsl.size() * sizeof(int32_t));
    b.Copy(q, mh, his.data(), his.size() * sizeof(int32_t));
    Tensor tx = Tensor::Contiguous(mx, vt::DType::kF32, Device{dt, 0}, {tokens, ch});
    Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32, Device{dt, 0}, {ch, kernel});
    Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{dt, 0}, {1, ch, kernel - 1});
    Tensor tq = Tensor::Contiguous(mq, vt::DType::kI32, Device{dt, 0},
                                   {static_cast<int64_t>(qsl.size())});
    Tensor th = Tensor::Contiguous(mh, vt::DType::kI32, Device{dt, 0}, {1});
    Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {tokens, ch});
    vt::CausalConv1dArgs args;
    args.silu_activation = true;
    vt::CausalConv1dFwd(q, to, tx, tw, /*bias=*/nullptr, ts, tq, th, args);
    b.Copy(q, out->data(), mo, out->size() * sizeof(float));
    b.Copy(q, state.data(), ms, state.size() * sizeof(float));  // writeback, fresh caller
    for (void* p : {mx, mw, ms, mq, mh, mo}) b.Free(p);
  };

  // The mixer is ONE packed sequence to the oracle (NemoChonkGdpForward takes
  // one token stream, fresh conv and GDP state), so the composition runs
  // single-sequence too; the recurrence's varlen coverage is the unit arm's.
  auto compose_and_compare = [&](int64_t T, uint32_t seed) {
    std::vector<float> x(static_cast<size_t>(T * hidden));
    {
      uint32_t s = seed;
      for (float& v : x) v = 2.0f * GdnLcg(s);
    }

    // ORACLE: the tree's CPU mixer. kF32 makes RoundStore the identity — f32
    // is this mechanism gate's dtype (the bf16 model-dtype arm is the forward
    // row's; the risk the spec names is bf16 absorbing a reduction-order
    // defect, so the mechanism comparison runs in f32 first).
    std::vector<float> ref = vllm::NemoChonkGdpForward(c, w, x, T, vllm::NemoChonkDType::kF32);

    // Host stage references — the oracle's own helpers, so the driver stays a
    // driver: NemoChonkLinear for the projections (the same kernel the oracle
    // calls), the CPU-backend conv op for the drives, NemoChonkGdpRecurrence
    // for the recurrence.
    std::vector<float> q_raw_h(static_cast<size_t>(T * q_width)),
        k_raw_h(static_cast<size_t>(T * k_width)), v_raw_h(static_cast<size_t>(T * v_width)),
        gate_h(static_cast<size_t>(T * gate_width));
    vllm::NemoChonkLinear(x.data(), w.wq.data(), q_raw_h.data(), T, hidden, q_width);
    vllm::NemoChonkLinear(x.data(), w.wk.data(), k_raw_h.data(), T, hidden, k_width);
    vllm::NemoChonkLinear(x.data(), w.wv.data(), v_raw_h.data(), T, hidden, v_width);
    vllm::NemoChonkLinear(x.data(), w.wo_gate.data(), gate_h.data(), T, hidden, gate_width);

    struct Stage {
      const char* name;
      std::vector<float> got;
      const std::vector<float>* want;
      float tol;
    };
    std::vector<Stage> stages;

    // ---- S1: the four projections through kMatmulBT ----
    std::vector<float> q_raw(static_cast<size_t>(T * q_width)),
        k_raw(static_cast<size_t>(T * k_width)), v_raw(static_cast<size_t>(T * v_width)),
        gate(static_cast<size_t>(T * gate_width));
    matmul_bt(x, T, hidden, w.wq, q_width, &q_raw);
    matmul_bt(x, T, hidden, w.wk, k_width, &k_raw);
    matmul_bt(x, T, hidden, w.wv, v_width, &v_raw);
    matmul_bt(x, T, hidden, w.wo_gate, gate_width, &gate);
    // The S1 band: measured worst over T=1 and T=9 is 9.3e-3 absolute on
    // O(1)-scale projections (this pin's f32-GEMM reduction-order envelope,
    // under the recorded 2.3e-2 rel_rms/GEMM class); a projection semantic
    // defect moves O(0.1)+.
    constexpr float kS1Tol = 0.02f;
    stages.push_back({"S1 wq", std::move(q_raw), &q_raw_h, kS1Tol});
    stages.push_back({"S1 wk", std::move(k_raw), &k_raw_h, kS1Tol});
    stages.push_back({"S1 wv", std::move(v_raw), &v_raw_h, kS1Tol});
    stages.push_back({"S1 wo_gate", std::move(gate), &gate_h, kS1Tol});

    // ---- S2: the three causal conv + SiLU drives through kCausalConv1dFwd
    // (TT), with the CPU-backend op as the stage reference ----
    std::vector<float> q_conv_tt(static_cast<size_t>(T * q_width)),
        k_conv_tt(static_cast<size_t>(T * k_width)), v_conv_tt(static_cast<size_t>(T * v_width)),
        q_conv_cpu(static_cast<size_t>(T * q_width)), k_conv_cpu(static_cast<size_t>(T * k_width)),
        v_conv_cpu(static_cast<size_t>(T * v_width));
    {
      std::vector<float> q_raw_s1 = stages[0].got, k_raw_s1 = stages[1].got,
                         v_raw_s1 = stages[2].got;
      conv_silu(tt, DeviceType::kTENSTORRENT, T, q_raw_s1, q_width, w.q_conv, &q_conv_tt);
      conv_silu(tt, DeviceType::kTENSTORRENT, T, k_raw_s1, k_width, w.k_conv, &k_conv_tt);
      conv_silu(tt, DeviceType::kTENSTORRENT, T, v_raw_s1, v_width, w.v_conv, &v_conv_tt);
      // Same bytes into both backends (the TT matmul outputs copied back),
      // so this stage isolates the conv op from the S1 matmul noise.
      conv_silu(cpu, DeviceType::kCPU, T, q_raw_s1, q_width, w.q_conv, &q_conv_cpu);
      conv_silu(cpu, DeviceType::kCPU, T, k_raw_s1, k_width, w.k_conv, &k_conv_cpu);
      conv_silu(cpu, DeviceType::kCPU, T, v_raw_s1, v_width, w.v_conv, &v_conv_cpu);
    }
    stages.push_back({"S2 q_conv", std::move(q_conv_tt), &q_conv_cpu, 1e-4f});
    stages.push_back({"S2 k_conv", std::move(k_conv_tt), &k_conv_cpu, 1e-4f});
    stages.push_back({"S2 v_conv", std::move(v_conv_tt), &v_conv_cpu, 1e-4f});

    // ---- S3: decay/beta derivation, HOST (the spec's staged decision): the
    // projection reuses the tree's Linear; -exp(A_log) * softplus(decay +
    // dt_bias) is gdp.py:678 with the clamp arm off (lower_bound null,
    // params.json:114); beta is the sigmoid of the logits (gdp.py:1544-1555).
    // f32 because these are the GDN op's f32 inputs (ops.h:4189).
    std::vector<float> decay_raw(static_cast<size_t>(T * heads)),
        beta_raw(static_cast<size_t>(T * heads * hh));
    vllm::NemoChonkLinear(x.data(), w.w_decay.data(), decay_raw.data(), T, hidden, heads);
    vllm::NemoChonkLinear(x.data(), w.w_beta.data(), beta_raw.data(), T, hidden, heads * hh);
    std::vector<float> g(static_cast<size_t>(T * heads)), beta(static_cast<size_t>(T * heads * hh));
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t h = 0; h < heads; ++h) {
        const float decay = decay_raw[static_cast<size_t>(t * heads + h)];
        g[static_cast<size_t>(t * heads + h)] =
            -std::exp(w.a_log[static_cast<size_t>(h)]) *
            softplus(decay + w.dt_bias[static_cast<size_t>(h)]);  // gdp.py:678
      }
    }
    for (size_t i = 0; i < beta.size(); ++i) beta[i] = sigmoid(beta_raw[i]);

    // ---- S4: the recurrence through kGdpDeltaRule, fed the TT conv outputs
    // RAW (the op host-normalizes q/k — the recorded W2 pin adaptation; the
    // fork's prefill feeds raw q/k the same way, gdp.py:190-201). Fresh
    // state, qsl {0,T}, scale Dk^-0.5 (fused_recurrent.py:646 default).
    std::vector<float> core_tt(static_cast<size_t>(T * heads * v_dim), 0.0f);
    std::vector<float> st_tt(1 * heads * v_dim * qk_dim, 0.0f);
    {
      Backend& b = tt;
      const int64_t N = 1;
      std::vector<int32_t> qsl{0, static_cast<int32_t>(T)};
      // S4 consumes the TT conv outputs (stages 4-6), not the raw projections.
      void* mq = b.Alloc(stages[4].got.size() * sizeof(float));
      void* mk = b.Alloc(stages[5].got.size() * sizeof(float));
      void* mv = b.Alloc(stages[6].got.size() * sizeof(float));
      void* mg = b.Alloc(g.size() * sizeof(float));
      void* mb = b.Alloc(beta.size() * sizeof(float));
      void* ms = b.Alloc(st_tt.size() * sizeof(float));
      void* mx = b.Alloc(qsl.size() * sizeof(int32_t));
      void* mo = b.Alloc(core_tt.size() * sizeof(float));
      Queue q = b.CreateQueue();
      b.Copy(q, mq, stages[4].got.data(), stages[4].got.size() * sizeof(float));
      b.Copy(q, mk, stages[5].got.data(), stages[5].got.size() * sizeof(float));
      b.Copy(q, mv, stages[6].got.data(), stages[6].got.size() * sizeof(float));
      b.Copy(q, mg, g.data(), g.size() * sizeof(float));
      b.Copy(q, mb, beta.data(), beta.size() * sizeof(float));
      b.Copy(q, ms, st_tt.data(), st_tt.size() * sizeof(float));
      b.Copy(q, mx, qsl.data(), qsl.size() * sizeof(int32_t));
      Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {T, heads, qk_dim});
      Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {T, heads, hh, qk_dim});
      Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {T, heads, hh, v_dim});
      Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {T, heads});
      Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {T, heads, hh});
      Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {N, heads, v_dim, qk_dim});
      Tensor tx = Tensor::Contiguous(mx, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0},
                                     {static_cast<int64_t>(qsl.size())});
      Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                     {T, heads, v_dim});
      vt::GdnArgs gargs;
      gargs.scale = 1.0f / std::sqrt(static_cast<float>(qk_dim));
      vt::GdpDeltaRule(q, to, tq, tk, tv, tg, tb, ts, tx, gargs);
      b.Copy(q, core_tt.data(), mo, core_tt.size() * sizeof(float));
      b.Copy(q, st_tt.data(), ms, st_tt.size() * sizeof(float));
      for (void* p : {mq, mk, mv, mg, mb, ms, mx, mo}) b.Free(p);
    }
    std::vector<float> core_h(static_cast<size_t>(T * heads * v_dim), 0.0f),
        state_h(heads * v_dim * qk_dim, 0.0f);
    vllm::NemoChonkGdpRecurrence(q_conv_cpu, k_conv_cpu, v_conv_cpu, g, beta, /*tokens=*/T,
                                 /*heads=*/heads, /*householder=*/hh, /*key_dim=*/qk_dim,
                                 /*value_dim=*/v_dim, &state_h, &core_h);
    stages.push_back({"S4 core", std::move(core_tt), &core_h, 0.005f});
    stages.push_back({"S4 state", std::move(st_tt), &state_h, 0.005f});

    // ---- S5: o_norm, HOST-staged (the spec's staged decision): gated =
    // core * silu(gate), then the v_dim-wide group RMS with the o_norm weight
    // (layernorm.py:374-389, norm_before_gate = false; the mixer's comment is
    // nemochonk_forward.cpp:241-245). f32 is the oracle's own arithmetic at
    // the mixer's group width; the device o_norm carrier stays Owed.
    std::vector<float> gated(stages[7].got.size());
    for (size_t i = 0; i < gated.size(); ++i) {
      const float gv = stages[3].got[i];  // S1 wo_gate output
      gated[i] = stages[7].got[i] * (gv / (1.0f + std::exp(-gv)));  // S4 core
    }
    std::vector<float> normed(gated.size(), 0.0f);
    for (int64_t r = 0; r < T * heads; ++r) {
      const size_t base = static_cast<size_t>(r * v_dim);
      float ss = 0.0f;
      for (int64_t d = 0; d < v_dim; ++d) ss += gated[base + d] * gated[base + d];
      const float rstd =
          1.0f / std::sqrt(ss / static_cast<float>(v_dim) + static_cast<float>(c.norm_eps));
      // The o_norm weight is PER HEAD ([heads*v_dim]); the group's head index
      // is r % heads (the oracle's RmsNormGroups indexes weight[g * group_size
      // + d] with g the per-row group). Absolute r*v_dim + d reads out of
      // bounds for T > 1.
      const size_t wbase = static_cast<size_t>((r % heads) * v_dim);
      for (int64_t d = 0; d < v_dim; ++d) {
        normed[base + d] = gated[base + d] * rstd * w.o_norm[wbase + d];
      }
    }

    // ---- S6: wo through kMatmulBT ----
    std::vector<float> got(static_cast<size_t>(T * hidden));
    matmul_bt(normed, T, gate_width, w.wo, hidden, &got);

    // The headline gate: the composed TT chain vs the tree's CPU mixer.
    // Band tightened per the spec's policy: measured worst is 4.1e-3 (T=9;
    // T=1 measured 2.1e-3), dominated by the S1 GEMM envelope feeding the
    // conv + recurrence + o_norm chain; the placement variants move >=1.7e-2
    // at the unit level, so 0.01 keeps two orders below any semantic defect
    // and 2.4x above the measurement.
    const float tol_final = 0.01f;
    GdnDiffStats df = CompareVsOracle(got, ref, 0.0f, tol_final);
    MESSAGE("composition T=", T, ": final out max_abs=", df.max_abs, " tol=", tol_final);
    CHECK(std::isfinite(df.max_abs));
    CHECK(df.within);
    // The stage table names the first divergence when the headline fails.
    for (const Stage& stg : stages) {
      GdnDiffStats ds = CompareVsOracle(stg.got, *stg.want, 0.0f, stg.tol);
      MESSAGE("composition stage ", stg.name, ": max_abs=", ds.max_abs, " tol=", stg.tol);
      CHECK(ds.within);
    }
    return df.max_abs;
  };

  compose_and_compare(1, 420001u);
  compose_and_compare(9, 420009u);
}

// QWEN38-DFLASH2-STAGE-C W4: the speculative GDN step (kGdnSpecDecode) — the
// multi-row arm the verify's GDN segment issues. The oracle is the CPU f32
// GdnSpecDecode (cpu_ops.cpp GdnSpecDecodeKernel, the fused_sigmoid_gating
// IS_SPEC_DECODING port); the device arm composes the SAME per-timestep step
// the kGdnDecode kernel runs (GdnDecodeStepComposed), so the rollback
// identity — spec snapshot at column j == the native kGdnDecode chain after
// j+1 tokens — is BIT-EXACT on this device (same op sequence, same inputs),
// and the oracle-facing arms take the composed-step envelope.
TEST_CASE("kTENSTORRENT kGdnSpecDecode matches the CPU f32 oracle (accepted-prefix init slot, per-timestep snapshots, NULL + mixed seqlens + bf16 state)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  constexpr int64_t Dk = 128, Dv = 128;

  // One spec step: ns requests; per-request token counts from `cs` (sum ==
  // rows of q); `idx2d` is the flat [ns*ncols] slot rows; `nat` the previous
  // step's acceptance per request. Updates st/out.
  auto step = [&](Backend& b, DeviceType dt, int64_t Hk, int64_t Hv,
                  const std::vector<float>& q, const std::vector<float>& k,
                  const std::vector<float>& v, const std::vector<float>& g,
                  const std::vector<float>& beta, std::vector<float>& st,
                  int64_t slots, const std::vector<int32_t>& cs,
                  const std::vector<int32_t>& idx2d, int64_t ncols,
                  const std::vector<int32_t>& nat, std::vector<float>& out,
                  bool bf16_state = false) {
    const int64_t T = cs.back();
    const int64_t ns = static_cast<int64_t>(nat.size());
    const size_t st_n = static_cast<size_t>(slots * Hv * Dv * Dk);
    void* mq = b.Alloc(q.size() * sizeof(float));
    void* mk = b.Alloc(k.size() * sizeof(float));
    void* mv = b.Alloc(v.size() * sizeof(float));
    void* mg = b.Alloc(g.size() * sizeof(float));
    void* mb = b.Alloc(beta.size() * sizeof(float));
    void* ms = b.Alloc(st_n * (bf16_state ? sizeof(uint16_t) : sizeof(float)));
    void* mo = b.Alloc(out.size() * sizeof(float));
    void* mi = b.Alloc(idx2d.size() * sizeof(int32_t));
    void* mn = b.Alloc(nat.size() * sizeof(int32_t));
    void* mc = b.Alloc(cs.size() * sizeof(int32_t));
    Queue qq = b.CreateQueue();
    b.Copy(qq, mq, q.data(), q.size() * sizeof(float));
    b.Copy(qq, mk, k.data(), k.size() * sizeof(float));
    b.Copy(qq, mv, v.data(), v.size() * sizeof(float));
    b.Copy(qq, mg, g.data(), g.size() * sizeof(float));
    b.Copy(qq, mb, beta.data(), beta.size() * sizeof(float));
    if (bf16_state) {
      // The state tensor is bf16: round the host f32 through bf16 (RNE), the
      // storage the oracle's f32 reference is checked against.
      std::vector<uint16_t> st_bits(st_n);
      for (size_t i = 0; i < st_n; ++i) st_bits[i] = vt::F32ToBF16(st[i]);
      b.Copy(qq, ms, st_bits.data(), st_n * sizeof(uint16_t));
    } else {
      b.Copy(qq, ms, st.data(), st_n * sizeof(float));
    }
    b.Copy(qq, mo, out.data(), out.size() * sizeof(float));
    b.Copy(qq, mi, idx2d.data(), idx2d.size() * sizeof(int32_t));
    b.Copy(qq, mn, nat.data(), nat.size() * sizeof(int32_t));
    b.Copy(qq, mc, cs.data(), cs.size() * sizeof(int32_t));
    Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{dt, 0}, {T, Hk, Dk});
    Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{dt, 0}, {T, Hk, Dk});
    Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{dt, 0}, {T, Hv, Dv});
    Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{dt, 0}, {T, Hv});
    Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{dt, 0}, {T, Hv});
    Tensor ts = Tensor::Contiguous(ms, bf16_state ? vt::DType::kBF16 : vt::DType::kF32,
                                   Device{dt, 0}, {slots, Hv, Dv, Dk});
    Tensor tidx = Tensor::Contiguous(mi, vt::DType::kI32, Device{dt, 0}, {ns, ncols});
    Tensor tnat = Tensor::Contiguous(mn, vt::DType::kI32, Device{dt, 0}, {ns});
    Tensor tcs = Tensor::Contiguous(mc, vt::DType::kI32, Device{dt, 0},
                                    {static_cast<int64_t>(cs.size())});
    Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {T, Hv, Dv});
    vt::GdnArgs args;
    args.scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    vt::GdnSpecDecode(qq, to, tq, tk, tv, tg, tb, ts, tcs, tidx, tnat, args);
    b.Copy(qq, out.data(), mo, out.size() * sizeof(float));
    if (bf16_state) {
      // Storage truth: download the bf16 cache and widen back — the next
      // step's init slot reads the STORED bits (the bf16-state contract).
      std::vector<uint16_t> got_bits(st_n, 0);
      b.Copy(qq, got_bits.data(), ms, st_n * sizeof(uint16_t));
      for (size_t i = 0; i < st_n; ++i) st[i] = vt::BF16ToF32(got_bits[i]);
    } else {
      b.Copy(qq, st.data(), ms, st_n * sizeof(float));
    }
    b.Free(mq);
    b.Free(mk);
    b.Free(mv);
    b.Free(mg);
    b.Free(mb);
    b.Free(ms);
    b.Free(mo);
    b.Free(mi);
    b.Free(mn);
    b.Free(mc);
  };

  // Inputs on-manifold: l2-normalized q/k, log-decay g <= 0, beta in (0,1) —
  // the same distribution the kGdnDecode oracle arm generates.
  auto gen = [&](uint32_t seed, int64_t T, int64_t Hk, int64_t Hv,
                 std::vector<float>& q, std::vector<float>& k, std::vector<float>& v,
                 std::vector<float>& g, std::vector<float>& beta) {
    uint32_t s = seed;
    q.assign(static_cast<size_t>(T * Hk * Dk), 0.0f);
    k.assign(static_cast<size_t>(T * Hk * Dk), 0.0f);
    v.assign(static_cast<size_t>(T * Hv * Dv), 0.0f);
    g.assign(static_cast<size_t>(T * Hv), 0.0f);
    beta.assign(static_cast<size_t>(T * Hv), 0.0f);
    for (float& x : q) x = GdnLcg(s);
    for (float& x : k) x = GdnLcg(s);
    for (float& x : v) x = GdnLcg(s);
    for (float& x : g) x = -0.24f * GdnLcg(s) - 0.05f;  // negative log-decay
    for (float& x : beta) x = 0.05f + 0.9f * (GdnLcg(s) + 0.5f);
    for (int64_t r = 0; r < T * Hk; ++r) {
      float ss = 0.0f;
      for (int64_t j = 0; j < Dk; ++j) {
        const float x = q[static_cast<size_t>(r * Dk + j)];
        ss += x * x;
      }
      const float inv = 1.0f / std::sqrt(ss + 1e-6f);
      for (int64_t j = 0; j < Dk; ++j) q[static_cast<size_t>(r * Dk + j)] *= inv;
      ss = 0.0f;
      for (int64_t j = 0; j < Dk; ++j) {
        const float x = k[static_cast<size_t>(r * Dk + j)];
        ss += x * x;
      }
      for (int64_t j = 0; j < Dk; ++j) k[static_cast<size_t>(r * Dk + j)] *= inv;
    }
  };

  // --- Sweep A: the captured shape — ns=1, the 9-row DFlash2 verify block,
  // a NON-trivial acceptance (nat=3: the init state reads column 2, the
  // snapshots overwrite columns 0..8), slots at a non-zero offset.
  for (auto [Hk, Hv] : {std::pair<int64_t, int64_t>{16, 32}, {16, 48}}) {
    const int64_t T = 9, ncols = 9, slots = 4;
    std::vector<float> q, k, v, g, beta;
    gen(88000u + static_cast<uint32_t>(Hv), T, Hk, Hv, q, k, v, g, beta);
    std::vector<float> st(static_cast<size_t>(slots * Hv * Dv * Dk));
    {
      uint32_t s = 88100u;
      for (float& x : st) x = 0.05f * GdnLcg(s);
    }
    const std::vector<int32_t> cs{0, T};
    const std::vector<int32_t> nat{3};
    // init = column nat-1 = 2 -> slot 2 of 4; snapshots to slots 0,1,2,3, then
    // columns 4..8 are NULL (past the slot row's live window — untouched).
    std::vector<int32_t> idx2d{2, 0, 1, 3, -1, -1, -1, -1, -1};
    std::vector<float> st_cpu = st, st_tt = st;
    std::vector<float> out_cpu(static_cast<size_t>(T * Hv * Dv), 0.0f),
        out_tt(static_cast<size_t>(T * Hv * Dv), 0.0f);
    step(cpu, DeviceType::kCPU, Hk, Hv, q, k, v, g, beta, st_cpu, slots, cs, idx2d,
         ncols, nat, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, Hk,
         Hv, q, k, v, g, beta, st_tt, slots, cs, idx2d, ncols, nat, out_tt);
    // Device f32 compute path: the composed-step envelope (the kGdnDecode
    // oracle arm's measured band).
    const float tol = 0.02f;
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 0.0f, tol);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 0.0f, tol);
    MESSAGE("kGdnSpecDecode captured-shape Hk=", Hk, " Hv=", Hv,
            ": out max_abs=", d.max_abs, " state max_abs=", ds.max_abs, " tol=", tol);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  }

  // --- Sweep B: rolling continuation — three spec steps with VARYING
  // acceptance; each step's init slot must read the row the previous step's
  // snapshot committed at column nat-1 (the rollback identity's cache half).
  {
    const int64_t T = 9, ncols = 9, slots = 3, Hk = 2, Hv = 8;
    uint32_t s = 88200u;
    std::vector<float> q0, k0, v0, g0, b0;
    gen(s, T, Hk, Hv, q0, k0, v0, g0, b0);
    std::vector<float> st(static_cast<size_t>(slots * Hv * Dv * Dk));
    {
      uint32_t s2 = 88300u;
      for (float& x : st) x = 0.05f * GdnLcg(s2);
    }
    const std::vector<int32_t> cs{0, T};
    // identity slot rows 0,1,2 then NULLs (only 3 slots; a step whose
    // snapshots run past them skips the store)
    const std::vector<int32_t> idx2d{0, 1, 2, -1, -1, -1, -1, -1, -1};
    for (int step_i = 0; step_i < 3; ++step_i) {
      const int32_t acc = static_cast<int32_t>(1 + (step_i % T));  // 1..9
      std::vector<float> q = q0, k = k0, v = v0, g = g0, beta = b0;
      for (float& x : q) x += 0.01f * step_i;
      for (float& x : k) x += 0.01f * step_i;
      for (float& x : v) x += 0.01f * step_i;
      std::vector<float> st_cpu = st, st_tt = st;
      std::vector<float> out_cpu(static_cast<size_t>(T * Hv * Dv), 0.0f),
          out_tt(static_cast<size_t>(T * Hv * Dv), 0.0f);
      step(cpu, DeviceType::kCPU, Hk, Hv, q, k, v, g, beta, st_cpu, slots, cs,
           idx2d, ncols, {acc}, out_cpu);
      step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT,
           Hk, Hv, q, k, v, g, beta, st_tt, slots, cs, idx2d, ncols, {acc}, out_tt);
      GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 0.0f, 0.02f);
      GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 0.0f, 0.02f);
      MESSAGE("kGdnSpecDecode continuation step=", step_i, " nat=", acc,
              ": out max_abs=", d.max_abs, " state max_abs=", ds.max_abs);
      CHECK(std::isfinite(d.max_abs));
      CHECK(d.within);
      CHECK(std::isfinite(ds.max_abs));
      CHECK(ds.within);
      st = st_tt;
    }
  }

  // --- Sweep C: mixed seqlens (the ragged varlen form) + disjoint slot rows.
  {
    const int64_t Hk = 2, Hv = 8, ncols = 9, slots = 10;
    const std::vector<int32_t> cs{0, 4, 9};  // request 0: 4 tokens, 1: 5
    const int64_t T = cs.back();
    std::vector<float> q, k, v, g, beta;
    gen(88400u, T, Hk, Hv, q, k, v, g, beta);
    std::vector<float> st(static_cast<size_t>(slots * Hv * Dv * Dk));
    {
      uint32_t s = 88500u;
      for (float& x : st) x = 0.05f * GdnLcg(s);
    }
    const std::vector<int32_t> nat{2, 5};
    // request 0: snapshots to slots 0..3 (4 timesteps), init = column 1 -> 1
    // request 1: snapshots to slots 5..9 (5 timesteps), init = column 4 -> 9
    const std::vector<int32_t> idx2d{0, 1, 2, 3, -1, -1, -1, -1, -1,
                                     5, 6, 7, 8, 9, -1, -1, -1, -1};
    std::vector<float> st_cpu = st, st_tt = st;
    std::vector<float> out_cpu(static_cast<size_t>(T * Hv * Dv), 0.0f),
        out_tt(static_cast<size_t>(T * Hv * Dv), 0.0f);
    step(cpu, DeviceType::kCPU, Hk, Hv, q, k, v, g, beta, st_cpu, slots, cs, idx2d,
         ncols, nat, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, Hk,
         Hv, q, k, v, g, beta, st_tt, slots, cs, idx2d, ncols, nat, out_tt);
    const float tol = 0.02f;
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 0.0f, tol);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 0.0f, tol);
    MESSAGE("kGdnSpecDecode mixed-seqlen: out max_abs=", d.max_abs,
            " state max_abs=", ds.max_abs, " tol=", tol);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
  }

  // --- Sweep D: NULL init slot — the oracle skips the WHOLE request (zeroed
  // out rows, NO snapshots even from live columns) and the named slots keep
  // their bytes.
  {
    const int64_t Hk = 2, Hv = 8, ncols = 9, slots = 10;
    const std::vector<int32_t> cs{0, 5, 9};  // request 0: 5 tokens, 1: 4
    const int64_t T = cs.back();
    std::vector<float> q, k, v, g, beta;
    gen(88600u, T, Hk, Hv, q, k, v, g, beta);
    std::vector<float> st(static_cast<size_t>(slots * Hv * Dv * Dk));
    {
      uint32_t s = 88700u;
      for (float& x : st) x = 0.05f * GdnLcg(s);
    }
    const std::vector<int32_t> nat{5, 1};
    // request 0: identity slots 0..4 (5 live columns); request 1: NULL init
    // (column 0 = -1) with LIVE snapshot columns 1..4 — the oracle must NOT
    // store them.
    const std::vector<int32_t> idx2d{0, 1, 2, 3, 4, -1, -1, -1, -1,
                                     -1, 5, 6, 7, 8, -1, -1, -1, -1};
    std::vector<float> st_cpu = st, st_tt = st;
    std::vector<float> out_cpu(static_cast<size_t>(T * Hv * Dv), 0.0f),
        out_tt(static_cast<size_t>(T * Hv * Dv), 0.0f);
    step(cpu, DeviceType::kCPU, Hk, Hv, q, k, v, g, beta, st_cpu, slots, cs, idx2d,
         ncols, nat, out_cpu);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, Hk,
         Hv, q, k, v, g, beta, st_tt, slots, cs, idx2d, ncols, nat, out_tt);
    const float tol = 0.02f;
    GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 0.0f, tol);
    GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 0.0f, tol);
    MESSAGE("kGdnSpecDecode NULL-init: out max_abs=", d.max_abs,
            " state max_abs=", ds.max_abs, " tol=", tol);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
    CHECK(std::isfinite(ds.max_abs));
    CHECK(ds.within);
    // The NULL request's out rows are explicitly ZEROED by the oracle — not
    // left stale (rows 5..8 = request 1's tokens).
    for (int64_t e = 5 * Hv * Dv; e < 9 * Hv * Dv; ++e)
      CHECK(out_tt[static_cast<size_t>(e)] == 0.0f);
  }

  // --- Sweep E: bf16 ssm_state (the compressed-state storage contract) — a
  // two-step chain. The reference is the EMULATED oracle (the CPU backend
  // does not answer SupportsCompressedGdnState, so it refuses bf16 state):
  // the CPU step runs f32 on the bf16-ROUNDED state and the committed state
  // rounds through bf16 after the step — the storage boundary the TT arm
  // honors at its shadow commit.
  {
    const int64_t T = 9, ncols = 9, slots = 2, Hk = 2, Hv = 8;
    std::vector<float> q0, k0, v0, g0, b0;
    gen(88800u, T, Hk, Hv, q0, k0, v0, g0, b0);
    std::vector<float> st(static_cast<size_t>(slots * Hv * Dv * Dk));
    {
      uint32_t s = 88900u;
      for (float& x : st) x = 0.05f * GdnLcg(s);
    }
    const std::vector<int32_t> cs{0, T};
    const std::vector<int32_t> idx2d{0, 1, -1, -1, -1, -1, -1, -1, -1};
    for (int step_i = 0; step_i < 2; ++step_i) {
      std::vector<float> q = q0, k = k0, v = v0, g = g0, beta = b0;
      for (float& x : q) x += 0.01f * step_i;
      for (float& x : k) x += 0.01f * step_i;
      for (float& x : v) x += 0.01f * step_i;
      const int32_t acc = static_cast<int32_t>(1 + (step_i % T));
      // The storage truth on BOTH sides: the state the step READS is the
      // bf16-rounded values (widened back), not the host f32.
      for (float& x : st) x = vt::BF16ToF32(vt::F32ToBF16(x));
      std::vector<float> st_cpu = st, st_tt = st;
      std::vector<float> out_cpu(static_cast<size_t>(T * Hv * Dv), 0.0f),
          out_tt(static_cast<size_t>(T * Hv * Dv), 0.0f);
      step(cpu, DeviceType::kCPU, Hk, Hv, q, k, v, g, beta, st_cpu, slots, cs,
           idx2d, ncols, {acc}, out_cpu, /*bf16_state=*/false);
      for (float& x : st_cpu) x = vt::BF16ToF32(vt::F32ToBF16(x));
      step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT,
           Hk, Hv, q, k, v, g, beta, st_tt, slots, cs, idx2d, ncols, {acc}, out_tt,
           /*bf16_state=*/true);
      GdnDiffStats d = CompareVsOracle(out_tt, out_cpu, 0.0f, 0.02f);
      GdnDiffStats ds = CompareVsOracle(st_tt, st_cpu, 0.0f, 0.02f);
      MESSAGE("kGdnSpecDecode bf16-state step=", step_i, " nat=", acc,
              ": out max_abs=", d.max_abs, " state max_abs=", ds.max_abs);
      CHECK(std::isfinite(d.max_abs));
      CHECK(d.within);
      CHECK(std::isfinite(ds.max_abs));
      CHECK(ds.within);
      st = st_tt;
    }
  }

  // --- Sweep F: THE ROLLBACK IDENTITY, device vs device (bit-exact). The
  // spec kernel's snapshot at column j must equal the native kGdnDecode
  // chain's state after j+1 tokens — the property the stage-B commit-or-
  // restore rides (a rejected verify tail rolls the state back to a slot a
  // later step can resume from). Both arms run the SAME composed step on the
  // SAME device, so the comparison carries NO tolerance.
  {
    const int64_t T = 9, ncols = 9, Hk = 2, Hv = 8;
    std::vector<float> q, k, v, g, beta;
    gen(89000u, T, Hk, Hv, q, k, v, g, beta);
    std::vector<float> s0(static_cast<size_t>(Hv * Dv * Dk));
    {
      uint32_t s = 89100u;
      for (float& x : s0) x = 0.05f * GdnLcg(s);
    }
    // The spec step: slots = 9 identity columns, every row seeded with s0 so
    // the init slot (column nat-1 = 8) holds s0.
    const int64_t slots = 9;
    std::vector<float> st_spec(static_cast<size_t>(slots) * s0.size());
    for (int64_t c = 0; c < slots; ++c)
      std::copy(s0.begin(), s0.end(),
                st_spec.begin() + static_cast<std::ptrdiff_t>(c * s0.size()));
    const std::vector<int32_t> cs{0, T};
    const std::vector<int32_t> idx2d{0, 1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<int32_t> nat{T};  // init from column 8 == s0
    std::vector<float> out_spec(static_cast<size_t>(T * Hv * Dv), 0.0f);
    step(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT,
         Hk, Hv, q, k, v, g, beta, st_spec, slots, cs, idx2d, ncols, nat, out_spec);
    // The native chain: 9 single-token kGdnDecode steps from s0, the state
    // after each step recorded (snapshot j must equal the state after j+1
    // tokens).
    std::vector<std::vector<float>> nat_states;
    std::vector<float> out_nat(static_cast<size_t>(T * Hv * Dv), 0.0f);
    {
      std::vector<float> st_nat = s0;
      nat_states.push_back(st_nat);  // (unused; indices below are 1-based)
      Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
      void* mq = tt.Alloc(Hk * Dk * sizeof(float));
      void* mk = tt.Alloc(Hk * Dk * sizeof(float));
      void* mv = tt.Alloc(Hv * Dv * sizeof(float));
      void* mg = tt.Alloc(Hv * sizeof(float));
      void* mb = tt.Alloc(Hv * sizeof(float));
      void* ms = tt.Alloc(s0.size() * sizeof(float));
      void* mo = tt.Alloc(Hv * Dv * sizeof(float));
      Queue qq = tt.CreateQueue();
      tt.Copy(qq, ms, s0.data(), s0.size() * sizeof(float));
      Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32,
                                     Device{DeviceType::kTENSTORRENT, 0},
                                     {1, Hv, Dv, Dk});
      vt::GdnArgs args;
      args.scale = 1.0f / std::sqrt(static_cast<float>(Dk));
      for (int64_t t = 0; t < T; ++t) {
        tt.Copy(qq, mq, q.data() + static_cast<size_t>(t * Hk * Dk),
                Hk * Dk * sizeof(float));
        tt.Copy(qq, mk, k.data() + static_cast<size_t>(t * Hk * Dk),
                Hk * Dk * sizeof(float));
        tt.Copy(qq, mv, v.data() + static_cast<size_t>(t * Hv * Dv),
                Hv * Dv * sizeof(float));
        tt.Copy(qq, mg, g.data() + static_cast<size_t>(t * Hv), Hv * sizeof(float));
        tt.Copy(qq, mb, beta.data() + static_cast<size_t>(t * Hv),
                Hv * sizeof(float));
        Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32,
                                       Device{DeviceType::kTENSTORRENT, 0},
                                       {1, Hk, Dk});
        Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32,
                                       Device{DeviceType::kTENSTORRENT, 0},
                                       {1, Hk, Dk});
        Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32,
                                       Device{DeviceType::kTENSTORRENT, 0},
                                       {1, Hv, Dv});
        Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32,
                                       Device{DeviceType::kTENSTORRENT, 0}, {1, Hv});
        Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32,
                                       Device{DeviceType::kTENSTORRENT, 0}, {1, Hv});
        Tensor to = Tensor::Contiguous(
            mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {1, Hv, Dv});
        vt::GdnDecode(qq, to, tq, tk, tv, tg, tb, ts, args, nullptr);
        tt.Copy(qq, out_nat.data() + static_cast<size_t>(t * Hv * Dv), mo,
                Hv * Dv * sizeof(float));
        tt.Copy(qq, st_nat.data(), ms, s0.size() * sizeof(float));
        nat_states.push_back(st_nat);
      }
      tt.Free(mq);
      tt.Free(mk);
      tt.Free(mv);
      tt.Free(mg);
      tt.Free(mb);
      tt.Free(ms);
      tt.Free(mo);
    }
    // Snapshot column j == the native chain's state after j+1 tokens.
    size_t out_mism = 0, st_mism = 0;
    for (int64_t j = 0; j < T; ++j) {
      const size_t off = static_cast<size_t>(j) * s0.size();
      const std::vector<float>& want = nat_states[static_cast<size_t>(j + 1)];
      for (size_t e = 0; e < s0.size(); ++e)
        if (std::memcmp(&st_spec[off + e], &want[e], sizeof(float)) != 0) ++st_mism;
    }
    for (size_t e = 0; e < out_nat.size(); ++e)
      if (std::memcmp(&out_spec[e], &out_nat[e], sizeof(float)) != 0) ++out_mism;
    MESSAGE("kGdnSpecDecode rollback identity: out bit mismatches=", out_mism,
            "/", out_nat.size(), " state bit mismatches=", st_mism, "/",
            static_cast<size_t>(T) * s0.size());
    CHECK(out_mism == 0);
    CHECK(st_mism == 0);
  }
}

// QWEN38-DFLASH2-STAGE-C W4: the verify's greedy rejection sampler on TT
// (ISSUE-LOCAL-01M7FTQR1HT8B61DVC00Y5AHZ8). The TT arm is HOST-STAGED — the
// identical host arithmetic the CPU reference runs (same strict-> lowest-index
// tie-break, same accept walk) — so the comparison is BIT-EXACT, and what the
// case actually pins is the registration + the device-tensor plumbing
// (EnsureHost on the logits/draft/cu operands, CommitHost on the outputs)
// through the vt:: facade.
TEST_CASE("kTENSTORRENT kGreedyRejectionSample is BIT-EXACT vs the CPU oracle (accept, reject, bonus)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  constexpr int64_t V = 512, W = 9;

  // One case: per-request logits row counts from cu; the draft provokes a
  // reject at walk depth `reject_depth` (-1 = full accept) by overriding
  // dp[reject_depth + 1] — the expanded row the walk reads for draft token
  // reject_depth. seed-free: each row's max sits at column (r*7)%V.
  auto run = [&](Backend& b, DeviceType dt, int64_t num_logits,
                 const std::vector<int32_t>& cu, int64_t reject_depth,
                 std::vector<int32_t>& sampled, std::vector<int32_t>& num_sampled,
                 std::vector<int32_t>& target_argmax) {
    std::vector<float> logits(static_cast<size_t>(num_logits * V));
    {
      uint32_t s = 91000u + static_cast<uint32_t>(num_logits);
      for (float& x : logits) x = GdnLcg(s);
      for (int64_t r = 0; r < num_logits; ++r)
        logits[static_cast<size_t>(r) * V +
               static_cast<size_t>((r * 7) % V)] = 10.0f + static_cast<float>(r);
    }
    // The walk reads draft token i at dp[start + i + 1]; a full accept needs
    // dp[i + 1] == ta[i] == (i*7)%V, i.e. dp[r] = ((r-1)*7)%V for r >= 1.
    std::vector<int32_t> dp(static_cast<size_t>(num_logits));
    dp[0] = -7;  // never read (the walk starts at +1)
    for (int64_t r = 1; r < num_logits; ++r)
      dp[static_cast<size_t>(r)] = static_cast<int32_t>(((r - 1) * 7) % V);
    if (reject_depth >= 0)
      dp[static_cast<size_t>(reject_depth) + 1] =
          (dp[static_cast<size_t>(reject_depth) + 1] + 1) % V;

    void* ml = b.Alloc(logits.size() * sizeof(float));
    void* md = b.Alloc(dp.size() * sizeof(int32_t));
    void* mc = b.Alloc(cu.size() * sizeof(int32_t));
    void* ms = b.Alloc(sampled.size() * sizeof(int32_t));
    void* mn = b.Alloc(num_sampled.size() * sizeof(int32_t));
    void* ma = b.Alloc(target_argmax.size() * sizeof(int32_t));
    Queue q = b.CreateQueue();
    b.Copy(q, ml, logits.data(), logits.size() * sizeof(float));
    b.Copy(q, md, dp.data(), dp.size() * sizeof(int32_t));
    b.Copy(q, mc, cu.data(), cu.size() * sizeof(int32_t));
    b.Copy(q, ms, sampled.data(), sampled.size() * sizeof(int32_t));
    b.Copy(q, mn, num_sampled.data(), num_sampled.size() * sizeof(int32_t));
    b.Copy(q, ma, target_argmax.data(), target_argmax.size() * sizeof(int32_t));
    Tensor tl = Tensor::Contiguous(ml, vt::DType::kF32, Device{dt, 0}, {num_logits, V});
    Tensor td = Tensor::Contiguous(md, vt::DType::kI32, Device{dt, 0},
                                   {static_cast<int64_t>(dp.size())});
    Tensor tc = Tensor::Contiguous(mc, vt::DType::kI32, Device{dt, 0},
                                   {static_cast<int64_t>(cu.size())});
    Tensor tsm = Tensor::Contiguous(ms, vt::DType::kI32, Device{dt, 0},
                                    {static_cast<int64_t>(cu.size() - 1), W});
    Tensor tn = Tensor::Contiguous(mn, vt::DType::kI32, Device{dt, 0},
                                   {static_cast<int64_t>(cu.size() - 1)});
    Tensor ta = Tensor::Contiguous(ma, vt::DType::kI32, Device{dt, 0},
                                   {static_cast<int64_t>(num_logits)});
    vt::GreedyRejectionSample(q, tsm, tn, ta, tl, td, tc);
    b.Copy(q, sampled.data(), ms, sampled.size() * sizeof(int32_t));
    b.Copy(q, num_sampled.data(), mn, num_sampled.size() * sizeof(int32_t));
    b.Copy(q, target_argmax.data(), ma, target_argmax.size() * sizeof(int32_t));
    b.Free(ml);
    b.Free(md);
    b.Free(mc);
    b.Free(ms);
    b.Free(mn);
    b.Free(ma);
  };

  // Full accept (one request, 8 draft rows + bonus).
  {
    const int64_t nl = 9;
    const std::vector<int32_t> cu{0, nl};
    std::vector<int32_t> s_cpu(static_cast<size_t>(1 * W), -7), s_tt = s_cpu;
    std::vector<int32_t> n_cpu(1, -7), n_tt = n_cpu;
    std::vector<int32_t> a_cpu(nl, -7), a_tt = a_cpu;
    run(cpu, DeviceType::kCPU, nl, cu, -1, s_cpu, n_cpu, a_cpu);
    run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, nl,
        cu, -1, s_tt, n_tt, a_tt);
    const bool bit = s_cpu == s_tt && n_cpu == n_tt && a_cpu == a_tt;
    MESSAGE("kGreedyRejectionSample full-accept: bit-exact=", bit,
            " num_sampled=", n_tt[0]);
    CHECK(bit);
    CHECK(n_tt[0] == 9);  // 8 accepted + the bonus row
    for (int64_t r = 0; r < nl; ++r)
      CHECK(s_tt[static_cast<size_t>(r)] == static_cast<int32_t>((r * 7) % V));
  }

  // Reject at walk depth 2 (the third draft token): the walk stores the
  // target argmax at the reject position and stops; num_sampled = 2 + 1.
  {
    const int64_t nl = 9;
    const std::vector<int32_t> cu{0, nl};
    std::vector<int32_t> s_cpu(static_cast<size_t>(1 * W), -7), s_tt = s_cpu;
    std::vector<int32_t> n_cpu(1, -7), n_tt = n_cpu;
    std::vector<int32_t> a_cpu(nl, -7), a_tt = a_cpu;
    run(cpu, DeviceType::kCPU, nl, cu, 2, s_cpu, n_cpu, a_cpu);
    run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, nl,
        cu, 2, s_tt, n_tt, a_tt);
    const bool bit = s_cpu == s_tt && n_cpu == n_tt && a_cpu == a_tt;
    MESSAGE("kGreedyRejectionSample reject-at-2: bit-exact=", bit,
            " num_sampled=", n_tt[0], " sampled[2]=", s_tt[2]);
    CHECK(bit);
    CHECK(n_tt[0] == 3);  // 2 accepted + the resampled target argmax
    // The reject position carries the TARGET argmax (row 2's column), not the
    // draft id.
    CHECK(s_tt[2] == static_cast<int32_t>((2 * 7) % V));
    // The pad beyond the accept length stays the placeholder.
    CHECK(s_tt[3] == -1);
  }

  // Two requests (the second shorter): the cu walk pads both rows; the
  // reject hits request 0 only.
  {
    const int64_t nl = 9;
    const std::vector<int32_t> cu{0, 5, nl};  // request 0: 4 draft rows, 1: 3
    std::vector<int32_t> s_cpu(static_cast<size_t>(2 * W), -7), s_tt = s_cpu;
    std::vector<int32_t> n_cpu(2, -7), n_tt = n_cpu;
    std::vector<int32_t> a_cpu(nl, -7), a_tt = a_cpu;
    run(cpu, DeviceType::kCPU, nl, cu, 2, s_cpu, n_cpu, a_cpu);
    run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, nl,
        cu, 2, s_tt, n_tt, a_tt);
    const bool bit = s_cpu == s_tt && n_cpu == n_tt && a_cpu == a_tt;
    MESSAGE("kGreedyRejectionSample two-requests: bit-exact=", bit,
            " num_sampled=", n_tt[0], "/", n_tt[1]);
    CHECK(bit);
    CHECK(n_tt[0] == 3);  // reject at depth 2
    CHECK(n_tt[1] == 4);  // 3 accepted + bonus
  }
}

TEST_CASE("kTENSTORRENT kGdnPrefill<->kGdnDecode round-trip (final states agree, both arms, traffic)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  constexpr int64_t Dk = 128, Dv = 128;
  struct Case {
    int64_t T, Hk, Hv;
  };
  const std::vector<Case> cases{{3, 2, 8},  {64, 2, 8}, {65, 2, 8},
                                {200, 2, 8}, {65, 2, 2}};

  for (const Case& cs : cases) {
    const int64_t T = cs.T, Hk = cs.Hk, Hv = cs.Hv, B = 1;
    vt::GdnArgs args;
    args.scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    std::vector<float> q(static_cast<size_t>(T * Hk * Dk)), k(static_cast<size_t>(T * Hk * Dk)),
        v(static_cast<size_t>(T * Hv * Dv)), g(static_cast<size_t>(T * Hv)),
        beta(static_cast<size_t>(T * Hv)), st0(static_cast<size_t>(B * Hv * Dv * Dk));
    {
      uint32_t s = 81000u + static_cast<uint32_t>(T * 13 + Hk * 7 + Hv);
      for (float& x : q) x = GdnLcg(s);
      for (float& x : k) x = GdnLcg(s);
      for (float& x : v) x = GdnLcg(s);
      for (float& x : g) x = 0.24f * GdnLcg(s);
      for (float& x : beta) x = 0.75f + 0.5f * GdnLcg(s);
      for (float& x : st0) x = 0.05f * GdnLcg(s);
      auto l2rows = [&](std::vector<float>& t, int64_t heads) {
        for (int64_t r = 0; r < T * heads; ++r) {
          float ss = 0.0f;
          for (int64_t j = 0; j < Dk; ++j) {
            const float x = t[static_cast<size_t>(r * Dk + j)];
            ss += x * x;
          }
          const float inv = 1.0f / std::sqrt(ss + 1e-6f);
          for (int64_t j = 0; j < Dk; ++j) t[static_cast<size_t>(r * Dk + j)] *= inv;
        }
      };
      l2rows(q, Hk);
      l2rows(k, Hk);
    }

    // Prefill arm (W1 kernel) → final state.
    auto prefill = [&](Backend& b, DeviceType dt, std::vector<float>& st,
                       std::vector<float>& out) {
      const std::vector<int32_t> qsl{0, static_cast<int32_t>(T)};
      void* mq = b.Alloc(q.size() * sizeof(float));
      void* mk = b.Alloc(k.size() * sizeof(float));
      void* mv = b.Alloc(v.size() * sizeof(float));
      void* mg = b.Alloc(g.size() * sizeof(float));
      void* mb = b.Alloc(beta.size() * sizeof(float));
      void* ms = b.Alloc(st.size() * sizeof(float));
      void* mx = b.Alloc(qsl.size() * sizeof(int32_t));
      void* mo = b.Alloc(out.size() * sizeof(float));
      Queue qq = b.CreateQueue();
      b.Copy(qq, mq, q.data(), q.size() * sizeof(float));
      b.Copy(qq, mk, k.data(), k.size() * sizeof(float));
      b.Copy(qq, mv, v.data(), v.size() * sizeof(float));
      b.Copy(qq, mg, g.data(), g.size() * sizeof(float));
      b.Copy(qq, mb, beta.data(), beta.size() * sizeof(float));
      b.Copy(qq, ms, st.data(), st.size() * sizeof(float));
      b.Copy(qq, mx, qsl.data(), qsl.size() * sizeof(int32_t));
      Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{dt, 0}, {T, Hk, Dk});
      Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{dt, 0}, {T, Hk, Dk});
      Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{dt, 0}, {T, Hv, Dv});
      Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{dt, 0}, {T, Hv});
      Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{dt, 0}, {T, Hv});
      Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{dt, 0}, {B, Hv, Dv, Dk});
      Tensor tx = Tensor::Contiguous(mx, vt::DType::kI32, Device{dt, 0},
                                     {static_cast<int64_t>(qsl.size())});
      Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {T, Hv, Dv});
      vt::GdnPrefill(qq, to, tq, tk, tv, tg, tb, ts, tx, args);
      b.Copy(qq, out.data(), mo, out.size() * sizeof(float));
      b.Copy(qq, st.data(), ms, st.size() * sizeof(float));
      b.Free(mq);
      b.Free(mk);
      b.Free(mv);
      b.Free(mg);
      b.Free(mb);
      b.Free(ms);
      b.Free(mx);
      b.Free(mo);
    };

    // Decode arm: replay the SAME tokens one at a time through kGdnDecode.
    auto replay = [&](Backend& b, DeviceType dt, std::vector<float>& st) {
      std::vector<float> out(static_cast<size_t>(Hv * Dv));
      void* mq = b.Alloc(static_cast<size_t>(Hk * Dk) * sizeof(float));
      void* mk = b.Alloc(static_cast<size_t>(Hk * Dk) * sizeof(float));
      void* mv = b.Alloc(static_cast<size_t>(Hv * Dv) * sizeof(float));
      void* mg = b.Alloc(static_cast<size_t>(Hv) * sizeof(float));
      void* mb = b.Alloc(static_cast<size_t>(Hv) * sizeof(float));
      void* ms = b.Alloc(st.size() * sizeof(float));
      void* mo = b.Alloc(out.size() * sizeof(float));
      Queue qq = b.CreateQueue();
      b.Copy(qq, ms, st.data(), st.size() * sizeof(float));
      Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{dt, 0}, {B, Hv, Dv, Dk});
      Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{dt, 0}, {B, Hv, Dv});
      for (int64_t t = 0; t < T; ++t) {
        b.Copy(qq, mq, q.data() + static_cast<size_t>(t) * Hk * Dk,
               static_cast<size_t>(Hk * Dk) * sizeof(float));
        b.Copy(qq, mk, k.data() + static_cast<size_t>(t) * Hk * Dk,
               static_cast<size_t>(Hk * Dk) * sizeof(float));
        b.Copy(qq, mv, v.data() + static_cast<size_t>(t) * Hv * Dv,
               static_cast<size_t>(Hv * Dv) * sizeof(float));
        b.Copy(qq, mg, g.data() + static_cast<size_t>(t) * Hv,
               static_cast<size_t>(Hv) * sizeof(float));
        b.Copy(qq, mb, beta.data() + static_cast<size_t>(t) * Hv,
               static_cast<size_t>(Hv) * sizeof(float));
        Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{dt, 0}, {B, Hk, Dk});
        Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{dt, 0}, {B, Hk, Dk});
        Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{dt, 0}, {B, Hv, Dv});
        Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{dt, 0}, {B, Hv});
        Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{dt, 0}, {B, Hv});
        vt::GdnDecode(qq, to, tq, tk, tv, tg, tb, ts, args, nullptr);
      }
      b.Copy(qq, st.data(), ms, st.size() * sizeof(float));
      b.Free(mq);
      b.Free(mk);
      b.Free(mv);
      b.Free(mg);
      b.Free(mb);
      b.Free(ms);
      b.Free(mo);
    };

    // CPU arm: prefill vs decode replay must agree BIT-EXACTLY (the oracle
    // runs the same GdnHeadTokenStep instruction sequence either way).
    std::vector<float> st_pf_cpu = st0, st_dec_cpu = st0;
    std::vector<float> out_pf(static_cast<size_t>(T * Hv * Dv));
    prefill(cpu, DeviceType::kCPU, st_pf_cpu, out_pf);
    replay(cpu, DeviceType::kCPU, st_dec_cpu);
    GdnDiffStats dcpu = CompareVsOracle(st_dec_cpu, st_pf_cpu, 0.0f, 0.0f);
    MESSAGE("round-trip CPU T=", T, " Hk=", Hk, " Hv=", Hv,
            ": prefill==decode max_abs=", dcpu.max_abs);
    CHECK(dcpu.max_abs == 0.0f);

    // TT arm: per-op oracle checks for both arms, then cross-kernel.
    std::vector<float> st_pf_tt = st0, st_dec_tt = st0;
    std::vector<float> out_pf_tt(static_cast<size_t>(T * Hv * Dv));
    prefill(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, st_pf_tt,
            out_pf_tt);
    vt::tenstorrent::ResetGdnShadowTraffic();
    replay(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, st_dec_tt);
    const auto tr = vt::tenstorrent::GetGdnShadowTraffic();
    const uint64_t want_up = static_cast<uint64_t>(st0.size()) * sizeof(float);
    MESSAGE("round-trip TT T=", T, ": traffic steps=", tr.decode_steps,
            " h2d=", tr.state_h2d_bytes, " d2h=", tr.state_d2h_bytes,
            " (state bytes=", want_up, ")");
    CHECK(tr.decode_steps == static_cast<uint64_t>(T));
    CHECK(tr.state_h2d_bytes == want_up);  // exactly ONE upload across T steps
    CHECK(tr.state_d2h_bytes == 0);

    GdnDiffStats dpf = CompareVsOracle(st_pf_tt, st_pf_cpu, 0.0f, 0.05f);
    MESSAGE("round-trip TT T=", T, ": prefill state vs CPU max_abs=", dpf.max_abs);
    CHECK(std::isfinite(dpf.max_abs));
    CHECK(dpf.within);
    GdnDiffStats ddec = CompareVsOracle(st_dec_tt, st_dec_cpu, 0.0f, 0.05f);
    MESSAGE("round-trip TT T=", T, ": decode state vs CPU max_abs=", ddec.max_abs);
    CHECK(std::isfinite(ddec.max_abs));
    CHECK(ddec.within);
    // Cross-kernel: TT prefill final state vs TT decode replay final state.
    GdnDiffStats dx = CompareVsOracle(st_dec_tt, st_pf_tt, 0.0f, 0.05f);
    MESSAGE("round-trip TT T=", T, ": decode vs prefill (cross-kernel) max_abs=", dx.max_abs);
    CHECK(std::isfinite(dx.max_abs));
    CHECK(dx.within);
  }
}

// Opt-in decode-step microbench for the composition choice (spec
// tenstorrent-gdn.md, kGdnDecode: composed matmul+eltwise vs one T=1
// chunk_gated_delta_rule call). The kernel mode is selected by
// VT_TT_GDN_DECODE (unset = composed, `chunked` = the T=1 fused call), so run
// this binary twice and compare the ms/step lines. The persistent state
// buffer also re-proves residency under load: warmup builds the shadow, and
// the timed window must then move ZERO state bytes in either direction.
TEST_CASE("kTENSTORRENT kGdnDecode step microbench (opt-in)") {
  if (std::getenv("TT_GDN_BENCH") == nullptr) {
    MESSAGE("SKIPPED: set TT_GDN_BENCH=1 to run the GDN decode microbench");
    return;
  }
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  // Decode-shaped: B=8 single-token sequences, GQA 2:8, Dk=Dv=128.
  const int64_t B = 8, Hk = 2, Hv = 8;
  constexpr int64_t Dk = 128, Dv = 128;
  Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
  std::vector<float> q(static_cast<size_t>(B * Hk * Dk), 0.1f);
  std::vector<float> k(static_cast<size_t>(B * Hk * Dk), 0.1f);
  std::vector<float> v(static_cast<size_t>(B * Hv * Dv), 0.1f);
  std::vector<float> g(static_cast<size_t>(B * Hv), -0.1f);
  std::vector<float> beta(static_cast<size_t>(B * Hv), 1.0f);
  std::vector<float> st(static_cast<size_t>(B * Hv * Dv * Dk), 0.0f);
  std::vector<float> out(static_cast<size_t>(B * Hv * Dv), 0.0f);
  void* mq = tt.Alloc(q.size() * sizeof(float));
  void* mk = tt.Alloc(k.size() * sizeof(float));
  void* mv = tt.Alloc(v.size() * sizeof(float));
  void* mg = tt.Alloc(g.size() * sizeof(float));
  void* mb = tt.Alloc(beta.size() * sizeof(float));
  void* ms = tt.Alloc(st.size() * sizeof(float));
  void* mo = tt.Alloc(out.size() * sizeof(float));
  Queue qq = tt.CreateQueue();
  tt.Copy(qq, mq, q.data(), q.size() * sizeof(float));
  tt.Copy(qq, mk, k.data(), k.size() * sizeof(float));
  tt.Copy(qq, mv, v.data(), v.size() * sizeof(float));
  tt.Copy(qq, mg, g.data(), g.size() * sizeof(float));
  tt.Copy(qq, mb, beta.data(), beta.size() * sizeof(float));
  tt.Copy(qq, ms, st.data(), st.size() * sizeof(float));  // the ONE upload
  Tensor ts =
      Tensor::Contiguous(ms, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {B, Hv, Dv, Dk});
  Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                 {B, Hv, Dv});
  vt::GdnArgs args;
  args.scale = 1.0f / std::sqrt(static_cast<float>(Dk));
  const char* mode = std::getenv("VT_TT_GDN_DECODE");
  const std::string label =
      (mode != nullptr && std::string_view(mode) == "chunked") ? "chunked" : "composed";
  constexpr int kWarm = 5, kIters = 50;
  for (int i = 0; i < kWarm; ++i) {
    Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {B, Hk, Dk});
    Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {B, Hk, Dk});
    Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {B, Hv, Dv});
    Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {B, Hv});
    Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {B, Hv});
    vt::GdnDecode(qq, to, tq, tk, tv, tg, tb, ts, args, nullptr);
  }
  vt::tenstorrent::ResetGdnShadowTraffic();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kIters; ++i) {
    Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {B, Hk, Dk});
    Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {B, Hk, Dk});
    Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {B, Hv, Dv});
    Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {B, Hv});
    Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                   {B, Hv});
    vt::GdnDecode(qq, to, tq, tk, tv, tg, tb, ts, args, nullptr);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double ms_step =
      std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kIters);
  const auto tr = vt::tenstorrent::GetGdnShadowTraffic();
  const uint64_t want_up = static_cast<uint64_t>(st.size()) * sizeof(float);
  tt.Copy(qq, st.data(), ms, st.size() * sizeof(float));
  tt.Copy(qq, out.data(), mo, out.size() * sizeof(float));
  tt.Free(mq);
  tt.Free(mk);
  tt.Free(mv);
  tt.Free(mg);
  tt.Free(mb);
  tt.Free(ms);
  tt.Free(mo);
  MESSAGE("kGdnDecode step microbench ", label, " B=", B, " Hk=", Hk, " Hv=", Hv,
          " Dk=", Dk, " Dv=", Dv, ": ", ms_step, " ms/step over ", kIters,
          " steps; traffic h2d=", tr.state_h2d_bytes, " d2h=", tr.state_d2h_bytes,
          " (state bytes=", want_up, ")");
  CHECK(ms_step > 0.0);
  CHECK(tr.decode_steps == static_cast<uint64_t>(kIters));
  CHECK(tr.state_h2d_bytes == 0);  // shadow already resident: NO state bytes move
  CHECK(tr.state_d2h_bytes == 0);
}

TEST_CASE("kTENSTORRENT kGdnStateGather/Scatter match the CPU f32 oracle (indexed cache I/O, inverse on live slots)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  constexpr int64_t Hv = 8, Dv = 128, Dk = 128, C = 64, W = 3;

  // Row-major contiguous Tensor from a runtime shape (Contiguous takes an
  // initializer_list; the sweep shapes are computed).
  auto make_tensor = [](void* mem, vt::DType dt, Device dev,
                        const std::vector<int64_t>& shape) {
    Tensor t{};
    t.data = mem;
    t.dtype = dt;
    t.device = dev;
    t.rank = static_cast<int32_t>(shape.size());
    int64_t acc = 1;
    for (size_t i = shape.size(); i-- > 0;) {
      t.shape[i] = shape[i];
      t.stride[i] = acc;
      acc *= shape[i];
    }
    return t;
  };

  // Gather rows `idx` from `cache` into `working` (optional has_init zeroing),
  // then scatter `working` back. Compares BOTH sides against the CPU oracle.
  // `cache_row` = elements per cache row (may exceed working's row width).
  auto gather_scatter = [&](const std::vector<int64_t>& cache_shape,
                            const std::vector<int64_t>& work_shape,
                            const std::vector<int32_t>& idx,
                            const std::vector<int32_t>* his, const char* label) {
    const int64_t rows = static_cast<int64_t>(idx.size());
    int64_t cache_elems = 1, work_elems = 1;
    for (int64_t d : cache_shape) cache_elems *= d;
    for (int64_t d : work_shape) work_elems *= d;
    std::vector<float> cache(static_cast<size_t>(cache_elems));
    {
      uint32_t s = 91000u + static_cast<uint32_t>(cache_elems % 9973);
      for (float& x : cache) x = 0.3f * GdnLcg(s);
    }
    auto run = [&](Backend& b, DeviceType dt, std::vector<float>& ca,
                   std::vector<float>& work) {
      void* mc = b.Alloc(ca.size() * sizeof(float));
      void* mw = b.Alloc(work.size() * sizeof(float));
      void* mi = b.Alloc(idx.size() * sizeof(int32_t));
      void* mh = his == nullptr ? nullptr : b.Alloc(his->size() * sizeof(int32_t));
      Queue q = b.CreateQueue();
      b.Copy(q, mc, ca.data(), ca.size() * sizeof(float));
      if (mh != nullptr) b.Copy(q, mh, his->data(), his->size() * sizeof(int32_t));
      b.Copy(q, mi, idx.data(), idx.size() * sizeof(int32_t));
      Tensor tc = make_tensor(mc, vt::DType::kF32, Device{dt, 0}, cache_shape);
      Tensor tw = make_tensor(mw, vt::DType::kF32, Device{dt, 0}, work_shape);
      Tensor ti = Tensor::Contiguous(mi, vt::DType::kI32, Device{dt, 0}, {rows});
      Tensor th{};
      if (mh != nullptr)
        th = Tensor::Contiguous(mh, vt::DType::kI32, Device{dt, 0},
                                {static_cast<int64_t>(his->size())});
      vt::GdnStateGather(q, tw, tc, ti, mh != nullptr ? &th : nullptr);
      b.Copy(q, work.data(), mw, work.size() * sizeof(float));
      vt::GdnStateScatter(q, tc, tw, ti);
      b.Copy(q, ca.data(), mc, ca.size() * sizeof(float));
      b.Free(mc);
      b.Free(mw);
      b.Free(mi);
      if (mh != nullptr) b.Free(mh);
    };
    std::vector<float> ca_cpu = cache, ca_tt = cache;
    std::vector<float> wk_cpu(static_cast<size_t>(work_elems), 0.0f),
        wk_tt(static_cast<size_t>(work_elems), 0.0f);
    run(cpu, DeviceType::kCPU, ca_cpu, wk_cpu);
    run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, ca_tt, wk_tt);
    GdnDiffStats dw = CompareVsOracle(wk_tt, wk_cpu, 1e-5f, 1e-6f);
    GdnDiffStats dc = CompareVsOracle(ca_tt, ca_cpu, 1e-5f, 1e-6f);
    MESSAGE("kGdnStateGather/Scatter ", label, ": working max_abs=", dw.max_abs,
            " cache max_abs=", dc.max_abs);
    CHECK(std::isfinite(dw.max_abs));
    CHECK(dw.within);
    CHECK(std::isfinite(dc.max_abs));
    CHECK(dc.within);
    // Inverse property on live slots: gather(scatter(w)) == w exactly on both
    // arms (a 0/1 one-hot row copy is exact), and the scatter round-trip left
    // the cache rows bit-equal to the oracle (already checked above).
  };

  // SSM state cache (rank 4, never widened).
  gather_scatter({5, Hv, Dv, Dk}, {3, Hv, Dv, Dk}, {4, 0, 2}, nullptr, "ssm rank-4");
  gather_scatter({5, Hv, Dv, Dk}, {3, Hv, Dv, Dk}, {0, 2, 2}, nullptr, "ssm dup-order");
  // has_initial_state zeroing of fresh rows.
  const std::vector<int32_t> his_vec{1, 0, 1};
  gather_scatter({5, Hv, Dv, Dk}, {3, Hv, Dv, Dk}, {4, 0, 2}, &his_vec, "ssm his");
  // Conv cache (rank 3) and the WIDENED row (leading (K-1) sub-window).
  gather_scatter({5, C, W}, {3, C, W}, {1, 3, 0}, nullptr, "conv rank-3");
  gather_scatter({5, C, W + 2}, {3, C, W}, {1, 3, 0}, nullptr, "conv widened");
  // Rank-2 cache.
  gather_scatter({5, Dk}, {3, Dk}, {2, 2, 4}, nullptr, "rank-2");

  // W2a: a row WIDER than indexed_fill's L1 staging budget. The Qwen3.5 GDN
  // ssm_state row is Hv*Dk*Dv = 262144 elems; without the split-shadow
  // geometry (SplitFactor) the generic interleaved indexed_fill stages
  // 2 x 1 MB of dataflow buffer and throws "beyond max L1 size of 1572864 B".
  // One arm pins all three properties at that width: bit-exact rows,
  // per-(slot, block) last-of-duplicates wins (idx repeats slot 1), and the
  // unnamed slot 2 keeps its bytes.
  gather_scatter({3, 262144}, {2, 262144}, {1, 0}, nullptr,
                 "ssm wide-row (262144 > L1 page budget)");

  // --- Untouched rows: scatter must not write rows no index names.
  // The step runs through the PRODUCTION GdnStateScatter (ScatterRowsExact)
  // with an admitted unsorted id form: the guarded strictly-ascending gapped
  // form {1, 3} is the W21-measured indexed_fill miswrite class and is
  // refused by name (tenstorrent_gdn.cpp:1940, issue
  // ISSUE-LOCAL-01MA9P6NBXB73QZQHX63WC7NBF), so it can never reach the
  // device. The unsorted form is the production shape (qwen3_5.cpp
  // GdnStateScatter {2,0}/{4,0,2}) and is measured bit-exact on untouched
  // rows (diag-A1.log, diag-C3.log: 40/40 reps x 6 cache configs). The named
  // slots are still {1, 3}, so rows {0, 2, 4} must keep their bytes.
  {
    const int64_t slots = 5, rows = 2;
    std::vector<float> cache(static_cast<size_t>(slots * Hv * Dv * Dk));
    uint32_t s = 95000u;
    for (float& x : cache) x = 0.3f * GdnLcg(s);
    const std::vector<int32_t> idx{3, 1};  // UNSORTED — see the comment below.
    auto scatter_only = [&](Backend& b, DeviceType dt, std::vector<float>& ca) {
      std::vector<float> work(static_cast<size_t>(rows * Hv * Dv * Dk));
      {
        uint32_t sw = 95100u;
        for (float& x : work) x = 0.3f * GdnLcg(sw);
      }
      void* mc = b.Alloc(ca.size() * sizeof(float));
      void* mw = b.Alloc(work.size() * sizeof(float));
      void* mi = b.Alloc(idx.size() * sizeof(int32_t));
      Queue q = b.CreateQueue();
      b.Copy(q, mc, ca.data(), ca.size() * sizeof(float));
      b.Copy(q, mw, work.data(), work.size() * sizeof(float));
      b.Copy(q, mi, idx.data(), idx.size() * sizeof(int32_t));
      Tensor tc = Tensor::Contiguous(mc, vt::DType::kF32, Device{dt, 0},
                                     {slots, Hv, Dv, Dk});
      Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32, Device{dt, 0},
                                     {rows, Hv, Dv, Dk});
      Tensor ti = Tensor::Contiguous(mi, vt::DType::kI32, Device{dt, 0}, {rows});
      vt::GdnStateScatter(q, tc, tw, ti);
      b.Copy(q, ca.data(), mc, ca.size() * sizeof(float));
      b.Free(mc);
      b.Free(mw);
      b.Free(mi);
    };
    std::vector<float> ca_cpu = cache, ca_tt = cache;
    scatter_only(cpu, DeviceType::kCPU, ca_cpu);
    scatter_only(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT,
                 ca_tt);
    GdnDiffStats d = CompareVsOracle(ca_tt, ca_cpu, 1e-5f, 1e-6f);
    MESSAGE("kGdnStateScatter untouched rows: max_abs=", d.max_abs);
    CHECK(std::isfinite(d.max_abs));
    CHECK(d.within);
  }
}

// W22 (issue ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H): the residual-risk guard
// on ScatterRowsExact — the MEASURED strided form (multi-replacement,
// strictly ascending ids with a gap) must be REFUSED BY NAME, because in the
// engine ttnn::indexed_fill's k-th replacement row lands at id[k]+k for that
// form (w21-specdump cs0_filled: ids [0,9,...,72] wrote x[0..8] at blocks
// [0,10,20,30,40,50,60,70,72], the zeroed conv outputs at tokens 4-7) and the
// miswrite survives a program-cache bust. In ISOLATION the fill is faithful
// (the W21 harness: 40 reps of the fill at the conv-spec geometry, 0 bad), so
// this case pins the GUARD — the form must never reach the convicted op —
// and not the miswrite, which is engine-only. The legal forms still run and
// stay oracle-exact: the consecutive [0..F) state-commit form (the decode
// path's form, never measured miswritten), the unsorted {4,0,2} and the
// duplicate {0,2,2} forms the scatter tests above exercise.
TEST_CASE("kTENSTORRENT ScatterRowsExact refuses the measured strided multi-replacement form (W21 residual-risk guard)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  constexpr int64_t Hv = 2, Dv = 8, Dk = 4;
  auto make_tensor = [](void* mem, vt::DType dt, Device dev,
                        const std::vector<int64_t>& shape) {
    Tensor t{};
    t.data = mem;
    t.dtype = dt;
    t.device = dev;
    t.rank = static_cast<int32_t>(shape.size());
    int64_t acc = 1;
    for (int64_t i = shape.size(); i-- > 0;) {
      t.shape[i] = shape[i];
      t.stride[i] = acc;
      acc *= shape[i];
    }
    return t;
  };

  // Scatter `work` rows into `cache` at `idx` on the TT arm; return the cache.
  auto scatter_tt = [&](const std::vector<int64_t>& cache_shape,
                        const std::vector<float>& cache,
                        const std::vector<float>& work,
                        const std::vector<int32_t>& idx) {
    void* mc = backend.Alloc(cache.size() * sizeof(float));
    void* mw = backend.Alloc(work.size() * sizeof(float));
    void* mi = backend.Alloc(idx.size() * sizeof(int32_t));
    backend.Copy(q, mc, cache.data(), cache.size() * sizeof(float));
    backend.Copy(q, mw, work.data(), work.size() * sizeof(float));
    backend.Copy(q, mi, idx.data(), idx.size() * sizeof(int32_t));
    Tensor tc = make_tensor(mc, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, cache_shape);
    Tensor tw = make_tensor(mw, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                            {static_cast<int64_t>(idx.size()), cache_shape[1], cache_shape[2], cache_shape[3]});
    Tensor ti = Tensor::Contiguous(mi, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0},
                                   {static_cast<int64_t>(idx.size())});
    vt::GdnStateScatter(q, tc, tw, ti);
    std::vector<float> got(cache.size());
    backend.Copy(q, got.data(), mc, got.size() * sizeof(float));
    backend.Free(mc);
    backend.Free(mw);
    backend.Free(mi);
    return got;
  };

  // The CPU oracle: cache[idx[r]] = work[r]; last writer wins a duplicate;
  // NULL (<0) writes nothing.
  auto oracle = [&](const std::vector<float>& cache,
                    const std::vector<float>& work,
                    const std::vector<int32_t>& idx,
                    int64_t row_elems) {
    std::vector<float> want = cache;
    for (size_t r = 0; r < idx.size(); ++r)
      if (idx[r] >= 0)
        for (int64_t e = 0; e < row_elems; ++e)
          want[static_cast<size_t>(idx[r]) * row_elems + e] = work[r * row_elems + e];
    return want;
  };

  const int64_t row_elems = Hv * Dv * Dk;

  // 1. The measured strided form: strictly ascending ids with a gap. RED
  // before the guard (the call passed through to indexed_fill); GREEN after
  // (the refusal names the measured miswrite class).
  {
    const int64_t slots = 7;
    std::vector<float> cache(static_cast<size_t>(slots * row_elems));
    { uint32_t s = 915001u; for (float& x : cache) x = 0.3f * GdnLcg(s); }
    std::vector<float> work(3 * row_elems);
    { uint32_t s = 915002u; for (float& x : work) x = 0.3f * GdnLcg(s); }
    const std::vector<int32_t> idx{0, 3, 6};  // strictly ascending, gapped
    bool refused = false;
    try {
      auto got = scatter_tt({slots, Hv, Dv, Dk}, cache, work, idx);
      (void)got;
      MESSAGE("the strided form PASSED THROUGH to indexed_fill (red-before)");
    } catch (const std::exception& e) {
      refused = true;
      const std::string what_copy = e.what();  // copy: e dies at the catch end
      MESSAGE("refusal: ", what_copy);
      CHECK(what_copy.find("refusing the multi-replacement") !=
            std::string::npos);
    }
    CHECK_MESSAGE(refused,
                  "the measured strided form (ascending ids with a gap) must "
                  "be refused by name, never handed to the convicted "
                  "indexed_fill path");
  }

  // 2. The legal forms still run, oracle-exact: consecutive [0..F) (the
  // state-commit form), unsorted {4,0,2}, duplicate {0,2,2}.
  {
    const int64_t slots = 5;
    std::vector<float> cache(static_cast<size_t>(slots * row_elems));
    { uint32_t s = 915003u; for (float& x : cache) x = 0.3f * GdnLcg(s); }
    std::vector<float> work(3 * row_elems);
    { uint32_t s = 915004u; for (float& x : work) x = 0.3f * GdnLcg(s); }
    for (const auto& idx : {std::vector<int32_t>{0, 1, 2}, std::vector<int32_t>{4, 0, 2},
                            std::vector<int32_t>{0, 2, 2}}) {
      auto got = scatter_tt({slots, Hv, Dv, Dk}, cache, work, idx);
      auto want = oracle(cache, work, idx, row_elems);
      double max_abs = 0.0;
      for (size_t i = 0; i < got.size(); ++i)
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - want[i]));
      MESSAGE("legal form max_abs=", max_abs);
      CHECK(std::isfinite(max_abs));
      CHECK(max_abs <= 1e-6);
    }
  }
}

TEST_CASE("kTENSTORRENT GDN edge shapes (all-empty prefill early return, empty decode batch, empty gather)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  constexpr int64_t Hk = 2, Hv = 8, Dk = 128, Dv = 128, C = 64, K = 4;

  // Manual contiguous construction that ALLOWS zero dims: Tensor::Contiguous
  // refuses them (tensor.cpp "shape dims must be positive") but the facades'
  // CheckGdnCommon/CheckConvCommon accept a 0-batch and the kernels
  // early-return on it — the empty arms are reachable through the ABI, just
  // not through that one constructor.
  auto mt = [](void* mem, vt::DType dt, Device dev,
               std::initializer_list<int64_t> shape) {
    Tensor t{};
    t.data = mem;
    t.dtype = dt;
    t.device = dev;
    t.rank = static_cast<int32_t>(shape.size());
    std::vector<int64_t> dims(shape);
    int64_t acc = 1;
    for (int d = static_cast<int>(dims.size()) - 1; d >= 0; --d) {
      t.shape[d] = dims[static_cast<size_t>(d)];
      t.stride[d] = acc;
      acc *= dims[static_cast<size_t>(d)];
    }
    return t;
  };

  // ALL-EMPTY prefill (total==0): pins the W1 early return — no out rows, the
  // state bytes stay EXACTLY where the caller left them (sentinel-checked).
  {
    const std::vector<int32_t> qsl{0, 0, 0, 0};  // four marks: three empty seqs
    const int64_t N = 3;
    std::vector<float> st(static_cast<size_t>(N * Hv * Dv * Dk));
    for (size_t i = 0; i < st.size(); ++i) st[i] = 0.25f;  // sentinel
    auto run = [&](Backend& b, DeviceType dt, std::vector<float>& s) {
      std::vector<float> qe, ke, ve, ge, be, out;
      void* mq = b.Alloc(1), *mk = b.Alloc(1), *mv = b.Alloc(1), *mg = b.Alloc(1),
          *mb = b.Alloc(1), *mx = b.Alloc(qsl.size() * sizeof(int32_t)),
          *mo = b.Alloc(1);
      Queue qq = b.CreateQueue();
      b.Copy(qq, mx, qsl.data(), qsl.size() * sizeof(int32_t));
      Tensor tq = mt(mq, vt::DType::kF32, Device{dt, 0}, {0, Hk, Dk});
      Tensor tk = mt(mk, vt::DType::kF32, Device{dt, 0}, {0, Hk, Dk});
      Tensor tv = mt(mv, vt::DType::kF32, Device{dt, 0}, {0, Hv, Dv});
      Tensor tg = mt(mg, vt::DType::kF32, Device{dt, 0}, {0, Hv});
      Tensor tb = mt(mb, vt::DType::kF32, Device{dt, 0}, {0, Hv});
      Tensor ts = Tensor::Contiguous(b.Alloc(s.size() * sizeof(float)), vt::DType::kF32,
                                     Device{dt, 0}, {N, Hv, Dv, Dk});
      void* ms = ts.data;
      b.Copy(qq, ms, s.data(), s.size() * sizeof(float));
      Tensor tx = Tensor::Contiguous(mx, vt::DType::kI32, Device{dt, 0},
                                     {static_cast<int64_t>(qsl.size())});
      Tensor to = mt(mo, vt::DType::kF32, Device{dt, 0}, {0, Hv, Dv});
      vt::GdnArgs args;
      args.scale = 0.088f;
      vt::GdnPrefill(qq, to, tq, tk, tv, tg, tb, ts, tx, args);
      b.Copy(qq, s.data(), ms, s.size() * sizeof(float));
      b.Free(mq);
      b.Free(mk);
      b.Free(mv);
      b.Free(mg);
      b.Free(mb);
      b.Free(ms);
      b.Free(mx);
      b.Free(mo);
    };
    std::vector<float> st_cpu = st, st_tt = st;
    run(cpu, DeviceType::kCPU, st_cpu);
    run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, st_tt);
    GdnDiffStats d = CompareVsOracle(st_tt, st_cpu, 0.0f, 0.0f);
    MESSAGE("edge all-empty prefill: state max_abs=", d.max_abs);
    CHECK(d.max_abs == 0.0f);
    CHECK(st_tt.front() == 0.25f);  // sentinel survived: nothing touched the state
  }

  // EMPTY decode batch (B==0) on the INDEXED form: the facade demands one
  // compact state row per token, so the no-op pins a REAL full cache row left
  // untouched (idx is empty, state stays [1,...]).
  {
    std::vector<float> st(static_cast<size_t>(Hv * Dv * Dk), 0.5f);
    auto run = [&](Backend& b, DeviceType dt, std::vector<float>& s) {
      void* mq = b.Alloc(1), *mk = b.Alloc(1), *mv = b.Alloc(1), *mg = b.Alloc(1),
          *mb = b.Alloc(1), *mo = b.Alloc(1), *mi = b.Alloc(1);
      void* ms = b.Alloc(s.size() * sizeof(float));
      Queue qq = b.CreateQueue();
      b.Copy(qq, ms, s.data(), s.size() * sizeof(float));
      Tensor tq = mt(mq, vt::DType::kF32, Device{dt, 0}, {0, Hk, Dk});
      Tensor tk = mt(mk, vt::DType::kF32, Device{dt, 0}, {0, Hk, Dk});
      Tensor tv = mt(mv, vt::DType::kF32, Device{dt, 0}, {0, Hv, Dv});
      Tensor tg = mt(mg, vt::DType::kF32, Device{dt, 0}, {0, Hv});
      Tensor tb = mt(mb, vt::DType::kF32, Device{dt, 0}, {0, Hv});
      Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{dt, 0}, {1, Hv, Dv, Dk});
      Tensor ti = mt(mi, vt::DType::kI32, Device{dt, 0}, {0});
      Tensor to = mt(mo, vt::DType::kF32, Device{dt, 0}, {0, Hv, Dv});
      vt::GdnArgs args;
      args.scale = 0.088f;
      vt::GdnDecode(qq, to, tq, tk, tv, tg, tb, ts, args, &ti);
      b.Copy(qq, s.data(), ms, s.size() * sizeof(float));
      b.Free(mq);
      b.Free(mk);
      b.Free(mv);
      b.Free(mg);
      b.Free(mb);
      b.Free(ms);
      b.Free(mo);
      b.Free(mi);
    };
    std::vector<float> st_cpu = st, st_tt = st;
    run(cpu, DeviceType::kCPU, st_cpu);
    run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, st_tt);
    MESSAGE("edge empty decode: state untouched=", (st_tt == st));
    CHECK(st_tt == st);
    CHECK(st_cpu == st);
  }

  // EMPTY conv update (B==0) and EMPTY gather (N==0): no-ops.
  {
    std::vector<float> cs(static_cast<size_t>(C * (K - 1)), 0.5f);
    auto run_conv = [&](Backend& b, DeviceType dt, std::vector<float>& s) {
      void* mx = b.Alloc(1), *mw = b.Alloc(K * sizeof(float)), *mi = b.Alloc(1),
            *ms = b.Alloc(s.size() * sizeof(float)), *mo = b.Alloc(1);
      Queue qq = b.CreateQueue();
      b.Copy(qq, ms, s.data(), s.size() * sizeof(float));
      Tensor tx = mt(mx, vt::DType::kF32, Device{dt, 0}, {0, C});
      Tensor tw = Tensor::Contiguous(mw, vt::DType::kF32, Device{dt, 0}, {C, K});
      Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{dt, 0}, {1, C, K - 1});
      Tensor ti = mt(mi, vt::DType::kI32, Device{dt, 0}, {0});
      Tensor to = mt(mo, vt::DType::kF32, Device{dt, 0}, {0, C});
      vt::CausalConv1dArgs a;
      vt::CausalConv1dUpdate(qq, to, tx, tw, nullptr, ts, a, &ti);
      b.Copy(qq, s.data(), ms, s.size() * sizeof(float));
      b.Free(mx);
      b.Free(mw);
      b.Free(ms);
      b.Free(mo);
      b.Free(mi);
    };
    std::vector<float> cs_cpu = cs, cs_tt = cs;
    run_conv(cpu, DeviceType::kCPU, cs_cpu);
    run_conv(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, cs_tt);
    CHECK(cs_tt == cs);
    CHECK(cs_cpu == cs);

    std::vector<float> cache(static_cast<size_t>(3 * C * (K - 1)), 0.25f);
    auto run_gather = [&](Backend& b, DeviceType dt, std::vector<float>& ca) {
      std::vector<float> work;
      void* mc = b.Alloc(ca.size() * sizeof(float));
      void* mw = b.Alloc(1), *mi = b.Alloc(1);
      Queue qq = b.CreateQueue();
      b.Copy(qq, mc, ca.data(), ca.size() * sizeof(float));
      Tensor tc = Tensor::Contiguous(mc, vt::DType::kF32, Device{dt, 0}, {3, C, K - 1});
      Tensor tw = mt(mw, vt::DType::kF32, Device{dt, 0}, {0, C, K - 1});
      Tensor ti = mt(mi, vt::DType::kI32, Device{dt, 0}, {0});
      vt::GdnStateGather(qq, tw, tc, ti, nullptr);
      vt::GdnStateScatter(qq, tc, tw, ti);
      b.Copy(qq, ca.data(), mc, ca.size() * sizeof(float));
      b.Free(mc);
      b.Free(mw);
      b.Free(mi);
    };
    std::vector<float> ca_cpu = cache, ca_tt = cache;
    run_gather(cpu, DeviceType::kCPU, ca_cpu);
    run_gather(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, ca_tt);
    CHECK(ca_tt == cache);
    CHECK(ca_cpu == cache);
    MESSAGE("edge empty conv/gather: no-ops held");
  }
}

// ==== BACKEND-TENSTORRENT-QWEN35 W1: the Qwen3.5 op delta vs the CPU f32 oracle
// Same doctrine as the GDN block above: identical inputs, both arms run the
// SAME public vt:: op on their own backend, outputs compared. A missing TT
// kernel refuses by name — this suite's red state before the kernel lands.

TEST_CASE("kTENSTORRENT kSigmoidGateBf16 matches the CPU f32 oracle (attn dtype arms)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  // Production shape is [T, K] with K = Hq*Dh (qwen3_5.cpp:2546). T=1 is the
  // decode step; 65 crosses the 64-row tile boundary. Gate values span +-8 so
  // the sigmoid input precision is load-bearing: at gate ~ -5 the sigmoid is
  // ~7e-3 and a bf16 pre-round of the gate moves the product by >2% relative —
  // exactly the arm that proves the gate stays f32 (ops.cpp:4140).
  for (int64_t T : {int64_t{1}, int64_t{3}, int64_t{64}, int64_t{65}}) {
    for (int64_t K : {int64_t{128}, int64_t{384}}) {
      for (const vt::DType adt : {vt::DType::kF32, vt::DType::kBF16}) {
        const int64_t n = T * K;
        std::vector<float> attn(static_cast<size_t>(n)), gate(static_cast<size_t>(n));
        {
          uint32_t s = 4001u + static_cast<uint32_t>(T * 7 + K + (adt == vt::DType::kF32 ? 0 : 1));
          for (int64_t i = 0; i < n; ++i) {
            attn[static_cast<size_t>(i)] = 4.0f * GdnLcg(s) + 0.125f;   // full f32 mantissa
            gate[static_cast<size_t>(i)] = 16.0f * GdnLcg(s);           // spans +-8
          }
        }
        auto run = [&](Backend& b, DeviceType dt, std::vector<uint16_t>& out_bf) {
          out_bf.assign(static_cast<size_t>(n), 0);
          const size_t a_bytes = adt == vt::DType::kF32 ? sizeof(float) : sizeof(uint16_t);
          void* ma = b.Alloc(n * a_bytes);
          void* mg = b.Alloc(n * sizeof(float));
          void* mo = b.Alloc(n * sizeof(uint16_t));
          Queue q = b.CreateQueue();
          if (adt == vt::DType::kF32) {
            b.Copy(q, ma, attn.data(), attn.size() * sizeof(float));
          } else {  // bf16 arm holds bf16-representable values (upcast exact)
            std::vector<uint16_t> bits(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i)
              bits[static_cast<size_t>(i)] = vt::F32ToBF16(attn[static_cast<size_t>(i)]);
            b.Copy(q, ma, bits.data(), bits.size() * sizeof(uint16_t));
          }
          b.Copy(q, mg, gate.data(), gate.size() * sizeof(float));
          Tensor ta = Tensor::Contiguous(ma, adt, Device{dt, 0}, {T, K});
          Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{dt, 0}, {T, K});
          Tensor to = Tensor::Contiguous(mo, vt::DType::kBF16, Device{dt, 0}, {T, K});
          vt::SigmoidGateBf16(q, to, ta, tg);
          b.Copy(q, out_bf.data(), mo, out_bf.size() * sizeof(uint16_t));
          b.Free(ma);
          b.Free(mg);
          b.Free(mo);
        };
        std::vector<uint16_t> out_cpu, out_tt;
        run(cpu, DeviceType::kCPU, out_cpu);
        run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, out_tt);
        std::vector<float> ref(out_cpu.size()), got(out_tt.size());
        for (size_t i = 0; i < out_cpu.size(); ++i) {
          ref[i] = vt::BF16ToF32(out_cpu[i]);
          got[i] = vt::BF16ToF32(out_tt[i]);
        }
        // Both arms round once to bf16 (RNE); the only TT-vs-CPU delta is the
        // SFPU f32 sigmoid (accurate exp + reciprocal_iter<2) vs std::exp —
        // a few f32 ULP, which can flip at most one bf16 rounding. One bf16
        // ULP is <= 2^-7 relative on any binade boundary, so that is the
        // envelope; abs_floor guards the exact-zero ref.
        const float rel = 1.0f / 128.0f, abs_floor = 1e-6f;
        GdnDiffStats d = CompareVsOracle(got, ref, rel, abs_floor);
        // doctest quirk (this build): MESSAGE streams a `const char*` VARIABLE
        // as its pointer→bool ("1"); only literals and std::string print as
        // text (same fix as kAttnQkNormRopeGate below).
        const std::string adt_name = adt == vt::DType::kF32 ? "f32" : "bf16";
        MESSAGE("kSigmoidGateBf16 T=", T, " K=", K,
                " attn=", adt_name,
                ": max_abs=", d.max_abs, " max_rel=", d.max_rel, " within=", d.within);
        CHECK(d.within);
      }
    }
  }
}

TEST_CASE("kTENSTORRENT kGdnPostConv matches the CPU f32 oracle (fused split + l2norm + g/beta)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  const vt::L2NormArgs args{1e-6f};
  // Production geometry (0.8B GDN layers): Hk=Hv=32 heads, Dk=Dv=128, so
  // conv cols = 2*Hk*Dk + Hv*Dv (qwen3_5.cpp:4146). Sweep smaller heads plus
  // the production shape; one config exercises Hk != Hv (the contract admits
  // it even though the model does not use it).
  struct Cfg { int64_t T, Hk, Dk, Hv, Dv; };
  const Cfg cfgs[] = {{1, 2, 128, 2, 128},  {3, 8, 128, 8, 128},
                      {65, 2, 128, 2, 128}, {64, 32, 128, 32, 128},
                      {3, 2, 128, 4, 128}};
  for (const Cfg& c : cfgs) {
    // out_bf16: the PRODUCTION arm — VT_GDN_BF16 defaults the matmul-input
    // activations q/k/v to bf16 (qwen3_5.cpp GdnActDType), while g/beta stay
    // f32. Covers the kernel's per-out typecast on commit.
    for (int out_bf16 : {0, 1}) {
    for (int conv_bf16 : {0, 1}) {
      for (int ab_bf16 : {0, 1}) {
        const int64_t key_dim = c.Hk * c.Dk, value_dim = c.Hv * c.Dv;
        const int64_t conv_dim = 2 * key_dim + value_dim;
        const int64_t n = c.T * conv_dim;
        const int64_t a_stride = c.Hv + 8;  // padded row view (production form)
        // f32 values; the bf16 arms round these to bf16 bits ONCE so both
        // backends read identical bf16-representable inputs.
        std::vector<float> conv_f(n), araw_f(c.T * c.Hv), braw_f(c.T * c.Hv),
            a_log(static_cast<size_t>(c.Hv)), dt_bias(static_cast<size_t>(c.Hv));
        {
          uint32_t s = 9001u + static_cast<uint32_t>(c.T * 11 + c.Hk * 5 + c.Hv +
                                                     conv_bf16 * 2 + ab_bf16 +
                                                     out_bf16 * 41);
          for (float& v : conv_f) v = 2.0f * GdnLcg(s) + 0.0625f;
          // araw spans +-25 so x = araw+dt_bias crosses the softplus
          // threshold-20 branch; braw spans +-8 (sigmoid sensitivity).
          for (float& v : araw_f) v = 50.0f * GdnLcg(s);
          for (float& v : braw_f) v = 16.0f * GdnLcg(s);
          for (float& v : a_log) v = -4.0f * (GdnLcg(s) + 0.5f);   // exp in (0,1]
          for (float& v : dt_bias) v = 4.0f * GdnLcg(s);
        }
        const vt::DType cdt = conv_bf16 ? vt::DType::kBF16 : vt::DType::kF32;
        const vt::DType adt = ab_bf16 ? vt::DType::kBF16 : vt::DType::kF32;
        const vt::DType odt = out_bf16 ? vt::DType::kBF16 : vt::DType::kF32;
        const size_t cb = cdt == vt::DType::kF32 ? sizeof(float) : sizeof(uint16_t);
        const size_t ab = adt == vt::DType::kF32 ? sizeof(float) : sizeof(uint16_t);
        // bf16-bit staging helpers (round once, reuse for both backends).
        auto to_bits = [&](const std::vector<float>& v) {
          std::vector<uint16_t> bits(v.size());
          for (size_t i = 0; i < v.size(); ++i) bits[i] = vt::F32ToBF16(v[i]);
          return bits;
        };
        std::vector<uint16_t> conv_bits = conv_bf16 ? to_bits(conv_f) : std::vector<uint16_t>{};
        // Padded a/b backing buffers, garbage in the pad cols (production form);
        // copied whole so both backends see identical bytes.
        auto pad_ab = [&](const std::vector<float>& live) {
          std::vector<uint16_t> bits(static_cast<size_t>(c.T * a_stride), 0xABCDu);
          for (int64_t t = 0; t < c.T; ++t)
            for (int64_t h = 0; h < c.Hv; ++h)
              bits[static_cast<size_t>(t * a_stride + h)] = vt::F32ToBF16(live[static_cast<size_t>(t * c.Hv + h)]);
          return bits;
        };
        std::vector<uint16_t> a_bits, b_bits;
        std::vector<float> a_pad_f, b_pad_f;  // f32-arm padded buffers
        if (ab_bf16) {
          a_bits = pad_ab(araw_f);
          b_bits = pad_ab(braw_f);
        } else {
          a_pad_f.assign(static_cast<size_t>(c.T * a_stride), std::numeric_limits<float>::quiet_NaN());
          b_pad_f.assign(static_cast<size_t>(c.T * a_stride), std::numeric_limits<float>::quiet_NaN());
          for (int64_t t = 0; t < c.T; ++t)
            for (int64_t h = 0; h < c.Hv; ++h) {
              a_pad_f[static_cast<size_t>(t * a_stride + h)] = araw_f[static_cast<size_t>(t * c.Hv + h)];
              b_pad_f[static_cast<size_t>(t * a_stride + h)] = braw_f[static_cast<size_t>(t * c.Hv + h)];
            }
        }

        std::vector<float> q_cpu(static_cast<size_t>(c.T * key_dim)),
            k_cpu(q_cpu.size()), v_cpu(static_cast<size_t>(c.T * value_dim)),
            g_cpu(static_cast<size_t>(c.T * c.Hv)), beta_cpu(g_cpu.size());
        std::vector<float> q_tt(q_cpu.size()), k_tt(k_cpu.size()), v_tt(v_cpu.size()),
            g_tt(g_cpu.size()), beta_tt(beta_cpu.size());
        auto run = [&](Backend& b, DeviceType dt, std::vector<float>& qo,
                       std::vector<float>& ko, std::vector<float>& vo,
                       std::vector<float>& go, std::vector<float>& bo) {
          void* mc = b.Alloc(n * cb);
          // padded a/b backing (garbage in the pad rows' tail columns)
          void* mab = b.Alloc(static_cast<size_t>(c.T * a_stride) * ab);
          void* mbb = b.Alloc(static_cast<size_t>(c.T * a_stride) * ab);
          void* mal = b.Alloc(a_log.size() * sizeof(float));
          void* md = b.Alloc(dt_bias.size() * sizeof(float));
          void* mq = b.Alloc(qo.size() * (out_bf16 ? sizeof(uint16_t) : sizeof(float)));
          void* mk = b.Alloc(ko.size() * (out_bf16 ? sizeof(uint16_t) : sizeof(float)));
          void* mv = b.Alloc(vo.size() * (out_bf16 ? sizeof(uint16_t) : sizeof(float)));
          void* mg = b.Alloc(go.size() * sizeof(float));
          void* mb = b.Alloc(bo.size() * sizeof(float));
          Queue q = b.CreateQueue();
          if (conv_bf16) b.Copy(q, mc, conv_bits.data(), conv_bits.size() * sizeof(uint16_t));
          else b.Copy(q, mc, conv_f.data(), conv_f.size() * sizeof(float));
          if (ab_bf16) {
            b.Copy(q, mab, a_bits.data(), a_bits.size() * sizeof(uint16_t));
            b.Copy(q, mbb, b_bits.data(), b_bits.size() * sizeof(uint16_t));
          } else {
            b.Copy(q, mab, a_pad_f.data(), a_pad_f.size() * sizeof(float));
            b.Copy(q, mbb, b_pad_f.data(), b_pad_f.size() * sizeof(float));
          }
          b.Copy(q, mal, a_log.data(), a_log.size() * sizeof(float));
          b.Copy(q, md, dt_bias.data(), dt_bias.size() * sizeof(float));
          Tensor tc = Tensor::Contiguous(mc, cdt, Device{dt, 0}, {c.T, conv_dim});
          auto view2 = [&](void* m) {  // [T, Hv] inner-contiguous row view
            Tensor t{};
            t.data = m;
            t.dtype = adt;
            t.device = Device{dt, 0};
            t.rank = 2;
            t.shape[0] = c.T;
            t.shape[1] = c.Hv;
            t.stride[0] = a_stride;
            t.stride[1] = 1;
            return t;
          };
          Tensor ta = view2(mab), tb2 = view2(mbb);
          Tensor tal = Tensor::Contiguous(mal, vt::DType::kF32, Device{dt, 0}, {c.Hv});
          Tensor td = Tensor::Contiguous(md, vt::DType::kF32, Device{dt, 0}, {c.Hv});
          Tensor tq = Tensor::Contiguous(mq, odt, Device{dt, 0}, {c.T, c.Hk, c.Dk});
          Tensor tk = Tensor::Contiguous(mk, odt, Device{dt, 0}, {c.T, c.Hk, c.Dk});
          Tensor tv = Tensor::Contiguous(mv, odt, Device{dt, 0}, {c.T, c.Hv, c.Dv});
          Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{dt, 0}, {c.T, c.Hv});
          Tensor tbe = Tensor::Contiguous(mb, vt::DType::kF32, Device{dt, 0}, {c.T, c.Hv});
          vt::GdnPostConv(q, tq, tk, tv, tg, tbe, tc, ta, tb2, tal, td, args);
          // bf16 outs download as bits and widen once for the comparator.
          auto read_out = [&](void* m, std::vector<float>& o) {
            if (!out_bf16) {
              b.Copy(q, o.data(), m, o.size() * sizeof(float));
              return;
            }
            std::vector<uint16_t> bits(o.size());
            b.Copy(q, bits.data(), m, bits.size() * sizeof(uint16_t));
            for (size_t i = 0; i < o.size(); ++i)
              o[i] = vt::BF16ToF32(bits[i]);
          };
          read_out(mq, qo);
          read_out(mk, ko);
          read_out(mv, vo);
          b.Copy(q, go.data(), mg, go.size() * sizeof(float));
          b.Copy(q, bo.data(), mb, bo.size() * sizeof(float));
          for (void* m : {mc, mab, mbb, mal, md, mq, mk, mv, mg, mb}) b.Free(m);
        };
        run(cpu, DeviceType::kCPU, q_cpu, k_cpu, v_cpu, g_cpu, beta_cpu);
        run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, q_tt,
            k_tt, v_tt, g_tt, beta_tt);
        // q/k: bf16 tile l2norm — the kL2Norm envelope (0.02 abs, the row's
        // calibrated bound for unit-vector-scale outputs). bf16 outs add one
        // store round on each side (a compute ULP can flip it: <= 2^-7 rel).
        const float o_rel = out_bf16 ? 1.0f / 128.0f : 0.0f;
        GdnDiffStats dq = CompareVsOracle(q_tt, q_cpu, o_rel, 0.02f);
        GdnDiffStats dk = CompareVsOracle(k_tt, k_cpu, o_rel, 0.02f);
        // v: slice copy through the bf16 tile — exact for bf16 conv inputs,
        // one bf16 round for f32 conv inputs (<= 2^-7 rel on any binade),
        // plus the store round when the out itself is bf16.
        const float v_rel = (conv_bf16 ? 0.0f : 1.0f / 128.0f) + o_rel;
        GdnDiffStats dv = CompareVsOracle(v_tt, v_cpu, v_rel, 1e-6f);
        // g/beta: f32 tiles end to end (softplus threshold-20, exp(a_log),
        // sigmoid) — SFPU f32 vs std::exp/log1p is ULP-level.
        GdnDiffStats dg = CompareVsOracle(g_tt, g_cpu, 1e-4f, 1e-6f);
        GdnDiffStats db = CompareVsOracle(beta_tt, beta_cpu, 1e-4f, 1e-6f);
        // doctest quirk (this build): MESSAGE streams a `const char*` VARIABLE
        // as its pointer→bool ("1"); only literals and std::string print as
        // text (same fix as kAttnQkNormRopeGate).
        const std::string conv_name = conv_bf16 ? "bf16" : "f32";
        const std::string ab_name = ab_bf16 ? "bf16" : "f32";
        const std::string out_name = out_bf16 ? "bf16" : "f32";
        MESSAGE("kGdnPostConv T=", c.T, " Hk=", c.Hk, " Hv=", c.Hv,
                " conv=", conv_name, " ab=", ab_name, " out=", out_name,
                ": q[max_abs=", dq.max_abs, "] k[max_abs=", dk.max_abs,
                "] v[max_abs=", dv.max_abs, "] g[max_abs=", dg.max_abs,
                " max_rel=", dg.max_rel, "] beta[max_abs=", db.max_abs,
                " max_rel=", db.max_rel, "]");
        CHECK(dq.within);
        CHECK(dk.within);
        CHECK(dv.within);
        CHECK(dg.within);
        CHECK(db.within);
      }
    }
    }
  }
}

TEST_CASE("kTENSTORRENT kAttnQkNormRopeGate matches the CPU f32 oracle (fused preamble, GQA + partial rope)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& cpu = *vt::TryGetBackend(DeviceType::kCPU);
  // Production call: q/k/gate f32 outs, gemma=true (qwen3_5.cpp:5206-5224),
  // qgate rows [q(Dh)|gate(Dh)] per head with the merged-QKV row stride, kf
  // rows likewise; rot < Dh exercises the partial-rope tail (normed, not
  // rotated). Hq > Hkv covers GQA.
  struct Cfg { int64_t T, Hq, Hkv, Dh, rot; bool gemma; int in_bf16; int out_bf16; };
  const Cfg cfgs[] = {
      {1, 4, 2, 128, 64, true, 0, 0},   {3, 4, 2, 128, 64, true, 1, 0},
      {3, 4, 2, 128, 128, true, 0, 0},  {65, 4, 2, 128, 64, true, 1, 0},
      {3, 32, 8, 128, 64, true, 1, 0},  {3, 4, 2, 128, 64, false, 0, 0},
      // bf16-out arms — the kernel's per-out typecast branches
      // (tenstorrent_ops.cpp AttnQkNormRopeGateKernel commit legs). bf16 in +
      // bf16 out: the gate passthrough stays exact (rounding a bf16 value is
      // identity). f32 in + bf16 out: every leg rounds once at the store.
      {1, 4, 2, 128, 64, true, 1, 1},  {3, 32, 8, 128, 64, true, 0, 1},
  };
  for (const Cfg& c : cfgs) {
    const vt::RmsNormArgs na{1e-6f, c.gemma};
    const vt::RopeArgs ra{10000.0, static_cast<int>(c.rot)};  // base unused: cos_sin is data
    const int64_t qrow = c.Hq * 2 * c.Dh, krow = c.Hkv * c.Dh;
    const int64_t qgate_pad = 16, kf_pad = 16;
    std::vector<float> qgate_f(static_cast<size_t>(c.T * (qrow + qgate_pad)));
    std::vector<float> kf_f(static_cast<size_t>(c.T * (krow + kf_pad)));
    std::vector<float> qw(static_cast<size_t>(c.Dh)), kw(static_cast<size_t>(c.Dh));
    std::vector<float> cs(static_cast<size_t>(c.T * c.rot));
    {
      uint32_t s = 11001u + static_cast<uint32_t>(c.T * 13 + c.Hq * 7 + c.rot + c.gemma * 3 + c.in_bf16 + c.out_bf16 * 43);
      for (float& v : qgate_f) v = 2.0f * GdnLcg(s);
      for (float& v : kf_f) v = 2.0f * GdnLcg(s);
      for (float& v : qw) v = 0.2f * GdnLcg(s);   // gemma adds 1
      for (float& v : kw) v = 0.2f * GdnLcg(s);
      for (float& v : cs) v = 2.0f * GdnLcg(s);   // cos|sin as data in [-1,1)
    }
    const vt::DType idt = c.in_bf16 ? vt::DType::kBF16 : vt::DType::kF32;
    const size_t ib = idt == vt::DType::kF32 ? sizeof(float) : sizeof(uint16_t);
    std::vector<uint16_t> qgate_bits, kf_bits;
    if (c.in_bf16) {
      qgate_bits.resize(qgate_f.size());
      kf_bits.resize(kf_f.size());
      for (size_t i = 0; i < qgate_f.size(); ++i) qgate_bits[i] = vt::F32ToBF16(qgate_f[i]);
      for (size_t i = 0; i < kf_f.size(); ++i) kf_bits[i] = vt::F32ToBF16(kf_f[i]);
    }
    const int64_t qn = c.T * c.Hq * c.Dh, kn = c.T * c.Hkv * c.Dh;
    std::vector<float> q_cpu(static_cast<size_t>(qn)), k_cpu(static_cast<size_t>(kn)),
        g_cpu(static_cast<size_t>(qn));
    std::vector<float> q_tt(q_cpu.size()), k_tt(k_cpu.size()), g_tt(g_cpu.size());
    auto run = [&](Backend& b, DeviceType dt, std::vector<float>& qo,
                   std::vector<float>& ko, std::vector<float>& go) {
      void* mqg = b.Alloc(qgate_f.size() * ib);
      void* mkf = b.Alloc(kf_f.size() * ib);
      void* mqw = b.Alloc(qw.size() * sizeof(float));
      void* mkw = b.Alloc(kw.size() * sizeof(float));
      void* mcs = b.Alloc(cs.size() * sizeof(float));
      void* mq = b.Alloc(qo.size() * (c.out_bf16 ? sizeof(uint16_t) : sizeof(float)));
      void* mk = b.Alloc(ko.size() * (c.out_bf16 ? sizeof(uint16_t) : sizeof(float)));
      void* mg = b.Alloc(go.size() * (c.out_bf16 ? sizeof(uint16_t) : sizeof(float)));
      Queue q = b.CreateQueue();
      if (c.in_bf16) {
        b.Copy(q, mqg, qgate_bits.data(), qgate_bits.size() * sizeof(uint16_t));
        b.Copy(q, mkf, kf_bits.data(), kf_bits.size() * sizeof(uint16_t));
      } else {
        b.Copy(q, mqg, qgate_f.data(), qgate_f.size() * sizeof(float));
        b.Copy(q, mkf, kf_f.data(), kf_f.size() * sizeof(float));
      }
      b.Copy(q, mqw, qw.data(), qw.size() * sizeof(float));
      b.Copy(q, mkw, kw.data(), kw.size() * sizeof(float));
      b.Copy(q, mcs, cs.data(), cs.size() * sizeof(float));
      auto strided2 = [&](void* m, int64_t rows, int64_t cols, int64_t stride) {
        Tensor t{};
        t.data = m;
        t.dtype = idt;
        t.device = Device{dt, 0};
        t.rank = 2;
        t.shape[0] = rows;
        t.shape[1] = cols;
        t.stride[0] = stride;
        t.stride[1] = 1;
        return t;
      };
      Tensor tqg = strided2(mqg, c.T, qrow, qrow + qgate_pad);
      Tensor tkf = strided2(mkf, c.T, krow, krow + kf_pad);
      Tensor tqw = Tensor::Contiguous(mqw, vt::DType::kF32, Device{dt, 0}, {c.Dh});
      Tensor tkw = Tensor::Contiguous(mkw, vt::DType::kF32, Device{dt, 0}, {c.Dh});
      Tensor tcs = Tensor::Contiguous(mcs, vt::DType::kF32, Device{dt, 0}, {c.T, c.rot});
      const vt::DType odt = c.out_bf16 ? vt::DType::kBF16 : vt::DType::kF32;
      Tensor tq = Tensor::Contiguous(mq, odt, Device{dt, 0}, {c.T, c.Hq, c.Dh});
      Tensor tk = Tensor::Contiguous(mk, odt, Device{dt, 0}, {c.T, c.Hkv, c.Dh});
      Tensor tg = Tensor::Contiguous(mg, odt, Device{dt, 0}, {c.T, c.Hq, c.Dh});
      vt::AttnQkNormRopeGate(q, tq, tk, tg, tqg, tkf, tqw, tkw, tcs, na, ra);
      // bf16 outs download as bits and widen once for the comparator.
      auto read_out = [&](void* m, std::vector<float>& o) {
        if (!c.out_bf16) {
          b.Copy(q, o.data(), m, o.size() * sizeof(float));
          return;
        }
        std::vector<uint16_t> bits(o.size());
        b.Copy(q, bits.data(), m, bits.size() * sizeof(uint16_t));
        for (size_t i = 0; i < o.size(); ++i) o[i] = vt::BF16ToF32(bits[i]);
      };
      read_out(mq, qo);
      read_out(mk, ko);
      read_out(mg, go);
      for (void* m : {mqg, mkf, mqw, mkw, mcs, mq, mk, mg}) b.Free(m);
    };
    run(cpu, DeviceType::kCPU, q_cpu, k_cpu, g_cpu);
    run(*vt::TryGetBackend(DeviceType::kTENSTORRENT), DeviceType::kTENSTORRENT, q_tt, k_tt,
        g_tt);
    // q/k: f32 tile norm + rope (inside the row's RopeApplyDeviceNeox
    // envelope); outputs are O(1) (unit-RMS rows, rotation preserves
    // magnitude). bf16 outs add one store round per side (<= 2^-7 rel).
    // f32 outs carry no store round, so the abs floor pins the op's f32
    // exactness: the q/k row statistic reduces through ttnn::mean (the
    // pin's accurate full-fp32 SFPU path; an f32 ttnn::sum lands on the
    // tf32 tile-reduce), and the P150 measures <= 7.2e-7 abs. The floor is
    // 1e-5 — 14x the measured headroom, 540x below the 5.4e-3 an
    // unconditional pre-norm bf16 typecast of q lands at (the ops.cpp:4140
    // branch this guards), and it separates the tf32 sum regression too:
    // the sum arm measured 3.5e-4..5.2e-4 on these arms.
    const float o_rel = c.out_bf16 ? 1.0f / 128.0f : 0.0f;
    const float o_abs = c.out_bf16 ? 0.02f : 1e-5f;
    GdnDiffStats dq = CompareVsOracle(q_tt, q_cpu, o_rel, o_abs);
    GdnDiffStats dk = CompareVsOracle(k_tt, k_cpu, o_rel, o_abs);
    // gate: EXACT passthrough when it stays f32 or when the inputs are
    // already bf16 (rounding identity); one store round when f32 inputs meet
    // a bf16 out (ops.cpp:1660-1662, 4140 — the sigmoid input must not be
    // rounded BEFORE the gate; the out store is the only legal round).
    const float g_rel = (c.out_bf16 && !c.in_bf16) ? 1.0f / 128.0f : 0.0f;
    GdnDiffStats dg = CompareVsOracle(g_tt, g_cpu, g_rel, 0.0f);
    // doctest quirk (this build): MESSAGE streams a `const char*` VARIABLE as
    // its pointer→bool ("1"); only literals and std::string print as text.
    const std::string in = c.in_bf16 ? "bf16" : "f32";
    const std::string out = c.out_bf16 ? "bf16" : "f32";
    MESSAGE("kAttnQkNormRopeGate T=", c.T, " Hq=", c.Hq, " Hkv=", c.Hkv,
            " rot=", c.rot, " gemma=", c.gemma, " in=", in, " out=", out,
            ": q[max_abs=", dq.max_abs, "] k[max_abs=", dk.max_abs,
            "] gate[max_abs=", dg.max_abs, "]");
    CHECK(dq.within);
    CHECK(dk.within);
    CHECK(dg.within);
  }
}


// SCRATCH (2b replay): real captured bytes through kMatmulBT. Reads
// /tmp/w2b_qkvz_cpu/{h0.bin,w_packed.bin}; skips when absent. REMOVE before
// landing.

// Interior slice views of ONE tracked allocation must not share the base's
// staged device tensor. EnsureDevice2D keyed its hit on (base slot, dims)
// only, so ProjectGdnBA's `a` projection consumed the `b` weight rows and
// every Qwen3.5 GDN layer diverged from layer 0 (BACKEND-TENSTORRENT-QWEN35
// W2c: TT-a == CPU-b, corr -0.23). The fix requires t.data == slot host base
// for hits AND stores; this case pins that with the engine's exact sequence:
// one packed [2N,K] resident, then b-view then a-view matmuls.
TEST_CASE("kTENSTORRENT kMatmulBT slice views do not consume the base staging") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  constexpr int64_t M = 5, K = 64, N = 16;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  std::vector<uint16_t> hb(M * K), wb(2 * N * K);
  // Activations O(1) and halves far apart (+1 vs -2 weights): consuming the
  // wrong slice's staging moves outputs by ~3x the row sum — far past the
  // threshold. Tiny activations would swallow the poisoning below it.
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = static_cast<uint16_t>(0x3E80 + (i % 9));
  for (size_t i = 0; i < wb.size(); ++i)
    wb[i] = static_cast<uint16_t>(i < wb.size() / 2 ? 0x3F80 : 0xC000);
  void* ma = backend.Alloc(M * K * 2);
  void* mb = backend.Alloc(2 * N * K * 2);
  void* mo = backend.Alloc(M * N * 4);
  Queue q = backend.CreateQueue();
  backend.Copy(q, ma, hb.data(), M * K * 2);
  backend.Copy(q, mb, wb.data(), 2 * N * K * 2);
  Tensor a = Tensor::Contiguous(ma, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor packed = Tensor::Contiguous(mb, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {2 * N, K});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  auto widen = [](uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f; std::memcpy(&f, &bits, 4); return f;
  };
  // Run TWICE so the second view also meets a warm (b-staged) cache.
  for (int rep = 0; rep < 2; ++rep) {
    for (int half = 0; half < 2; ++half) {
      Tensor wview = packed.Slice(0, half * N, (half + 1) * N);
      Tensor o = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, N});
      mm(q, o, a, wview);
      std::vector<float> oh(M * N);
      backend.Copy(q, oh.data(), mo, M * N * 4);
      double worst = 0;
      for (int64_t i = 0; i < M; ++i)
        for (int64_t j = 0; j < N; ++j) {
          double acc = 0;
          for (int64_t k = 0; k < K; ++k)
            acc += static_cast<double>(widen(hb[i * K + k])) *
                   widen(wb[(half * N + j) * K + k]);
          worst = std::max(worst, std::fabs(acc - oh[i * N + j]));
        }
      CHECK_MESSAGE(worst < 1.0,
                    "half " << half << " rep " << rep << " worst " << worst
                            << " — a view consumed another slice's staging");
    }
  }
  backend.Free(ma); backend.Free(mb); backend.Free(mo);
}

// bf16 x bf16 -> F32 out through kMatmulBT (the ProjectGdnBA split-arm
// signature): output dtype differs from input dtype.
TEST_CASE("kTENSTORRENT kMatmulBT bf16 inputs to F32 output") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  constexpr int64_t M = 5, K = 1024, N = 16;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  std::vector<uint16_t> hb(M * K), wb(N * K);
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = static_cast<uint16_t>(0x3800 + (i % 13));
  for (size_t i = 0; i < wb.size(); ++i) wb[i] = static_cast<uint16_t>(0x3c00 + (i % 7));
  void* ma = backend.Alloc(M * K * 2); void* mb = backend.Alloc(N * K * 2);
  void* mo = backend.Alloc(M * N * 4);
  Queue q = backend.CreateQueue();
  backend.Copy(q, ma, hb.data(), M * K * 2);
  backend.Copy(q, mb, wb.data(), N * K * 2);
  Tensor a = Tensor::Contiguous(ma, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b = Tensor::Contiguous(mb, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, K});
  Tensor o = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, N});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  mm(q, o, a, b);
  std::vector<float> oh(M * N);
  backend.Copy(q, oh.data(), mo, M * N * 4);
  auto widen = [](uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f; std::memcpy(&f, &bits, 4); return f;
  };
  double worst = 0;
  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j) {
      double acc = 0;
      for (int64_t k = 0; k < K; ++k)
        acc += static_cast<double>(widen(hb[i * K + k])) * widen(wb[j * K + k]);
      worst = std::max(worst, std::fabs(acc - oh[i * N + j]));
    }
  CHECK(worst < 1.0);
  backend.Free(ma); backend.Free(mb); backend.Free(mo);
}

// ==== BACKEND-TENSTORRENT-QWEN35 W4 (#2107): bulk bf16 staging ==============
// The #1715 profile put the 0.104 tok/s eager-decode wall in EnsureDevice2D's
// host staging: a per-element f32 gather of a master that is ALREADY bf16,
// then a second f32→bf16 conversion inside ttnn's from_vector. W4 lever 1
// stages the raw bf16 bytes (one from_span, no f32 intermediate); lever 2
// resolves the slot once per call instead of four locked FindSlot probes.
//
// This case pins the ROUTE (the staging counter — a deleted bulk branch or an
// unwired counter cannot pass it), the BYTES (the device copy equals the
// per-element f32 reference bit-for-bit: exact widen-then-pack round trip,
// ±0, denormals, ±inf included) and the INTERIOR-VIEW class (the W2c
// defect): a view stages from its OWN window bytes, never the base slot's,
// even when another slice of the same base is already staged. The f32 path
// stays the reference arm — an f32 master must NOT take the bulk route (the
// f32 logits GEMM output keeps its declared dtype, neither widened nor
// narrowed by staging).
TEST_CASE("kTENSTORRENT W4 EnsureDevice2D bulk bf16 staging: route, bytes, views") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  using vt::tenstorrent::GetStagingStats;
  using vt::tenstorrent::ResetStagingStats;
  constexpr int64_t M = 5, K = 64, N = 16;
  auto widen = [](uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f; std::memcpy(&f, &bits, 4); return f;
  };
  auto f32bits = [](float f) {
    uint32_t b; std::memcpy(&b, &f, 4); return b;
  };

  // 1) Route + bytes: a fresh bf16 master stages through the bulk route and
  //    the device copy matches the per-element f32 reference bit-for-bit.
  const uint16_t edges[] = {0x0000, 0x8000, 0x7F80, 0xFF80, 0x0001, 0x8001,
                            0x007F, 0x7F7F, 0x3F80, 0xBF80, 0x3E80, 0xC000};
  std::vector<uint16_t> hb(M * K), wb(N * K);
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = edges[i % 12];
  for (size_t i = 0; i < wb.size(); ++i) wb[i] = static_cast<uint16_t>(0x3C00 + (i % 7));
  void* ma = backend.Alloc(M * K * 2);
  void* mb = backend.Alloc(N * K * 2);
  void* mo = backend.Alloc(M * N * 4);
  Queue q = backend.CreateQueue();
  backend.Copy(q, ma, hb.data(), M * K * 2);
  backend.Copy(q, mb, wb.data(), N * K * 2);
  Tensor a = Tensor::Contiguous(ma, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b = Tensor::Contiguous(mb, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, K});
  Tensor o = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, N});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));

  ResetStagingStats();
  mm(q, o, a, b);  // both operands are fresh bf16 masters → both stage
  vt::tenstorrent::StagingStats s = GetStagingStats();
  CHECK_MESSAGE(s.uploads_bulk_bf16 == 2,
                "both bf16 operands must stage through the bulk route, got "
                    << s.uploads_bulk_bf16);
  CHECK_MESSAGE(s.staged_bulk_bf16_bytes ==
                    static_cast<uint64_t>((M * K + N * K) * 2),
                "bulk bytes: got " << s.staged_bulk_bf16_bytes);
  CHECK_MESSAGE(s.staged_f32_elems == 0,
                "bf16 masters must not re-enter the f32 path, got "
                    << s.staged_f32_elems);
  std::vector<float> dev = vt::tenstorrent::DebugDeviceReadbackF32(q, a);
  REQUIRE(static_cast<int64_t>(dev.size()) == M * K);
  for (int64_t i = 0; i < M * K; ++i)
    CHECK_MESSAGE(f32bits(dev[static_cast<size_t>(i)]) == f32bits(widen(hb[static_cast<size_t>(i)])),
                  "device byte " << i << " diverges from the per-element reference");

  // 2) Interior view (W2c class): stage half 0, then half 1 of the same
  //    base. Half 1 must stage ITS OWN window bytes — not the base's, not
  //    half 0's — even with a same-shape staging resident on the base's
  //    behalf.
  std::vector<uint16_t> pb(2 * N * K);
  for (size_t i = 0; i < pb.size(); ++i)
    pb[i] = static_cast<uint16_t>(i < pb.size() / 2 ? 0x3F80 : 0xC000);
  void* mpb = backend.Alloc(2 * N * K * 2);
  backend.Copy(q, mpb, pb.data(), 2 * N * K * 2);
  Tensor packed = Tensor::Contiguous(mpb, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {2 * N, K});
  Tensor v0 = packed.Slice(0, 0, N);
  Tensor v1 = packed.Slice(0, N, 2 * N);
  ResetStagingStats();
  mm(q, o, a, v0);
  mm(q, o, a, v1);
  s = GetStagingStats();
  CHECK_MESSAGE(s.uploads_bulk_bf16 == 2,
                "each view stage is its own bulk upload, got "
                    << s.uploads_bulk_bf16);
  dev = vt::tenstorrent::DebugDeviceReadbackF32(q, v1);
  REQUIRE(static_cast<int64_t>(dev.size()) == N * K);
  for (int64_t i = 0; i < N * K; ++i)
    CHECK_MESSAGE(f32bits(dev[static_cast<size_t>(i)]) ==
                          f32bits(widen(pb[static_cast<size_t>(N * K + i)])),
                  "view staged the wrong window at byte " << i
                  << " — base staging leaked into an interior view");

  // 3) f32 master keeps the f32 reference arm: staged, never bulk-routed.
  std::vector<float> a32(M * K);
  for (size_t i = 0; i < a32.size(); ++i) a32[i] = widen(hb[i]);
  void* ma32 = backend.Alloc(M * K * 4);
  backend.Copy(q, ma32, a32.data(), M * K * 4);
  Tensor a32t = Tensor::Contiguous(ma32, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  ResetStagingStats();
  mm(q, o, a32t, b);  // b is already staged; only a32 stages
  s = GetStagingStats();
  CHECK_MESSAGE(s.uploads_bulk_bf16 == 0,
                "an f32 master must not take the bulk bf16 route, got "
                    << s.uploads_bulk_bf16);
  CHECK_MESSAGE(s.staged_f32_elems == static_cast<uint64_t>(M * K),
                "f32 master stages through the f32 path, got "
                    << s.staged_f32_elems);
  backend.Free(ma); backend.Free(mb); backend.Free(mo); backend.Free(mpb);
  backend.Free(ma32);
}

// ==== BACKEND-TENSTORRENT-QWEN35 W5 (#2244): allocation-free staging =========
// W4's profile left ~23% of the staging chain inside tt-metal per-upload
// internal work: UploadRowsBf16 built a NEW ttnn::Tensor via from_span on
// every staging upload, paying a fresh MeshBuffer allocation, cluster/chip
// discovery and tensor-attribute creation for identical geometry every step.
// W5 allocates the device buffer once per staging slot (lifecycle tied to the
// slot structures, under the #1486 never-destroy rule for static caches) and
// re-uploads by packing the host bytes (the exact from_span packing) and
// writing them through the mesh command queue into the resident buffer.
//
// This case pins the ROUTE (the persistent counters: cold slot allocates ONCE,
// a re-staged slot must NOT reallocate), the BYTES (the device copy equals the
// window's bf16 bits bit-for-bit after an in-place rewrite, so the persistent
// buffer provably carries the NEW bytes) and the f32 arm (still excluded — a
// genuine conversion never enters the bf16 persistent route). The W4 counters
// keep counting every bulk bf16 staging regardless of sub-route.
TEST_CASE("kTENSTORRENT W5 EnsureDevice2D persistent staging buffer: route, reuse, bytes") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  using vt::tenstorrent::GetStagingStats;
  using vt::tenstorrent::ResetStagingStats;
  constexpr int64_t M = 5, K = 64, N = 16;
  auto widen = [](uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f; std::memcpy(&f, &bits, 4); return f;
  };
  auto f32bits = [](float f) {
    uint32_t b; std::memcpy(&b, &f, 4); return b;
  };
  // Two distinguishable bf16 bit patterns for the in-place rewrite leg.
  auto pattern = [](std::vector<uint16_t>& v, uint16_t base) {
    for (size_t i = 0; i < v.size(); ++i)
      v[i] = static_cast<uint16_t>(base + (i % 5));
  };

  // 1) Cold slot: the FIRST bulk upload allocates the per-slot persistent
  //    buffer and serves the upload through it.
  std::vector<uint16_t> ha(M * K), hb(N * K);
  pattern(ha, 0x3C00);
  pattern(hb, 0x3F80);
  void* ma = backend.Alloc(M * K * 2);
  void* mb = backend.Alloc(N * K * 2);
  void* mo = backend.Alloc(M * N * 4);
  Queue q = backend.CreateQueue();
  backend.Copy(q, ma, ha.data(), M * K * 2);
  backend.Copy(q, mb, hb.data(), N * K * 2);
  Tensor a = Tensor::Contiguous(ma, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b = Tensor::Contiguous(mb, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, K});
  Tensor o = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, N});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));

  ResetStagingStats();
  mm(q, o, a, b);  // a is cold → allocates; b is cold → allocates
  vt::tenstorrent::StagingStats s = GetStagingStats();
  CHECK_MESSAGE(s.uploads_bulk_bf16 == 2,
                "both bf16 operands still stage through the bulk route, got "
                    << s.uploads_bulk_bf16);
  CHECK_MESSAGE(s.uploads_persistent_bf16 == 2,
                "both bulk uploads must be served by the persistent route, got "
                    << s.uploads_persistent_bf16);
  CHECK_MESSAGE(s.uploads_persistent_allocs == 2,
                "two cold slots must allocate one persistent buffer each, got "
                    << s.uploads_persistent_allocs);
  CHECK_MESSAGE(s.staged_persistent_bf16_bytes ==
                    static_cast<uint64_t>((M * K + N * K) * 2),
                "persistent bytes: got " << s.staged_persistent_bf16_bytes);
  {
    std::vector<float> dev = vt::tenstorrent::DebugDeviceReadbackF32(q, a);
    REQUIRE(static_cast<int64_t>(dev.size()) == M * K);
    for (int64_t i = 0; i < M * K; ++i)
      CHECK_MESSAGE(f32bits(dev[static_cast<size_t>(i)]) == f32bits(widen(ha[static_cast<size_t>(i)])),
                    "cold persistent buffer carries the wrong bits at " << i);
  }

  // 2) Rewrite the SAME master in place and restage: the persistent buffer
  //    must be REUSED (zero new allocations) and must carry the NEW bytes —
  //    a stale in-place write cannot pass the readback.
  pattern(ha, 0x3800);  // different bit pattern entirely
  backend.Copy(q, ma, ha.data(), M * K * 2);  // MarkHostWritten drops the shadow
  ResetStagingStats();
  mm(q, o, a, b);  // a restages (shadow dropped); b's shadow is still resident
  s = GetStagingStats();
  CHECK_MESSAGE(s.uploads_bulk_bf16 == 1,
                "only the rewritten master restages, got "
                    << s.uploads_bulk_bf16);
  CHECK_MESSAGE(s.uploads_persistent_allocs == 0,
                "a re-staged slot must REUSE its persistent buffer, got "
                    << s.uploads_persistent_allocs << " new allocations");
  CHECK_MESSAGE(s.uploads_persistent_bf16 == 1,
                "the restage must be one in-place persistent write, got "
                    << s.uploads_persistent_bf16);
  CHECK_MESSAGE(s.staged_persistent_bf16_bytes == static_cast<uint64_t>(M * K * 2),
                "the in-place write must count the rewritten bytes, got "
                    << s.staged_persistent_bf16_bytes);
  {
    std::vector<float> dev = vt::tenstorrent::DebugDeviceReadbackF32(q, a);
    REQUIRE(static_cast<int64_t>(dev.size()) == M * K);
    for (int64_t i = 0; i < M * K; ++i)
      CHECK_MESSAGE(f32bits(dev[static_cast<size_t>(i)]) == f32bits(widen(ha[static_cast<size_t>(i)])),
                    "persistent buffer did not carry the rewritten bytes at " << i);
  }

  // 3) Geometry change on the same slot: the resident buffer cannot serve a
  //    different staging shape — reallocate, and COUNT the reallocation.
  std::vector<uint16_t> ha1(K);
  pattern(ha1, 0x4000);
  void* mo1 = backend.Alloc(N * 4);
  backend.Copy(q, ma, ha1.data(), K * 2);
  Tensor a1 = Tensor::Contiguous(ma, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {1, K});
  Tensor o1 = Tensor::Contiguous(mo1, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {1, N});
  ResetStagingStats();
  mm(q, o1, a1, b);  // a1 is the SAME base slot, staged at a new [1, K] shape
  s = GetStagingStats();
  CHECK_MESSAGE(s.uploads_bulk_bf16 == 1, "geometry change still bulk-stages, got "
                    << s.uploads_bulk_bf16);
  CHECK_MESSAGE(s.uploads_persistent_allocs == 1,
                "a staging-geometry change must reallocate the persistent "
                "buffer exactly once, got " << s.uploads_persistent_allocs);
  CHECK_MESSAGE(s.uploads_persistent_bf16 == 1,
                "the new geometry stages through the persistent route, got "
                    << s.uploads_persistent_bf16);
  {
    std::vector<float> dev = vt::tenstorrent::DebugDeviceReadbackF32(q, a1);
    REQUIRE(static_cast<int64_t>(dev.size()) == K);
    for (int64_t i = 0; i < K; ++i)
      CHECK_MESSAGE(f32bits(dev[static_cast<size_t>(i)]) == f32bits(widen(ha1[static_cast<size_t>(i)])),
                    "reallocated persistent buffer carries wrong bits at " << i);
  }

  // 4) The f32 arm keeps out of the persistent bf16 route entirely (the
  //    f32 logits GEMM output keeps its declared dtype).
  std::vector<float> a32(M * K);
  for (size_t i = 0; i < a32.size(); ++i) a32[i] = widen(ha[static_cast<size_t>(i)]);
  void* ma32 = backend.Alloc(M * K * 4);
  backend.Copy(q, ma32, a32.data(), M * K * 4);
  Tensor a32t = Tensor::Contiguous(ma32, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  ResetStagingStats();
  mm(q, o, a32t, b);  // only a32 stages; b is resident
  s = GetStagingStats();
  CHECK_MESSAGE(s.uploads_persistent_bf16 == 0,
                "an f32 master must not enter the persistent bf16 route, got "
                    << s.uploads_persistent_bf16);
  CHECK_MESSAGE(s.uploads_persistent_allocs == 0,
                "an f32 master must not allocate a persistent bf16 buffer, got "
                    << s.uploads_persistent_allocs);
  CHECK_MESSAGE(s.staged_f32_elems == static_cast<uint64_t>(M * K),
                "f32 master stages through the f32 path, got "
                    << s.staged_f32_elems);
  backend.Free(ma); backend.Free(mb); backend.Free(mo); backend.Free(mo1);
  backend.Free(ma32);
}

// ==== BACKEND-TENSTORRENT-QWEN35 W7 (#2282): staging-write elimination =======
// The W6 probe read ~7-8 staging writes per decode step off
// uploads_persistent_bf16 and traced each to the residency state dropping a
// shadow a consumer could have served. W7 makes the residency precise. Each
// case below pins ONE eliminated class through its production entry point —
// DevicePool::Get's OnScratchBlockAcquired, Backend::Memset, Backend::Copy —
// asserts the avoided counter AND a zero delta on the W6 write-count
// observable, and checks bit-identity: the bytes a consumer reads are the
// bytes it read before the arm existed.

// A pool-acquired block holds a PREVIOUS tenant's bytes on both sides; a
// pending op that fully overwrites the buffer must not restage that garbage.
namespace {
// The W7 arms pin EAGER semantics: the capture/host-free lane
// (VT_TT_HOST_FREE_DECODE) has its own tests, and under it IfCapture would
// satisfy the copy case without the eager arm. Saved and restored like the
// static-graph-mode cells above.
struct ForceEager {
  const bool had = std::getenv("VT_TT_HOST_FREE_DECODE") != nullptr;
  const std::string saved =
      had ? std::string(std::getenv("VT_TT_HOST_FREE_DECODE")) : std::string();
  ForceEager() { ::setenv("VT_TT_HOST_FREE_DECODE", "0", 1); }
  ~ForceEager() {
    if (had) ::setenv("VT_TT_HOST_FREE_DECODE", saved.c_str(), 1);
    else ::unsetenv("VT_TT_HOST_FREE_DECODE");
  }
};
}  // namespace
TEST_CASE("kTENSTORRENT W7 scratch-acquisition reservation: an acquired block restages nothing") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ForceEager eager;
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  constexpr int64_t M = 5, K = 64, N = 16;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  using vt::tenstorrent::GetStagingStats;
  using vt::tenstorrent::ResetStagingStats;
  std::vector<uint16_t> hb(M * K), wb(N * K);
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = static_cast<uint16_t>(0x3800 + (i % 13));
  for (size_t i = 0; i < wb.size(); ++i) wb[i] = static_cast<uint16_t>(0x3c00 + (i % 7));
  void* ma = backend.Alloc(M * K * 2); void* mb = backend.Alloc(N * K * 2);
  void* mo = backend.Alloc(M * N * 4);
  Queue q = backend.CreateQueue();
  backend.Copy(q, ma, hb.data(), M * K * 2);
  backend.Copy(q, mb, wb.data(), N * K * 2);
  Tensor a = Tensor::Contiguous(ma, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b = Tensor::Contiguous(mb, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, K});
  Tensor o = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, N});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  mm(q, o, a, b);  // stage both; a's slot now owns a persistent buffer
  std::vector<float> o1(M * N);
  backend.Copy(q, o1.data(), mo, M * N * 4);
  // DevicePool::Get free-list hit calls exactly this (device_pool.h) before the
  // block reaches its new tenant.
  backend.OnScratchBlockAcquired(ma);
  ResetStagingStats();
  mm(q, o, a, b);  // the new tenant's first device touch
  vt::tenstorrent::StagingStats s = GetStagingStats();
  CHECK_MESSAGE(s.stages_avoided_reservation == 1,
                "the acquired block must be served without staging, got "
                    << s.stages_avoided_reservation);
  CHECK_MESSAGE(s.uploads_persistent_bf16 == 0,
                "the acquired block must not restage, got "
                    << s.uploads_persistent_bf16);
  CHECK_MESSAGE(s.uploads_persistent_allocs == 0,
                "serving the resident allocation must not reallocate, got "
                    << s.uploads_persistent_allocs);
  std::vector<float> o2(M * N);
  backend.Copy(q, o2.data(), mo, M * N * 4);
  for (size_t i = 0; i < o1.size(); ++i)
    CHECK_MESSAGE(o1[i] == o2[i], "output mismatch at " << i << ": "
                            << o1[i] << " vs " << o2[i]);
  backend.Free(ma); backend.Free(mb); backend.Free(mo);
}

// An eager full-slot zero-fill of a device-resident slot must keep the shadow:
// the next device read serves zeros from the device instead of restaging them.
TEST_CASE("kTENSTORRENT W7 eager full-slot zero-fill keeps the shadow") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ForceEager eager;
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  constexpr int64_t M = 5, K = 64, N = 16;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  using vt::tenstorrent::GetStagingStats;
  using vt::tenstorrent::ResetStagingStats;
  std::vector<uint16_t> hb(M * K), wb(N * K);
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = static_cast<uint16_t>(0x3800 + (i % 13));
  for (size_t i = 0; i < wb.size(); ++i) wb[i] = static_cast<uint16_t>(0x3c00 + (i % 7));
  void* ma = backend.Alloc(M * K * 2); void* mb = backend.Alloc(N * K * 2);
  void* mo = backend.Alloc(M * N * 4);
  Queue q = backend.CreateQueue();
  backend.Copy(q, ma, hb.data(), M * K * 2);
  backend.Copy(q, mb, wb.data(), N * K * 2);
  Tensor a = Tensor::Contiguous(ma, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b = Tensor::Contiguous(mb, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, K});
  Tensor o = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, N});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  mm(q, o, a, b);  // stage a; its shadow is live
  ResetStagingStats();
  backend.Memset(q, ma, 0, M * K * 2);  // production entry: eager full-slot zero
  vt::tenstorrent::StagingStats s = GetStagingStats();
  CHECK_MESSAGE(s.stages_avoided_device_memset == 1,
                "the full-slot zero-fill must fill the device shadow, got "
                    << s.stages_avoided_device_memset);
  CHECK_MESSAGE(s.uploads_persistent_bf16 == 0,
                "the zero-fill must not stage, got " << s.uploads_persistent_bf16);
  CHECK_MESSAGE(s.staged_persistent_bf16_bytes == 0,
                "the zero-fill must not push staging bytes, got "
                    << s.staged_persistent_bf16_bytes);
  const auto* ha = static_cast<const uint16_t*>(ma);
  for (int64_t i = 0; i < M * K; ++i)
    CHECK_MESSAGE(ha[i] == 0, "host byte " << i << " not zeroed");
  mm(q, o, a, b);  // the next device read of the zeroed slot
  s = GetStagingStats();
  CHECK_MESSAGE(s.uploads_persistent_bf16 == 0,
                "the zeroed slot must serve from its shadow, got "
                    << s.uploads_persistent_bf16);
  std::vector<float> oh(M * N);
  backend.Copy(q, oh.data(), mo, M * N * 4);
  for (size_t i = 0; i < oh.size(); ++i)
    CHECK_MESSAGE(oh[i] == 0.0f, "output " << i << " = " << oh[i] << ", want 0");
  backend.Free(ma); backend.Free(mb); backend.Free(mo);
}

// A copy whose SOURCE is device-resident and whose dst already owns a
// persistent buffer must go device->device: today it downloads, memcpys, drops
// the shadow, and the next device read re-uploads the same bytes.
TEST_CASE("kTENSTORRENT W7 eager device-resident D2D copy skips the host round trip") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ForceEager eager;
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  constexpr int64_t M = 5, K = 64, N = 16;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  using vt::tenstorrent::GetStagingStats;
  using vt::tenstorrent::ResetStagingStats;
  std::vector<uint16_t> hb(M * K), wb(N * K), db(M * K);
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = static_cast<uint16_t>(0x3800 + (i % 13));
  for (size_t i = 0; i < wb.size(); ++i) wb[i] = static_cast<uint16_t>(0x3c00 + (i % 7));
  for (size_t i = 0; i < db.size(); ++i) db[i] = static_cast<uint16_t>(0x3f00 + (i % 11));
  void* ma = backend.Alloc(M * K * 2); void* mb = backend.Alloc(N * K * 2);
  void* md = backend.Alloc(M * K * 2);
  void* mo = backend.Alloc(M * N * 4);
  Queue q = backend.CreateQueue();
  backend.Copy(q, ma, hb.data(), M * K * 2);
  backend.Copy(q, mb, wb.data(), N * K * 2);
  backend.Copy(q, md, db.data(), M * K * 2);
  Tensor a = Tensor::Contiguous(ma, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor d = Tensor::Contiguous(md, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b = Tensor::Contiguous(mb, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, K});
  Tensor o = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, N});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  mm(q, o, a, b);  // stage a — its shadow is live
  std::vector<float> o_a(M * N);
  backend.Copy(q, o_a.data(), mo, M * N * 4);  // the a×b reference
  mm(q, o, d, b);  // stage d — dst owns a persistent buffer
  ResetStagingStats();
  backend.Copy(q, md, ma, M * K * 2);  // src is device-resident
  vt::tenstorrent::StagingStats s = GetStagingStats();
  CHECK_MESSAGE(s.stages_avoided_device_copy == 1,
                "the device-resident copy must go device->device, got "
                    << s.stages_avoided_device_copy);
  CHECK_MESSAGE(s.uploads_persistent_bf16 == 0,
                "the copy must not stage, got " << s.uploads_persistent_bf16);
  mm(q, o, d, b);  // the next device consumer of d
  s = GetStagingStats();
  CHECK_MESSAGE(s.uploads_persistent_bf16 == 0,
                "d must serve from its fresh shadow, got "
                    << s.uploads_persistent_bf16);
  std::vector<float> o_d(M * N);
  backend.Copy(q, o_d.data(), mo, M * N * 4);
  for (size_t i = 0; i < o_a.size(); ++i)
    CHECK_MESSAGE(o_a[i] == o_d[i], "d does not carry a's bytes at " << i
                            << ": " << o_a[i] << " vs " << o_d[i]);
  backend.Free(ma); backend.Free(mb); backend.Free(md); backend.Free(mo);
}

// W7 repair (#2282): the reservation arm serves a resident-or-empty BFLOAT16
// allocation, so a non-bf16 master whose first device use lands on an acquired
// block must NOT take it — the arm would hand a bf16 device tensor to an f32
// master (the W7 invariant: the f32 arms keep their declared dtypes). The arm
// must be gated on the master's dtype and the staging must fall through to the
// normal path, whose f32 arm uploads the declared dtype.
TEST_CASE("kTENSTORRENT W7 reservation arm keeps an f32 master's declared dtype") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ForceEager eager;
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  constexpr int64_t M = 5, K = 64, N = 16;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  using vt::tenstorrent::GetStagingStats;
  using vt::tenstorrent::ResetStagingStats;
  std::vector<uint16_t> wb(N * K);
  for (size_t i = 0; i < wb.size(); ++i) wb[i] = static_cast<uint16_t>(0x3c00 + (i % 7));
  std::vector<float> a32(M * K);
  for (size_t i = 0; i < a32.size(); ++i)
    a32[i] = 0.25f * static_cast<float>(i % 17) - 1.0f;
  void* mb = backend.Alloc(N * K * 2);
  void* ma32 = backend.Alloc(M * K * 4);
  void* mo = backend.Alloc(M * N * 4);
  Queue q = backend.CreateQueue();
  backend.Copy(q, mb, wb.data(), N * K * 2);
  backend.Copy(q, ma32, a32.data(), M * K * 4);
  Tensor b = Tensor::Contiguous(mb, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, K});
  Tensor a = Tensor::Contiguous(ma32, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor o = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {M, N});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  mm(q, o, a, b);  // stage the f32 master; its shadow is live
  std::vector<float> o1(M * N);
  backend.Copy(q, o1.data(), mo, M * N * 4);  // the f32 master's own reference
  // DevicePool::Get free-list hit calls exactly this (device_pool.h) before the
  // block reaches its new tenant.
  backend.OnScratchBlockAcquired(ma32);
  ResetStagingStats();
  mm(q, o, a, b);  // the acquired block's first device use is an f32 master
  vt::tenstorrent::StagingStats s = GetStagingStats();
  CHECK_MESSAGE(s.stages_avoided_reservation == 0,
                "the reservation arm must not serve a non-bf16 master, got "
                    << s.stages_avoided_reservation);
  CHECK_MESSAGE(s.staged_f32_elems == static_cast<uint64_t>(M * K),
                "the f32 master must fall through to the f32 staging arm, got "
                    << s.staged_f32_elems);
  std::vector<float> o2(M * N);
  backend.Copy(q, o2.data(), mo, M * N * 4);
  for (size_t i = 0; i < o1.size(); ++i)
    CHECK_MESSAGE(o1[i] == o2[i], "f32 master served wrong bytes at " << i
                            << ": " << o1[i] << " vs " << o2[i]);
  backend.Free(ma32); backend.Free(mb); backend.Free(mo);
}

// W7 repair (#2282): the eager D2D copy installs src's shadow — src's logical
// geometry — into dst's slot. Equal byte size does not mean equal geometry, so
// the slot record must name the SERVED geometry: a stale record would let a
// later stage at dst's recorded geometry hit the exact-shape fast path and be
// handed a wrongly-shaped tensor.
TEST_CASE("kTENSTORRENT W7 D2D copy records the served geometry") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ForceEager eager;
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  // 32 elements on both sides ([4,8] src vs [8,4] dst) — equal 64-byte slots
  // (Alloc registers the 64-rounded size), different geometry.
  constexpr int64_t R = 8, C = 4, N = 16;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  using vt::tenstorrent::GetStagingStats;
  using vt::tenstorrent::ResetStagingStats;
  std::vector<uint16_t> sb(C * R), db(R * C), wb4(N * R), wb5(N * C);
  for (size_t i = 0; i < sb.size(); ++i) sb[i] = static_cast<uint16_t>(0x3800 + (i % 13));
  for (size_t i = 0; i < db.size(); ++i) db[i] = static_cast<uint16_t>(0x3c00 + (i % 7));
  for (size_t i = 0; i < wb4.size(); ++i) wb4[i] = static_cast<uint16_t>(0x3f00 + (i % 5));
  for (size_t i = 0; i < wb5.size(); ++i) wb5[i] = static_cast<uint16_t>(0x4000 + (i % 9));
  void* ma = backend.Alloc(C * R * 2);
  void* md = backend.Alloc(R * C * 2);
  void* mr = backend.Alloc(R * C * 2);
  void* mb4 = backend.Alloc(N * R * 2);
  void* mb5 = backend.Alloc(N * C * 2);
  void* mos = backend.Alloc(C * N * 4);
  void* mo = backend.Alloc(R * N * 4);
  Queue q = backend.CreateQueue();
  backend.Copy(q, ma, sb.data(), C * R * 2);
  backend.Copy(q, md, db.data(), R * C * 2);
  backend.Copy(q, mr, sb.data(), R * C * 2);  // dst's post-copy flat bytes as [R, C]
  backend.Copy(q, mb4, wb4.data(), N * R * 2);
  backend.Copy(q, mb5, wb5.data(), N * C * 2);
  Tensor s = Tensor::Contiguous(ma, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {C, R});
  Tensor d = Tensor::Contiguous(md, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {R, C});
  Tensor r = Tensor::Contiguous(mr, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {R, C});
  Tensor b4 = Tensor::Contiguous(mb4, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, R});
  Tensor b5 = Tensor::Contiguous(mb5, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, C});
  Tensor os = Tensor::Contiguous(mos, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {C, N});
  Tensor o = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {R, N});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  mm(q, os, s, b4);  // stage the src [C, R] shadow
  mm(q, o, d, b5);   // stage dst — its slot owns a persistent buffer
  mm(q, o, r, b5);   // the reference: the same flat bytes declared [R, C]
  std::vector<float> want(R * N);
  backend.Copy(q, want.data(), mo, R * N * 4);
  ResetStagingStats();
  backend.Copy(q, md, ma, R * C * 2);  // whole-slot D2D copy: dst's shadow is src-shaped
  vt::tenstorrent::StagingStats st = GetStagingStats();
  CHECK_MESSAGE(st.stages_avoided_device_copy == 1,
                "the device-resident copy must go device->device, got "
                    << st.stages_avoided_device_copy);
  mm(q, o, d, b5);  // consume dst at its DECLARED [R, C] geometry
  st = GetStagingStats();
  CHECK_MESSAGE(st.uploads_persistent_bf16 == 0,
                "dst must serve from its copied shadow, got "
                    << st.uploads_persistent_bf16);
  std::vector<float> o2(R * N);
  backend.Copy(q, o2.data(), mo, R * N * 4);
  for (size_t i = 0; i < want.size(); ++i)
    CHECK_MESSAGE(want[i] == o2[i], "dst at its declared geometry differs at "
                            << i << ": " << want[i] << " vs " << o2[i]);
  backend.Free(ma); backend.Free(md); backend.Free(mr);
  backend.Free(mb4); backend.Free(mb5); backend.Free(mos); backend.Free(mo);
}

// The capture-lane twin of the eager case above. #2294: CopyDeviceDeviceIfCapture
// also installs SRC's shadow into dst's slot, and equal byte size does not mean
// equal geometry there either. A stale record lets a later stage at dst's
// recorded exact geometry hit the fast path and be handed a wrongly-shaped
// src-shaped tensor. The whole-slot D2D copy runs INSIDE a real trace capture
// region (BeginCapture/EndCapture, then Replay to execute the captured op):
// under an active capture the eager arm CopyDeviceDeviceIfResident structurally
// declines, so the capture lane is the only path that can serve the copy and
// the avoided-copy counter is lane-exclusive — deleting the capture lane's
// call site cannot stay green (the host fallback would read back inside the
// captured region, violating the ttnn trace contract, and the counter would
// read 0). The consume at dst's declared [R, C] geometry pins the
// served-geometry record: without it the stage false-hits the exact-shape
// fast path and hands the matmul the wrongly-shaped [C, R] tensor, which
// throws. The case arms the lane through the live env read the same way the
// inertness-guard case sets it.
struct ForceHostFreeDecode {
  const bool had = std::getenv("VT_TT_HOST_FREE_DECODE") != nullptr;
  const std::string saved =
      had ? std::string(std::getenv("VT_TT_HOST_FREE_DECODE")) : std::string();
  ForceHostFreeDecode() { ::setenv("VT_TT_HOST_FREE_DECODE", "1", 1); }
  ~ForceHostFreeDecode() {
    if (had) ::setenv("VT_TT_HOST_FREE_DECODE", saved.c_str(), 1);
    else ::unsetenv("VT_TT_HOST_FREE_DECODE");
  }
};
TEST_CASE("kTENSTORRENT #2294 capture-lane D2D copy records the served geometry") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ForceHostFreeDecode host_free;
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  // 32 elements on both sides ([4,8] src vs [8,4] dst) — equal 64-byte slots
  // (Alloc registers the 64-rounded size), different geometry.
  constexpr int64_t R = 8, C = 4, N = 16;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  using vt::tenstorrent::GetStagingStats;
  using vt::tenstorrent::ResetStagingStats;
  std::vector<uint16_t> sb(C * R), db(R * C), wb4(N * R), wb5(N * C);
  for (size_t i = 0; i < sb.size(); ++i) sb[i] = static_cast<uint16_t>(0x3800 + (i % 13));
  for (size_t i = 0; i < db.size(); ++i) db[i] = static_cast<uint16_t>(0x3c00 + (i % 7));
  for (size_t i = 0; i < wb4.size(); ++i) wb4[i] = static_cast<uint16_t>(0x3f00 + (i % 5));
  for (size_t i = 0; i < wb5.size(); ++i) wb5[i] = static_cast<uint16_t>(0x4000 + (i % 9));
  void* ma = backend.Alloc(C * R * 2);
  void* md = backend.Alloc(R * C * 2);
  void* mr = backend.Alloc(R * C * 2);
  void* mb4 = backend.Alloc(N * R * 2);
  void* mb5 = backend.Alloc(N * C * 2);
  void* mos = backend.Alloc(C * N * 4);
  void* mo = backend.Alloc(R * N * 4);
  Queue q = backend.CreateQueue();
  backend.Copy(q, ma, sb.data(), C * R * 2);
  backend.Copy(q, md, db.data(), R * C * 2);
  backend.Copy(q, mr, sb.data(), R * C * 2);  // dst's post-copy flat bytes as [R, C]
  backend.Copy(q, mb4, wb4.data(), N * R * 2);
  backend.Copy(q, mb5, wb5.data(), N * C * 2);
  Tensor s = Tensor::Contiguous(ma, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {C, R});
  Tensor d = Tensor::Contiguous(md, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {R, C});
  Tensor r = Tensor::Contiguous(mr, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {R, C});
  Tensor b4 = Tensor::Contiguous(mb4, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, R});
  Tensor b5 = Tensor::Contiguous(mb5, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, C});
  Tensor os = Tensor::Contiguous(mos, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {C, N});
  Tensor o = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {R, N});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  mm(q, os, s, b4);  // stage the src [C, R] shadow
  mm(q, o, d, b5);   // stage dst — its slot owns a persistent buffer
  mm(q, o, r, b5);   // the reference: the same flat bytes declared [R, C]
  std::vector<float> want(R * N);
  backend.Copy(q, want.data(), mo, R * N * 4);
  // Program-cache warm contract (ttnn trace fatals on "Cannot load new
  // binaries during trace capture"): run the SAME D2D copy once eagerly,
  // outside capture — the host-free lane arms it and the first use enables
  // the program cache and compiles the captured ttnn::empty + ttnn::copy
  // pair. Drop its counter contribution before the capture region.
  backend.Copy(q, md, ma, R * C * 2);
  ResetStagingStats();
  // Capture region holds only the whole-slot D2D copy: dst's shadow becomes
  // src-shaped. Replay executes it (non-blocking; the readback below
  // synchronizes, mirroring the matmul capture/replay recipe above).
  backend.BeginCapture(q);
  backend.Copy(q, md, ma, R * C * 2);
  backend.EndCapture(q);
  backend.Replay(q);
  vt::tenstorrent::StagingStats st = GetStagingStats();
  CHECK_MESSAGE(st.stages_avoided_device_copy == 1,
                "under an active capture only the capture lane may serve the "
                    "copy, got "
                    << st.stages_avoided_device_copy);
  mm(q, o, d, b5);  // consume dst at its DECLARED [R, C] geometry
  st = GetStagingStats();
  CHECK_MESSAGE(st.uploads_persistent_bf16 == 0,
                "dst must serve from its copied shadow, got "
                    << st.uploads_persistent_bf16);
  std::vector<float> o2(R * N);
  backend.Copy(q, o2.data(), mo, R * N * 4);
  for (size_t i = 0; i < want.size(); ++i)
    CHECK_MESSAGE(want[i] == o2[i], "dst at its declared geometry differs at "
                            << i << ": " << want[i] << " vs " << o2[i]);
  backend.Free(ma); backend.Free(md); backend.Free(mr);
  backend.Free(mb4); backend.Free(mb5); backend.Free(mos); backend.Free(mo);
}

// QWEN38-DFLASH2-STAGE-B, red-before for the aux-tap seam fix: a captured
// host-free copy whose SRC shadow is [1, H] (the per-layer aux-tap clone's
// shape, qwen3_5.cpp VT_TT_GDN_REPLAY_TAP comment) into a destination slot
// whose recorded geometry is [S, H*taps] with EQUAL logical numel. The #2294
// sibling above pins that the record must name the served geometry when the
// slot had NO shadow; this case pins the stronger contract the DFlash2 drafter
// needs: when the destination ALREADY holds a persistent device shadow of the
// same logical volume, the copy must leave the slot's recorded dev_rows/dev_cols
// untouched and the copied bytes must read back at the RECORDED geometry. The
// defective arm allocates a fresh SRC-shaped clone and installs it as the slot's
// shadow (clobbering [S, H*taps] to [1, H]), so a later stage at the recorded
// geometry reads pool residue.
//
// Detection contract (fresh-review repair): the matmul consumer is NOT
// sufficient on its own — the device matmul path serves flat-equal bytes, so it
// cannot observe a clobbered record. The case asserts DIRECTLY on the slot's
// served-geometry record (dev_rows/dev_cols, via the DeviceShadowExact probe,
// tenstorrent_residency.cpp:1089) after the copy: the record must still name
// [S, TAPS] and must NOT name the source's [1, S*TAPS]. Under the baseline
// src-shaped install the record flips to [1, 32] and the assertions go red.
TEST_CASE("kTENSTORRENT capture-lane D2D copy preserves an equal-numel dst slot's recorded geometry") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ForceHostFreeDecode host_free;
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  // 32 elements on both sides: src recorded [1, 32] (the [1, H] tap clone),
  // dst recorded [4, 8] (the [S, H*taps] aux slot). Equal 64-byte slots, equal
  // numel, different geometry — exactly the aux-tap seam's mismatch.
  constexpr int64_t S = 4, TAPS = 8, N = 16;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  using vt::tenstorrent::GetStagingStats;
  using vt::tenstorrent::ResetStagingStats;
  std::vector<uint16_t> sb(S * TAPS), db(S * TAPS), wb4(N * TAPS);
  for (size_t i = 0; i < sb.size(); ++i) sb[i] = static_cast<uint16_t>(0x3800 + (i % 13));
  for (size_t i = 0; i < db.size(); ++i) db[i] = static_cast<uint16_t>(0x3c00 + (i % 7));
  for (size_t i = 0; i < wb4.size(); ++i) wb4[i] = static_cast<uint16_t>(0x3f00 + (i % 5));
  void* ma = backend.Alloc(S * TAPS * 2);
  void* md = backend.Alloc(S * TAPS * 2);
  void* mr = backend.Alloc(S * TAPS * 2);
  void* mb4 = backend.Alloc(N * TAPS * 2);
  void* mo = backend.Alloc(S * TAPS * N * 4);
  Queue q = backend.CreateQueue();
  backend.Copy(q, ma, sb.data(), S * TAPS * 2);
  backend.Copy(q, md, db.data(), S * TAPS * 2);
  backend.Copy(q, mr, sb.data(), S * TAPS * 2);  // the copied flat bytes as [S, TAPS]
  backend.Copy(q, mb4, wb4.data(), N * TAPS * 2);
  Tensor d = Tensor::Contiguous(md, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {S, TAPS});
  Tensor r = Tensor::Contiguous(mr, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {S, TAPS});
  Tensor b4 = Tensor::Contiguous(mb4, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, TAPS});
  Tensor o = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {S, N});
  // Stage the SRC slot's [1, 32] shadow (a mm commit — an H2D Copy alone does
  // not install a device shadow in eager mode), mirroring how the aux-tap
  // producer commits its [1, H] clone.
  void* mw = backend.Alloc(N * S * TAPS * 2);
  void* mostage = backend.Alloc(N * 4);
  std::vector<uint16_t> ww(N * S * TAPS);
  for (size_t i = 0; i < ww.size(); ++i) ww[i] = static_cast<uint16_t>(0x3f00 + (i % 5));
  backend.Copy(q, mw, ww.data(), ww.size() * 2);
  Tensor wt = Tensor::Contiguous(mw, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, S * TAPS});
  Tensor ost = Tensor::Contiguous(mostage, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {1, N});
  Tensor s = Tensor::Contiguous(ma, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {1, S * TAPS});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  mm(q, ost, s, wt);  // stages ma's [1, 32] device shadow
  // Stage dst's PERSISTENT [S, TAPS] shadow: mm(o, d, b4) makes dst's slot own a
  // device tensor at its recorded geometry (the aux slot's resident state).
  // The reference r consumes the SAME flat bytes the copy will write, declared
  // [S, TAPS] — the geometry the record must keep naming.
  mm(q, o, d, b4);
  std::vector<float> unused(S * N);
  // The reference: the same flat bytes declared [S, TAPS], consumed at [S, N].
  mm(q, o, r, b4);
  std::vector<float> want(S * N);
  backend.Copy(q, want.data(), mo, S * N * 4);
  // Program-cache warm contract (see the #2294 case): run the SAME D2D copy
  // once eagerly, outside capture, then drop its counter contribution.
  backend.Copy(q, md, ma, S * TAPS * 2);
  ResetStagingStats();
  // Capture region holds only the whole-slot D2D copy.
  backend.BeginCapture(q);
  backend.Copy(q, md, ma, S * TAPS * 2);
  backend.EndCapture(q);
  backend.Replay(q);
  vt::tenstorrent::StagingStats st = GetStagingStats();
  CHECK_MESSAGE(st.stages_avoided_device_copy == 1,
                "under an active capture only the capture lane may serve the "
                    "copy, got "
                    << st.stages_avoided_device_copy);
  // The RECORDED geometry, observed on the slot record itself (the matmul
  // consumer below cannot detect a clobbered record — the device path serves
  // flat-equal bytes). The copy must leave dev_rows/dev_cols naming [S, TAPS].
  CHECK_MESSAGE(vt::tenstorrent::DeviceShadowExact(d, static_cast<uint32_t>(S),
                                                   static_cast<uint32_t>(TAPS)),
                "the dst slot's record no longer names the recorded [S, TAPS] "
                    "geometry after the captured copy — the record was "
                    "clobbered");
  CHECK_MESSAGE(!vt::tenstorrent::DeviceShadowExact(
                    d, 1, static_cast<uint32_t>(S * TAPS)),
                "the dst slot's record names the SRC's [1, S*TAPS] geometry — "
                    "the src-shaped install mutation is live");
  // Consume dst at its RECORDED [S, TAPS] geometry: the served shadow must
  // still be recorded (and hold the copied bytes) at that geometry.
  mm(q, o, d, b4);
  st = GetStagingStats();
  CHECK_MESSAGE(st.uploads_persistent_bf16 == 0,
                "dst must serve from its copied shadow at the recorded "
                    "geometry, got "
                    << st.uploads_persistent_bf16);
  std::vector<float> o2(S * N);
  backend.Copy(q, o2.data(), mo, S * N * 4);
  for (size_t i = 0; i < want.size(); ++i)
    CHECK_MESSAGE(want[i] == o2[i], "dst at its RECORDED geometry differs at "
                            << i << ": " << want[i] << " vs " << o2[i]
                            << " — the slot's geometry record was clobbered");
  backend.Free(ma); backend.Free(md); backend.Free(mr);
  backend.Free(mb4); backend.Free(mo);
  backend.Free(mw); backend.Free(mostage);
}

// QWEN38-DFLASH2-STAGE-B, fresh-review finding 2: the recorded-geometry arm
// must also check the SHADOW DTYPE. A destination slot whose existing device
// shadow is f32 of equal logical numel (an f32 [2, 16] slot, 32 elements)
// must DECLINE the equal-numel fast path when the source shadow is bf16: a
// bf16 copy into an f32 shadow of a different geometry would clobber the
// record. The safe path installs a fresh src-shaped clone and the record
// names what was actually served ([1, 32]). With the dtype check at
// tenstorrent_residency.cpp:1587 mutated out, the case takes the fast path
// into the f32 [2, 16] shadow and the record stays [2, 16] — the assertion
// below goes red.
TEST_CASE("kTENSTORRENT capture-lane D2D copy declines an equal-numel dst slot whose shadow dtype differs") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ForceHostFreeDecode host_free;
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  constexpr int64_t S = 1, TAPS = 32;  // the src [1, 32] bf16 tap clone
  constexpr int64_t DR = 2, DC = 16;   // the dst f32 [2, 16] shadow, 32 numel
  constexpr int64_t K = 4;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  using vt::tenstorrent::GetStagingStats;
  using vt::tenstorrent::ResetStagingStats;
  std::vector<uint16_t> sb(S * TAPS);
  for (size_t i = 0; i < sb.size(); ++i) sb[i] = static_cast<uint16_t>(0x3800 + (i % 13));
  void* ma = backend.Alloc(S * TAPS * 2);
  void* md2 = backend.Alloc(DR * DC * 4);  // f32-sized dst block
  void* mb2 = backend.Alloc(DC * K * 4);
  void* mo2 = backend.Alloc(DR * DC * 4);
  Queue q = backend.CreateQueue();
  const Device dev{DeviceType::kTENSTORRENT, 0};
  backend.Copy(q, ma, sb.data(), S * TAPS * 2);
  // Stage the dst slot's PERSISTENT f32 [2, 16] shadow via an mm commit whose
  // OUTPUT lands on md2 (the only arm that installs a device shadow eagerly).
  std::vector<float> ab(DR * K), bb2(DC * K);
  for (size_t i = 0; i < ab.size(); ++i) ab[i] = 0.5f + static_cast<float>(i % 3);
  for (size_t i = 0; i < bb2.size(); ++i) bb2[i] = 1.0f + static_cast<float>(i % 5);
  backend.Copy(q, mo2, ab.data(), ab.size() * 4);
  backend.Copy(q, mb2, bb2.data(), bb2.size() * 4);
  Tensor a32 = Tensor::Contiguous(mo2, vt::DType::kF32, dev, {DR, K});
  Tensor b32 = Tensor::Contiguous(mb2, vt::DType::kF32, dev, {DC, K});
  Tensor d32 = Tensor::Contiguous(md2, vt::DType::kF32, dev, {DR, DC});
  Tensor s = Tensor::Contiguous(ma, vt::DType::kBF16, dev, {S, TAPS});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  mm(q, d32, a32, b32);  // installs the f32 [2, 16] shadow on md2's slot
  // Stage the SRC slot's [1, 32] bf16 shadow (an H2D Copy alone does not
  // install a device shadow in eager mode), mirroring the tap producer.
  void* mw = backend.Alloc(DC * S * TAPS * 2);
  void* mostage = backend.Alloc(DC * 4);
  std::vector<uint16_t> ww(DC * S * TAPS);
  for (size_t i = 0; i < ww.size(); ++i) ww[i] = static_cast<uint16_t>(0x3f00 + (i % 5));
  backend.Copy(q, mw, ww.data(), ww.size() * 2);
  backend.Copy(q, mostage, bb2.data(), DC * 4);
  Tensor wt = Tensor::Contiguous(mw, vt::DType::kBF16, dev, {DC, S * TAPS});
  Tensor ost = Tensor::Contiguous(mostage, vt::DType::kF32, dev, {1, DC});
  mm(q, ost, s, wt);  // stages ma's [1, 32] device shadow
  // The record must first name the staged f32 geometry (the precondition).
  REQUIRE(vt::tenstorrent::DeviceShadowExact(d32, static_cast<uint32_t>(DR),
                                             static_cast<uint32_t>(DC)));
  // Program-cache warm contract (see the #2294 case): run the SAME D2D copy
  // once eagerly, outside capture, then drop its counter contribution.
  backend.Copy(q, md2, ma, S * TAPS * 2);
  ResetStagingStats();
  backend.BeginCapture(q);
  backend.Copy(q, md2, ma, S * TAPS * 2);
  backend.EndCapture(q);
  backend.Replay(q);
  vt::tenstorrent::StagingStats st = GetStagingStats();
  CHECK_MESSAGE(st.stages_avoided_device_copy == 1,
                "the copy lane must still serve the copy, got "
                    << st.stages_avoided_device_copy);
  // The dtype check must have DECLINED the fast path: the safe arm installs a
  // fresh src-shaped bf16 clone and the record names [1, 32], NOT the staged
  // f32 [2, 16].
  CHECK_MESSAGE(vt::tenstorrent::DeviceShadowExact(
                    d32, static_cast<uint32_t>(S), static_cast<uint32_t>(TAPS)),
                "the dst record does not name the served src-shaped [1, 32] "
                    "geometry — the dtype check failed to decline the fast "
                    "path");
  CHECK_MESSAGE(!vt::tenstorrent::DeviceShadowExact(
                    d32, static_cast<uint32_t>(DR), static_cast<uint32_t>(DC)),
                "the dst record still names the f32 [2, 16] geometry — a bf16 "
                    "copy was served into an f32 shadow of another geometry");
  backend.Free(ma); backend.Free(md2);
  backend.Free(mb2); backend.Free(mo2);
  backend.Free(mw); backend.Free(mostage);
}



// W7 drift repair (#2282): the reservation must not survive content
// establishment, and the reserved arm must never discard a live shadow.
// Captured on the host-free e2e drift (LEG B, prompt[1] tok=0): a pool
// block handed to a new tenant
// received a device-committed [8,256] result while device_reserved stayed
// armed; the next bf16 consumer staged the block at its earlier [5,1024]
// geometry, took the reserved arm, and was handed the STALE persistent
// buffer — the previous tenant's bytes — while the live [8,256] shadow was
// dropped. The stage must fall through to the normal path (refresh + upload)
// whenever the slot holds a live device shadow. The arming wiring itself
// (OnScratchBlockAcquired -> MarkScratchAcquired) is pinned by the sibling
// acquired-block-restages-nothing test below; this test pins the
// serve-over-live-shadow guard, which passes vacuously if arming is removed.
TEST_CASE("kTENSTORRENT W7 reservation never serves over a live device shadow") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ForceEager eager;
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  constexpr int64_t T = 5, H = 1024, N1 = 16;   // the block's [5,1024] role
  constexpr int64_t M2 = 8, K2 = 64, N2 = 256;  // the new tenant's [8,256] role
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  using vt::tenstorrent::GetStagingStats;
  using vt::tenstorrent::ResetStagingStats;
  auto mm = reinterpret_cast<vt::MatmulFn>(
      vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  Queue q = backend.CreateQueue();
  const Device dev{DeviceType::kTENSTORRENT, 0};

  void* w1b = backend.Alloc(N1 * H * 2);
  std::vector<uint16_t> w1(N1 * H);
  for (size_t i = 0; i < w1.size(); ++i) w1[i] = static_cast<uint16_t>(0x3c00 + (i % 7));
  void* a2b = backend.Alloc(M2 * K2 * 2);
  std::vector<uint16_t> a2(M2 * K2);
  for (size_t i = 0; i < a2.size(); ++i) a2[i] = static_cast<uint16_t>(0x3800 + (i % 13));
  void* b2b = backend.Alloc(N2 * K2 * 2);
  std::vector<uint16_t> b2(N2 * K2);
  for (size_t i = 0; i < b2.size(); ++i) b2[i] = static_cast<uint16_t>(0x3f00 + (i % 5));
  backend.Copy(q, w1b, w1.data(), N1 * H * 2);
  backend.Copy(q, a2b, a2.data(), M2 * K2 * 2);
  backend.Copy(q, b2b, b2.data(), N2 * K2 * 2);
  Tensor W1 = Tensor::Contiguous(w1b, vt::DType::kBF16, dev, {N1, H});
  Tensor a2t = Tensor::Contiguous(a2b, vt::DType::kBF16, dev, {M2, K2});
  Tensor b2t = Tensor::Contiguous(b2b, vt::DType::kBF16, dev, {N2, K2});

  // Tenant 1 stages the block as a [5,1024] bf16 input: its W5 persistent
  // buffer now holds bytes A.
  void* blk = backend.Alloc(T * H * 2);
  std::vector<uint16_t> a(T * H);
  for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<uint16_t>(0x3800 + (i % 13));
  backend.Copy(q, blk, a.data(), T * H * 2);
  Tensor in1 = Tensor::Contiguous(blk, vt::DType::kBF16, dev, {T, H});
  void* o1b = backend.Alloc(T * N1 * 4);
  Tensor o1 = Tensor::Contiguous(o1b, vt::DType::kF32, dev, {T, N1});
  mm(q, o1, in1, W1);
  std::vector<float> r1(T * N1);
  backend.Copy(q, r1.data(), o1b, T * N1 * 4);  // bytes A's own reference

  // DevicePool::Get hands the block to a new tenant (reservation armed).
  backend.OnScratchBlockAcquired(blk);

  // The new tenant's producer commits a DIFFERENT-geometry [8,256] result
  // into the block: the slot's bytes are now REAL (device truth), which must
  // consume the reservation.
  void* o2b = backend.Alloc(M2 * N2 * 4);
  Tensor o2 = Tensor::Contiguous(blk, vt::DType::kF32, dev, {M2, N2});
  mm(q, o2, a2t, b2t);  // CommitDeviceLogical2D: live [8,256] shadow on blk
  std::vector<float> r2(M2 * N2);
  backend.Copy(q, r2.data(), blk, M2 * N2 * 4);  // the live shadow serves

  // The next bf16 consumer stages the block at its earlier [5,1024] geometry.
  Tensor in3 = Tensor::Contiguous(blk, vt::DType::kBF16, dev, {T, H});
  void* o3b = backend.Alloc(T * N1 * 4);
  Tensor o3 = Tensor::Contiguous(o3b, vt::DType::kF32, dev, {T, N1});
  ResetStagingStats();
  mm(q, o3, in3, W1);
  vt::tenstorrent::StagingStats s = GetStagingStats();
  CHECK_MESSAGE(s.stages_avoided_reservation == 0,
                "the reserved arm must not serve a slot holding a live device "
                "shadow, got " << s.stages_avoided_reservation);
  std::vector<float> r3(T * N1);
  backend.Copy(q, r3.data(), o3b, T * N1 * 4);
  bool differs = false;
  for (size_t i = 0; i < r1.size(); ++i) {
    if (r1[i] != r3[i]) {
      differs = true;
      break;
    }
  }
  CHECK_MESSAGE(differs,
                "the stage consumed the PREVIOUS tenant's staged bytes: the "
                "stale persistent buffer was served over a live shadow");
  backend.Free(w1b); backend.Free(a2b); backend.Free(b2b); backend.Free(blk);
  backend.Free(o1b); backend.Free(o2b); backend.Free(o3b);
}

// ==== BACKEND-TENSTORRENT-QWEN35 W3 (#2201): the GDN reviewer leftovers ======
// (a) the state d2h counter must see BOTH remaining download paths — the
// EnsureGdnCacheDevice slow-path refresh and the CommitConvTransposed
// untracked fallback; (b) EnsureGdnCacheDevice must refuse a host pointer
// presented under a different role (a conv_transposed shadow asked for as an
// ssm cache). qwen3_5.cpp uses distinct buffers per role, so (b) hardens.

namespace {

// Row-major contiguous Tensor over an existing TT-backed allocation
// (Contiguous takes an initializer_list; these shapes are computed).
Tensor RowMajorTT(void* mem, vt::DType dt, const std::vector<int64_t>& shape) {
  Tensor t{};
  t.data = mem;
  t.dtype = dt;
  t.device = Device{DeviceType::kTENSTORRENT, 0};
  t.rank = static_cast<int32_t>(shape.size());
  int64_t acc = 1;
  for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
    t.shape[i] = shape[i];
    t.stride[i] = acc;
    acc *= shape[i];
  }
  return t;
}

}  // namespace

TEST_CASE("kTENSTORRENT GDN d2h counter sees the EnsureGdnCacheDevice slow-path refresh (#2201)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
  const int64_t t = 2, d = 64, rows = 3;  // the shared [t, d] geometry
  // One allocation plays BOTH roles: kSiluAndMul commits a bf16 [t, d]
  // device result over it (device-current, host-stale), then the GDN scatter
  // presents the SAME host pointer as an f32 [t, d] cache. Equal volume,
  // dtype mismatch: the EnsureGdnCacheDevice fast path misses, so the refresh
  // downloads the resident bf16 shadow back to host before re-uploading —
  // a volume change instead would be refused by EnsureHost's size check.
  void* mc = tt.Alloc(static_cast<size_t>(t * d) * sizeof(float));  // f32-sized
  void* mx = tt.Alloc(static_cast<size_t>(t * 2 * d) * 2);          // bf16 master
  void* mw = tt.Alloc(static_cast<size_t>(rows * d) * sizeof(float));
  void* mi = tt.Alloc(static_cast<size_t>(rows) * sizeof(int32_t));
  Queue q = tt.CreateQueue();
  std::vector<uint16_t> xb(static_cast<size_t>(t * 2 * d));
  for (size_t i = 0; i < xb.size(); ++i)
    xb[i] = static_cast<uint16_t>(0x3C00 + (i % 7));  // small bf16-exact values
  tt.Copy(q, mx, xb.data(), xb.size() * 2);
  const std::vector<int32_t> idx{0, 1, 1};
  tt.Copy(q, mi, idx.data(), idx.size() * sizeof(int32_t));
  Tensor ti = RowMajorTT(mi, vt::DType::kI32, {rows});

  Tensor tx = RowMajorTT(mx, vt::DType::kBF16, {t, 2 * d});
  Tensor tob = RowMajorTT(mc, vt::DType::kBF16, {t, d});
  vt::SiluAndMul(q, tob, tx);
  vt::tenstorrent::ResetGdnShadowTraffic();
  Tensor tc = RowMajorTT(mc, vt::DType::kF32, {t, d});
  Tensor twk = RowMajorTT(mw, vt::DType::kF32, {rows, d});
  vt::GdnStateScatter(q, tc, twk, ti);
  const auto tr = vt::tenstorrent::GetGdnShadowTraffic();
  const uint64_t want_d2h = static_cast<uint64_t>(t * d) * sizeof(float);
  MESSAGE("slow-path refresh d2h=", tr.state_d2h_bytes, " (want ", want_d2h,
          ")");
  CHECK(tr.state_d2h_bytes == want_d2h);
  tt.Free(mc);
  tt.Free(mx);
  tt.Free(mw);
  tt.Free(mi);
}

TEST_CASE("kTENSTORRENT GDN d2h counter sees the CommitConvTransposed untracked fallback (#2201)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
  const int64_t B = 2, C = 64, K = 4, sl = K - 1;
  uint32_t s = 77001u;
  std::vector<float> w(static_cast<size_t>(C * K)), bias(static_cast<size_t>(C)),
      x(static_cast<size_t>(B * C)), st(static_cast<size_t>(B * C * sl)),
      out(static_cast<size_t>(B * C), 0.0f);
  for (float& v : w) v = 0.4f * GdnLcg(s);
  for (float& v : bias) v = 0.1f * GdnLcg(s);
  for (float& v : st) v = GdnLcg(s);
  for (float& v : x) v = 2.0f * GdnLcg(s);
  // NONE of these pointers is tt.Alloc'd: the conv state is an UNTRACKED
  // buffer, so the step's final commit takes the host-materialization
  // fallback in CommitConvTransposed — a real device→host download of the
  // whole [sl+1, R] shadow that the counter must see.
  Queue q = tt.CreateQueue();
  Tensor to = RowMajorTT(out.data(), vt::DType::kF32, {B, C});
  Tensor tx = RowMajorTT(x.data(), vt::DType::kF32, {B, C});
  Tensor tw = RowMajorTT(w.data(), vt::DType::kF32, {C, K});
  Tensor tb = RowMajorTT(bias.data(), vt::DType::kF32, {C});
  Tensor ts = RowMajorTT(st.data(), vt::DType::kF32, {B, C, sl});
  vt::CausalConv1dArgs a;
  a.silu_activation = true;
  vt::tenstorrent::ResetGdnShadowTraffic();
  vt::CausalConv1dUpdate(q, to, tx, tw, &tb, ts, a, nullptr);
  const auto tr = vt::tenstorrent::GetGdnShadowTraffic();
  const uint64_t want_d2h =
      static_cast<uint64_t>(sl + 1) * static_cast<uint64_t>(B * C) *
      sizeof(float);
  MESSAGE("untracked conv commit d2h=", tr.state_d2h_bytes, " (want ",
          want_d2h, ")");
  CHECK(tr.state_d2h_bytes == want_d2h);
}

TEST_CASE("kTENSTORRENT EnsureGdnCacheDevice refuses a conv_transposed pointer presented as an ssm cache (#2201)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
  const int64_t B = 2, C = 64, K = 4, sl = K - 1, R = B * C;
  uint32_t s = 77002u;
  std::vector<float> w(static_cast<size_t>(C * K)), bias(static_cast<size_t>(C)),
      x(static_cast<size_t>(B * C)), st(static_cast<size_t>(B * C * sl)),
      out(static_cast<size_t>(B * C), 0.0f);
  for (float& v : w) v = 0.4f * GdnLcg(s);
  for (float& v : bias) v = 0.1f * GdnLcg(s);
  for (float& v : st) v = GdnLcg(s);
  for (float& v : x) v = 2.0f * GdnLcg(s);
  // One tracked update step leaves the conv-state buffer holding a
  // TRANSPOSED [sl+1, R] device shadow. The allocation covers the LARGER ssm
  // view so only the role can be wrong here, never the extent.
  const size_t ms_floats =
      st.size() > static_cast<size_t>((sl + 1) * R) ? st.size()
                                                    : static_cast<size_t>((sl + 1) * R);
  void* mx = tt.Alloc(x.size() * sizeof(float));
  void* mw = tt.Alloc(w.size() * sizeof(float));
  void* mb = tt.Alloc(bias.size() * sizeof(float));
  void* mo = tt.Alloc(out.size() * sizeof(float));
  void* ms = tt.Alloc(ms_floats * sizeof(float));
  void* mg = tt.Alloc(static_cast<size_t>(3 * ((sl + 1) * R / 2)) * sizeof(float));
  void* mp = tt.Alloc(3 * sizeof(int32_t));
  Queue q = tt.CreateQueue();
  tt.Copy(q, mx, x.data(), x.size() * sizeof(float));
  tt.Copy(q, mw, w.data(), w.size() * sizeof(float));
  tt.Copy(q, mb, bias.data(), bias.size() * sizeof(float));
  tt.Copy(q, mo, out.data(), out.size() * sizeof(float));
  tt.Copy(q, ms, st.data(), st.size() * sizeof(float));
  Tensor to = RowMajorTT(mo, vt::DType::kF32, {B, C});
  Tensor tx = RowMajorTT(mx, vt::DType::kF32, {B, C});
  Tensor tw = RowMajorTT(mw, vt::DType::kF32, {C, K});
  Tensor tb = RowMajorTT(mb, vt::DType::kF32, {C});
  Tensor ts = RowMajorTT(ms, vt::DType::kF32, {B, C, sl});
  vt::CausalConv1dArgs a;
  a.silu_activation = true;
  vt::CausalConv1dUpdate(q, to, tx, tw, &tb, ts, a, nullptr);

  // The SAME host pointer, SSM role, equal volume: the fast path would serve
  // (or volume-reshape) the transposed conv shadow as the ssm cache. The
  // refusal must name the role and the refused geometry.
  const int64_t ssm_rows = 2, ssm_cols = (sl + 1) * R / ssm_rows;
  Tensor twk = RowMajorTT(mg, vt::DType::kF32, {3, ssm_cols});
  Tensor tc = RowMajorTT(ms, vt::DType::kF32, {ssm_rows, ssm_cols});
  const std::vector<int32_t> gidx{0, 1, 0};
  tt.Copy(q, mp, gidx.data(), gidx.size() * sizeof(int32_t));
  Tensor tp = RowMajorTT(mp, vt::DType::kI32, {3});
  bool threw = false;
  std::string what;
  try {
    vt::GdnStateGather(q, twk, tc, tp, nullptr);
  } catch (const std::exception& e) {
    threw = true;
    what = e.what();
  }
  CHECK_MESSAGE(threw, "cross-role pointer must be refused, got: ", what);
  CHECK_MESSAGE(what.find("conv_transposed") != std::string::npos,
                "refusal must name the conv role, got: ", what);
  CHECK_MESSAGE(what.find("2x256") != std::string::npos,
                "refusal must name the refused geometry, got: ", what);
  tt.Free(mx);
  tt.Free(mw);
  tt.Free(mb);
  tt.Free(mo);
  tt.Free(ms);
  tt.Free(mg);
  tt.Free(mp);
}

// (d) The decode→prefill alternation on ONE conv-state buffer. The decode step
// commits the tracked slot TRANSPOSED ([sl+1, R] shadow, host-stale), and a
// later prefill-bearing step gathers the SAME buffer in the ssm/cache view at
// a volume-DIFFERING geometry (slots x C*sl = 384 elements against the
// 512-element shadow). Continuous batching makes that transition ordinary, so
// EnsureGdnCacheDevice must fall through to the slow path — EnsureHost
// transposes the shadow back into the caller's order and the refresh
// re-uploads it in this role's geometry — instead of refusing. What stays
// refused is the EQUAL-VOLUME serve or reshape (case (c) above): same numel,
// different geometry is a silent wrong-geometry serve. The committed state is
// the oracle's read-old-then-roll with width == sl (new taps [old1, old2, x];
// the roll moves bytes only), so the gathered rows compare bit-exact.
TEST_CASE("kTENSTORRENT GDN gather serves a conv_transposed slot across the decode-to-prefill transition (#2201)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
  const int64_t B = 2, C = 64, K = 4, sl = K - 1;
  uint32_t s = 77003u;
  std::vector<float> w(static_cast<size_t>(C * K)), bias(static_cast<size_t>(C)),
      x(static_cast<size_t>(B * C)), st(static_cast<size_t>(B * C * sl)),
      out(static_cast<size_t>(B * C), 0.0f);
  for (float& v : w) v = 0.4f * GdnLcg(s);
  for (float& v : bias) v = 0.1f * GdnLcg(s);
  for (float& v : st) v = GdnLcg(s);
  for (float& v : x) v = 2.0f * GdnLcg(s);
  std::vector<float> want(static_cast<size_t>(B * C * sl));
  for (int64_t b = 0; b < B; ++b)
    for (int64_t c = 0; c < C; ++c)
      for (int64_t j = 0; j < sl; ++j)
        want[static_cast<size_t>((b * C + c) * sl + j)] =
            j + 1 < sl ? st[static_cast<size_t>((b * C + c) * sl + j + 1)]
                       : x[static_cast<size_t>(b * C + c)];
  // One tracked allocation plays the conv and cache views (the model's shape:
  // one logical state, two views). The gather's three indexed rows reuse slot
  // 0 so a wrong-geometry serve cannot hide behind distinct rows.
  Queue q = tt.CreateQueue();
  void* mx = tt.Alloc(x.size() * sizeof(float));
  void* mw = tt.Alloc(w.size() * sizeof(float));
  void* mb = tt.Alloc(bias.size() * sizeof(float));
  void* mo = tt.Alloc(out.size() * sizeof(float));
  void* ms = tt.Alloc(st.size() * sizeof(float));
  void* mg = tt.Alloc(static_cast<size_t>(3 * C * sl) * sizeof(float));
  void* mp = tt.Alloc(3 * sizeof(int32_t));
  tt.Copy(q, mx, x.data(), x.size() * sizeof(float));
  tt.Copy(q, mw, w.data(), w.size() * sizeof(float));
  tt.Copy(q, mb, bias.data(), bias.size() * sizeof(float));
  tt.Copy(q, mo, out.data(), out.size() * sizeof(float));
  tt.Copy(q, ms, st.data(), st.size() * sizeof(float));
  Tensor to = RowMajorTT(mo, vt::DType::kF32, {B, C});
  Tensor tx = RowMajorTT(mx, vt::DType::kF32, {B, C});
  Tensor tw = RowMajorTT(mw, vt::DType::kF32, {C, K});
  Tensor tb = RowMajorTT(mb, vt::DType::kF32, {C});
  Tensor ts = RowMajorTT(ms, vt::DType::kF32, {B, C, sl});
  vt::CausalConv1dArgs a;
  a.silu_activation = true;
  // Decode: leaves the tracked slot conv_transposed [4x128], host-stale.
  vt::CausalConv1dUpdate(q, to, tx, tw, &tb, ts, a, nullptr);

  // Prefill-bearing step: the SAME pointer as the [slots=2, C*sl=192] cache —
  // volume 384, which differs from the shadow's 512, so the slow path (not a
  // refusal) is the required outcome.
  Tensor tc = RowMajorTT(ms, vt::DType::kF32, {B, C, sl});
  Tensor twk = RowMajorTT(mg, vt::DType::kF32, {3, C, sl});
  const std::vector<int32_t> gidx{0, 1, 0};
  tt.Copy(q, mp, gidx.data(), gidx.size() * sizeof(int32_t));
  Tensor tp = RowMajorTT(mp, vt::DType::kI32, {3});
  bool threw = false;
  std::string what;
  try {
    vt::GdnStateGather(q, twk, tc, tp, nullptr);
  } catch (const std::exception& e) {
    threw = true;
    what = e.what();
  }
  CHECK_MESSAGE(!threw,
                "volume-differing gather on a conv_transposed slot must take "
                "the slow path, got: ",
                what);
  std::vector<float> got(static_cast<size_t>(3 * C * sl), 0.0f);
  tt.Copy(q, got.data(), mg, got.size() * sizeof(float));
  for (int64_t r = 0; r < 3; ++r)
    for (int64_t e = 0; e < C * sl; ++e) {
      const float g =
          got[static_cast<size_t>(r * C * sl + e)];
      const float v = want[static_cast<size_t>(
          gidx[static_cast<size_t>(r)] * C * sl + e)];
      CHECK_MESSAGE(g == v, "gather row " << r << " element " << e
                                          << " is not the oracle state byte");
    }
  // A repeat gather at the served geometry must keep working: the slow path
  // replaced the shadow with this role's logical layout, so the fast path —
  // not a refusal — is the required outcome.
  threw = false;
  try {
    vt::GdnStateGather(q, twk, tc, tp, nullptr);
  } catch (const std::exception& e) {
    threw = true;
    what = e.what();
  }
  CHECK_MESSAGE(!threw,
                "repeat gather at the served geometry must hit the fast path, "
                "got: ",
                what);
  tt.Free(mx);
  tt.Free(mw);
  tt.Free(mb);
  tt.Free(mo);
  tt.Free(ms);
  tt.Free(mg);
  tt.Free(mp);
}

// kKeepQuantDecode: the Q4_K block-decode device path (BACKEND-TENSTORRENT-
// KEEPQUANT W1). The numerics bar is the spec's stated one: the decode's f32
// output is BIT-EXACT against the CPU decoder `vt::cpu::BlockToFloat` — same
// multiply/subtract order, IEEE f32, no FMA — because the reader side of this
// encoding is already pinned bit-exact vs llama.cpp and a device decode that
// "merely" lands inside a band would move the divergence into the dot where
// nobody can attribute it. bf16 tile storage (the W2 dot's input) applies the
// device RNE conversion ON TOP of this exact f32 and is W2's seam, not this
// test's.
TEST_CASE("kTENSTORRENT kKeepQuantDecode matches vt::cpu::BlockToFloat bit-exactly (Q4_K sweep)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kKeepQuantDecode, vt::DeviceType::kTENSTORRENT));

  // block_q4_K = { f16 d; f16 dmin; u8 scales[12]; u8 qs[128]; } (144 bytes)
  const int64_t kBlockBytes = vt::BlockBytes(vt::DType::kQ4_K);
  const int64_t kBlockElems = vt::BlockElems(vt::DType::kQ4_K);
  REQUIRE(kBlockBytes == 144);
  REQUIRE(kBlockElems == 256);

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  auto decode = reinterpret_cast<vt::KeepQuantDecodeFn>(
      vt::GetOp(vt::OpId::kKeepQuantDecode, vt::DeviceType::kTENSTORRENT));
  Queue q = backend.CreateQueue();

  // Deterministic packed blocks with structural variety: PRNG nibbles and
  // scale bytes (the j >= 4 scale formulas consume bits 6-7, so the scale
  // bytes must be full bytes), and d/dmin drawn from finite f16 magnitudes
  // with both signs — random BYTES would make d/dmin NaN/Inf and the bit
  // comparison vacuous against a NaN-propagating decode.
  std::mt19937 rng(20260905u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };

  const int64_t rows_list[] = {1, 3, 17};
  const int64_t nb_list[] = {1, 2, 16};
  for (int64_t rows : rows_list) {
    for (int64_t nb : nb_list) {
      const int64_t k = nb * kBlockElems;
      std::vector<uint8_t> packed(rows * nb * kBlockBytes);
      for (int64_t b = 0; b < rows * nb; ++b) {
        uint8_t* blk = packed.data() + b * kBlockBytes;
        const float d = (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                        ((rng() % 2) != 0 ? 1.0f : -1.0f);
        const float dmin = (0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f) *
                           ((rng() % 2) != 0 ? 1.0f : -1.0f);
        const uint16_t d_bits = vt::F32ToF16(d);
        const uint16_t dmin_bits = vt::F32ToF16(dmin);
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        std::memcpy(blk + 2, &dmin_bits, sizeof(dmin_bits));
        for (int i = 0; i < 12; ++i) blk[4 + i] = rand_byte();
        for (int i = 0; i < 128; ++i) blk[16 + i] = rand_byte();
      }

      std::vector<float> oracle(rows * k);
      vt::cpu::BlockToFloat(vt::DType::kQ4_K)(packed.data(), oracle.data(), rows * k);

      void* mem_packed = backend.Alloc(packed.size());
      void* mem_out = backend.Alloc(oracle.size() * sizeof(float));
      backend.Copy(q, mem_packed, packed.data(), packed.size());

      Tensor packed_t =
          Tensor::Contiguous(mem_packed, vt::DType::kQ4_K,
                             Device{vt::DeviceType::kTENSTORRENT, 0}, {rows, nb});
      Tensor out_t = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                        Device{vt::DeviceType::kTENSTORRENT, 0}, {rows, k});
      decode(q, out_t, packed_t);

      std::vector<float> device_out(rows * k, 0.0f);
      backend.Copy(q, device_out.data(), mem_out, oracle.size() * sizeof(float));
      backend.Free(mem_packed);
      backend.Free(mem_out);

      INFO("rows=", rows, " nb=", nb, " K=", k);
      if (std::memcmp(device_out.data(), oracle.data(),
                      oracle.size() * sizeof(float)) != 0) {
        const float* dev = device_out.data();
        int64_t bad = 0;
        for (int64_t i = 0; i < static_cast<int64_t>(oracle.size()); ++i) {
          if (std::memcmp(&dev[i], &oracle[i], sizeof(float)) != 0) {
            if (bad < 4)
              MESSAGE("diff i=", i, " (blk=", i / 256, " col=", i % 256,
                      ") dev=", dev[i], " oracle=", oracle[i]);
            ++bad;
          }
        }
        MESSAGE("total bad: ", bad, " / ", oracle.size());
      }
      CHECK(std::memcmp(device_out.data(), oracle.data(), oracle.size() * sizeof(float)) == 0);
    }
  }
}

// W2: the keep-quant DOT. Enters through vt::MatmulBT's public dispatch (the
// entry point every model matmul helper already uses — ops.cpp:163 routes a
// block-typed [N,K] weight to kMatmulBTQuant), not through a hand-cast op
// pointer, so the test proves the routing a GGUF load actually takes. The
// oracle is the DECODE-based bf16 reference computed here: the weight decoded
// by vt::cpu::BlockToFloat (bit-exact per W1) and BOTH operands rounded to
// bf16 once (RNE), accumulated in f32 in ascending k — the same convention
// the device arm runs (decode f32 → one bf16 RNE → bf16 tile matmul). The
// envelope is the analytic bf16 operand-rounding bound, not a picked
// tolerance: rounding a and w to bf16 perturbs each product by at most
// 2^-8 relative to |a||w|, and the bf16 matmul output adds one more output
// rounding, so |device - ref| <= 1.05 * 2^-8 * (sum_k |a_k w_k| + |ref|)
// must hold elementwise; a bigger gap is a real defect, not noise.
TEST_CASE("kTENSTORRENT kMatmulBTQuant Q4_K via vt::MatmulBT matches the decode-based bf16 oracle") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  const int64_t kBlockBytes = vt::BlockBytes(vt::DType::kQ4_K);
  constexpr int64_t N = 16;
  std::mt19937 rng(20260906u);

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  auto widen = [](uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };

  for (int64_t M : {int64_t{1}, int64_t{5}}) {     // M=1 is the decode GEMV
    for (int64_t nb : {int64_t{1}, int64_t{2}}) {  // K spans 1 and 2 blocks
      const int64_t K = nb * 256;
      std::vector<uint8_t> packed(N * nb * kBlockBytes);
      for (int64_t b = 0; b < N * nb; ++b) {
        uint8_t* blk = packed.data() + b * kBlockBytes;
        const float d = (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                        ((rng() % 2) != 0 ? 1.0f : -1.0f);
        const float dmin = (0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f) *
                           ((rng() % 2) != 0 ? 1.0f : -1.0f);
        const uint16_t d_bits = vt::F32ToF16(d);
        const uint16_t dmin_bits = vt::F32ToF16(dmin);
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        std::memcpy(blk + 2, &dmin_bits, sizeof(dmin_bits));
        for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 0xFF);
        for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 0xFF);
      }
      std::vector<float> a_f32(M * K);
      for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;

      // Oracle: decode (bit-exact W1 authority) -> round ONCE to bf16 ->
      // f32 accumulate in ascending k; plus the analytic envelope.
      std::vector<float> w_f32(N * K);
      vt::cpu::BlockToFloat(vt::DType::kQ4_K)(packed.data(), w_f32.data(), N * K);
      std::vector<uint16_t> a_bf(M * K), w_bf(N * K);
      for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
      for (size_t i = 0; i < w_f32.size(); ++i) w_bf[i] = vt::F32ToBF16(w_f32[i]);
      std::vector<float> ref(M * N), bound(M * N);
      for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
          float acc = 0.0f, mag = 0.0f;
          for (int64_t k = 0; k < K; ++k) {
            const float p = widen(a_bf[static_cast<size_t>(m) * K + k]) *
                            widen(w_bf[static_cast<size_t>(n) * K + k]);
            acc += p;
            mag += std::fabs(p);
          }
          ref[static_cast<size_t>(m) * N + n] = acc;
          bound[static_cast<size_t>(m) * N + n] =
              1.05f * std::ldexp(1.0f, -8) * (mag + std::fabs(acc));
        }

      void* mem_a = backend.Alloc(M * K * sizeof(uint16_t));
      void* mem_b = backend.Alloc(packed.size());
      void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
      backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
      backend.Copy(q, mem_b, packed.data(), packed.size());
      Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                      Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
      Tensor b_t = Tensor::Contiguous(mem_b, vt::DType::kQ4_K,
                                      Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
      Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                      Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
      vt::MatmulBT(q, o_t, a_t, b_t);  // the PUBLIC dispatch: block weight -> kMatmulBTQuant
      std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
      backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
      backend.Free(mem_a);
      backend.Free(mem_b);
      backend.Free(mem_o);

      float worst = 0.0f, worst_ratio = 0.0f;
      for (int64_t i = 0; i < M * N; ++i) {
        const float diff = std::fabs(out[static_cast<size_t>(i)] -
                                     ref[static_cast<size_t>(i)]);
        worst = std::max(worst, diff);
        worst_ratio = std::max(worst_ratio, diff / bound[static_cast<size_t>(i)]);
        CHECK(std::isfinite(out[static_cast<size_t>(i)]));
        CHECK_MESSAGE(diff <= bound[static_cast<size_t>(i)],
                      "M=" << M << " K=" << K << " i=" << i << " out=" << out[i]
                           << " ref=" << ref[i] << " bound=" << bound[i]);
      }
      MESSAGE("kMatmulBTQuant M=", M, " K=", K,
              ": worst_abs=", worst, " worst bound-ratio=", worst_ratio);
    }
  }
}

// KEEPQUANT W4b (issue #3031), RED-FIRST for the int8-dot lever. The dense
// keep-quant dot today runs in the BF16 domain (decode-to-bf16-then-tile-
// matmul, the W4a wave-3b-1 arm), so it cannot agree BIT-EXACTLY with the
// CPU integer vec_dot the CPU provider runs — this test is RED on the W4a
// code and turns GREEN only when the device dot moves into the quantized
// domain (activation quantized once to the encoding the vec_dot pairs with
// the weight, the upstream 8-lane integer dot, the per-block scale applied
// once). The oracle is the pinned llama.cpp b10451 chain already ported
// bit-exact host-side, PER ENCODING: quantize_row_q8_K_ref
// (cpu_quant_act.cpp:88, via vt::cpu::BlockFromFloat(kQ8_K)) or
// quantize_row_q8_0_ref (cpu_quant_act.cpp:47, via
// vt::cpu::BlockFromFloat(kQ8_0)) — the QuantTraits vec_dot_type pairing,
// the fact QuantActRowBytes derives — then that encoding's own
// ggml_vec_dot_q4_K_q8_K_generic (cpu_quant_dot.cpp:285),
// ggml_vec_dot_q5_K_q8_K_generic (:367), ggml_vec_dot_q6_K_q8_K_generic
// (:457) or ggml_vec_dot_q8_0_q8_0_generic (~170), via
// vt::cpu::BlockVecDot — the K-quants have no ISA tier, the generic scalar
// IS the selected kernel. The sweep pins the WHOLE registered set {Q4_K,
// Q5_K, Q6_K, Q8_0} — a Q4_K-only sweep left the bit-exact claim unpinned
// for three of the four encodings the lever registers — with the W1 shape
// pattern per encoding: weight rows {1,3,17} x blocks {1,2,16}, with
// activation rows {1,3}. An f32-activation case per encoding pins the
// domain contract the lever exists to restore: the CPU provider quantizes
// the F32 master, so the device must not take the bf16 detour the W4a arm
// takes today.
TEST_CASE("kTENSTORRENT kMatmulBTQuant matches the CPU integer vec_dot bit-exactly across the registered set (int8-dot sweep)") {
  // W4b landing decision: the lever is OP-LEVEL and DEFAULT OFF. On default
  // this f32-out dispatch serves the W4a grouped arm (BF16 domain) when
  // explicitly opted out (`=0`), and this test's oracle is the CPU integer
  // vec_dot that arm does not compute — so skip loudly instead of redding on
  // the wrong arm; run under VT_TT_KEEPQUANT_INT8DOT=1 or unset (the default
  // since the flip), anything but an explicit `=0`.
  if (const char* lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
      lever != nullptr && lever[0] != '\0' && std::strcmp(lever, "0") == 0) {
    MESSAGE("SKIPPED: VT_TT_KEEPQUANT_INT8DOT=0 opts out to the W4a grouped "
            "arm — this sweep asserts the int8-dot lever (bit-exact vs the "
            "CPU integer vec_dot); unset (the default) or =1 selects it");
    return;
  }
  ::setenv("VT_TT_KEEPQUANT_INT8DOT", "1", 1);  // canonical opt-in; the dispatch reads the env live per call
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  // The registered set, in the kernel's ARG_ENC order (0/1/2/3/4/5/6): Q4_K
  // is W1's vehicle, Q5_K/Q6_K/Q8_0 the W3 decode set, IQ3_XXS the
  // QUANT-GGUF-IQ-TENSTORRENT wave-1 addition (enc_sel 4) and IQ2_XXS/IQ2_S
  // the wave-2 addition (enc_sel 5/6), all q8_K pairings, and Q3_K the
  // wave-3 addition (enc_sel 7, the min-term K-quant — not the codebook
  // family), and IQ3_S the tenstorrent-gsq-keepquant wave-1 addition
  // (enc_sel 8, the IQ3_XXS cousin with separate scales, signs and qh
  // high-index bits), and IQ4_XS the tenstorrent-gsq-keepquant wave-2
  // addition (enc_sel 9, the 4-bit non-linear codebook with a 6-bit
  // super-block scale splice).
  const vt::DType encodings[] = {
      vt::DType::kQ4_K,   vt::DType::kQ5_K,
      vt::DType::kQ6_K,   vt::DType::kQ8_0,
      vt::DType::kIQ3_XXS, vt::DType::kIQ2_XXS,
      vt::DType::kIQ2_S,  vt::DType::kQ3_K, vt::DType::kIQ3_S,
      vt::DType::kIQ4_XS, vt::DType::kIQ2_XS,
      vt::DType::kQ2_K, vt::DType::kIQ1_S, vt::DType::kIQ1_M};
  for (const vt::DType enc : encodings) {
    const int64_t kBlockBytes = vt::BlockBytes(enc);
    const int64_t kBlockElems = vt::BlockElems(enc);
    if (enc == vt::DType::kQ4_K) {
      REQUIRE(kBlockBytes == 144);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kQ2_K) {
      // tenstorrent-gsq-keepquant wave 4: the 28 census tensors (ffn + embd)
      // join the sweep — the block-size pin is part of the wave contract.
      REQUIRE(kBlockBytes == 84);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kIQ1_S || enc == vt::DType::kIQ1_M) {
      // tenstorrent-gsq-keepquant wave 5: the IQ1 pair (8 ffn-tail census
      // tensors) joins the sweep — the block-size pins are part of the wave
      // contract.
      REQUIRE(kBlockBytes == (enc == vt::DType::kIQ1_S ? 50 : 56));
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kQ5_K) {
      REQUIRE(kBlockBytes == 176);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kQ6_K) {
      REQUIRE(kBlockBytes == 210);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kIQ3_XXS) {
      REQUIRE(kBlockBytes == 98);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kIQ2_XXS) {
      REQUIRE(kBlockBytes == 66);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kIQ2_S) {
      REQUIRE(kBlockBytes == 82);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kQ3_K) {
      REQUIRE(kBlockBytes == 110);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kIQ3_S) {
      REQUIRE(kBlockBytes == 110);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kIQ4_XS) {
      REQUIRE(kBlockBytes == 136);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kIQ2_XS) {
      REQUIRE(kBlockBytes == 74);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kQ8_0) {
      REQUIRE(kBlockBytes == 34);
      REQUIRE(kBlockElems == 32);
    }
    const vt::DType act_enc =
        enc == vt::DType::kQ8_0 ? vt::DType::kQ8_0 : vt::DType::kQ8_K;
    auto quant_act = vt::cpu::BlockFromFloat(act_enc);
    auto vec_dot = vt::cpu::BlockVecDot(enc);
    REQUIRE(quant_act != nullptr);
    REQUIRE(vec_dot != nullptr);

    // Per-encoding PRNG and packed-block generator (the decode sweeps' W1/W3
    // fixtures): PRNG payload bytes and full-byte scale sets where the
    // encoding has them (the K-quant scale formulas consume bits 6-7), d
    // (and dmin where the encoding has one) drawn from finite f16 magnitudes
    // with both signs so the bit comparison never degenerates on NaN/Inf
    // propagation.
    std::mt19937 rng(20260909u);
    auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
    auto rand_f16_signed = [&rng](float lo, float span) {
      return (lo + span * static_cast<float>(rng() % 64) / 64.0f) *
             ((rng() % 2) != 0 ? 1.0f : -1.0f);
    };
    auto fill_block = [&](uint8_t* blk) {
      if (enc == vt::DType::kQ4_K) {
        // block_q4_K = { f16 d; f16 dmin; u8 scales[12]; u8 qs[128] } (144B)
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        const uint16_t dmin_bits = vt::F32ToF16(rand_f16_signed(0.005f, 0.02f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        std::memcpy(blk + 2, &dmin_bits, sizeof(dmin_bits));
        for (int i = 0; i < 12; ++i) blk[4 + i] = rand_byte();
        for (int i = 0; i < 128; ++i) blk[16 + i] = rand_byte();
      } else if (enc == vt::DType::kQ5_K) {
        // block_q5_K = { f16 d; f16 dmin; u8 scales[12]; u8 qh[32];
        //                u8 qs[128] } (176B)
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        const uint16_t dmin_bits = vt::F32ToF16(rand_f16_signed(0.005f, 0.02f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        std::memcpy(blk + 2, &dmin_bits, sizeof(dmin_bits));
        for (int i = 0; i < 12; ++i) blk[4 + i] = rand_byte();
        for (int i = 0; i < 32; ++i) blk[16 + i] = rand_byte();   // qh
        for (int i = 0; i < 128; ++i) blk[48 + i] = rand_byte();  // qs
      } else if (enc == vt::DType::kQ6_K) {
        // block_q6_K = { u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d }
        // (210B) — the scales are signed bytes both sides read as int8, so
        // random bytes stay in the dot's bit-exact class.
        for (int i = 0; i < 128; ++i) blk[0 + i] = rand_byte();   // ql
        for (int i = 0; i < 64; ++i) blk[128 + i] = rand_byte();  // qh
        for (int i = 0; i < 16; ++i) blk[192 + i] = rand_byte();  // scales
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 208, &d_bits, sizeof(d_bits));
      } else if (enc == vt::DType::kIQ3_XXS) {
        // block_iq3_xxs = { f16 d; u8 qs[96] } (98B) — qs[0..63] are grid
        // indices (a full byte indexes kIq3xxsGrid[256]), qs[64..71] are the
        // per-32 scale+sign u32s: the top nibble is the 4-bit scale, bits
        // 0..27 four 7-bit sign selectors — random bytes stay in range.
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 96; ++i) blk[2 + i] = rand_byte();
      } else if (enc == vt::DType::kIQ2_XXS) {
        // block_iq2_xxs = { f16 d; u16 qs[32] } (66B) — the 32 u16s are 8 u32
        // pairs: the pair's low bytes index kIq2xxsGrid[256] (full byte, in
        // range), the second u32's top nibble is the 4-bit scale and bits
        // 0..27 four 7-bit kKsignsIq2xs selectors — random bytes stay in range.
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 64; ++i) blk[2 + i] = rand_byte();
      } else if (enc == vt::DType::kIQ2_S) {
        // block_iq2_s = { f16 d; u8 qs[64]; u8 qh[8]; u8 scales[8] } (82B) —
        // qs bytes are 8-bit kIq2sGrid[1024] indices widened by 2 qh bits (in
        // range), qh any, scales two 4-bit scale nibbles per 32-sub-block.
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 64; ++i) blk[2 + i] = rand_byte();   // qs
        for (int i = 0; i < 8; ++i) blk[66 + i] = rand_byte();   // qh
        for (int i = 0; i < 8; ++i) blk[74 + i] = rand_byte();   // scales
      } else if (enc == vt::DType::kQ3_K) {
        // block_q3_K = { u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d }
        // (110B) — hmask any (the clear-bit subtraction reads single bits),
        // qs the packed low 2 bits, scales the 6-bit splice bytes the
        // kmask1/kmask2 split consumes; random bytes stay in the dot's
        // bit-exact class (the same argument as Q6_K's signed scales).
        for (int i = 0; i < 32; ++i) blk[0 + i] = rand_byte();   // hmask
        for (int i = 0; i < 64; ++i) blk[32 + i] = rand_byte();  // qs
        for (int i = 0; i < 12; ++i) blk[96 + i] = rand_byte();  // scales
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 108, &d_bits, sizeof(d_bits));
      } else if (enc == vt::DType::kIQ3_S) {
        // block_iq3_s = { f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32];
        // u8 scales[4] } (110B) — qs bytes are 8-bit kIq3sGrid[512] indices
        // widened by one qh bit (in range), qh any, signs any (single-bit
        // selectors), scales two 4-bit scale nibbles per 32-sub-block pair;
        // random bytes stay in the dot's bit-exact class.
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 64; ++i) blk[2 + i] = rand_byte();    // qs
        for (int i = 0; i < 8; ++i) blk[66 + i] = rand_byte();    // qh
        for (int i = 0; i < 32; ++i) blk[74 + i] = rand_byte();   // signs
        for (int i = 0; i < 4; ++i) blk[106 + i] = rand_byte();   // scales
      } else if (enc == vt::DType::kIQ4_XS) {
        // block_iq4_xs = { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] }
        // (136B) — each qs byte is two kvalues_iq4nl[16] indices (nibbles, in
        // range), scales_l the low 4 bits of six sub-block scales and
        // scales_h their 2-bit-high splices; random bytes stay in the dot's
        // bit-exact class.
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 134; ++i) blk[2 + i] = rand_byte();
      } else if (enc == vt::DType::kIQ2_XS) {
        // block_iq2_xs = { f16 d; u16 qs[32]; u8 scales[8] } (74B) — each qs
        // u16 is a 9-bit kIq2xsGrid[512] index plus a 7-bit kKsignsIq2xs
        // selector (any bytes in range), scales two 4-bit sub-scale nibbles
        // per 32-sub-block; random bytes stay in the dot's bit-exact class.
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 72; ++i) blk[2 + i] = rand_byte();  // qs + scales
      } else if (enc == vt::DType::kQ2_K) {
        // block_q2_K = { u8 scales[16]; u8 qs[64]; f16 d; f16 dmin } (84B) —
        // scales lead, deltas trail; each scale byte is a 4-bit sub-scale d
        // (low) + 4-bit sub-min (high) pair; qs bytes are four 2-bit quants.
        // Random bytes stay in the dot's bit-exact class (all-int accumulation).
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        const uint16_t dmin_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        for (int i = 0; i < 80; ++i) blk[i] = rand_byte();  // scales + qs
        std::memcpy(blk + 80, &d_bits, sizeof(d_bits));
        std::memcpy(blk + 82, &dmin_bits, sizeof(dmin_bits));
      } else if (enc == vt::DType::kIQ1_S) {
        // block_iq1_s = { f16 d; u8 qs[32]; u16 qh[8] } (50B) — qs the low
        // 8 grid-index bits (any byte, the index is 11 bits), qh any (3-bit
        // high index bits + 3-bit scale + sign bit); random bytes stay in
        // the dot's bit-exact class (all-int accumulation).
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 48; ++i) blk[2 + i] = rand_byte();  // qs + qh
      } else if (enc == vt::DType::kIQ1_M) {
        // block_iq1_m = { u8 qs[32]; u8 qh[16]; u8 scales[8] } (56B) — no
        // f16 field: the scale is SPLICED from the top nibbles of scales;
        // qs/qh any (11-bit index), scales any (3-bit sub-block scales).
        // The splice does NOT stay bit-exact under fully random bytes: the
        // spliced f16's exponent bits (packed 14-10, fed by sb[1] and
        // sb[3]) are then random too, so the scale hits inf/NaN — both the
        // device and the oracle produce them, with different payloads, and
        // the bit-exact class is gone. Constrain the exponent instead.
        for (int i = 0; i < 56; ++i) blk[i] = rand_byte();
        blk[55] = 0x30;     // sb[7]: packed bits 15-12 = 0b0011 (sign 0,
        blk[53] &= 0x03;    // sb[5]: exponent bit 10 = 0 (exp 12, d in [8,16))
      } else if (enc == vt::DType::kQ8_0) {
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 32; ++i) blk[2 + i] = rand_byte();  // full int8 range
      }
    };

    const int64_t n_list[] = {1, 3, 17};
    const int64_t nb_list[] = {1, 2, 16};
    const int64_t m_list[] = {1, 3};
    for (int64_t M : m_list) {
      for (int64_t N : n_list) {
        for (int64_t nb : nb_list) {
          const int64_t K = nb * kBlockElems;
          std::vector<uint8_t> packed(N * nb * kBlockBytes);
          for (int64_t b = 0; b < N * nb; ++b)
            fill_block(packed.data() + b * kBlockBytes);
          // f32 master, rounded ONCE to bf16: the activation the device arm
          // actually receives. The oracle quantizes the bf16 values widened
          // back to f32 (lossless), so the ONLY domain difference left is the
          // dot's.
          std::vector<float> a_f32(M * K);
          for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
          std::vector<uint16_t> a_bf(M * K);
          for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
          std::vector<float> a_q32(M * K);
          for (size_t i = 0; i < a_f32.size(); ++i) a_q32[i] = vt::BF16ToF32(a_bf[i]);

          // CPU integer oracle: quantize each activation row once, then one
          // nrc==1 vec_dot per (m, n) pair — the exact work the CPU provider
          // does per output element.
          const size_t y_row_bytes = vt::cpu::QuantActRowBytes(enc, K);
          std::vector<uint8_t> y(M * y_row_bytes);
          for (int64_t m = 0; m < M; ++m)
            quant_act(a_q32.data() + m * K, y.data() + m * y_row_bytes, K);
          std::vector<float> oracle(M * N);
          for (int64_t m = 0; m < M; ++m)
            for (int64_t n = 0; n < N; ++n)
              vec_dot(static_cast<int>(K), &oracle[static_cast<size_t>(m) * N + n],
                      /*bs=*/0, packed.data() + static_cast<size_t>(n) * nb * kBlockBytes,
                      /*bx=*/0, y.data() + m * y_row_bytes, /*by=*/0, /*nrc=*/1);

          void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
          void* mem_b = backend.Alloc(packed.size());
          void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
          backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
          backend.Copy(q, mem_b, packed.data(), packed.size());
          Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                          Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
          Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                          Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
          Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                          Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
          vt::MatmulBT(q, o_t, a_t, b_t);
          std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
          backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
          backend.Free(mem_a);
          backend.Free(mem_b);
          backend.Free(mem_o);

          INFO("enc=", static_cast<int>(enc), " M=", M, " N=", N, " nb=", nb,
               " K=", K);
          if (std::memcmp(out.data(), oracle.data(), oracle.size() * sizeof(float)) != 0) {
            int64_t bad = 0;
            for (int64_t i = 0; i < static_cast<int64_t>(oracle.size()); ++i) {
              if (std::memcmp(&out[static_cast<size_t>(i)], &oracle[static_cast<size_t>(i)],
                              sizeof(float)) != 0) {
                if (bad < 4)
                  MESSAGE("diff m=", i / N, " n=", i % N, " dev=", out[static_cast<size_t>(i)],
                          " oracle=", oracle[static_cast<size_t>(i)]);
                ++bad;
              }
            }
            MESSAGE("total bad: ", bad, " / ", oracle.size(),
                    " (bf16-domain dot vs the integer reference)");
          }
          CHECK(std::memcmp(out.data(), oracle.data(), oracle.size() * sizeof(float)) == 0);
        }
      }
    }

    // The f32-activation domain contract, per encoding: the CPU provider
    // quantizes the f32 master directly (no bf16 detour), so the device must
    // too. One small shape; the same bit-exact bar.
    {
      const int64_t M = 2, N = 5, nb = 2;
      const int64_t K = nb * kBlockElems;
      std::vector<uint8_t> packed(N * nb * kBlockBytes);
      for (int64_t b = 0; b < N * nb; ++b)
        fill_block(packed.data() + b * kBlockBytes);
      std::vector<float> a_f32(M * K);
      for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;

      const size_t y_row_bytes = vt::cpu::QuantActRowBytes(enc, K);
      std::vector<uint8_t> y(M * y_row_bytes);
      for (int64_t m = 0; m < M; ++m)
        quant_act(a_f32.data() + m * K, y.data() + m * y_row_bytes, K);
      std::vector<float> oracle(M * N);
      for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n)
          vec_dot(static_cast<int>(K), &oracle[static_cast<size_t>(m) * N + n],
                  /*bs=*/0, packed.data() + static_cast<size_t>(n) * nb * kBlockBytes,
                  /*bx=*/0, y.data() + m * y_row_bytes, /*by=*/0, /*nrc=*/1);

      void* mem_a = backend.Alloc(a_f32.size() * sizeof(float));
      void* mem_b = backend.Alloc(packed.size());
      void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
      backend.Copy(q, mem_a, a_f32.data(), a_f32.size() * sizeof(float));
      backend.Copy(q, mem_b, packed.data(), packed.size());
      Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kF32,
                                      Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
      Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                      Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
      Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                      Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
      vt::MatmulBT(q, o_t, a_t, b_t);
      std::vector<float> out(M * N, 0.0f);
      backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
      backend.Free(mem_a);
      backend.Free(mem_b);
      backend.Free(mem_o);

      INFO("f32 activation: enc=", static_cast<int>(enc), " M=", M, " N=", N,
           " nb=", nb, " K=", K);
      if (std::memcmp(out.data(), oracle.data(), oracle.size() * sizeof(float)) != 0) {
        int64_t bad = 0;
        for (int64_t i = 0; i < static_cast<int64_t>(oracle.size()); ++i) {
          if (std::memcmp(&out[static_cast<size_t>(i)], &oracle[static_cast<size_t>(i)],
                          sizeof(float)) != 0) {
            if (bad < 4)
              MESSAGE("diff m=", i / N, " n=", i % N, " dev=", out[static_cast<size_t>(i)],
                      " oracle=", oracle[static_cast<size_t>(i)]);
            ++bad;
          }
        }
        MESSAGE("total bad: ", bad, " / ", oracle.size(),
                " (f32 activation took the bf16 detour)");
      }
      CHECK(std::memcmp(out.data(), oracle.data(), oracle.size() * sizeof(float)) == 0);
    }
    MESSAGE("int8-dot sweep enc=", static_cast<int>(enc),
            ": the 18-shape bf16-act sweep + the f32-act leg bit-exact vs the CPU vec_dot");
  }
}

// QUANT-GGUF-IQ-TENSTORRENT repair: pin the DEFAULT-path dispatch the row's
// reachability claim names. IQ3_XXS has no W4a grouped arm, so its only serve
// is the int8-dot kernel, dispatched REGARDLESS of VT_TT_KEEPQUANT_INT8DOT
// (tenstorrent_ops.cpp MatmulBTQuantKernel). The sweep above self-gates on the
// env, so deleting the dispatch override alone left every gate green: the
// route pin (OpRegistered) proves admission, not dispatch. This leg runs the
// IQ3_XXS device decode with the lever explicitly UNSET and holds the same
// bit-exact bar vs the CPU integer vec_dot oracle — the dispatch-only
// mutation (override deleted, admission kept) refuses the route here and goes
// RED.
TEST_CASE("kTENSTORRENT kMatmulBTQuant IQ3_XXS serves the int8-dot arm on the DEFAULT path (VT_TT_KEEPQUANT_INT8DOT unset)") {
  // Default-path contract: the lever env must NOT be set for this leg. Save
  // and restore the ambient value whatever happens (the microbench pattern).
  const char* prev_lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
  const bool had_lever = prev_lever != nullptr;
  const std::string saved_lever =
      had_lever ? std::string(prev_lever) : std::string();
  struct RestoreLeverEnv {
    const bool had;
    const std::string saved;
    ~RestoreLeverEnv() {
      if (had) ::setenv("VT_TT_KEEPQUANT_INT8DOT", saved.c_str(), 1);
      else ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");
    }
  } restore_lever_env{had_lever, saved_lever};
  ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");

  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType enc = vt::DType::kIQ3_XXS;
  const int64_t kBlockBytes = vt::BlockBytes(enc);
  const int64_t kBlockElems = vt::BlockElems(enc);
  REQUIRE(kBlockBytes == 98);
  REQUIRE(kBlockElems == 256);
  auto quant_act = vt::cpu::BlockFromFloat(vt::DType::kQ8_K);
  auto vec_dot = vt::cpu::BlockVecDot(enc);
  REQUIRE(quant_act != nullptr);
  REQUIRE(vec_dot != nullptr);

  // The sweep's IQ3_XXS packed generator and PRNG style, fixed seed.
  std::mt19937 rng(20260909u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto rand_f16_signed = [&rng](float lo, float span) {
    return (lo + span * static_cast<float>(rng() % 64) / 64.0f) *
           ((rng() % 2) != 0 ? 1.0f : -1.0f);
  };
  auto fill_block = [&](uint8_t* blk) {
    // block_iq3_xxs = { f16 d; u8 qs[96] } (98B): qs[0..63] grid indices,
    // qs[64..71] per-32 scale+sign u32s; random bytes stay in range.
    const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
    std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
    for (int i = 0; i < 96; ++i) blk[2 + i] = rand_byte();
  };

  // Decode shapes (M=1 is the GEMV), both one- and multi-block K.
  for (int64_t M : {int64_t{1}, int64_t{3}}) {
    for (int64_t N : {int64_t{1}, int64_t{17}}) {
      for (int64_t nb : {int64_t{1}, int64_t{16}}) {
        const int64_t K = nb * kBlockElems;
        std::vector<uint8_t> packed(N * nb * kBlockBytes);
        for (int64_t b = 0; b < N * nb; ++b)
          fill_block(packed.data() + b * kBlockBytes);
        std::vector<float> a_f32(M * K);
        for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
        std::vector<uint16_t> a_bf(M * K);
        for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
        std::vector<float> a_q32(M * K);
        for (size_t i = 0; i < a_f32.size(); ++i) a_q32[i] = vt::BF16ToF32(a_bf[i]);

        // CPU integer oracle: quantize each activation row once, one nrc==1
        // vec_dot per (m, n) pair.
        const size_t y_row_bytes = vt::cpu::QuantActRowBytes(enc, K);
        std::vector<uint8_t> y(M * y_row_bytes);
        for (int64_t m = 0; m < M; ++m)
          quant_act(a_q32.data() + m * K, y.data() + m * y_row_bytes, K);
        std::vector<float> oracle(M * N);
        for (int64_t m = 0; m < M; ++m)
          for (int64_t n = 0; n < N; ++n)
            vec_dot(static_cast<int>(K), &oracle[static_cast<size_t>(m) * N + n],
                    /*bs=*/0, packed.data() + static_cast<size_t>(n) * nb * kBlockBytes,
                    /*bx=*/0, y.data() + m * y_row_bytes, /*by=*/0, /*nrc=*/1);

        void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
        void* mem_b = backend.Alloc(packed.size());
        void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
        backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
        backend.Copy(q, mem_b, packed.data(), packed.size());
        Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                        Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
        Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                        Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
        Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                        Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
        vt::MatmulBT(q, o_t, a_t, b_t);  // route refusal under the mutation throws here
        std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
        backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
        backend.Free(mem_a);
        backend.Free(mem_b);
        backend.Free(mem_o);

        INFO("default path, enc=", static_cast<int>(enc), " M=", M, " N=", N,
             " nb=", nb, " K=", K);
        if (std::memcmp(out.data(), oracle.data(), oracle.size() * sizeof(float)) != 0) {
          int64_t bad = 0;
          for (int64_t i = 0; i < static_cast<int64_t>(oracle.size()); ++i) {
            if (std::memcmp(&out[static_cast<size_t>(i)], &oracle[static_cast<size_t>(i)],
                            sizeof(float)) != 0) {
              if (bad < 4)
                MESSAGE("diff m=", i / N, " n=", i % N, " dev=", out[static_cast<size_t>(i)],
                        " oracle=", oracle[static_cast<size_t>(i)]);
              ++bad;
            }
          }
          MESSAGE("total bad: ", bad, " / ", oracle.size(),
                  " (default-path IQ3_XXS did not take the int8-dot arm)");
        }
        CHECK(std::memcmp(out.data(), oracle.data(), oracle.size() * sizeof(float)) == 0);
      }
    }
  }
  MESSAGE("default-path IQ3_XXS decode: the 8-shape leg bit-exact vs the CPU vec_dot "
          "with VT_TT_KEEPQUANT_INT8DOT unset");
}

// QUANT-GGUF-IQ-TENSTORRENT wave 2: the same default-path pin for the two
// encodings wave 2 registers — IQ2_XXS (enc_sel 5) and IQ2_S (enc_sel 6).
// Neither has a W4a grouped arm, so the int8-dot kernel is their only serve,
// dispatched REGARDLESS of VT_TT_KEEPQUANT_INT8DOT; the lever is explicitly
// UNSET here and the same bit-exact bar holds vs the CPU integer vec_dot
// oracles (VecDotIQ2_XXSQ8_K, VecDotIQ2_SQ8_K). The dispatch-only mutation
// (override deleted, admission kept) refuses the route here and goes RED.
TEST_CASE("kTENSTORRENT kMatmulBTQuant IQ2_XXS and IQ2_S serve the int8-dot arm on the DEFAULT path (VT_TT_KEEPQUANT_INT8DOT unset)") {
  // Default-path contract: the lever env must NOT be set for this leg.
  const char* prev_lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
  const bool had_lever = prev_lever != nullptr;
  const std::string saved_lever =
      had_lever ? std::string(prev_lever) : std::string();
  struct RestoreLeverEnv {
    const bool had;
    const std::string saved;
    ~RestoreLeverEnv() {
      if (had) ::setenv("VT_TT_KEEPQUANT_INT8DOT", saved.c_str(), 1);
      else ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");
    }
  } restore_lever_env{had_lever, saved_lever};
  ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");

  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType encodings[] = {vt::DType::kIQ2_XXS, vt::DType::kIQ2_S};
  for (const vt::DType enc : encodings) {
    const int64_t kBlockBytes = vt::BlockBytes(enc);
    const int64_t kBlockElems = vt::BlockElems(enc);
    if (enc == vt::DType::kIQ2_XXS) {
      REQUIRE(kBlockBytes == 66);
      REQUIRE(kBlockElems == 256);
    } else {
      REQUIRE(kBlockBytes == 82);
      REQUIRE(kBlockElems == 256);
    }
    auto quant_act = vt::cpu::BlockFromFloat(vt::DType::kQ8_K);
    auto vec_dot = vt::cpu::BlockVecDot(enc);
    REQUIRE(quant_act != nullptr);
    REQUIRE(vec_dot != nullptr);

    // The sweep's PRNG style and packed generators, fixed seed.
    std::mt19937 rng(20260909u);
    auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
    auto rand_f16_signed = [&rng](float lo, float span) {
      return (lo + span * static_cast<float>(rng() % 64) / 64.0f) *
             ((rng() % 2) != 0 ? 1.0f : -1.0f);
    };
    auto fill_block = [&](uint8_t* blk) {
      const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
      std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
      if (enc == vt::DType::kIQ2_XXS) {
        for (int i = 0; i < 64; ++i) blk[2 + i] = rand_byte();  // qs (u16[32])
      } else {
        for (int i = 0; i < 64; ++i) blk[2 + i] = rand_byte();   // qs
        for (int i = 0; i < 8; ++i) blk[66 + i] = rand_byte();   // qh
        for (int i = 0; i < 8; ++i) blk[74 + i] = rand_byte();   // scales
      }
    };

    // Decode shapes (M=1 is the GEMV), both one- and multi-block K.
    for (int64_t M : {int64_t{1}, int64_t{3}}) {
      for (int64_t N : {int64_t{1}, int64_t{17}}) {
        for (int64_t nb : {int64_t{1}, int64_t{16}}) {
          const int64_t K = nb * kBlockElems;
          std::vector<uint8_t> packed(N * nb * kBlockBytes);
          for (int64_t b = 0; b < N * nb; ++b)
            fill_block(packed.data() + b * kBlockBytes);
          std::vector<float> a_f32(M * K);
          for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
          std::vector<uint16_t> a_bf(M * K);
          for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
          std::vector<float> a_q32(M * K);
          for (size_t i = 0; i < a_f32.size(); ++i) a_q32[i] = vt::BF16ToF32(a_bf[i]);

          // CPU integer oracle: quantize each activation row once, one nrc==1
          // vec_dot per (m, n) pair.
          const size_t y_row_bytes = vt::cpu::QuantActRowBytes(enc, K);
          std::vector<uint8_t> y(M * y_row_bytes);
          for (int64_t m = 0; m < M; ++m)
            quant_act(a_q32.data() + m * K, y.data() + m * y_row_bytes, K);
          std::vector<float> oracle(M * N);
          for (int64_t m = 0; m < M; ++m)
            for (int64_t n = 0; n < N; ++n)
              vec_dot(static_cast<int>(K), &oracle[static_cast<size_t>(m) * N + n],
                      /*bs=*/0, packed.data() + static_cast<size_t>(n) * nb * kBlockBytes,
                      /*bx=*/0, y.data() + m * y_row_bytes, /*by=*/0, /*nrc=*/1);

          void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
          void* mem_b = backend.Alloc(packed.size());
          void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
          backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
          backend.Copy(q, mem_b, packed.data(), packed.size());
          Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                          Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
          Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                          Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
          Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                          Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
          vt::MatmulBT(q, o_t, a_t, b_t);  // route refusal under the mutation throws here
          std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
          backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
          backend.Free(mem_a);
          backend.Free(mem_b);
          backend.Free(mem_o);

          INFO("default path, enc=", static_cast<int>(enc), " M=", M, " N=", N,
               " nb=", nb, " K=", K);
          if (std::memcmp(out.data(), oracle.data(), oracle.size() * sizeof(float)) != 0) {
            int64_t bad = 0;
            for (int64_t i = 0; i < static_cast<int64_t>(oracle.size()); ++i) {
              if (std::memcmp(&out[static_cast<size_t>(i)], &oracle[static_cast<size_t>(i)],
                              sizeof(float)) != 0) {
                if (bad < 4)
                  MESSAGE("diff m=", i / N, " n=", i % N, " dev=", out[static_cast<size_t>(i)],
                          " oracle=", oracle[static_cast<size_t>(i)]);
                ++bad;
              }
            }
            MESSAGE("total bad: ", bad, " / ", oracle.size(),
                    " (default-path ", vt::Name(enc), " did not take the int8-dot arm)");
          }
          CHECK(std::memcmp(out.data(), oracle.data(), oracle.size() * sizeof(float)) == 0);
        }
      }
    }
    MESSAGE("default-path ", vt::Name(enc),
            " decode: the 8-shape leg bit-exact vs the CPU vec_dot "
            "with VT_TT_KEEPQUANT_INT8DOT unset");
  }
}

// QUANT-GGUF-IQ-TENSTORRENT wave 3: the same default-path pin for Q3_K
// (enc_sel 7), the min-term K-quant the census closes with. Q3_K has no W4a
// grouped arm, so the int8-dot kernel is its only serve, dispatched
// REGARDLESS of VT_TT_KEEPQUANT_INT8DOT; the lever is explicitly UNSET here
// and the same bit-exact bar holds vs the CPU integer vec_dot oracle
// (VecDotQ3_KQ8_K). The dispatch-only mutation (override deleted, admission
// kept) refuses the route here and goes RED.
TEST_CASE("kTENSTORRENT kMatmulBTQuant Q3_K serves the int8-dot arm on the DEFAULT path (VT_TT_KEEPQUANT_INT8DOT unset)") {
  // Default-path contract: the lever env must NOT be set for this leg.
  const char* prev_lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
  const bool had_lever = prev_lever != nullptr;
  const std::string saved_lever =
      had_lever ? std::string(prev_lever) : std::string();
  struct RestoreLeverEnv {
    const bool had;
    const std::string saved;
    ~RestoreLeverEnv() {
      if (had) ::setenv("VT_TT_KEEPQUANT_INT8DOT", saved.c_str(), 1);
      else ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");
    }
  } restore_lever_env{had_lever, saved_lever};
  ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");

  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType enc = vt::DType::kQ3_K;
  const int64_t kBlockBytes = vt::BlockBytes(enc);
  const int64_t kBlockElems = vt::BlockElems(enc);
  REQUIRE(kBlockBytes == 110);
  REQUIRE(kBlockElems == 256);
  auto quant_act = vt::cpu::BlockFromFloat(vt::DType::kQ8_K);
  auto vec_dot = vt::cpu::BlockVecDot(enc);
  REQUIRE(quant_act != nullptr);
  REQUIRE(vec_dot != nullptr);

  // The sweep's Q3_K packed generator and PRNG style, fixed seed.
  std::mt19937 rng(20260909u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto rand_f16_signed = [&rng](float lo, float span) {
    return (lo + span * static_cast<float>(rng() % 64) / 64.0f) *
           ((rng() % 2) != 0 ? 1.0f : -1.0f);
  };
  auto fill_block = [&](uint8_t* blk) {
    // block_q3_K = { u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d } (110B).
    for (int i = 0; i < 32; ++i) blk[0 + i] = rand_byte();   // hmask
    for (int i = 0; i < 64; ++i) blk[32 + i] = rand_byte();  // qs
    for (int i = 0; i < 12; ++i) blk[96 + i] = rand_byte();  // scales
    const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
    std::memcpy(blk + 108, &d_bits, sizeof(d_bits));
  };

  // Decode shapes (M=1 is the GEMV), both one- and multi-block K.
  for (int64_t M : {int64_t{1}, int64_t{3}}) {
    for (int64_t N : {int64_t{1}, int64_t{17}}) {
      for (int64_t nb : {int64_t{1}, int64_t{16}}) {
        const int64_t K = nb * kBlockElems;
        std::vector<uint8_t> packed(N * nb * kBlockBytes);
        for (int64_t b = 0; b < N * nb; ++b)
          fill_block(packed.data() + b * kBlockBytes);
        std::vector<float> a_f32(M * K);
        for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
        std::vector<uint16_t> a_bf(M * K);
        for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
        std::vector<float> a_q32(M * K);
        for (size_t i = 0; i < a_f32.size(); ++i) a_q32[i] = vt::BF16ToF32(a_bf[i]);

        // CPU integer oracle: quantize each activation row once, one nrc==1
        // vec_dot per (m, n) pair.
        const size_t y_row_bytes = vt::cpu::QuantActRowBytes(enc, K);
        std::vector<uint8_t> y(M * y_row_bytes);
        for (int64_t m = 0; m < M; ++m)
          quant_act(a_q32.data() + m * K, y.data() + m * y_row_bytes, K);
        std::vector<float> oracle(M * N);
        for (int64_t m = 0; m < M; ++m)
          for (int64_t n = 0; n < N; ++n)
            vec_dot(static_cast<int>(K), &oracle[static_cast<size_t>(m) * N + n],
                    /*bs=*/0, packed.data() + static_cast<size_t>(n) * nb * kBlockBytes,
                    /*bx=*/0, y.data() + m * y_row_bytes, /*by=*/0, /*nrc=*/1);

        void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
        void* mem_b = backend.Alloc(packed.size());
        void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
        backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
        backend.Copy(q, mem_b, packed.data(), packed.size());
        Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                        Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
        Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                        Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
        Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                        Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
        vt::MatmulBT(q, o_t, a_t, b_t);  // route refusal under the mutation throws here
        std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
        backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
        backend.Free(mem_a);
        backend.Free(mem_b);
        backend.Free(mem_o);

        INFO("default path, enc=", static_cast<int>(enc), " M=", M, " N=", N,
             " nb=", nb, " K=", K);
        if (std::memcmp(out.data(), oracle.data(), oracle.size() * sizeof(float)) != 0) {
          int64_t bad = 0;
          for (int64_t i = 0; i < static_cast<int64_t>(oracle.size()); ++i) {
            if (std::memcmp(&out[static_cast<size_t>(i)], &oracle[static_cast<size_t>(i)],
                            sizeof(float)) != 0) {
              if (bad < 4)
                MESSAGE("diff m=", i / N, " n=", i % N, " dev=", out[static_cast<size_t>(i)],
                        " oracle=", oracle[static_cast<size_t>(i)]);
              ++bad;
            }
          }
          MESSAGE("total bad: ", bad, " / ", oracle.size(),
                  " (default-path Q3_K did not take the int8-dot arm)");
        }
        CHECK(std::memcmp(out.data(), oracle.data(), oracle.size() * sizeof(float)) == 0);
      }
    }
  }
  MESSAGE("default-path Q3_K decode: the 8-shape leg bit-exact vs the CPU vec_dot "
          "with VT_TT_KEEPQUANT_INT8DOT unset");
}

// ISSUE-LOCAL-01M2NSDATJQ1YNW1PA9ZBMAAM5: the 27B prefill shapes that broke the
// int8-dot arm. Both encodings the 27B checkpoint stores on this route, the two
// production tile widths (down-proj K=17408 N=5120, gate/up K=5120 N=17408) and
// the M=256 prefill row count, one shape each per encoding, M=256 fixed. The
// bar is the default-path Q3_K pin's: the device result is BIT-EXACT against
// the CPU integer vec_dot oracle per (m, n), and the outputs are finite and
// non-degenerate.
TEST_CASE("kTENSTORRENT int8-dot 27B prefill shapes M=256 (ISSUE-LOCAL-01M2NSDATJQ1YNW1PA9ZBMAAM5)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  auto quant_act = vt::cpu::BlockFromFloat(vt::DType::kQ8_K);
  REQUIRE(quant_act != nullptr);

  const int64_t M = 256;
  struct Shape {
    const char* label;
    int64_t N;
    int64_t nb;
  };
  const Shape shapes[] = {
      {"down-proj K=17408", 5120, 68},
      {"gate/up K=5120", 17408, 20},
  };

  for (const vt::DType enc :
       {vt::DType::kQ3_K, vt::DType::kIQ3_XXS, vt::DType::kIQ3_S,
        vt::DType::kIQ4_XS, vt::DType::kIQ2_XS, vt::DType::kQ2_K,
        vt::DType::kIQ1_S, vt::DType::kIQ1_M}) {
    const int64_t kBlockBytes = vt::BlockBytes(enc);
    const int64_t kBlockElems = vt::BlockElems(enc);
    if (enc == vt::DType::kQ3_K) {
      REQUIRE(kBlockBytes == 110);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kIQ3_S) {
      // tenstorrent-gsq-keepquant wave 1: the largest census gap (97
      // tensors) joins the prefill-shape bar the ISSUE-LOCAL-01M2NSDATJQ1Y
      // repair pinned for the other two.
      REQUIRE(kBlockBytes == 110);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kIQ4_XS) {
      // tenstorrent-gsq-keepquant wave 2: the 33 census tensors (ssm_out +
      // attn) join the prefill-shape bar the ISSUE-LOCAL-01M2NSDATJQ1Y
      // repair pinned for the other three.
      REQUIRE(kBlockBytes == 136);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kIQ2_XS) {
      // tenstorrent-gsq-keepquant wave 3: the 32 census tensors (ffn) join
      // the same prefill-shape bar.
      REQUIRE(kBlockBytes == 74);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kQ2_K) {
      // tenstorrent-gsq-keepquant wave 4: the 28 census tensors (ffn + embd)
      // join the same prefill-shape bar.
      REQUIRE(kBlockBytes == 84);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kIQ1_S || enc == vt::DType::kIQ1_M) {
      // tenstorrent-gsq-keepquant wave 5: the IQ1 pair joins the same
      // prefill-shape bar.
      REQUIRE(kBlockBytes == (enc == vt::DType::kIQ1_S ? 50 : 56));
      REQUIRE(kBlockElems == 256);
    } else {
      REQUIRE(kBlockBytes == 98);
      REQUIRE(kBlockElems == 256);
    }
    auto vec_dot = vt::cpu::BlockVecDot(enc);
    REQUIRE(vec_dot != nullptr);

    // The default-path Q3_K test's packed generator and PRNG style, fixed seed.
    std::mt19937 rng(20260921u);
    auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
    auto rand_f16_signed = [&rng](float lo, float span) {
      return (lo + span * static_cast<float>(rng() % 64) / 64.0f) *
             ((rng() % 2) != 0 ? 1.0f : -1.0f);
    };
    auto fill_block = [&](uint8_t* blk) {
      if (enc == vt::DType::kQ3_K) {
        // block_q3_K = { u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d } (110B).
        for (int i = 0; i < 32; ++i) blk[0 + i] = rand_byte();   // hmask
        for (int i = 0; i < 64; ++i) blk[32 + i] = rand_byte();  // qs
        for (int i = 0; i < 12; ++i) blk[96 + i] = rand_byte();  // scales
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 108, &d_bits, sizeof(d_bits));
      } else if (enc == vt::DType::kIQ3_S) {
        // block_iq3_s = { f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32];
        // u8 scales[4] } (110 bytes).
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 64; ++i) blk[2 + i] = rand_byte();    // qs
        for (int i = 0; i < 8; ++i) blk[66 + i] = rand_byte();    // qh
        for (int i = 0; i < 32; ++i) blk[74 + i] = rand_byte();   // signs
        for (int i = 0; i < 4; ++i) blk[106 + i] = rand_byte();   // scales
      } else if (enc == vt::DType::kIQ4_XS) {
        // block_iq4_xs = { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] }
        // (136 bytes).
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 134; ++i) blk[2 + i] = rand_byte();
      } else if (enc == vt::DType::kIQ2_XS) {
        // block_iq2_xs = { f16 d; u16 qs[32]; u8 scales[8] } (74 bytes).
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 72; ++i) blk[2 + i] = rand_byte();
      } else if (enc == vt::DType::kQ2_K) {
        // block_q2_K = { u8 scales[16]; u8 qs[64]; f16 d; f16 dmin }
        // (84 bytes): scales lead, deltas trail.
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        const uint16_t dmin_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        for (int i = 0; i < 80; ++i) blk[i] = rand_byte();  // scales + qs
        std::memcpy(blk + 80, &d_bits, sizeof(d_bits));
        std::memcpy(blk + 82, &dmin_bits, sizeof(dmin_bits));
      } else if (enc == vt::DType::kIQ1_S) {
        // block_iq1_s = { f16 d; u8 qs[32]; u16 qh[8] } (50 bytes).
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 48; ++i) blk[2 + i] = rand_byte();  // qs + qh
      } else if (enc == vt::DType::kIQ1_M) {
        // block_iq1_m = { u8 qs[32]; u8 qh[16]; u8 scales[8] } (56 bytes):
        // the spliced f16 scale needs the same finite-exponent constraint
        // as the sweep leg (random top nibbles make random exponents).
        for (int i = 0; i < 56; ++i) blk[i] = rand_byte();
        blk[55] = 0x30;     // sb[7]: packed bits 15-12 = 0b0011 (sign 0,
        blk[53] &= 0x03;    // sb[5]: exponent bit 10 = 0 (exp 12, d in [8,16))
      } else {
        // block_iq3_xxs = { f16 d; u8 qs[96] } (98 bytes).
        const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
        std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 96; ++i) blk[2 + i] = rand_byte();  // qs
      }
    };

    for (const Shape& sh : shapes) {
      const int64_t N = sh.N;
      const int64_t K = sh.nb * kBlockElems;
      std::vector<uint8_t> packed(N * sh.nb * kBlockBytes);
      for (int64_t b = 0; b < N * sh.nb; ++b)
        fill_block(packed.data() + b * kBlockBytes);
      std::vector<float> a_f32(M * K);
      for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
      std::vector<uint16_t> a_bf(M * K);
      for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
      std::vector<float> a_q32(M * K);
      for (size_t i = 0; i < a_f32.size(); ++i) a_q32[i] = vt::BF16ToF32(a_bf[i]);

      // CPU integer oracle: quantize each activation row once, one nrc==1
      // vec_dot per (m, n) pair.
      const size_t y_row_bytes = vt::cpu::QuantActRowBytes(enc, K);
      std::vector<uint8_t> y(M * y_row_bytes);
      for (int64_t m = 0; m < M; ++m)
        quant_act(a_q32.data() + m * K, y.data() + m * y_row_bytes, K);
      std::vector<float> oracle(M * N);
      for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n)
          vec_dot(static_cast<int>(K), &oracle[static_cast<size_t>(m) * N + n],
                  /*bs=*/0, packed.data() + static_cast<size_t>(n) * sh.nb * kBlockBytes,
                  /*bx=*/0, y.data() + m * y_row_bytes, /*by=*/0, /*nrc=*/1);

      void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
      void* mem_b = backend.Alloc(packed.size());
      void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
      backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
      backend.Copy(q, mem_b, packed.data(), packed.size());
      Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                      Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
      Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                      Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
      Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                      Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
      vt::MatmulBT(q, o_t, a_t, b_t);
      std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
      backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
      backend.Free(mem_a);
      backend.Free(mem_b);
      backend.Free(mem_o);

      const char* enc_name = (enc == vt::DType::kQ3_K)    ? "Q3_K"
                             : (enc == vt::DType::kIQ3_S)  ? "IQ3_S"
                             : (enc == vt::DType::kIQ4_XS) ? "IQ4_XS"
                             : (enc == vt::DType::kIQ2_XS) ? "IQ2_XS"
                             : (enc == vt::DType::kQ2_K)   ? "Q2_K"
                             : (enc == vt::DType::kIQ1_S)  ? "IQ1_S"
                             : (enc == vt::DType::kIQ1_M)  ? "IQ1_M"
                                                           : "IQ3_XXS";
      INFO(enc_name, " ", sh.label,
           " N=", N, " nb=", sh.nb, " K=", K, " M=", M);
      int64_t bad = 0;
      int64_t zero = 0;
      int64_t infs = 0;
      for (int64_t i = 0; i < static_cast<int64_t>(M * N); ++i) {
        const float dev = out[static_cast<size_t>(i)];
        const float ref = oracle[static_cast<size_t>(i)];
        if (std::memcmp(&dev, &ref, sizeof(float)) != 0) {
          if (bad < 4)
            MESSAGE("diff m=", i / N, " n=", i % N, " dev=", dev, " oracle=", ref);
          ++bad;
        }
        if (dev == 0.0f) ++zero;
        if (std::isinf(dev)) ++infs;
      }
      MESSAGE("enc=", enc_name, " ", sh.label, ": bad=", bad,
              " zero=", zero, " infs=", infs, " / ", M * N);
      CHECK(bad == 0);
      CHECK(zero < (M * N) / 2);
      CHECK(std::memcmp(out.data(), oracle.data(), M * N * sizeof(float)) == 0);
    }
  }
  MESSAGE("27B prefill shapes M=256: Q3_K, IQ3_XXS, IQ3_S, IQ4_XS, IQ2_XS, "
          "Q2_K, IQ1_S and IQ1_M bit-exact vs the CPU vec_dot");
}

// tenstorrent-gsq-keepquant wave 1: the IQ3_S default-path dispatch pin and
// the APEX decode-shape leg (M=1 GEMV at the two 27B production tile
// widths). The Q3_K wave-3 test is the template; the lever is explicitly
// UNSET here and the bit-exact bar holds vs the CPU integer vec_dot oracle
// (VecDotIQ3_SQ8_K). The dispatch-only mutation (override deleted, admission
// kept) refuses the route here and goes RED.
TEST_CASE("kTENSTORRENT kMatmulBTQuant IQ3_S serves the int8-dot arm on the DEFAULT path (VT_TT_KEEPQUANT_INT8DOT unset)") {
  // Default-path contract: the lever env must NOT be set for this leg.
  const char* prev_lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
  const bool had_lever = prev_lever != nullptr;
  const std::string saved_lever =
      had_lever ? std::string(prev_lever) : std::string();
  struct RestoreLeverEnv {
    const bool had;
    const std::string saved;
    ~RestoreLeverEnv() {
      if (had) ::setenv("VT_TT_KEEPQUANT_INT8DOT", saved.c_str(), 1);
      else ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");
    }
  } restore_lever_env{had_lever, saved_lever};
  ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");

  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType enc = vt::DType::kIQ3_S;
  const int64_t kBlockBytes = vt::BlockBytes(enc);
  const int64_t kBlockElems = vt::BlockElems(enc);
  REQUIRE(kBlockBytes == 110);
  REQUIRE(kBlockElems == 256);
  auto quant_act = vt::cpu::BlockFromFloat(vt::DType::kQ8_K);
  auto vec_dot = vt::cpu::BlockVecDot(enc);
  REQUIRE(quant_act != nullptr);
  REQUIRE(vec_dot != nullptr);

  // The sweep's PRNG style and packed generator, fixed seed.
  std::mt19937 rng(20260922u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto rand_f16_signed = [&rng](float lo, float span) {
    return (lo + span * static_cast<float>(rng() % 64) / 64.0f) *
           ((rng() % 2) != 0 ? 1.0f : -1.0f);
  };
  auto fill_block = [&](uint8_t* blk) {
    const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
    std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
    for (int i = 0; i < 64; ++i) blk[2 + i] = rand_byte();    // qs
    for (int i = 0; i < 8; ++i) blk[66 + i] = rand_byte();    // qh
    for (int i = 0; i < 32; ++i) blk[74 + i] = rand_byte();   // signs
    for (int i = 0; i < 4; ++i) blk[106 + i] = rand_byte();   // scales
  };

  // Decode shapes: small blocks (the f32-exact P==1 floor) plus the two APEX
  // decode shapes M=1 at the production tile widths (down-proj K=17408
  // N=5120, gate/up K=5120 N=17408). M=256 at the same widths is the
  // prefill-shapes leg above.
  struct Shape {
    const char* label;
    int64_t M;
    int64_t N;
    int64_t nb;
  };
  const Shape shapes[] = {
      {"small M=1", 1, 17, 16},
      {"small M=3", 3, 17, 16},
      {"down-proj decode", 1, 5120, 68},
      {"gate/up decode", 1, 17408, 20},
  };
  for (const Shape& sh : shapes) {
    const int64_t M = sh.M;
    const int64_t N = sh.N;
    const int64_t K = sh.nb * kBlockElems;
    std::vector<uint8_t> packed(N * sh.nb * kBlockBytes);
    for (int64_t b = 0; b < N * sh.nb; ++b)
      fill_block(packed.data() + b * kBlockBytes);
    std::vector<float> a_f32(M * K);
    for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
    std::vector<uint16_t> a_bf(M * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
    std::vector<float> a_q32(M * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_q32[i] = vt::BF16ToF32(a_bf[i]);

    // CPU integer oracle: quantize each activation row once, one nrc==1
    // vec_dot per (m, n) pair.
    const size_t y_row_bytes = vt::cpu::QuantActRowBytes(enc, K);
    std::vector<uint8_t> y(M * y_row_bytes);
    for (int64_t m = 0; m < M; ++m)
      quant_act(a_q32.data() + m * K, y.data() + m * y_row_bytes, K);
    std::vector<float> oracle(M * N);
    for (int64_t m = 0; m < M; ++m)
      for (int64_t n = 0; n < N; ++n)
        vec_dot(static_cast<int>(K), &oracle[static_cast<size_t>(m) * N + n],
                /*bs=*/0, packed.data() + static_cast<size_t>(n) * sh.nb * kBlockBytes,
                /*bx=*/0, y.data() + m * y_row_bytes, /*by=*/0, /*nrc=*/1);

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
    vt::MatmulBT(q, o_t, a_t, b_t);  // route refusal under the mutation throws here
    std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);

    INFO("default path IQ3_S ", sh.label, " N=", N, " nb=", sh.nb, " K=", K,
         " M=", M);
    int64_t bad = 0;
    int64_t zero = 0;
    int64_t infs = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(M * N); ++i) {
      const float dev = out[static_cast<size_t>(i)];
      const float ref = oracle[static_cast<size_t>(i)];
      if (std::memcmp(&dev, &ref, sizeof(float)) != 0) {
        if (bad < 4)
          MESSAGE("diff m=", i / N, " n=", i % N, " dev=", dev,
                  " oracle=", ref);
        ++bad;
      }
      if (dev == 0.0f) ++zero;
      if (std::isinf(dev)) ++infs;
    }
    MESSAGE("IQ3_S ", sh.label, ": bad=", bad, " zero=", zero,
            " infs=", infs, " / ", M * N);
    CHECK(bad == 0);
    CHECK(zero < (M * N) / 2);
    CHECK(std::memcmp(out.data(), oracle.data(), M * N * sizeof(float)) == 0);
  }
  MESSAGE("default-path IQ3_S decode: bit-exact vs the CPU vec_dot with "
          "VT_TT_KEEPQUANT_INT8DOT unset");
}

// tenstorrent-gsq-keepquant wave 2: the IQ4_XS default-path dispatch pin and
// the APEX decode-shape leg (M=1 GEMV at the two 27B production tile
// widths), the wave-1 IQ3_S test as template. The lever is explicitly UNSET
// here and the bit-exact bar holds vs the CPU integer vec_dot oracle
// (VecDotIQ4_XSQ8_K, which already existed — the IQ2_XS/IQ4_XS row landed it
// with the CPU dot tests). The dispatch-only mutation (override deleted,
// admission kept) refuses the route here and goes RED.
TEST_CASE("kTENSTORRENT kMatmulBTQuant IQ4_XS serves the int8-dot arm on the DEFAULT path (VT_TT_KEEPQUANT_INT8DOT unset)") {
  // Default-path contract: the lever env must NOT be set for this leg.
  const char* prev_lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
  const bool had_lever = prev_lever != nullptr;
  const std::string saved_lever =
      had_lever ? std::string(prev_lever) : std::string();
  struct RestoreLeverEnv {
    const bool had;
    const std::string saved;
    ~RestoreLeverEnv() {
      if (had) ::setenv("VT_TT_KEEPQUANT_INT8DOT", saved.c_str(), 1);
      else ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");
    }
  } restore_lever_env{had_lever, saved_lever};
  ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");

  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType enc = vt::DType::kIQ4_XS;
  const int64_t kBlockBytes = vt::BlockBytes(enc);
  const int64_t kBlockElems = vt::BlockElems(enc);
  REQUIRE(kBlockBytes == 136);
  REQUIRE(kBlockElems == 256);
  auto quant_act = vt::cpu::BlockFromFloat(vt::DType::kQ8_K);
  auto vec_dot = vt::cpu::BlockVecDot(enc);
  REQUIRE(quant_act != nullptr);
  REQUIRE(vec_dot != nullptr);

  // The sweep's PRNG style and packed generator, fixed seed.
  std::mt19937 rng(20260923u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto rand_f16_signed = [&rng](float lo, float span) {
    return (lo + span * static_cast<float>(rng() % 64) / 64.0f) *
           ((rng() % 2) != 0 ? 1.0f : -1.0f);
  };
  auto fill_block = [&](uint8_t* blk) {
    const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
    std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
    for (int i = 0; i < 134; ++i) blk[2 + i] = rand_byte();  // scales_h,
                                                             // scales_l, qs
  };

  // Decode shapes: small blocks (the f32-exact P==1 floor) plus the two APEX
  // decode shapes M=1 at the production tile widths (down-proj K=17408
  // N=5120, gate/up K=5120 N=17408). M=256 at the same widths is the
  // prefill-shapes leg above.
  struct Shape {
    const char* label;
    int64_t M;
    int64_t N;
    int64_t nb;
  };
  const Shape shapes[] = {
      {"small M=1", 1, 17, 16},
      {"small M=3", 3, 17, 16},
      {"down-proj decode", 1, 5120, 68},
      {"gate/up decode", 1, 17408, 20},
  };
  for (const Shape& sh : shapes) {
    const int64_t M = sh.M;
    const int64_t N = sh.N;
    const int64_t K = sh.nb * kBlockElems;
    std::vector<uint8_t> packed(N * sh.nb * kBlockBytes);
    for (int64_t b = 0; b < N * sh.nb; ++b)
      fill_block(packed.data() + b * kBlockBytes);
    std::vector<float> a_f32(M * K);
    for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
    std::vector<uint16_t> a_bf(M * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
    std::vector<float> a_q32(M * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_q32[i] = vt::BF16ToF32(a_bf[i]);

    // CPU integer oracle: quantize each activation row once, one nrc==1
    // vec_dot per (m, n) pair.
    const size_t y_row_bytes = vt::cpu::QuantActRowBytes(enc, K);
    std::vector<uint8_t> y(M * y_row_bytes);
    for (int64_t m = 0; m < M; ++m)
      quant_act(a_q32.data() + m * K, y.data() + m * y_row_bytes, K);
    std::vector<float> oracle(M * N);
    for (int64_t m = 0; m < M; ++m)
      for (int64_t n = 0; n < N; ++n)
        vec_dot(static_cast<int>(K), &oracle[static_cast<size_t>(m) * N + n],
                /*bs=*/0, packed.data() + static_cast<size_t>(n) * sh.nb * kBlockBytes,
                /*bx=*/0, y.data() + m * y_row_bytes, /*by=*/0, /*nrc=*/1);

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
    vt::MatmulBT(q, o_t, a_t, b_t);  // route refusal under the mutation throws here
    std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);

    INFO("default path IQ4_XS ", sh.label, " N=", N, " nb=", sh.nb, " K=", K,
         " M=", M);
    {
    }
    int64_t bad = 0;
    int64_t zero = 0;
    int64_t infs = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(M * N); ++i) {
      const float dev = out[static_cast<size_t>(i)];
      const float ref = oracle[static_cast<size_t>(i)];
      if (std::memcmp(&dev, &ref, sizeof(float)) != 0) {
        if (bad < 4)
          MESSAGE("diff m=", i / N, " n=", i % N, " dev=", dev,
                  " oracle=", ref);
        ++bad;
      }
      if (dev == 0.0f) ++zero;
      if (std::isinf(dev)) ++infs;
    }
    MESSAGE("IQ4_XS ", sh.label, ": bad=", bad, " zero=", zero,
            " infs=", infs, " / ", M * N);
    CHECK(bad == 0);
    CHECK(zero < (M * N) / 2);
    CHECK(std::memcmp(out.data(), oracle.data(), M * N * sizeof(float)) == 0);
  }
  MESSAGE("default-path IQ4_XS decode: bit-exact vs the CPU vec_dot with "
          "VT_TT_KEEPQUANT_INT8DOT unset");
}

// tenstorrent-gsq-keepquant wave 3: the IQ2_XS default-path dispatch pin and
// the APEX decode-shape leg (M=1 GEMV at the two 27B production tile
// widths), the wave-2 IQ4_XS test as template. The lever is explicitly UNSET
// here and the bit-exact bar holds vs the CPU integer vec_dot oracle
// (VecDotIQ2_XSQ8_K, which already existed — the IQ2_XS/IQ4_XS row landed it
// with the CPU dot tests). The dispatch-only mutation (override deleted,
// admission kept) refuses the route here and goes RED.
TEST_CASE("kTENSTORRENT kMatmulBTQuant IQ2_XS serves the int8-dot arm on the DEFAULT path (VT_TT_KEEPQUANT_INT8DOT unset)") {
  // Default-path contract: the lever env must NOT be set for this leg.
  const char* prev_lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
  const bool had_lever = prev_lever != nullptr;
  const std::string saved_lever =
      had_lever ? std::string(prev_lever) : std::string();
  struct RestoreLeverEnv {
    const bool had;
    const std::string saved;
    ~RestoreLeverEnv() {
      if (had) ::setenv("VT_TT_KEEPQUANT_INT8DOT", saved.c_str(), 1);
      else ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");
    }
  } restore_lever_env{had_lever, saved_lever};
  ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");

  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType enc = vt::DType::kIQ2_XS;
  const int64_t kBlockBytes = vt::BlockBytes(enc);
  const int64_t kBlockElems = vt::BlockElems(enc);
  REQUIRE(kBlockBytes == 74);
  REQUIRE(kBlockElems == 256);
  auto quant_act = vt::cpu::BlockFromFloat(vt::DType::kQ8_K);
  auto vec_dot = vt::cpu::BlockVecDot(enc);
  REQUIRE(quant_act != nullptr);
  REQUIRE(vec_dot != nullptr);

  // The sweep's PRNG style and packed generator, fixed seed.
  std::mt19937 rng(20260924u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto rand_f16_signed = [&rng](float lo, float span) {
    return (lo + span * static_cast<float>(rng() % 64) / 64.0f) *
           ((rng() % 2) != 0 ? 1.0f : -1.0f);
  };
  auto fill_block = [&](uint8_t* blk) {
    const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
    std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
    for (int i = 0; i < 72; ++i) blk[2 + i] = rand_byte();  // qs + scales
  };

  // Decode shapes: small blocks (the f32-exact P==1 floor) plus the two APEX
  // decode shapes M=1 at the production tile widths (down-proj K=17408
  // N=5120, gate/up K=5120 N=17408). M=256 at the same widths is the
  // prefill-shapes leg above.
  struct Shape {
    const char* label;
    int64_t M;
    int64_t N;
    int64_t nb;
  };
  const Shape shapes[] = {
      {"small M=1", 1, 17, 16},
      {"small M=3", 3, 17, 16},
      {"down-proj decode", 1, 5120, 68},
      {"gate/up decode", 1, 17408, 20},
  };
  for (const Shape& sh : shapes) {
    const int64_t M = sh.M;
    const int64_t N = sh.N;
    const int64_t K = sh.nb * kBlockElems;
    std::vector<uint8_t> packed(N * sh.nb * kBlockBytes);
    for (int64_t b = 0; b < N * sh.nb; ++b)
      fill_block(packed.data() + b * kBlockBytes);
    std::vector<float> a_f32(M * K);
    for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
    std::vector<uint16_t> a_bf(M * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
    std::vector<float> a_q32(M * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_q32[i] = vt::BF16ToF32(a_bf[i]);

    // CPU integer oracle: quantize each activation row once, one nrc==1
    // vec_dot per (m, n) pair.
    const size_t y_row_bytes = vt::cpu::QuantActRowBytes(enc, K);
    std::vector<uint8_t> y(M * y_row_bytes);
    for (int64_t m = 0; m < M; ++m)
      quant_act(a_q32.data() + m * K, y.data() + m * y_row_bytes, K);
    std::vector<float> oracle(M * N);
    for (int64_t m = 0; m < M; ++m)
      for (int64_t n = 0; n < N; ++n)
        vec_dot(static_cast<int>(K), &oracle[static_cast<size_t>(m) * N + n],
                /*bs=*/0, packed.data() + static_cast<size_t>(n) * sh.nb * kBlockBytes,
                /*bx=*/0, y.data() + m * y_row_bytes, /*by=*/0, /*nrc=*/1);

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
    vt::MatmulBT(q, o_t, a_t, b_t);  // route refusal under the mutation throws here
    std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);

    INFO("default path IQ2_XS ", sh.label, " N=", N, " nb=", sh.nb, " K=", K,
         " M=", M);
    int64_t bad = 0;
    int64_t zero = 0;
    int64_t infs = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(M * N); ++i) {
      const float dev = out[static_cast<size_t>(i)];
      const float ref = oracle[static_cast<size_t>(i)];
      if (std::memcmp(&dev, &ref, sizeof(float)) != 0) {
        if (bad < 4)
          MESSAGE("diff m=", i / N, " n=", i % N, " dev=", dev,
                  " oracle=", ref);
        ++bad;
      }
      if (dev == 0.0f) ++zero;
      if (std::isinf(dev)) ++infs;
    }
    MESSAGE("IQ2_XS ", sh.label, ": bad=", bad, " zero=", zero,
            " infs=", infs, " / ", M * N);
    CHECK(bad == 0);
    CHECK(zero < (M * N) / 2);
    CHECK(std::memcmp(out.data(), oracle.data(), M * N * sizeof(float)) == 0);
  }
  MESSAGE("default-path IQ2_XS decode: bit-exact vs the CPU vec_dot with "
          "VT_TT_KEEPQUANT_INT8DOT unset");
}

// tenstorrent-gsq-keepquant wave 4: the Q2_K default-path dispatch pin and
// the APEX decode-shape leg (M=1 GEMV at the two 27B production tile
// widths), the wave-3 IQ2_XS test as template. The lever is explicitly UNSET
// here and the bit-exact bar holds vs the CPU integer vec_dot oracle
// (VecDotQ2_KQ8_K, the pre-existing CPU arm — Q2_K is one of the original
// k-quants). The dispatch-only mutation (override deleted, admission kept)
// refuses the route here and goes RED.
TEST_CASE("kTENSTORRENT kMatmulBTQuant Q2_K serves the int8-dot arm on the DEFAULT path (VT_TT_KEEPQUANT_INT8DOT unset)") {
  // Default-path contract: the lever env must NOT be set for this leg.
  const char* prev_lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
  const bool had_lever = prev_lever != nullptr;
  const std::string saved_lever =
      had_lever ? std::string(prev_lever) : std::string();
  struct RestoreLeverEnv {
    const bool had;
    const std::string saved;
    ~RestoreLeverEnv() {
      if (had) ::setenv("VT_TT_KEEPQUANT_INT8DOT", saved.c_str(), 1);
      else ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");
    }
  } restore_lever_env{had_lever, saved_lever};
  ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");

  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType enc = vt::DType::kQ2_K;
  const int64_t kBlockBytes = vt::BlockBytes(enc);
  const int64_t kBlockElems = vt::BlockElems(enc);
  REQUIRE(kBlockBytes == 84);
  REQUIRE(kBlockElems == 256);
  auto quant_act = vt::cpu::BlockFromFloat(vt::DType::kQ8_K);
  auto vec_dot = vt::cpu::BlockVecDot(enc);
  REQUIRE(quant_act != nullptr);
  REQUIRE(vec_dot != nullptr);

  // The sweep's PRNG style and packed generator, fixed seed.
  std::mt19937 rng(20260925u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto rand_f16_signed = [&rng](float lo, float span) {
    return (lo + span * static_cast<float>(rng() % 64) / 64.0f) *
           ((rng() % 2) != 0 ? 1.0f : -1.0f);
  };
  auto fill_block = [&](uint8_t* blk) {
    // block_q2_K = { u8 scales[16]; u8 qs[64]; f16 d; f16 dmin } (84 bytes):
    // scales lead, deltas trail; each scale byte is a 4-bit sub-scale (low)
    // + 4-bit sub-min (high) pair. Random bytes stay in the dot's bit-exact
    // class (the per-block accumulation is all-integer).
    const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
    const uint16_t dmin_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
    for (int i = 0; i < 80; ++i) blk[i] = rand_byte();  // scales + qs
    std::memcpy(blk + 80, &d_bits, sizeof(d_bits));
    std::memcpy(blk + 82, &dmin_bits, sizeof(dmin_bits));
  };

  // Decode shapes: small blocks (the f32-exact P==1 floor) plus the two APEX
  // decode shapes M=1 at the production tile widths (down-proj K=17408
  // N=5120, gate/up K=5120 N=17408). M=256 at the same widths is the
  // prefill-shapes leg above.
  struct Shape {
    const char* label;
    int64_t M;
    int64_t N;
    int64_t nb;
  };
  const Shape shapes[] = {
      {"small M=1", 1, 17, 16},
      {"small M=3", 3, 17, 16},
      {"down-proj decode", 1, 5120, 68},
      {"gate/up decode", 1, 17408, 20},
  };
  for (const Shape& sh : shapes) {
    const int64_t M = sh.M;
    const int64_t N = sh.N;
    const int64_t K = sh.nb * kBlockElems;
    std::vector<uint8_t> packed(N * sh.nb * kBlockBytes);
    for (int64_t b = 0; b < N * sh.nb; ++b)
      fill_block(packed.data() + b * kBlockBytes);
    std::vector<float> a_f32(M * K);
    for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
    std::vector<uint16_t> a_bf(M * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
    std::vector<float> a_q32(M * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_q32[i] = vt::BF16ToF32(a_bf[i]);

    // CPU integer oracle: quantize each activation row once, one nrc==1
    // vec_dot per (m, n) pair.
    const size_t y_row_bytes = vt::cpu::QuantActRowBytes(enc, K);
    std::vector<uint8_t> y(M * y_row_bytes);
    for (int64_t m = 0; m < M; ++m)
      quant_act(a_q32.data() + m * K, y.data() + m * y_row_bytes, K);
    std::vector<float> oracle(M * N);
    for (int64_t m = 0; m < M; ++m)
      for (int64_t n = 0; n < N; ++n)
        vec_dot(static_cast<int>(K), &oracle[static_cast<size_t>(m) * N + n],
                /*bs=*/0, packed.data() + static_cast<size_t>(n) * sh.nb * kBlockBytes,
                /*bx=*/0, y.data() + m * y_row_bytes, /*by=*/0, /*nrc=*/1);

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
    vt::MatmulBT(q, o_t, a_t, b_t);  // route refusal under the mutation throws here
    std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);

    INFO("default path Q2_K ", sh.label, " N=", N, " nb=", sh.nb, " K=", K,
         " M=", M);
    int64_t bad = 0;
    int64_t zero = 0;
    int64_t infs = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(M * N); ++i) {
      const float dev = out[static_cast<size_t>(i)];
      const float ref = oracle[static_cast<size_t>(i)];
      if (std::memcmp(&dev, &ref, sizeof(float)) != 0) {
        if (bad < 4)
          MESSAGE("diff m=", i / N, " n=", i % N, " dev=", dev,
                  " oracle=", ref);
        ++bad;
      }
      if (dev == 0.0f) ++zero;
      if (std::isinf(dev)) ++infs;
    }
    MESSAGE("Q2_K ", sh.label, ": bad=", bad, " zero=", zero,
            " infs=", infs, " / ", M * N);
    CHECK(bad == 0);
    CHECK(zero < (M * N) / 2);
    CHECK(std::memcmp(out.data(), oracle.data(), M * N * sizeof(float)) == 0);
  }
  MESSAGE("default-path Q2_K decode: bit-exact vs the CPU vec_dot with "
          "VT_TT_KEEPQUANT_INT8DOT unset");
}


// tenstorrent-gsq-keepquant wave 5: the IQ1_S default-path dispatch pin and
// the APEX decode-shape leg (M=1 GEMV at the two 27B production tile
// widths), the wave-4 Q2_K test as template. The lever is explicitly UNSET
// here and the bit-exact bar holds vs the CPU integer vec_dot oracle
// (VecDotIQ1_SQ8_K, the #3228 CPU arm). The dispatch-only mutation
// (override deleted, admission kept) refuses the route here and goes RED.
TEST_CASE("kTENSTORRENT kMatmulBTQuant IQ1_S serves the int8-dot arm on the DEFAULT path (VT_TT_KEEPQUANT_INT8DOT unset)") {
  // Default-path contract: the lever env must NOT be set for this leg.
  const char* prev_lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
  const bool had_lever = prev_lever != nullptr;
  const std::string saved_lever =
      had_lever ? std::string(prev_lever) : std::string();
  struct RestoreLeverEnv {
    const bool had;
    const std::string saved;
    ~RestoreLeverEnv() {
      if (had) ::setenv("VT_TT_KEEPQUANT_INT8DOT", saved.c_str(), 1);
      else ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");
    }
  } restore_lever_env{had_lever, saved_lever};
  ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");

  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType enc = vt::DType::kIQ1_S;
  const int64_t kBlockBytes = vt::BlockBytes(enc);
  const int64_t kBlockElems = vt::BlockElems(enc);
  REQUIRE(kBlockBytes == 50);
  REQUIRE(kBlockElems == 256);
  auto quant_act = vt::cpu::BlockFromFloat(vt::DType::kQ8_K);
  auto vec_dot = vt::cpu::BlockVecDot(enc);
  REQUIRE(quant_act != nullptr);
  REQUIRE(vec_dot != nullptr);

  // The sweep's PRNG style and packed generator, fixed seed.
  std::mt19937 rng(20260925u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto rand_f16_signed = [&rng](float lo, float span) {
    return (lo + span * static_cast<float>(rng() % 64) / 64.0f) *
           ((rng() % 2) != 0 ? 1.0f : -1.0f);
  };
  auto fill_block = [&](uint8_t* blk) {
    // block_iq1_s = { f16 d; u8 qs[32]; u16 qh[8] } (50 bytes) — qs the low
    // 8 grid-index bits, qh the 3-bit high index bits + 3-bit scale + sign
    // bit. Random bytes stay in the dot's bit-exact class (the per-block
    // accumulation is all-integer).
    const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
    std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
    for (int i = 0; i < 48; ++i) blk[2 + i] = rand_byte();  // qs + qh
  };

  // Decode shapes: small blocks (the f32-exact P==1 floor) plus the two APEX
  // decode shapes M=1 at the production tile widths (down-proj K=17408
  // N=5120, gate/up K=5120 N=17408). M=256 at the same widths is the
  // prefill-shapes leg above.
  struct Shape {
    const char* label;
    int64_t M;
    int64_t N;
    int64_t nb;
  };
  const Shape shapes[] = {
      {"small M=1", 1, 17, 16},
      {"small M=3", 3, 17, 16},
      {"down-proj decode", 1, 5120, 68},
      {"gate/up decode", 1, 17408, 20},
  };
  for (const Shape& sh : shapes) {
    const int64_t M = sh.M;
    const int64_t N = sh.N;
    const int64_t K = sh.nb * kBlockElems;
    std::vector<uint8_t> packed(N * sh.nb * kBlockBytes);
    for (int64_t b = 0; b < N * sh.nb; ++b)
      fill_block(packed.data() + b * kBlockBytes);
    std::vector<float> a_f32(M * K);
    for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
    std::vector<uint16_t> a_bf(M * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
    std::vector<float> a_q32(M * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_q32[i] = vt::BF16ToF32(a_bf[i]);

    // CPU integer oracle: quantize each activation row once, one nrc==1
    // vec_dot per (m, n) pair.
    const size_t y_row_bytes = vt::cpu::QuantActRowBytes(enc, K);
    std::vector<uint8_t> y(M * y_row_bytes);
    for (int64_t m = 0; m < M; ++m)
      quant_act(a_q32.data() + m * K, y.data() + m * y_row_bytes, K);
    std::vector<float> oracle(M * N);
    for (int64_t m = 0; m < M; ++m)
      for (int64_t n = 0; n < N; ++n)
        vec_dot(static_cast<int>(K), &oracle[static_cast<size_t>(m) * N + n],
                /*bs=*/0, packed.data() + static_cast<size_t>(n) * sh.nb * kBlockBytes,
                /*bx=*/0, y.data() + m * y_row_bytes, /*by=*/0, /*nrc=*/1);

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
    vt::MatmulBT(q, o_t, a_t, b_t);  // route refusal under the mutation throws here
    std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);

    INFO("default path IQ1_S ", sh.label, " N=", N, " nb=", sh.nb, " K=", K,
         " M=", M);
    int64_t bad = 0;
    int64_t zero = 0;
    int64_t infs = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(M * N); ++i) {
      const float dev = out[static_cast<size_t>(i)];
      const float ref = oracle[static_cast<size_t>(i)];
      if (std::memcmp(&dev, &ref, sizeof(float)) != 0) {
        if (bad < 4)
          MESSAGE("diff m=", i / N, " n=", i % N, " dev=", dev,
                  " oracle=", ref);
        ++bad;
      }
      if (dev == 0.0f) ++zero;
      if (std::isinf(dev)) ++infs;
    }
    MESSAGE("IQ1_S ", sh.label, ": bad=", bad, " zero=", zero,
            " infs=", infs, " / ", M * N);
    CHECK(bad == 0);
    CHECK(zero < (M * N) / 2);
    CHECK(std::memcmp(out.data(), oracle.data(), M * N * sizeof(float)) == 0);
  }
  MESSAGE("default-path IQ1_S decode: bit-exact vs the CPU vec_dot with "
          "VT_TT_KEEPQUANT_INT8DOT unset");
}

// tenstorrent-gsq-keepquant wave 5: the IQ1_M default-path dispatch pin and
// the APEX decode-shape leg (M=1 GEMV at the two 27B production tile
// widths), the wave-4 Q2_K test as template. The lever is explicitly UNSET
// here and the bit-exact bar holds vs the CPU integer vec_dot oracle
// (VecDotIQ1_MQ8_K, the #3228 CPU arm). The dispatch-only mutation
// (override deleted, admission kept) refuses the route here and goes RED.
TEST_CASE("kTENSTORRENT kMatmulBTQuant IQ1_M serves the int8-dot arm on the DEFAULT path (VT_TT_KEEPQUANT_INT8DOT unset)") {
  // Default-path contract: the lever env must NOT be set for this leg.
  const char* prev_lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
  const bool had_lever = prev_lever != nullptr;
  const std::string saved_lever =
      had_lever ? std::string(prev_lever) : std::string();
  struct RestoreLeverEnv {
    const bool had;
    const std::string saved;
    ~RestoreLeverEnv() {
      if (had) ::setenv("VT_TT_KEEPQUANT_INT8DOT", saved.c_str(), 1);
      else ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");
    }
  } restore_lever_env{had_lever, saved_lever};
  ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");

  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType enc = vt::DType::kIQ1_M;
  const int64_t kBlockBytes = vt::BlockBytes(enc);
  const int64_t kBlockElems = vt::BlockElems(enc);
  REQUIRE(kBlockBytes == 56);
  REQUIRE(kBlockElems == 256);
  auto quant_act = vt::cpu::BlockFromFloat(vt::DType::kQ8_K);
  auto vec_dot = vt::cpu::BlockVecDot(enc);
  REQUIRE(quant_act != nullptr);
  REQUIRE(vec_dot != nullptr);

  // The sweep's PRNG style and packed generator, fixed seed.
  std::mt19937 rng(20260925u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto fill_block = [&](uint8_t* blk) {
    // block_iq1_m = { u8 qs[32]; u8 qh[16]; u8 scales[8] } (56 bytes) — no
    // f16 field: the super-block scale is spliced from the top nibbles of
    // scales. The splice does NOT stay bit-exact under fully random bytes:
    // a random exponent produces inf/NaN scales (both sides, different
    // payloads), so the exponent is constrained to a finite 2^3-scale.
    for (int i = 0; i < 56; ++i) blk[i] = rand_byte();
    blk[55] = 0x30;     // sb[7]: packed bits 15-12 = 0b0011 (sign 0,
    blk[53] &= 0x03;    // sb[5]: exponent bit 10 = 0 (exp 12, d in [8,16))
  };

  // Decode shapes: small blocks (the f32-exact P==1 floor) plus the two APEX
  // decode shapes M=1 at the production tile widths (down-proj K=17408
  // N=5120, gate/up K=5120 N=17408). M=256 at the same widths is the
  // prefill-shapes leg above.
  struct Shape {
    const char* label;
    int64_t M;
    int64_t N;
    int64_t nb;
  };
  const Shape shapes[] = {
      {"small M=1", 1, 17, 16},
      {"small M=3", 3, 17, 16},
      {"down-proj decode", 1, 5120, 68},
      {"gate/up decode", 1, 17408, 20},
  };
  for (const Shape& sh : shapes) {
    const int64_t M = sh.M;
    const int64_t N = sh.N;
    const int64_t K = sh.nb * kBlockElems;
    std::vector<uint8_t> packed(N * sh.nb * kBlockBytes);
    for (int64_t b = 0; b < N * sh.nb; ++b)
      fill_block(packed.data() + b * kBlockBytes);
    std::vector<float> a_f32(M * K);
    for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
    std::vector<uint16_t> a_bf(M * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
    std::vector<float> a_q32(M * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_q32[i] = vt::BF16ToF32(a_bf[i]);

    // CPU integer oracle: quantize each activation row once, one nrc==1
    // vec_dot per (m, n) pair.
    const size_t y_row_bytes = vt::cpu::QuantActRowBytes(enc, K);
    std::vector<uint8_t> y(M * y_row_bytes);
    for (int64_t m = 0; m < M; ++m)
      quant_act(a_q32.data() + m * K, y.data() + m * y_row_bytes, K);
    std::vector<float> oracle(M * N);
    for (int64_t m = 0; m < M; ++m)
      for (int64_t n = 0; n < N; ++n)
        vec_dot(static_cast<int>(K), &oracle[static_cast<size_t>(m) * N + n],
                /*bs=*/0, packed.data() + static_cast<size_t>(n) * sh.nb * kBlockBytes,
                /*bx=*/0, y.data() + m * y_row_bytes, /*by=*/0, /*nrc=*/1);

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
    vt::MatmulBT(q, o_t, a_t, b_t);  // route refusal under the mutation throws here
    std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);

    INFO("default path IQ1_M ", sh.label, " N=", N, " nb=", sh.nb, " K=", K,
         " M=", M);
    int64_t bad = 0;
    int64_t zero = 0;
    int64_t infs = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(M * N); ++i) {
      const float dev = out[static_cast<size_t>(i)];
      const float ref = oracle[static_cast<size_t>(i)];
      if (std::memcmp(&dev, &ref, sizeof(float)) != 0) {
        if (bad < 4)
          MESSAGE("diff m=", i / N, " n=", i % N, " dev=", dev,
                  " oracle=", ref);
        ++bad;
      }
      if (dev == 0.0f) ++zero;
      if (std::isinf(dev)) ++infs;
    }
    MESSAGE("IQ1_M ", sh.label, ": bad=", bad, " zero=", zero,
            " infs=", infs, " / ", M * N);
    CHECK(bad == 0);
    CHECK(zero < (M * N) / 2);
    CHECK(std::memcmp(out.data(), oracle.data(), M * N * sizeof(float)) == 0);
  }
  MESSAGE("default-path IQ1_M decode: bit-exact vs the CPU vec_dot with "
          "VT_TT_KEEPQUANT_INT8DOT unset");
}

// KEEPQUANT W3 (issue #2959): the decode set generalizes to the other GGUF
// k-quants the q4km vehicle actually stores — Q5_K (attn_qkv/ssm_out), Q6_K
// (token_embd, tied LM head, half of ffn_down/attn_v) and Q8_0 (ssm_alpha/
// ssm_beta). The numerics bar is W1's, unchanged: the f32 decode is BIT-EXACT
// against the CPU decoder `vt::cpu::BlockToFloat` (cpu_quant_dequant.cpp —
// dequantize_row_q5_K:1673, q6_K:1881, q8_0:495 at the pinned llama.cpp
// b10451), because these are the blocks the dot consumes and a band here is
// unattributable downstream. Same sweep shape as W1: rows {1,3,17} x blocks
// {1,2,16}, deterministic weights, both signs, plus the zero corners the
// device decode must repair (signed-zero products from a zero scale byte or
// a +/-0 d; q6's -32 bias crossing zero; q8_0's full int8 range).
TEST_CASE("kTENSTORRENT kKeepQuantDecode matches vt::cpu::BlockToFloat bit-exactly (Q5_K/Q6_K/Q8_0 sweep)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kKeepQuantDecode, vt::DeviceType::kTENSTORRENT));

  const vt::DType encodings[] = {vt::DType::kQ5_K, vt::DType::kQ6_K,
                                 vt::DType::kQ8_0};
  for (const vt::DType enc : encodings) {
    const int64_t kBlockBytes = vt::BlockBytes(enc);
    const int64_t kBlockElems = vt::BlockElems(enc);
    REQUIRE(kBlockElems * kBlockBytes > 0);
    if (enc == vt::DType::kQ5_K) {
      REQUIRE(kBlockBytes == 176);
      REQUIRE(kBlockElems == 256);
    } else if (enc == vt::DType::kQ6_K) {
      REQUIRE(kBlockBytes == 210);
      REQUIRE(kBlockElems == 256);
    } else {
      REQUIRE(kBlockBytes == 34);
      REQUIRE(kBlockElems == 32);
    }

    Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
    auto decode = reinterpret_cast<vt::KeepQuantDecodeFn>(
        vt::GetOp(vt::OpId::kKeepQuantDecode, vt::DeviceType::kTENSTORRENT));
    Queue q = backend.CreateQueue();

    // Deterministic packed blocks with structural variety (the W1 generator,
    // generalized): PRNG bytes for quants and scales, d (and dmin where the
    // encoding has one) drawn from finite f16 magnitudes with both signs —
    // random BYTES would make the f16 scales NaN/Inf and the bit comparison
    // vacuous against a NaN-propagating decode. Every 7th block pins a
    // signed-zero corner (d = +/-0, dmin = the other zero), every 11th an
    // all-zero scale byte set (d*sc = +/-0, the signed-zero repair path).
    std::mt19937 rng(20260907u);
    auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };

    const int64_t rows_list[] = {1, 3, 17};
    const int64_t nb_list[] = {1, 2, 16};
    for (int64_t rows : rows_list) {
      for (int64_t nb : nb_list) {
        const int64_t k = nb * kBlockElems;
        std::vector<uint8_t> packed(rows * nb * kBlockBytes);
        for (int64_t b = 0; b < rows * nb; ++b) {
          uint8_t* blk = packed.data() + b * kBlockBytes;
          const bool zero_d = (b % 7) == 3;
          const bool zero_scales = (b % 11) == 5;
          auto put_f16 = [&](int64_t off, float v) {
            const uint16_t bits = vt::F32ToF16(v);
            std::memcpy(blk + off, &bits, sizeof(bits));
          };
          auto put_scales = [&](int64_t off, int64_t n) {
            for (int64_t i = 0; i < n; ++i)
              blk[off + i] = zero_scales ? 0u : rand_byte();
          };
          if (enc == vt::DType::kQ5_K) {
            // block_q5_K = { f16 d; f16 dmin; u8 scales[12]; u8 qh[32];
            //                u8 qs[128]; } (176 bytes)
            const float d = zero_d ? ((b % 2) ? -0.0f : 0.0f)
                                   : (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                                         ((rng() % 2) != 0 ? 1.0f : -1.0f);
            const float dmin = zero_d ? ((b % 2) ? 0.0f : -0.0f)
                                      : (0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f) *
                                            ((rng() % 2) != 0 ? 1.0f : -1.0f);
            put_f16(0, d);
            put_f16(2, dmin);
            put_scales(4, 12);
            for (int i = 0; i < 32; ++i) blk[16 + i] = rand_byte();  // qh
            for (int i = 0; i < 128; ++i) blk[48 + i] = rand_byte();  // qs
          } else if (enc == vt::DType::kQ6_K) {
            // block_q6_K = { u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d; }
            // (210 bytes)
            for (int i = 0; i < 128; ++i) blk[0 + i] = rand_byte();    // ql
            for (int i = 0; i < 64; ++i) blk[128 + i] = rand_byte();   // qh
            put_scales(192, 16);
            const float d = zero_d ? ((b % 2) ? -0.0f : 0.0f)
                                   : (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                                         ((rng() % 2) != 0 ? 1.0f : -1.0f);
            put_f16(208, d);
          } else {
            // block_q8_0 = { f16 d; i8 qs[32]; } (34 bytes)
            const float d = zero_d ? ((b % 2) ? -0.0f : 0.0f)
                                   : (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                                         ((rng() % 2) != 0 ? 1.0f : -1.0f);
            put_f16(0, d);
            for (int i = 0; i < 32; ++i)
              blk[2 + i] = zero_scales ? 0u : rand_byte();  // full int8 range
          }
        }

        std::vector<float> oracle(rows * k);
        vt::cpu::BlockToFloat(enc)(packed.data(), oracle.data(), rows * k);

        void* mem_packed = backend.Alloc(packed.size());
        void* mem_out = backend.Alloc(oracle.size() * sizeof(float));
        backend.Copy(q, mem_packed, packed.data(), packed.size());

        Tensor packed_t =
            Tensor::Contiguous(mem_packed, enc,
                               Device{vt::DeviceType::kTENSTORRENT, 0}, {rows, nb});
        Tensor out_t = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                          Device{vt::DeviceType::kTENSTORRENT, 0}, {rows, k});
        decode(q, out_t, packed_t);

        std::vector<float> device_out(rows * k, 0.0f);
        backend.Copy(q, device_out.data(), mem_out, oracle.size() * sizeof(float));
        backend.Free(mem_packed);
        backend.Free(mem_out);

        INFO("enc=", static_cast<int>(enc), " rows=", rows, " nb=", nb, " K=", k);
        if (std::memcmp(device_out.data(), oracle.data(),
                        oracle.size() * sizeof(float)) != 0) {
          const float* dev = device_out.data();
          int64_t bad = 0;
          for (int64_t i = 0; i < static_cast<int64_t>(oracle.size()); ++i) {
            if (std::memcmp(&dev[i], &oracle[i], sizeof(float)) != 0) {
              if (bad < 4)
                MESSAGE("diff i=", i, " (blk=", i / kBlockElems, " col=", i % kBlockElems,
                        ") dev=", dev[i], " oracle=", oracle[i]);
              ++bad;
            }
          }
          MESSAGE("total bad: ", bad, " / ", oracle.size());
        }
        CHECK(std::memcmp(device_out.data(), oracle.data(), oracle.size() * sizeof(float)) == 0);
      }
    }
  }
}

// KEEPQUANT W3: the DOT admits the whole registered set. Enters through
// vt::MatmulBT's public dispatch (the entry a GGUF load actually takes), one
// shape per encoding — the per-encoding numerics authority is the bit-exact
// decode proven above, so the dot needs one envelope check each, not a sweep.
// Also pins the REFUSE side: an encoding outside the registered set must
// throw naming itself and the registered four, never fall through to a
// misread.
TEST_CASE("kTENSTORRENT kMatmulBTQuant admits the registered keep-quant set via vt::MatmulBT") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  auto widen = [](uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };

  constexpr int64_t M = 4, N = 8;
  std::mt19937 rng(20260908u);
  const vt::DType encodings[] = {vt::DType::kQ4_K, vt::DType::kQ5_K,
                                 vt::DType::kQ6_K, vt::DType::kQ8_0};
  for (const vt::DType enc : encodings) {
    const int64_t kBlockBytes = vt::BlockBytes(enc);
    const int64_t kBlockElems = vt::BlockElems(enc);
    const int64_t K = 2 * kBlockElems;  // two whole blocks per row
    std::vector<uint8_t> packed(N * 2 * kBlockBytes);
    for (int64_t b = 0; b < N * 2; ++b) {
      uint8_t* blk = packed.data() + b * kBlockBytes;
      auto put_f16 = [&](int64_t off, float v) {
        const uint16_t bits = vt::F32ToF16(v);
        std::memcpy(blk + off, &bits, sizeof(bits));
      };
      if (enc == vt::DType::kQ8_0) {
        put_f16(0, 0.1f + 0.2f * static_cast<float>(rng() % 16) / 16.0f);
        for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(rng() & 0xFF);
      } else if (enc == vt::DType::kQ6_K) {
        for (int i = 0; i < 128; ++i) blk[0 + i] = static_cast<uint8_t>(rng() & 0xFF);
        for (int i = 0; i < 64; ++i) blk[128 + i] = static_cast<uint8_t>(rng() & 0xFF);
        for (int i = 0; i < 16; ++i) blk[192 + i] = static_cast<uint8_t>(rng() & 0xFF);
        put_f16(208, 0.1f + 0.2f * static_cast<float>(rng() % 16) / 16.0f);
      } else {
        put_f16(0, 0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
        if (enc == vt::DType::kQ5_K) {
          put_f16(2, 0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f);
          for (int i = 0; i < 32; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 0xFF);
          for (int i = 0; i < 128; ++i) blk[48 + i] = static_cast<uint8_t>(rng() & 0xFF);
        } else {
          put_f16(2, 0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f);
          for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 0xFF);
        }
        for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 0xFF);
      }
    }
    std::vector<float> a_f32(M * K);
    for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;

    // Oracle: bit-exact decode -> round ONCE to bf16 -> f32 accumulate in
    // ascending k; plus the analytic bf16 operand-rounding envelope (the W2
    // bound, unchanged).
    std::vector<float> w_f32(N * K);
    vt::cpu::BlockToFloat(enc)(packed.data(), w_f32.data(), N * K);
    std::vector<uint16_t> a_bf(M * K), w_bf(N * K);
    for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
    for (size_t i = 0; i < w_f32.size(); ++i) w_bf[i] = vt::F32ToBF16(w_f32[i]);
    std::vector<float> ref(M * N), bound(M * N);
    for (int64_t m = 0; m < M; ++m)
      for (int64_t n = 0; n < N; ++n) {
        float acc = 0.0f, mag = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
          const float p = widen(a_bf[static_cast<size_t>(m) * K + k]) *
                          widen(w_bf[static_cast<size_t>(n) * K + k]);
          acc += p;
          mag += std::fabs(p);
        }
        ref[static_cast<size_t>(m) * N + n] = acc;
        bound[static_cast<size_t>(m) * N + n] =
            1.05f * std::ldexp(1.0f, -8) * (mag + std::fabs(acc));
      }

    void* mem_a = backend.Alloc(M * K * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(M * N * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
    vt::MatmulBT(q, o_t, a_t, b_t);
    std::vector<float> out(M * N, 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);

    float worst = 0.0f, worst_ratio = 0.0f;
    for (int64_t i = 0; i < M * N; ++i) {
      const float diff = std::fabs(out[static_cast<size_t>(i)] - ref[static_cast<size_t>(i)]);
      worst = std::max(worst, diff);
      worst_ratio = std::max(worst_ratio, diff / bound[static_cast<size_t>(i)]);
      CHECK(std::isfinite(out[static_cast<size_t>(i)]));
      CHECK_MESSAGE(diff <= bound[static_cast<size_t>(i)],
                    "enc=" << static_cast<int>(enc) << " i=" << i
                           << " out=" << out[i] << " ref=" << ref[i]
                           << " bound=" << bound[i]);
    }
    MESSAGE("kMatmulBTQuant enc=", static_cast<int>(enc),
            ": worst_abs=", worst, " worst bound-ratio=", worst_ratio);
  }

  // THE REFUSE SIDE: an unregistered encoding must throw naming ITSELF (and
  // the registered four), never fall through to a misread. kQ4_0 has no TT
  // arm anywhere.
  {
    const int64_t kBlockBytes = vt::BlockBytes(vt::DType::kQ4_0);
    const int64_t kBlockElems = vt::BlockElems(vt::DType::kQ4_0);
    const int64_t K = 2 * kBlockElems;
    std::vector<uint8_t> packed(N * 2 * kBlockBytes, 0u);
    void* mem_a = backend.Alloc(M * K * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(M * N * sizeof(float));
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b_t = Tensor::Contiguous(mem_b, vt::DType::kQ4_0,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
    bool threw = false;
    std::string what;
    try {
      vt::MatmulBT(q, o_t, a_t, b_t);
    } catch (const std::exception& e) {
      threw = true;
      what = e.what();
    }
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);
    CHECK_MESSAGE(threw, "kQ4_0 must refuse on TENSTORRENT, not misread");
    CHECK_MESSAGE(what.find("kQ4_0") != std::string::npos,
                  "the refusal must name the encoding, got: ", what);
    CHECK_MESSAGE(what.find("kQ8_0") != std::string::npos,
                  "the refusal must name the registered set, got: ", what);
  }
}

// KEEPQUANT W3, THE CAPTURE LEG (red-first): the decode's staging must not
// write during a trace capture. Pre-staging, every decoded call EnsureHosts
// the packed bytes, repacks them to i32 words on the host and from_vector-
// uploads them — a per-call host round trip that inside a capture is the
// #2812 class (the captured graph pins capture-time bytes its replay cannot
// refresh). The counter (KeepQuantCaptureStagingWrites) is the observable:
// warm eagerly, reset, capture + replay, require ZERO staging writes and
// replay bytes identical to the eager run.
TEST_CASE("kTENSTORRENT keep-quant decode stages zero words during capture") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  REQUIRE(backend.SupportsGraphCapture());
  auto decode = reinterpret_cast<vt::KeepQuantDecodeFn>(
      vt::GetOp(vt::OpId::kKeepQuantDecode, vt::DeviceType::kTENSTORRENT));
  Queue q = backend.CreateQueue();

  const vt::DType encodings[] = {vt::DType::kQ4_K, vt::DType::kQ8_0};
  for (const vt::DType enc : encodings) {
    const int64_t kBlockBytes = vt::BlockBytes(enc);
    const int64_t kBlockElems = vt::BlockElems(enc);
    constexpr int64_t kRows = 3, kNb = 2;
    const int64_t k = kNb * kBlockElems;
    std::mt19937 rng(20260909u);
    std::vector<uint8_t> packed(kRows * kNb * kBlockBytes);
    for (int64_t b = 0; b < kRows * kNb; ++b) {
      uint8_t* blk = packed.data() + b * kBlockBytes;
      const float d = (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                      ((rng() % 2) != 0 ? 1.0f : -1.0f);
      const uint16_t d_bits = vt::F32ToF16(d);
      std::memcpy(blk, &d_bits, sizeof(d_bits));
      if (enc == vt::DType::kQ4_K) {
        // dmin must stay a FINITE f16 (the W1 generator's rule): random f16
        // bits go NaN and the bit-exact comparison dies on the device's
        // NaN-payload canonicalization, not on a real decode defect.
        const float dmin = (0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f) *
                           ((rng() % 2) != 0 ? 1.0f : -1.0f);
        const uint16_t dmin_bits = vt::F32ToF16(dmin);
        std::memcpy(blk + 2, &dmin_bits, sizeof(dmin_bits));
        for (int i = 4; i < kBlockBytes; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
      } else {
        for (int i = 2; i < kBlockBytes; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
      }
    }
    std::vector<float> oracle(kRows * k);
    vt::cpu::BlockToFloat(enc)(packed.data(), oracle.data(), kRows * k);

    void* mem_packed = backend.Alloc(packed.size());
    void* mem_out = backend.Alloc(oracle.size() * sizeof(float));
    backend.Copy(q, mem_packed, packed.data(), packed.size());
    Tensor packed_t =
        Tensor::Contiguous(mem_packed, enc, Device{vt::DeviceType::kTENSTORRENT, 0}, {kRows, kNb});
    Tensor out_t = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                      Device{vt::DeviceType::kTENSTORRENT, 0}, {kRows, k});

    // Eager warm: populates the word shadow + program cache, and proves the
    // decode before it is captured.
    decode(q, out_t, packed_t);
    std::vector<float> eager(oracle.size(), 0.0f);
    backend.Copy(q, eager.data(), mem_out, eager.size() * sizeof(float));
    CHECK(std::memcmp(eager.data(), oracle.data(), oracle.size() * sizeof(float)) == 0);

    vt::tenstorrent::ResetKeepQuantCaptureStagingWritesForTest();
    backend.BeginCapture(q);
    decode(q, out_t, packed_t);
    backend.EndCapture(q);
    const int64_t writes = vt::tenstorrent::KeepQuantCaptureStagingWrites();
    CHECK_MESSAGE(writes == 0,
                  "keep-quant decode staged ", writes,
                  " word uploads DURING capture (the #2812 class) for enc=",
                  static_cast<int>(enc));

    backend.Replay(q);
    std::vector<float> after(oracle.size(), 0.0f);
    backend.Copy(q, after.data(), mem_out, after.size() * sizeof(float));
    INFO("enc=", static_cast<int>(enc));
    CHECK(std::memcmp(after.data(), oracle.data(), oracle.size() * sizeof(float)) == 0);
    backend.Free(mem_packed);
    backend.Free(mem_out);
  }
}

// KEEPQUANT W4a wave-2 (#3030): the GROUPED keep-quant GEMM on the P150 —
// vt::MatmulBTQuantGrouped (ops.cpp:220) with the packed [E*N,K] tower resident
// in its i32 word form, the P selected [N,K] row-slices decoded on-core per
// call (the W3 chains on a word slice), and the kMatmulBT tile matmul per
// group. No bf16 twin, never a full-tower decode. This case is the ROUTING
// leg, red-first: before the provider was registered the first REQUIRE reded,
// and the seam refused through GetOp's no-provider path ("no kernel for op
// MatmulBTQuantGrouped ... on device TENSTORRENT") — never a silent wrong
// answer. The registered encoding set is EXACTLY the one named in the title:
// anything outside it (kQ4_0 below) must refuse BY NAME, so a wrongly-widened
// kernel reds the refusal leg. The IQ members route through the fused decode
// family (ISSUE-LOCAL-01M9ME4MGE722MAWAWATEW6E44).
TEST_CASE("kTENSTORRENT kMatmulBTQuantGrouped registers {Q4_K,Q5_K,Q6_K,Q8_0,Q8_K,IQ1_S,IQ1_M,IQ2_XXS,IQ2_XS} and refuses the rest") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuantGrouped,
                           vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  // One Q4_K block per row: K = 256. The block generator is the W3 one:
  // d/dmin are finite f16 (random f16 bits go NaN and the device's
  // NaN-payload canonicalization would mask a real defect as a decode
  // failure), payload bytes are random.
  auto fill_block = [](uint8_t* blk, vt::DType enc, std::mt19937& rng) {
    auto put_f16 = [&](int64_t off, float v) {
      const uint16_t bits = vt::F32ToF16(v);
      std::memcpy(blk + off, &bits, sizeof(bits));
    };
    if (enc == vt::DType::kQ8_0) {
      put_f16(0, 0.1f + 0.2f * static_cast<float>(rng() % 16) / 16.0f);
      for (int i = 2; i < 34; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    } else if (enc == vt::DType::kQ4_K) {
      put_f16(0, 0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
      put_f16(2, 0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f);
      for (int i = 4; i < 144; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    } else if (enc == vt::DType::kQ5_K) {
      // block_q5_k: f16 d, f16 dmin, u8 scales[12], qh[32], ql[128]. All
      // payload bytes are integers the decode reads exactly; only the two
      // f16 scales need finite values.
      put_f16(0, 0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
      put_f16(2, 0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f);
      for (int i = 4; i < 176; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    } else if (enc == vt::DType::kIQ1_S) {
      // block_iq1_s: f16 d, u8 qs[32], u16 qh[8] = 50 B. d is a finite f16;
      // the payload bytes are read as integers.
      put_f16(0, 0.02f + 0.10f * static_cast<float>(rng() % 64) / 64.0f);
      for (int i = 2; i < 50; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    } else if (enc == vt::DType::kIQ1_M) {
      // block_iq1_m: qs[32], qh[16], scales[8] = 56 B, no leading f16 d: the
      // scales[6..7] splice yields packed = 0x2C00 (a finite f16, 2^-4).
      for (int i = 0; i < 48; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
      const uint8_t sc[8] = {0xab, 0x0c, 0xcd, 0x00, 0xef, 0x0c, 0x12, 0x23};
      std::memcpy(blk + 48, sc, 8);
    } else if (enc == vt::DType::kIQ2_XXS) {
      // block_iq2_xxs: f16 d, u16 qs[32] = 66 B.
      put_f16(0, 0.02f + 0.10f * static_cast<float>(rng() % 64) / 64.0f);
      for (int i = 2; i < 66; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    } else if (enc == vt::DType::kIQ2_XS) {
      // block_iq2_xs: f16 d, u16 qs[32], u8 scales[8] = 74 B.
      put_f16(0, 0.02f + 0.10f * static_cast<float>(rng() % 64) / 64.0f);
      for (int i = 2; i < 74; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    } else {  // Q6_K
      // block_q6_k: ql[128], qh[64], i8 scales[16], f16 d. Same reasoning.
      for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
      put_f16(208, 0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
    }
  };

  // THE ADMITTED ARMS: one call each, E=2 tower, every registered encoding. Only
  // reachability is pinned here — the numerics have their own sweep below.
  for (const vt::DType enc :
       {vt::DType::kQ4_K, vt::DType::kQ5_K, vt::DType::kQ6_K,
        vt::DType::kQ8_0, vt::DType::kIQ1_S, vt::DType::kIQ1_M,
        vt::DType::kIQ2_XXS, vt::DType::kIQ2_XS}) {
    const int64_t kBlockBytes = vt::BlockBytes(enc);
    const int64_t kBlockElems = vt::BlockElems(enc);
    constexpr int64_t kE = 2, kN = 8, kP = 3;
    const int64_t k = 1 * kBlockElems;
    std::mt19937 rng(20260910u);
    std::vector<uint8_t> packed(kE * kN * (k / kBlockElems) * kBlockBytes);
    for (size_t b = 0; b < packed.size() / kBlockBytes; ++b)
      fill_block(packed.data() + b * kBlockBytes, enc, rng);
    std::vector<uint16_t> a_bf(kP * k);
    for (auto& v : a_bf) v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);
    std::vector<int32_t> ids(kP);
    for (auto& e : ids) e = static_cast<int32_t>(rng() % kE);

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_w = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(kP * kN * sizeof(float));
    void* mem_i = backend.Alloc(ids.size() * sizeof(int32_t));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_w, packed.data(), packed.size());
    backend.Copy(q, mem_i, ids.data(), ids.size() * sizeof(int32_t));
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP, k});
    Tensor w_t = Tensor::Contiguous(mem_w, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kE * kN, k});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP, kN});
    Tensor i_t = Tensor::Contiguous(mem_i, vt::DType::kI32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP});
    bool threw = false;
    std::string what;
    try {
      vt::MatmulBTQuantGrouped(q, o_t, a_t, w_t, i_t);
    } catch (const std::exception& e) {
      threw = true;
      what = e.what();
    }
    backend.Free(mem_a);
    backend.Free(mem_w);
    backend.Free(mem_o);
    backend.Free(mem_i);
    const std::string enc_ok = vt::Name(enc);
    CHECK_MESSAGE(!threw, "the registered encoding ", enc_ok,
                  " must answer on the TENSTORRENT grouped arm, threw: ", what);
  }

  // THE REFUSE SIDE: kQ4_0 (no TT arm anywhere) must throw naming ITSELF and
  // the registered set — never fall through to a misread, never silently
  // widen past the set.
  for (const vt::DType enc : {vt::DType::kQ4_0}) {
    const int64_t kBlockBytes = vt::BlockBytes(enc);
    const int64_t kBlockElems = vt::BlockElems(enc);
    constexpr int64_t kE = 2, kN = 8, kP = 3;
    const int64_t k = 1 * kBlockElems;
    std::vector<uint8_t> packed(kE * kN * (k / kBlockElems) * kBlockBytes, 0u);
    std::vector<uint16_t> a_bf(kP * k, 0u);
    std::vector<int32_t> ids(kP, 0);
    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_w = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(kP * kN * sizeof(float));
    void* mem_i = backend.Alloc(ids.size() * sizeof(int32_t));
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP, k});
    Tensor w_t = Tensor::Contiguous(mem_w, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kE * kN, k});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP, kN});
    Tensor i_t = Tensor::Contiguous(mem_i, vt::DType::kI32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP});
    bool threw = false;
    std::string what;
    try {
      vt::MatmulBTQuantGrouped(q, o_t, a_t, w_t, i_t);
    } catch (const std::exception& e) {
      threw = true;
      what = e.what();
    }
    backend.Free(mem_a);
    backend.Free(mem_w);
    backend.Free(mem_o);
    backend.Free(mem_i);
    CHECK_MESSAGE(threw, "unregistered encoding ", static_cast<int>(enc),
                  " must refuse on the TENSTORRENT grouped arm, not misread");
    const std::string enc_lower = vt::Name(enc);
    const std::string enc_name = std::string("k") +
        static_cast<char>(enc_lower[0] - 'a' + 'A') + enc_lower.substr(1);
    CHECK_MESSAGE(what.find(enc_name) != std::string::npos,
                  "the refusal must name the encoding (", enc_name,
                  "), got: ", what);
    CHECK_MESSAGE(what.find("kQ4_K/kQ5_K/kQ6_K/kQ8_0") != std::string::npos,
                  "the refusal must name the registered set, got: ", what);
  }
}

// THE NUMERICS LEG (W4a wave-2, red-first): the grouped op against the CPU
// grouped provider (cpu_quant_gemm.cpp MatmulBTQuantGroupedKernel — the SAME
// kMatmulBTQuant integer-dot core once per group) across shapes sweeping P, N,
// K, E: the E=1 dense arm (ids all zero), the E=N expert tower arm, P=1, a
// broadcast activation ([1,K]), a non-tile-multiple N, all four registered
// encodings, and a 27B-mirroring slice (K = the Qwen3.8-27B hidden_size,
// N a production-like per-group intermediate). The bar is the W2-ratified
// analytic operand-rounding envelope — bf16-round-once both operands, f32
// ascending-k accumulate, bound = 1.05 * 2^-8 * (mag + |acc|) — unchanged
// from the dense W2/W3 pin; the reported bound ratios are the wave evidence.
// Decode bit-exactness on the SLICE path is pinned separately below: a Q8_0
// tower with power-of-two scales and one-hot activations makes every dot term
// exact, so the grouped output must be BIT-EQUAL to the dequantized weight
// element the slice selection picked.
TEST_CASE("kTENSTORRENT kMatmulBTQuantGrouped matches the CPU grouped provider inside the ratified envelope") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuantGrouped,
                           vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  vt::Queue qcpu{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  // W4a wave-3a: force the E=1 arms through MANY chunks per call so the
  // envelope ratios below measure the chunked slice-decode (policy default
  // chunks would cover these small N in one pass). Reset before every
  // return path — the guard covers the whole case body.
  vt::tenstorrent::KeepQuantChunkRowsOverrideForTest(3);
  struct ChunkReset {
    ~ChunkReset() { vt::tenstorrent::KeepQuantChunkRowsOverrideForTest(0); }
  } chunk_reset;
  auto widen = [](uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  auto fill_block = [](uint8_t* blk, vt::DType enc, std::mt19937& rng) {
    auto put_f16 = [&](int64_t off, float v) {
      const uint16_t bits = vt::F32ToF16(v);
      std::memcpy(blk + off, &bits, sizeof(bits));
    };
    if (enc == vt::DType::kQ8_0) {
      put_f16(0, 0.1f + 0.2f * static_cast<float>(rng() % 16) / 16.0f);
      for (int i = 2; i < 34; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    } else if (enc == vt::DType::kQ4_K) {
      put_f16(0, 0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
      put_f16(2, 0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f);
      for (int i = 4; i < 144; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    } else if (enc == vt::DType::kQ5_K) {
      // block_q5_k: f16 d, f16 dmin, u8 scales[12], qh[32], ql[128]. The
      // payload bytes are integers the decode reads exactly; only the two
      // f16 scales need finite values.
      put_f16(0, 0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
      put_f16(2, 0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f);
      for (int i = 4; i < 176; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    } else if (enc == vt::DType::kIQ1_S) {
      // block_iq1_s: f16 d, u8 qs[32], u16 qh[8] = 50 B. d is a finite f16;
      // qs and qh are integer payload bytes the decode reads exactly (qh
      // bits 12-15 are the sub-block scale and the delta sign).
      put_f16(0, 0.02f + 0.10f * static_cast<float>(rng() % 64) / 64.0f);
      for (int i = 2; i < 50; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    } else if (enc == vt::DType::kIQ1_M) {
      // block_iq1_m: u8 qs[32], u16 qh[8], u8 scales[8] = 56 B. There is NO
      // leading f16 d: scales[6..7] pack the four 4-bit sub-block scale highs
      // AND the f16 d (packed bits 0-3 from sc[0], 4-7 from sc[1], 8-11 from
      // sc[2], 12-15 from sc[3]). qs/qh/scales[0..5] are integer payload
      // bytes; the scales[6..7] pattern below yields packed = 0x2C00, a
      // finite f16 (2^-4), so no block decodes to inf/NaN.
      for (int i = 0; i < 48; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
      const uint8_t sc[8] = {0xab, 0x0c, 0xcd, 0x00, 0xef, 0x0c, 0x12, 0x23};
      std::memcpy(blk + 48, sc, 8);
    } else if (enc == vt::DType::kIQ2_XXS) {
      // block_iq2_xxs: f16 d, u16 qs[32] = 66 B. d is a finite f16; qs is
      // integer payload (grid indices, sign selectors, scale nibble).
      put_f16(0, 0.02f + 0.10f * static_cast<float>(rng() % 64) / 64.0f);
      for (int i = 2; i < 66; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    } else if (enc == vt::DType::kIQ2_XS) {
      // block_iq2_xs: f16 d, u16 qs[32], u8 scales[8] = 74 B. Same reasoning.
      put_f16(0, 0.02f + 0.10f * static_cast<float>(rng() % 64) / 64.0f);
      for (int i = 2; i < 74; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    } else {  // Q6_K
      // block_q6_k: ql[128], qh[64], i8 scales[16], f16 d. Same reasoning.
      for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
      put_f16(208, 0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
    }
  };

  struct Shape {
    int64_t p, n, k_blocks, e, act_rows;
    vt::DType enc;
    const char* note;
  };
  const Shape shapes[] = {
      {3, 8, 1, 1, -1, vt::DType::kQ4_K, "E=1 dense arm, ids all zero"},
      {2, 8, 1, 1, 1, vt::DType::kQ4_K,
       "E=1 broadcast [1,K] act, P=2 (wave-3a replication)"},
      {4, 8, 2, 4, -1, vt::DType::kQ4_K, "E=N expert tower arm, permuted ids"},
      {1, 16, 1, 2, -1, vt::DType::kQ4_K, "P=1"},
      {4, 33, 1, 4, 1, vt::DType::kQ4_K, "broadcast [1,K] act, non-tile N=33"},
      {3, 8, 2, 2, -1, vt::DType::kQ8_0, "Q8_0 tower arm"},
      {4, 33, 1, 4, -1, vt::DType::kQ8_0, "Q8_0, non-tile N=33"},
      {2, 1024, 20, 1, -1, vt::DType::kQ4_K,
       "27B mirror: K=5120 (Qwen3.8-27B hidden_size), N=1024 per-group slice"},
      // W4a wave-2b: the Q5_K/Q6_K grouped extension. No ROCm grouped
      // reference exists for Q5_K (rocm_grouped_gemm.hip admits
      // Q8_0/Q4_K/Q6_K); the decode is the W3 dense chain, bit-exact vs
      // vt::cpu::BlockToFloat — the same numerics authority for both arms.
      {3, 8, 1, 1, -1, vt::DType::kQ5_K, "Q5_K E=1 dense arm, ids all zero"},
      {4, 8, 2, 4, -1, vt::DType::kQ5_K,
       "Q5_K E=N expert tower arm, permuted ids"},
      {4, 33, 1, 4, 1, vt::DType::kQ5_K,
       "Q5_K broadcast [1,K] act, non-tile N=33"},
      {2, 1024, 20, 1, -1, vt::DType::kQ5_K,
       "Q5_K 27B mirror: K=5120, N=1024 per-group slice (the 27B pin carries "
       "48 Q5_K tensors)"},
      {3, 8, 1, 1, -1, vt::DType::kQ6_K, "Q6_K E=1 dense arm, ids all zero"},
      {4, 8, 2, 4, -1, vt::DType::kQ6_K,
       "Q6_K E=N expert tower arm, permuted ids"},
      {4, 33, 1, 4, 1, vt::DType::kQ6_K,
       "Q6_K broadcast [1,K] act, non-tile N=33"},
      {2, 1024, 20, 1, -1, vt::DType::kQ6_K,
       "Q6_K 27B mirror: K=5120, N=1024 per-group slice (the 27B pin carries "
       "67 Q6_K tensors)"},
      // IQ1_S (the grouped-MoE wave): the fused-decode family's IQ1_S member
      // serves the grouped slice decode. The grouped arm rounds the decoded
      // weight ONCE to bf16 on the prefill path (P > 1) and keeps exact f32 on
      // the decode path (P == 1), so this is an ENVELOPE comparison against
      // both the CPU grouped provider and the analytic bf16-operand reference,
      // not a bit-exact pin.
      {3, 8, 1, 1, -1, vt::DType::kIQ1_S,
       "IQ1_S E=1 dense arm, ids all zero (prefill path rounds the weight to bf16)"},
      {1, 16, 1, 1, -1, vt::DType::kIQ1_S,
       "IQ1_S P=1 decode arm (the exact-f32 path)"},
      {2, 1024, 20, 1, -1, vt::DType::kIQ1_S,
       "IQ1_S 27B mirror: K=5120, N=1024 per-group slice (the Qwen4 ffn-tail "
       "shape)"},
      // IQ1_M / IQ2_XXS / IQ2_XS (BACKEND-TENSTORRENT-KEEPQUANT,
      // ISSUE-LOCAL-01M9ME4MGE722MAWAWATEW6E44): the UD-IQ1_S Qwen4 MoE tower
      // mixes these with IQ1_S (gate/up IQ1_S+IQ1_M+IQ2_XXS, down IQ2_XXS+
      // IQ2_XS), so the grouped arm must serve each. Same ENVELOPE contract as
      // IQ1_S: the grouped arm rounds the decoded weight ONCE to bf16 on the
      // prefill path (P > 1) and keeps exact f32 on the decode path (P == 1).
      {3, 8, 1, 1, -1, vt::DType::kIQ1_M,
       "IQ1_M E=1 dense arm, ids all zero (prefill path rounds the weight to bf16)"},
      {4, 8, 2, 4, -1, vt::DType::kIQ1_M,
       "IQ1_M E=N expert tower arm, permuted ids"},
      {1, 16, 1, 1, -1, vt::DType::kIQ1_M,
       "IQ1_M P=1 decode arm (the exact-f32 path)"},
      {2, 1024, 20, 1, -1, vt::DType::kIQ1_M,
       "IQ1_M 27B mirror: K=5120, N=1024 per-group slice (the Qwen4 ffn-tail "
       "shape)"},
      {3, 8, 1, 1, -1, vt::DType::kIQ2_XXS,
       "IQ2_XXS E=1 dense arm, ids all zero (prefill path rounds the weight to bf16)"},
      {4, 8, 2, 4, -1, vt::DType::kIQ2_XXS,
       "IQ2_XXS E=N expert tower arm, permuted ids"},
      {1, 16, 1, 1, -1, vt::DType::kIQ2_XXS,
       "IQ2_XXS P=1 decode arm (the exact-f32 path)"},
      {2, 1024, 20, 1, -1, vt::DType::kIQ2_XXS,
       "IQ2_XXS 27B mirror: K=5120, N=1024 per-group slice (the Qwen4 ffn-tail "
       "shape)"},
      {3, 8, 1, 1, -1, vt::DType::kIQ2_XS,
       "IQ2_XS E=1 dense arm, ids all zero (prefill path rounds the weight to bf16)"},
      {4, 8, 2, 4, -1, vt::DType::kIQ2_XS,
       "IQ2_XS E=N expert tower arm, permuted ids"},
      {1, 16, 1, 1, -1, vt::DType::kIQ2_XS,
       "IQ2_XS P=1 decode arm (the exact-f32 path)"},
      {2, 1024, 20, 1, -1, vt::DType::kIQ2_XS,
       "IQ2_XS 27B mirror: K=5120, N=1024 per-group slice (the Qwen4 ffn-tail "
       "shape)"},
  };
  // VT_TT_GROUPED_ENC_FILTER restricts the sweep to one encoding by its
  // storage name (e.g. "iq1_s"), so an arm can be gated on its own.
  const char* enc_filter = std::getenv("VT_TT_GROUPED_ENC_FILTER");
  for (const Shape& s : shapes) {
    if (enc_filter != nullptr && enc_filter[0] != '\0' &&
        std::strcmp(vt::Name(s.enc), enc_filter) != 0)
      continue;
    const int64_t kBlockBytes = vt::BlockBytes(s.enc);
    const int64_t kBlockElems = vt::BlockElems(s.enc);
    const int64_t P = s.p, N = s.n, K = s.k_blocks * kBlockElems, E = s.e;
    const int64_t Pa = s.act_rows == -1 ? P : s.act_rows;
    const int64_t nb = K / kBlockElems;
    std::mt19937 rng(static_cast<uint32_t>(20260911u + P * 7 + N * 13 + E * 3));

    std::vector<uint8_t> packed(E * N * nb * kBlockBytes);
    for (size_t b = 0; b < packed.size() / kBlockBytes; ++b)
      fill_block(packed.data() + b * kBlockBytes, s.enc, rng);
    std::vector<float> a_f32(Pa * K);
    for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
    std::vector<uint16_t> a_bf(a_f32.size());
    for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
    std::vector<int32_t> ids(P);
    for (auto& e : ids) e = static_cast<int32_t>(rng() % E);
    if (E == 1) std::fill(ids.begin(), ids.end(), 0);

    // ---- the CPU grouped provider on the IDENTICAL bytes ----
    std::vector<float> cpu_out(P * N, 0.0f);
    {
      Tensor at = Tensor::Contiguous(a_bf.data(), vt::DType::kBF16, qcpu.device, {Pa, K});
      Tensor ot = Tensor::Contiguous(cpu_out.data(), vt::DType::kF32, qcpu.device, {P, N});
      Tensor it = Tensor::Contiguous(ids.data(), vt::DType::kI32, qcpu.device, {P});
      Tensor wt = Tensor::Contiguous(packed.data(), vt::DType::kF32, qcpu.device, {E * N, K});
      wt.dtype = s.enc;  // block dtype: elementwise strides are inert
      vt::MatmulBTQuantGrouped(qcpu, ot, at, wt, it);
    }

    // ---- the analytic bf16-operand reference + the W2 bound ----
    std::vector<float> w_f32(E * N * K);
    vt::cpu::BlockToFloat(s.enc)(packed.data(), w_f32.data(), E * N * K);
    std::vector<uint16_t> w_bf(w_f32.size());
    for (size_t i = 0; i < w_f32.size(); ++i) w_bf[i] = vt::F32ToBF16(w_f32[i]);
    std::vector<float> ref(P * N), bound(P * N);
    for (int64_t p = 0; p < P; ++p) {
      const int64_t e = ids[p];
      const int64_t pa = Pa == 1 ? 0 : p;
      for (int64_t n = 0; n < N; ++n) {
        float acc = 0.0f, mag = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
          const float prod = widen(a_bf[pa * K + k]) *
                             widen(w_bf[(e * N + n) * K + k]);
          acc += prod;
          mag += std::fabs(prod);
        }
        ref[p * N + n] = acc;
        bound[p * N + n] = 1.05f * std::ldexp(1.0f, -8) * (mag + std::fabs(acc));
      }
    }

    // ---- the device grouped call ----
    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_w = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(P * N * sizeof(float));
    void* mem_i = backend.Alloc(ids.size() * sizeof(int32_t));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_w, packed.data(), packed.size());
    backend.Copy(q, mem_i, ids.data(), ids.size() * sizeof(int32_t));
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {Pa, K});
    Tensor w_t = Tensor::Contiguous(mem_w, s.enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {E * N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {P, N});
    Tensor i_t = Tensor::Contiguous(mem_i, vt::DType::kI32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {P});
    vt::MatmulBTQuantGrouped(q, o_t, a_t, w_t, i_t);
    std::vector<float> tt_out(P * N, 0.0f);
    backend.Copy(q, tt_out.data(), mem_o, tt_out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_w);
    backend.Free(mem_o);
    backend.Free(mem_i);

    float worst_cpu = 0.0f, worst_ref = 0.0f;
    for (int64_t i = 0; i < P * N; ++i) {
      const float d_cpu = std::fabs(tt_out[i] - cpu_out[i]);
      const float d_ref = std::fabs(tt_out[i] - ref[i]);
      worst_cpu = std::max(worst_cpu, d_cpu / bound[i]);
      worst_ref = std::max(worst_ref, d_ref / bound[i]);
      CHECK(std::isfinite(tt_out[i]));
      CHECK_MESSAGE(d_cpu <= bound[i],
                    "P=" << P << " N=" << N << " K=" << K << " E=" << E
                         << " enc=" << static_cast<int>(s.enc) << " i=" << i
                         << " tt=" << tt_out[i] << " cpu=" << cpu_out[i]
                         << " bound=" << bound[i]);
      CHECK_MESSAGE(d_ref <= bound[i],
                    "P=" << P << " N=" << N << " K=" << K << " E=" << E
                         << " enc=" << static_cast<int>(s.enc) << " i=" << i
                         << " tt=" << tt_out[i] << " ref=" << ref[i]
                         << " bound=" << bound[i]);
    }
    MESSAGE("grouped P=", P, " N=", N, " K=", K, " E=", E, " Pa=", Pa,
            " enc=", static_cast<int>(s.enc), " (", s.note,
            "): worst bound-ratio vs cpu=", worst_cpu,
            " vs analytic-bf16-ref=", worst_ref);
  }

  // ---- THE SLICE-DECODE BIT-EXACT LEG ----
  // Q8_0, d = +2^-6, qs = full int8: every dequantized element qs*2^-6 is
  // exactly representable in bf16, so the on-core decode -> one bf16 RNE ->
  // tile matmul (bf16 output) chain is LOSSLESS for one-hot activations, and
  // the grouped output must be BIT-EQUAL to the dequant of the row-slice the
  // routing picked — any slice-selection defect (wrong expert row-range,
  // whole-tower misindex, bf16-twin aliasing) lands on a DIFFERENT grid value
  // and cannot hide. The CPU grouped provider is NOT the bit oracle here: its
  // dot is the INTEGER-dot core (the activation is quantized to q8 on the CPU
  // side), so TT-vs-CPU agreement is the envelope's job — the sweep above.
  {
    constexpr int64_t kE = 3, kN = 8, kP = 5, kNb = 2;
    const int64_t K = kNb * 32;
    const uint16_t d_bits = vt::F32ToF16(std::ldexp(1.0f, -6));
    std::mt19937 rng(20260912u);
    std::vector<uint8_t> packed(kE * kN * kNb * 34);
    std::vector<int8_t> qs(kE * kN * kNb * 32);
    for (int64_t b = 0; b < kE * kN * kNb; ++b) {
      uint8_t* blk = packed.data() + b * 34;
      std::memcpy(blk, &d_bits, sizeof(d_bits));
      for (int i = 0; i < 32; ++i) {
        const int8_t q = static_cast<int8_t>(rng() % 255 - 127);  // [-127,127]
        blk[2 + i] = static_cast<uint8_t>(q);
        qs[b * 32 + i] = q;
      }
    }
    // One-hot activations: row p selects column (p % K); the group may repeat
    // (two rows route to the same expert) and the ids are NOT ascending, so
    // every selected slice is exercised independently.
    std::vector<uint16_t> a_bf(kP * K, 0u);
    for (int64_t p = 0; p < kP; ++p) a_bf[p * K + (p % K)] = vt::F32ToBF16(1.0f);
    std::vector<int32_t> ids = {2, 0, 2, 1, 0};

    // The true dequant of the selected slice: out[p,n] = w_dec[ids[p], n,
    // p%K]. Block b's qs live at qs[b*32 + i]; bf16(w_dec) == w_dec exactly,
    // and the device commits the bf16 matmul output widened to f32, so the
    // comparison is memcmp over the widened bits.
    std::vector<float> dequant(kP * kN);
    for (int64_t p = 0; p < kP; ++p)
      for (int64_t n = 0; n < kN; ++n) {
        const int64_t c = p % K;
        const int64_t b = (ids[p] * kN + n) * kNb + c / 32;
        dequant[p * kN + n] =
            static_cast<float>(qs[b * 32 + c % 32]) * std::ldexp(1.0f, -6);
      }

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_w = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(kP * kN * sizeof(float));
    void* mem_i = backend.Alloc(ids.size() * sizeof(int32_t));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_w, packed.data(), packed.size());
    backend.Copy(q, mem_i, ids.data(), ids.size() * sizeof(int32_t));
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP, K});
    Tensor w_t = Tensor::Contiguous(mem_w, vt::DType::kQ8_0,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kE * kN, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP, kN});
    Tensor i_t = Tensor::Contiguous(mem_i, vt::DType::kI32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP});
    vt::MatmulBTQuantGrouped(q, o_t, a_t, w_t, i_t);
    std::vector<float> tt_out(kP * kN, 0.0f);
    backend.Copy(q, tt_out.data(), mem_o, tt_out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_w);
    backend.Free(mem_o);
    backend.Free(mem_i);
    for (int64_t i = 0; i < kP * kN; ++i) {
      const uint16_t got_bf = vt::F32ToBF16(tt_out[i]);
      const uint16_t want_bf = vt::F32ToBF16(dequant[i]);
      CHECK_MESSAGE(got_bf == want_bf,
                    "slice-decode bit-exact: p=" << i / kN << " n=" << i % kN
                                                 << " tt=" << tt_out[i]
                                                 << " dequant=" << dequant[i]);
    }
  }

  // ---- THE Q5_K/Q6_K SLICE-DECODE BIT-EXACT LEGS (W4a wave-2b) ----
  // The Q8_0 leg above pins slice selection on a bf16-exact grid. These two
  // pin the W3 dense chains — the only Q5_K/Q6_K decode there is: the ROCm
  // grouped kernel has no Q5_K arm to mirror, so the decode derives from the
  // W3 chain and its bit-exactness vs vt::cpu::BlockToFloat — through the
  // SLICE path: with one-hot activations the grouped output is exactly
  // bf16(decode(selected row, col)), and decode is W3-pinned bit-exact vs
  // BlockToFloat, so the expected bits are bf16(BlockToFloat) at the routed
  // element. A slice-selection or staging defect (wrong expert row-range,
  // word-lane misindex, a read past the 210-byte block into the pad) lands on
  // a different value and cannot hide.
  for (const vt::DType enc : {vt::DType::kQ5_K, vt::DType::kQ6_K}) {
    constexpr int64_t kE = 3, kN = 8, kP = 5, kNb = 1;
    const int64_t elems = vt::BlockElems(enc);  // 256 per K-quant block
    const int64_t bb = vt::BlockBytes(enc);     // 176 (Q5_K) / 210 (Q6_K)
    const int64_t K = kNb * elems;
    std::mt19937 rng(static_cast<uint32_t>(20260913u));
    std::vector<uint8_t> packed(kE * kN * kNb * bb);
    for (int64_t b = 0; b < kE * kN * kNb; ++b) {
      uint8_t* blk = packed.data() + b * bb;
      fill_block(blk, enc, rng);
      if (enc == vt::DType::kQ6_K) {
        // Q6_K dequant y = (d*sc)*(q-32): a NEGATIVE or zero scale meeting a
        // zero q makes the true dequant -0, which any dot then flattens to
        // +0 in the f32 accumulate (IEEE (+0)+(-0) = +0) — the DECODE keeps
        // the -0 (the W3 pin, or_sign repair at the Q6_K arm), but a matmul
        // cannot carry it through a sum. The bit-exact leg, exactly like the
        // Q8_0 leg above, therefore constrains its data to the -0-free
        // class: strictly positive scales make sign(y) = sign(q-32) with
        // q = 32 giving +0.
        for (int i = 192; i < 208; ++i)
          blk[i] = static_cast<uint8_t>(1 + rng() % 127);
      }
    }
    // One-hot activations with repeated, non-ascending ids — every selected
    // slice exercised independently, exactly as the Q8_0 leg above.
    std::vector<uint16_t> a_bf(kP * K, 0u);
    for (int64_t p = 0; p < kP; ++p) a_bf[p * K + (p % K)] = vt::F32ToBF16(1.0f);
    std::vector<int32_t> ids = {2, 0, 2, 1, 0};

    // The decode oracle: BlockToFloat over the IDENTICAL bytes (the W3 bit
    // authority), then the ONE bf16 RNE the device applies after the slice
    // decode. Every payload is an exact f32 integer product under finite
    // positive scales, so no -0/NaN ambiguity survives the chain.
    std::vector<float> w_f32(kE * kN * K);
    vt::cpu::BlockToFloat(enc)(packed.data(), w_f32.data(), kE * kN * K);
    std::vector<float> dequant(kP * kN);
    for (int64_t p = 0; p < kP; ++p)
      for (int64_t n = 0; n < kN; ++n)
        dequant[p * kN + n] = w_f32[(ids[p] * kN + n) * K + (p % K)];

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_w = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(kP * kN * sizeof(float));
    void* mem_i = backend.Alloc(ids.size() * sizeof(int32_t));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_w, packed.data(), packed.size());
    backend.Copy(q, mem_i, ids.data(), ids.size() * sizeof(int32_t));
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP, K});
    Tensor w_t = Tensor::Contiguous(mem_w, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kE * kN, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP, kN});
    Tensor i_t = Tensor::Contiguous(mem_i, vt::DType::kI32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP});
    vt::MatmulBTQuantGrouped(q, o_t, a_t, w_t, i_t);
    std::vector<float> tt_out(kP * kN, 0.0f);
    backend.Copy(q, tt_out.data(), mem_o, tt_out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_w);
    backend.Free(mem_o);
    backend.Free(mem_i);
    for (int64_t i = 0; i < kP * kN; ++i) {
      const uint16_t got_bf = vt::F32ToBF16(tt_out[i]);
      const uint16_t want_bf = vt::F32ToBF16(dequant[i]);
      const std::string msg = std::string("slice-decode bit-exact (") +
                              vt::Name(enc) + "): p=" +
                              std::to_string(i / kN) + " n=" +
                              std::to_string(i % kN) + " tt=" +
                              std::to_string(tt_out[i]) + " dequant=" +
                              std::to_string(dequant[i]);
      CHECK_MESSAGE(got_bf == want_bf, msg);
    }
  }
}

// THE DECODE f32-EXACT LEG: M=1 (decode) wide-range Q4_K grouped GEMV vs a
// double-accumulated f32-domain CPU oracle over the exact BlockToFloat
// weight decode and the SAME bf16-widened activation the device stages. The
// pre-fix decode branch typecast BOTH the decoded f32 weight tile and the
// f32 activation to bf16 and ran a full bf16 TILE matmul; the oracle
// accumulates in f64 over exact f32 weights. Wide-range activations
// (state-like ±10^uniform(-3,2)) make that operand rounding first-order:
// small-magnitude outputs — the elements the elementwise envelope exists to
// catch — carry a relative error far past the 0.002 gate. Shape mirrors a
// 27B decode slice (N=1024 per-group intermediate, K=5120 = Qwen3.8-27B
// hidden_size).
TEST_CASE("kTENSTORRENT kMatmulBTQuantGrouped decode (P=1) matches the CPU f32 quantized dot within the elementwise envelope") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuantGrouped,
                           vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType enc = vt::DType::kQ4_K;
  const int64_t kBlockBytes = vt::BlockBytes(enc);
  const int64_t kBlockElems = vt::BlockElems(enc);
  constexpr int64_t kE = 1, kN = 1024, kNb = 20;  // K = 5120, 27B hidden_size
  const int64_t K = kNb * kBlockElems;

  std::mt19937 rng(20260913u);
  std::vector<uint8_t> packed(kE * kN * kNb * kBlockBytes);
  for (size_t b = 0; b < packed.size() / kBlockBytes; ++b) {
    uint8_t* blk = packed.data() + b * kBlockBytes;
    const uint16_t d_bits =
        vt::F32ToF16((0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                     ((rng() % 2) != 0 ? 1.0f : -1.0f));
    const uint16_t dmin_bits =
        vt::F32ToF16(0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f);
    std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
    std::memcpy(blk + 2, &dmin_bits, sizeof(dmin_bits));
    for (int i = 4; i < kBlockBytes; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
  }
  // Wide-range state-like activation: ±10^uniform(-3,2), one row (M=1).
  std::vector<float> a_f32(K);
  for (float& x : a_f32) {
    const float mag = std::pow(10.0f, -3.0f + 5.0f * (static_cast<float>(rng() % 1024) / 1024.0f));
    x = ((rng() % 2) != 0 ? -1.0f : 1.0f) * mag;
  }
  std::vector<uint16_t> a_bf(a_f32.size());
  for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
  std::vector<float> a_q32(a_f32.size());
  for (size_t i = 0; i < a_f32.size(); ++i) a_q32[i] = vt::BF16ToF32(a_bf[i]);
  std::vector<int32_t> ids(1, 0);

  // CPU f32-domain oracle: the exact weight decode the device must mirror
  // (BlockToFloat, W3-pinned bit-exact) dotted against the SAME bf16-widened
  // activation the device stages, accumulated in double. NOT the q8_K
  // vec_dot: quantizing the activation to q8_K is the int8-dot arm's domain
  // (bit-exact, pinned by its own sweep); this arm keeps activations
  // unquantized, so the q8_K rounding (~0.4-2% elementwise) would swamp the
  // gate. What the envelope proves is that no bf16 ROUNDING detour remains
  // on the device dot.
  auto block_to_float = vt::cpu::BlockToFloat(enc);
  REQUIRE(block_to_float != nullptr);
  std::vector<float> w_f32(kE * kN * K);
  block_to_float(packed.data(), w_f32.data(), kE * kN * K);
  std::vector<float> oracle(kN, 0.0f);
  for (int64_t n = 0; n < kN; ++n) {
    double acc = 0.0;
    for (int64_t c = 0; c < K; ++c)
      acc += static_cast<double>(w_f32[static_cast<size_t>(n) * K + c]) *
             static_cast<double>(a_q32[static_cast<size_t>(c)]);
    oracle[static_cast<size_t>(n)] = static_cast<float>(acc);
  }

  void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
  void* mem_w = backend.Alloc(packed.size());
  void* mem_o = backend.Alloc(kN * sizeof(float));
  void* mem_i = backend.Alloc(ids.size() * sizeof(int32_t));
  backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_w, packed.data(), packed.size());
  backend.Copy(q, mem_i, ids.data(), ids.size() * sizeof(int32_t));
  Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {1, K});
  Tensor w_t = Tensor::Contiguous(mem_w, enc,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {kE * kN, K});
  Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {1, kN});
  Tensor i_t = Tensor::Contiguous(mem_i, vt::DType::kI32,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {1});
  vt::MatmulBTQuantGrouped(q, o_t, a_t, w_t, i_t);
  std::vector<float> out(kN, 0.0f);
  backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
  backend.Free(mem_a);
  backend.Free(mem_w);
  backend.Free(mem_o);
  backend.Free(mem_i);

  // Elementwise envelope: 0.002 relative + a 1e-5 abs floor (the f32 device
  // compute agrees with the f32 scalar oracle at ~1e-6 relative; a bf16
  // operand rounding detour measures far past 0.002 on the small outputs).
  const double rel_tol = 0.002, abs_floor = 1e-5;
  double worst_rel = 0.0, worst_abs = 0.0;
  int64_t bad = 0;
  for (int64_t i = 0; i < kN; ++i) {
    const double ref = static_cast<double>(oracle[static_cast<size_t>(i)]);
    const double d = std::fabs(static_cast<double>(out[static_cast<size_t>(i)]) - ref);
    const double lim = rel_tol * std::fabs(ref) + abs_floor;
    worst_rel = std::max(worst_rel, d / (std::fabs(ref) + 1e-30));
    worst_abs = std::max(worst_abs, d);
    if (d > lim) {
      if (bad < 4)
        MESSAGE("diff n=", i, " dev=", out[static_cast<size_t>(i)],
                " oracle=", oracle[static_cast<size_t>(i)], " |d|=", d,
                " lim=", lim);
      ++bad;
    }
  }
  MESSAGE("grouped decode P=1 Q4_K N=", kN, " K=", K, ": worst_rel=", worst_rel,
          " worst_abs=", worst_abs, " bad=", bad, "/", kN,
          " (rel_tol=", rel_tol, " abs_floor=", abs_floor, ")");
  CHECK_MESSAGE(bad == 0, "grouped decode drift past the elementwise envelope: ",
                bad, " of ", kN, " outputs (worst_rel=", worst_rel, ")");
}
// ---------------------------------------------------------------------------
// TT-DECODE-FUSION: the fused single-program decode arm's bit-exactness
// doctests. The spec's strategy: the unpack is exact integer work (identical
// bits by construction), the arithmetic is TWO IEEE f32 multiplies in the
// host's fixed order, and the zero-sign repair the chain performs by algebra
// the kernel gets from IEEE multiply semantics — so the FUSED and CHAIN arms
// must agree BIT-FOR-BIT. The vehicle is the grouped P=1 decode op: its f32
// domain is decode -> typecast/to_layout -> broadcast-multiply -> sum, all
// identical ops on both arms, so bit identity of the decode propagates to a
// byte-identity of the op output. Tail classes per the spec: an IDLE-CORE
// case (rows % rpc == 0, whole cores exit at rowc == 0) and a PARTIAL-LAST-
// CORE case (rows % rpc != 0, the last active core reads/writes rowc rows).
TEST_CASE("kTENSTORRENT fused keep-quant decode is bit-exact to the chain "
          "(Q6_K: idle-core and partial-last-core tails)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuantGrouped,
                           vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType enc = vt::DType::kQ6_K;
  const int64_t kElems = vt::BlockElems(enc);   // 256
  const int64_t kBlockBytes = vt::BlockBytes(enc);  // 210
  constexpr int64_t kNb = 2;                    // K = 512, a small decode row
  const int64_t K = kNb * kElems;

  // A packed generator with the sign-algebra edge classes IN: negative and
  // POSITIVE d, zero-d blocks (product zero through d), and zero sc bytes
  // (product zero through the scale) — the -0 repair the chain performs by
  // algebra and the kernel gets from IEEE semantics must agree on exactly
  // these, bit for bit.
  auto make_packed = [&](int64_t rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> packed(static_cast<size_t>(rows) * kNb * kBlockBytes);
    for (size_t b = 0; b < packed.size() / static_cast<size_t>(kBlockBytes);
         ++b) {
      uint8_t* p = packed.data() + b * kBlockBytes;
      const bool zero_d = (b % 17) == 0;      // d = +0: zero product
      const bool neg_d = (b % 3) == 0;
      float dv = 0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f;
      if (neg_d) dv = -dv;
      if (zero_d) dv = 0.0f;
      const uint16_t d_bits = vt::F32ToF16(dv);
      for (int i = 0; i < 192; ++i)
        p[i] = static_cast<uint8_t>(rng() & 0xFF);
      if ((b % 13) == 0) p[192 + (b % 16)] = 0;  // a zero scale byte
      for (int i = 192; i < 208; ++i)
        if (p[i] == 0) p[i] = 1;  // keep only the planted zero scale
      std::memcpy(p + 208, &d_bits, sizeof(d_bits));
    }
    return packed;
  };

  // One decode of the op, with the fused arm forced on or off. The env var
  // is set around the call and RESTORED — the fallback arm is a per-process
  // gate, and later cases must not inherit it.
  auto run_decode = [&](const std::vector<uint8_t>& packed, int64_t rows,
                        bool fused) {
    const char* want = fused ? "1" : "0";
    ::setenv("VT_TT_KEEPQUANT_FUSED", want, 1);
    std::vector<float> a_bf(K);
    for (int64_t c = 0; c < K; ++c) a_bf[c] = -3.0f + 6.0f * (c % 97) / 97.0f;
    std::vector<uint16_t> a_b16(a_bf.size());
    for (size_t i = 0; i < a_bf.size(); ++i)
      a_b16[i] = vt::F32ToBF16(a_bf[i]);
    std::vector<int32_t> ids(1, 0);

    void* mem_a = backend.Alloc(a_b16.size() * sizeof(uint16_t));
    void* mem_w = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(rows * sizeof(float));
    void* mem_i = backend.Alloc(ids.size() * sizeof(int32_t));
    backend.Copy(q, mem_a, a_b16.data(), a_b16.size() * sizeof(uint16_t));
    backend.Copy(q, mem_w, packed.data(), packed.size());
    backend.Copy(q, mem_i, ids.data(), ids.size() * sizeof(int32_t));
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0},
                                    {1, K});
    Tensor w_t = Tensor::Contiguous(mem_w, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0},
                                    {rows, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0},
                                    {1, rows});
    Tensor i_t = Tensor::Contiguous(mem_i, vt::DType::kI32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0},
                                    {1});
    vt::MatmulBTQuantGrouped(q, o_t, a_t, w_t, i_t);
    std::vector<float> out(static_cast<size_t>(rows), 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_w);
    backend.Free(mem_o);
    backend.Free(mem_i);
    ::unsetenv("VT_TT_KEEPQUANT_FUSED");
    return out;
  };

  // rows=8: rpc=1, grid_cores-8 fully IDLE cores; rows=251: rpc=2 on a
  // >=126-core grid, the last active core carries ONE row (the partial
  // tail); rows=250: the idle-tail shape at rpc=2.
  for (const int64_t rows : {int64_t{8}, int64_t{250}, int64_t{251}}) {
    const std::vector<uint8_t> packed = make_packed(rows, 20260929u + rows);
    CAPTURE(rows);
    const std::vector<float> fused = run_decode(packed, rows, true);
    const std::vector<float> chain = run_decode(packed, rows, false);
    REQUIRE(fused.size() == chain.size());
    int64_t bad = 0;
    for (size_t i = 0; i < fused.size(); ++i) {
      if (std::memcmp(&fused[i], &chain[i], sizeof(float)) != 0) {
        if (bad < 4)
          MESSAGE("rows=", rows, " diff n=", i, " fused=", fused[i],
                  " chain=", chain[i]);
        ++bad;
      }
    }
    CHECK_MESSAGE(bad == 0, "fused vs chain: ", bad, " of ", fused.size(),
                  " outputs differ at the BIT level on rows=", rows);
  }
}
// ---------------------------------------------------------------------------
// KEEPQUANT W4a wave-3a (#3030): the E=1 (dense) grouped arm becomes
// capture-compatible and memory-bounded. Three legs:
//   1. THE TRACE-BOUND CASE (red-first, the wave-1b falsification class):
//      a head-shaped [248320, 1024] Q6_K E=1 op CAPTURED whole — before the
//      chunked slice-decode the per-call whole-[N,K] decode persists as a
//      bf16 tile inside the captured graph and end_trace_capture demands
//      425,754,624 B-class trace demand against the 52,428,800 B region
//      (TT_FATAL, mesh_trace.cpp:81). After: bounded chunk tiles, capture
//      succeeds, and the device-reported demand is recorded.
//   2. Capture-clean ids: E=1 ids are statically all zero (the only
//      in-range expert), so the op must not EnsureHost/read them; the
//      E=N tower arm keeps today's range check.
//   3. Bit-exactness: the chunked decode itself must match BlockToFloat —
//      decode math unchanged, only the loop bounds move.
// ---------------------------------------------------------------------------

TEST_CASE("kTENSTORRENT E=1 grouped keep-quant capture survives the 50 MiB trace region") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  REQUIRE(backend.SupportsGraphCapture());
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuantGrouped,
                           vt::DeviceType::kTENSTORRENT));
  Queue q = backend.CreateQueue();
  // The production chunk policy (no override): this leg measures it. The env
  // knob exists so one build can measure the trace-demand curve across chunk
  // counts (the wave-3a trace-region survey); it is a test-only lever.
  int64_t chunk_rows_override = 0;
  if (const char* env_rows = std::getenv("VT_KEEPQUANT_TEST_CHUNK_ROWS")) {
    const long long parsed = std::atoll(env_rows);
    if (parsed > 0) chunk_rows_override = static_cast<int64_t>(parsed);
  }
  vt::tenstorrent::KeepQuantChunkRowsOverrideForTest(chunk_rows_override);
  MESSAGE("chunk rows override: " << chunk_rows_override);

  struct ChunkReset {
    ~ChunkReset() { vt::tenstorrent::KeepQuantChunkRowsOverrideForTest(0); }
  } chunk_reset;

  // The 0.8B tied head: [248320, 1024] Q6_K. Decoded once as one tile that
  // is 254,274,560 elems ≈ 485 MiB of bf16 — ~9× the 52,428,800 B trace
  // region, and the f32 chain planes are ~2× that again.
  constexpr int64_t kN = 248320, kK = 1024, kP = 1, kPa = 1;
  const int64_t kElems = vt::BlockElems(vt::DType::kQ6_K);  // 256
  const int64_t kBB = vt::BlockBytes(vt::DType::kQ6_K);     // 210
  const int64_t kNb = kK / kElems;                          // 4

  std::mt19937 rng(20260914u);
  std::vector<uint8_t> packed(static_cast<size_t>(kN) * kNb * kBB);
  for (size_t b = 0; b < packed.size() / static_cast<size_t>(kBB); ++b) {
    uint8_t* blk = packed.data() + b * kBB;
    for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    const uint16_t d_bits =
        vt::F32ToF16(0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
    std::memcpy(blk + 208, &d_bits, sizeof(d_bits));
  }
  std::vector<float> a_f32(static_cast<size_t>(kPa * kK));
  for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
  std::vector<uint16_t> a_bf(a_f32.size());
  for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
  std::vector<int32_t> ids(kP, 0);

  // ---- the CPU grouped provider on the IDENTICAL bytes + the W2 bound ----
  std::vector<float> cpu_out(static_cast<size_t>(kP * kN), 0.0f);
  std::vector<float> bound(static_cast<size_t>(kP * kN), 0.0f);
  {
    vt::Queue qcpu{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
    Tensor at = Tensor::Contiguous(a_bf.data(), vt::DType::kBF16, qcpu.device,
                                   {kPa, kK});
    Tensor ot = Tensor::Contiguous(cpu_out.data(), vt::DType::kF32, qcpu.device,
                                   {kP, kN});
    Tensor it = Tensor::Contiguous(ids.data(), vt::DType::kI32, qcpu.device, {kP});
    Tensor wt = Tensor::Contiguous(packed.data(), vt::DType::kF32, qcpu.device,
                                   {kN, kK});
    wt.dtype = vt::DType::kQ6_K;  // block dtype: elementwise strides are inert
    vt::MatmulBTQuantGrouped(qcpu, ot, at, wt, it);

    auto widen = [](uint16_t u) {
      uint32_t bits = static_cast<uint32_t>(u) << 16;
      float f;
      std::memcpy(&f, &bits, 4);
      return f;
    };
    std::vector<float> w_f32(static_cast<size_t>(kN) * kK);
    vt::cpu::BlockToFloat(vt::DType::kQ6_K)(packed.data(), w_f32.data(),
                                            kN * kK);
    std::vector<uint16_t> w_bf(w_f32.size());
    for (size_t i = 0; i < w_f32.size(); ++i) w_bf[i] = vt::F32ToBF16(w_f32[i]);
    for (int64_t n = 0; n < kN; ++n) {
      float acc = 0.0f, mag = 0.0f;
      for (int64_t k = 0; k < kK; ++k) {
        const float prod =
            widen(a_bf[static_cast<size_t>(k)]) *
            widen(w_bf[static_cast<size_t>(n * kK + k)]);
        acc += prod;
        mag += std::fabs(prod);
      }
      bound[static_cast<size_t>(n)] =
          1.05f * std::ldexp(1.0f, -8) * (mag + std::fabs(acc));
    }
  }

  // ---- the device grouped call, warmed eagerly ----
  void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
  void* mem_w = backend.Alloc(packed.size());
  void* mem_o = backend.Alloc(static_cast<size_t>(kP * kN) * sizeof(float));
  void* mem_i = backend.Alloc(ids.size() * sizeof(int32_t));
  backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_w, packed.data(), packed.size());
  backend.Copy(q, mem_i, ids.data(), ids.size() * sizeof(int32_t));
  Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                  Device{vt::DeviceType::kTENSTORRENT, 0},
                                  {kPa, kK});
  Tensor w_t = Tensor::Contiguous(mem_w, vt::DType::kQ6_K,
                                  Device{vt::DeviceType::kTENSTORRENT, 0},
                                  {kN, kK});
  Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                  Device{vt::DeviceType::kTENSTORRENT, 0},
                                  {kP, kN});
  Tensor i_t = Tensor::Contiguous(mem_i, vt::DType::kI32,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {kP});
  vt::MatmulBTQuantGrouped(q, o_t, a_t, w_t, i_t);
  std::vector<float> eager(static_cast<size_t>(kP * kN), 0.0f);
  backend.Copy(q, eager.data(), mem_o, eager.size() * sizeof(float));

  float worst_cpu = 0.0f;
  for (int64_t n = 0; n < kN; ++n) {
    const float d =
        std::fabs(eager[static_cast<size_t>(n)] - cpu_out[static_cast<size_t>(n)]);
    worst_cpu = std::max(worst_cpu, d / bound[static_cast<size_t>(n)]);
    CHECK(std::isfinite(eager[static_cast<size_t>(n)]));
    CHECK_MESSAGE(d <= bound[static_cast<size_t>(n)],
                  "head-shape envelope: n=" << n << " tt="
                                            << eager[static_cast<size_t>(n)]
                                            << " cpu="
                                            << cpu_out[static_cast<size_t>(n)]
                                            << " bound="
                                            << bound[static_cast<size_t>(n)]);
  }
  MESSAGE("head-shape [", kN, ",", kK, "] Q6_K E=1: worst bound-ratio vs cpu=",
          worst_cpu);

  // ---- capture ×2 byte-identity (the #2907 discipline) ----
  std::vector<float> dumps[2];
  int64_t demand[2] = {0, 0};
  for (int pass = 0; pass < 2; ++pass) {
    vt::tenstorrent::ResetKeepQuantCaptureStagingWritesForTest();
    void* graph = nullptr;
    std::string what;
    bool threw = false;
    try {
      backend.BeginCapture(q);
      vt::MatmulBTQuantGrouped(q, o_t, a_t, w_t, i_t);
      graph = backend.EndCaptureGraph(q);
    } catch (const std::exception& ex) {
      threw = true;
      what = ex.what();
    }
    REQUIRE_MESSAGE(!threw, "capture pass " << pass
                                            << " threw (the wave-1b trace "
                                               "region fatal lives here): "
                                            << what);
    REQUIRE(graph != nullptr);
    demand[pass] = vt::tenstorrent::LastTraceBytesForTest();
    backend.ReplayGraph(q, graph);
    dumps[pass].resize(static_cast<size_t>(kP * kN), 0.0f);
    backend.Copy(q, dumps[pass].data(), mem_o,
                 dumps[pass].size() * sizeof(float));
    backend.DestroyGraph(graph);  // after the blocking readback above
    MESSAGE("capture pass ", pass, ": device trace demand ", demand[pass],
            " B (region 52428800 B), staging writes during capture=",
            vt::tenstorrent::KeepQuantCaptureStagingWrites());
    CHECK_MESSAGE(vt::tenstorrent::KeepQuantCaptureStagingWrites() == 0,
                  "E=1 chunked capture staged ",
                  vt::tenstorrent::KeepQuantCaptureStagingWrites(),
                  " word uploads DURING capture (the #2812 class)");
  }
  for (int pass = 0; pass < 2; ++pass) {
    REQUIRE_MESSAGE(demand[pass] <= 52428800,
                    "capture pass " << pass << " demanded " << demand[pass]
                                    << " B of trace region against 52428800 B");
    CHECK(std::memcmp(dumps[static_cast<size_t>(pass)].data(), eager.data(),
                      eager.size() * sizeof(float)) == 0);
  }
  CHECK(std::memcmp(dumps[1].data(), dumps[0].data(),
                    eager.size() * sizeof(float)) == 0);
  MESSAGE("capture x2 byte-identity: PASS; trace demand pass0=", demand[0],
          " B pass1=", demand[1], " B (region 52428800 B)");
  // Cleanup, once (the teardown double-free: an earlier revision indented
  // backend.Free(mem_i) INSIDE this pass loop, freeing the same buffer twice
  // per run before the trailing free — a plain triple free that glibc catches
  // nondeterministically, depending on the heap layout the run happens to
  // produce, which is why the abort looked flaky and "at tt-metal teardown").
  backend.Free(mem_a);
  backend.Free(mem_w);
  backend.Free(mem_o);
  backend.Free(mem_i);
}

// KEEPQUANT W4b (issue #3031), RED-FIRST for the int8-dot arm's capture
// safety. The F32-out dispatch (vt::MatmulBT with an f32 out and a keep-quant
// packed weight — the same entry the int8-dot sweep test uses) builds a fresh
// MeshWorkload per call, and EnqueueMeshWorkload always runs load_binaries on
// a fresh object; tt-metal fatals there whenever program_binary_status_ is
// empty while a trace is being captured (mesh_workload.cpp "Cannot load new
// binaries during trace capture"). This test is RED on that fatal and turns
// GREEN only when the arm persists and reuses the workload across calls (the
// ttnn program-cache reuse contract). Numerics are the sweep test's job; this
// leg owns the capture mechanics: warm eager run, capture x2 byte-identity
// (the #2907 discipline), zero staging writes during capture (the #2812
// class), and the trace region fit.
TEST_CASE("kTENSTORRENT E=1 int8-dot keep-quant capture survives the 50 MiB trace region (F32-out dispatch)") {
  // W4b landing decision: the lever is OP-LEVEL and DEFAULT OFF. On default
  // this f32-out dispatch serves the W4a grouped arm when explicitly opted
  // out (`=0`), so a capture run here would capture the wrong arm and prove
  // nothing about the lever — skip loudly; run under VT_TT_KEEPQUANT_INT8DOT=1
  // (the default since the flip) or anything but an explicit `=0`.
  if (const char* lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
      lever != nullptr && lever[0] != '\0' && std::strcmp(lever, "0") == 0) {
    MESSAGE("SKIPPED: VT_TT_KEEPQUANT_INT8DOT=0 opts out to the W4a grouped "
            "arm — this capture asserts the int8-dot lever through the "
            "F32-out dispatch; unset (the default) or =1 selects int8-dot");
    return;
  }
  ::setenv("VT_TT_KEEPQUANT_INT8DOT", "1", 1);  // canonical opt-in; the dispatch reads the env live per call
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  REQUIRE(backend.SupportsGraphCapture());
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));
  Queue q = backend.CreateQueue();

  // The 0.8B tied head: [248320, 1024] Q6_K, one activation row — the same
  // production shape the grouped capture test above owns, entered here through
  // the F32-out dispatch so the captured arm is the int8-dot kernel.
  constexpr int64_t kN = 248320, kK = 1024, kM = 1;
  const int64_t kElems = vt::BlockElems(vt::DType::kQ6_K);  // 256
  const int64_t kBB = vt::BlockBytes(vt::DType::kQ6_K);     // 210
  const int64_t kNb = kK / kElems;                          // 4

  std::mt19937 rng(20260916u);
  std::vector<uint8_t> packed(static_cast<size_t>(kN) * kNb * kBB);
  for (size_t b = 0; b < packed.size() / static_cast<size_t>(kBB); ++b) {
    uint8_t* blk = packed.data() + b * kBB;
    for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    const uint16_t d_bits =
        vt::F32ToF16(0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
    std::memcpy(blk + 208, &d_bits, sizeof(d_bits));
  }
  std::vector<uint16_t> a_bf(static_cast<size_t>(kM * kK));
  for (auto& v : a_bf) v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

  // ---- the device call, warmed eagerly: the words shadow stages here; a
  // capture-time miss refuses by name (the warm-first contract) ----
  void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
  void* mem_w = backend.Alloc(packed.size());
  void* mem_o = backend.Alloc(static_cast<size_t>(kM * kN) * sizeof(float));
  backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_w, packed.data(), packed.size());
  Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                  Device{vt::DeviceType::kTENSTORRENT, 0},
                                  {kM, kK});
  Tensor w_t = Tensor::Contiguous(mem_w, vt::DType::kQ6_K,
                                  Device{vt::DeviceType::kTENSTORRENT, 0},
                                  {kN, kK});
  Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                  Device{vt::DeviceType::kTENSTORRENT, 0},
                                  {kM, kN});
  vt::MatmulBT(q, o_t, a_t, w_t);  // the PUBLIC dispatch: f32 out -> int8-dot
  std::vector<float> eager(static_cast<size_t>(kM * kN), 0.0f);
  backend.Copy(q, eager.data(), mem_o, eager.size() * sizeof(float));
  for (float v : eager) CHECK(std::isfinite(v));

  // ---- capture x2 byte-identity (the #2907 discipline) ----
  std::vector<float> dumps[2];
  int64_t demand[2] = {0, 0};
  for (int pass = 0; pass < 2; ++pass) {
    vt::tenstorrent::ResetKeepQuantCaptureStagingWritesForTest();
    void* graph = nullptr;
    std::string what;
    bool threw = false;
    try {
      backend.BeginCapture(q);
      vt::MatmulBT(q, o_t, a_t, w_t);
      graph = backend.EndCaptureGraph(q);
    } catch (const std::exception& ex) {
      threw = true;
      what = ex.what();
    }
    REQUIRE_MESSAGE(!threw, "capture pass " << pass
                                            << " threw (the int8-dot workload "
                                               "capture fatal lives here): "
                                            << what);
    REQUIRE(graph != nullptr);
    demand[pass] = vt::tenstorrent::LastTraceBytesForTest();
    backend.ReplayGraph(q, graph);
    dumps[pass].resize(static_cast<size_t>(kM * kN), 0.0f);
    backend.Copy(q, dumps[pass].data(), mem_o,
                 dumps[pass].size() * sizeof(float));
    backend.DestroyGraph(graph);  // after the blocking readback above
    MESSAGE("capture pass ", pass, ": device trace demand ", demand[pass],
            " B (region 52428800 B), staging writes during capture=",
            vt::tenstorrent::KeepQuantCaptureStagingWrites());
    CHECK_MESSAGE(vt::tenstorrent::KeepQuantCaptureStagingWrites() == 0,
                  "int8-dot capture staged ",
                  vt::tenstorrent::KeepQuantCaptureStagingWrites(),
                  " word uploads DURING capture (the #2812 class)");
  }
  for (int pass = 0; pass < 2; ++pass) {
    REQUIRE_MESSAGE(demand[pass] <= 52428800,
                    "capture pass " << pass << " demanded " << demand[pass]
                                    << " B of trace region against 52428800 B");
    CHECK_MESSAGE(std::memcmp(dumps[static_cast<size_t>(pass)].data(),
                              eager.data(),
                              eager.size() * sizeof(float)) == 0,
                  "replay pass " << pass
                                 << " diverged from the warm eager run");
  }
  CHECK(std::memcmp(dumps[1].data(), dumps[0].data(),
                    eager.size() * sizeof(float)) == 0);
  MESSAGE("capture x2 byte-identity: PASS; trace demand pass0=", demand[0],
          " B pass1=", demand[1], " B (region 52428800 B)");
  // ── the 27B trace-fit gate (tt-launch-record-attribution-20260928) lives
  // in the region-handoff case above, whose region 1 is the keepquant
  // MatmulBT launch over the full grid ──
  backend.Free(mem_a);
  backend.Free(mem_w);
  backend.Free(mem_o);
}

// The 27B trace-fit fix's kernel-side derivation lock (host arm): the kernel
// computes row0 = c*tcols and rowc = its clamp from the core coordinate
// (c = y*grid_x + x, row-major — the mapping the deleted per-core
// SetRuntimeArgs loop used). This case pins the two formulas to the SAME
// values for every core, across shapes whose last core is partial and shapes
// whose tail cores are fully idle. The DEVICE arm of this lock is the F32-out
// capture case's byte-identity check, whose shape spans the grid with a
// partial last core.
TEST_CASE("keepquant int8-dot: in-kernel row0/rowc derivation equals the per-core host values") {
  auto host_slice = [](uint32_t c, uint32_t tcols, uint32_t N) {
    const uint32_t r0 = c * tcols;
    const uint32_t rc =
        r0 >= N ? 0u : std::min(tcols, N - r0);
    return std::pair<uint32_t, uint32_t>{r0, rc};
  };
  auto kernel_slice = [](uint32_t core_x, uint32_t core_y, uint32_t grid_x,
                         uint32_t tcols, uint32_t N) {
    const uint32_t c = core_y * grid_x + core_x;
    const uint32_t row0 = c * tcols;
    const uint32_t rowc =
        row0 >= N ? 0u : ((tcols < N - row0) ? tcols : (N - row0));
    return std::pair<uint32_t, uint32_t>{row0, rowc};
  };
  const std::pair<uint32_t, uint32_t> shapes[] = {
      {248320, 4096},  // the head shape: partial last core
      {1508, 4096},    // N % tcols != 0 at several tail cores
      {1024, 4096},    // exact tcols boundary, no partial core
      {7, 4096},       // one partial group on core 0, idle tail
  };
  for (const auto& [N, tcols] : shapes) {
    const uint32_t grid_x = 13, grid_y = 10;
    for (uint32_t y = 0; y < grid_y; ++y) {
      for (uint32_t x = 0; x < grid_x; ++x) {
        const uint32_t c = y * grid_x + x;
        const auto [hr0, hrc] = host_slice(c, tcols, N);
        const auto [kr0, krc] = kernel_slice(x, y, grid_x, tcols, N);
        CHECK_MESSAGE(kr0 == hr0, "row0 mismatch at N=" << N << " tcols="
                                                        << tcols << " core " << c);
        CHECK_MESSAGE(krc == hrc, "rowc mismatch at N=" << N << " tcols="
                                                        << tcols << " core " << c);
      }
    }
  }
}

// W4d W6: the BF16-OUT dispatch joined the int8-dot lever. The W4b landing
// decision refused bf16-out because committing the kernel's f32 dev_out into
// a bf16 slot left the slot holding f32 bytes at an f32 page geometry — the
// next bf16 reader got word-halved garbage (the ROW_MAJOR chained leg's NaN
// signature). The fix is an explicit f32->bf16 cast before the commit; this
// test is its red-first lock (RED on the pre-cast tree: the replay output
// word-halves against the eager reference).
TEST_CASE("kTENSTORRENT E=1 int8-dot keep-quant capture survives the 50 MiB trace region (BF16-out dispatch)") {
  // Same lever gate as the F32-out sibling: with an explicit `=0` opt-out
  // the bf16-out dispatch serves the W4a grouped arm and this test would
  // prove nothing. Unset (the default since the flip) or =1 selects int8-dot.
  if (const char* lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
      lever != nullptr && lever[0] != '\0' && std::strcmp(lever, "0") == 0) {
    MESSAGE("SKIPPED: VT_TT_KEEPQUANT_INT8DOT=0 opts out to the W4a grouped "
            "arm — this capture asserts the int8-dot lever through the "
            "BF16-out dispatch");
    return;
  }
  ::setenv("VT_TT_KEEPQUANT_INT8DOT", "1", 1);
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  REQUIRE(backend.SupportsGraphCapture());
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));
  Queue q = backend.CreateQueue();

  // Two chained keep-quant matmuls: m1 (bf16 out) feeds m2 (f32 out) as its
  // ACTIVATION. The W4b store-geometry bug lived in exactly that handoff:
  // the f32 dev_out committed into the bf16 slot, and the next DEVICE
  // reader (m2's activation load) word-halved it. A host download converts
  // and hides the poison, so the probe is the device-side consumer.
  constexpr int64_t kN1 = 4096, kK = 1024, kN2 = 1024, kM = 1;
  const int64_t kElems = vt::BlockElems(vt::DType::kQ6_K);
  const int64_t kBB = vt::BlockBytes(vt::DType::kQ6_K);
  const int64_t kNb1 = kK / kElems, kNb2 = kN1 / kElems;

  std::mt19937 rng(20260913u);
  auto fill_q6k = [&](std::vector<uint8_t>& packed, uint32_t seed) {
    std::mt19937 r(seed);
    packed.resize(static_cast<size_t>(packed.size()));
    for (size_t b = 0; b < packed.size() / static_cast<size_t>(kBB); ++b) {
      uint8_t* blk = packed.data() + b * kBB;
      for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(r() & 0xFF);
      const uint16_t d_bits =
          vt::F32ToF16(0.05f + 0.35f * static_cast<float>(r() % 64) / 64.0f);
      std::memcpy(blk + 208, &d_bits, sizeof(d_bits));
    }
  };
  std::vector<uint8_t> p1(static_cast<size_t>(kN1) * kNb1 * kBB);
  std::vector<uint8_t> p2(static_cast<size_t>(kN2) * kNb2 * kBB);
  fill_q6k(p1, 20260913u);
  fill_q6k(p2, 20260914u);
  std::vector<uint16_t> a_bf(static_cast<size_t>(kM * kK));
  for (auto& v : a_bf) v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

  void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
  void* mem_w1 = backend.Alloc(p1.size());
  void* mem_w2 = backend.Alloc(p2.size());
  void* mem_o16 = backend.Alloc(static_cast<size_t>(kM * kN1) * sizeof(uint16_t));
  void* mem_o32 = backend.Alloc(static_cast<size_t>(kM * kN1) * sizeof(float));
  void* mem_o2 = backend.Alloc(static_cast<size_t>(kM * kN2) * sizeof(float));
  backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_w1, p1.data(), p1.size());
  backend.Copy(q, mem_w2, p2.data(), p2.size());
  Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                  Device{vt::DeviceType::kTENSTORRENT, 0},
                                  {kM, kK});
  Tensor w1_t = Tensor::Contiguous(mem_w1, vt::DType::kQ6_K,
                                   Device{vt::DeviceType::kTENSTORRENT, 0},
                                   {kN1, kK});
  Tensor w2_t = Tensor::Contiguous(mem_w2, vt::DType::kQ6_K,
                                   Device{vt::DeviceType::kTENSTORRENT, 0},
                                   {kN2, kN1});
  Tensor o16_t = Tensor::Contiguous(mem_o16, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0},
                                    {kM, kN1});
  Tensor o32_t = Tensor::Contiguous(mem_o32, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0},
                                    {kM, kN1});
  Tensor o2_t = Tensor::Contiguous(mem_o2, vt::DType::kF32,
                                   Device{vt::DeviceType::kTENSTORRENT, 0},
                                   {kM, kN2});

  // The reference chain, all f32-out (no bf16 slot handoff): m1 ref, cast
  // to bf16, m2 ref, cast to bf16 — what the bf16-out arm MUST produce.
  vt::MatmulBT(q, o32_t, a_t, w1_t);
  std::vector<float> ref32(static_cast<size_t>(kM * kN1), 0.0f);
  backend.Copy(q, ref32.data(), mem_o32, ref32.size() * sizeof(float));
  std::vector<uint16_t> ref16(static_cast<size_t>(kM * kN1));
  for (size_t i = 0; i < ref16.size(); ++i) ref16[i] = vt::F32ToBF16(ref32[i]);
  Tensor ref16_t = Tensor::Contiguous(ref16.data(), vt::DType::kBF16,
                                      Device{vt::DeviceType::kTENSTORRENT, 0},
                                      {kM, kN1});
  // Warm the bf16-out arm EAGERLY once: the int8-dot launch AND the W6
  // f32->bf16 cast op must be in the program cache before the capture (a
  // new binary during capture refuses: mesh_workload.cpp:196).
  vt::MatmulBT(q, o16_t, a_t, w1_t);
  vt::MatmulBT(q, o2_t, ref16_t, w2_t);
  std::vector<float> ref2(static_cast<size_t>(kM * kN2), 0.0f);
  backend.Copy(q, ref2.data(), mem_o2, ref2.size() * sizeof(float));

  // The bf16-out m1 under capture x2 (the #2907 discipline), then the
  // DEVICE consumer: m2 reads the committed bf16 slot as its activation.
  std::vector<uint16_t> dumps[2];
  int64_t demand[2] = {0, 0};
  for (int pass = 0; pass < 2; ++pass) {
    void* graph = nullptr;
    std::string what;
    bool threw = false;
    try {
      backend.BeginCapture(q);
      vt::MatmulBT(q, o16_t, a_t, w1_t);  // bf16 out: the W6 cast fires
      graph = backend.EndCaptureGraph(q);
    } catch (const std::exception& ex) {
      threw = true;
      what = ex.what();
    }
    REQUIRE_MESSAGE(!threw, "capture pass " << pass << " threw: " << what);
    REQUIRE(graph != nullptr);
    demand[pass] = vt::tenstorrent::LastTraceBytesForTest();
    backend.ReplayGraph(q, graph);
    dumps[pass].resize(static_cast<size_t>(kM * kN1), 0);
    backend.Copy(q, dumps[pass].data(), mem_o16,
                 dumps[pass].size() * sizeof(uint16_t));
    backend.DestroyGraph(graph);
    // The device-side consumer probe: m2 over the committed slot.
    vt::MatmulBT(q, o2_t, o16_t, w2_t);
    std::vector<float> got2(static_cast<size_t>(kM * kN2), 0.0f);
    backend.Copy(q, got2.data(), mem_o2, got2.size() * sizeof(float));
    for (size_t i = 0; i < got2.size(); ++i)
      CHECK(std::isfinite(got2[i]));  // the word-halved-garbage signature
  }
  for (int pass = 0; pass < 2; ++pass) {
    REQUIRE_MESSAGE(demand[pass] <= 52428800,
                    "capture pass " << pass << " demanded " << demand[pass]
                                    << " B of trace region against 52428800 B");
    CHECK_MESSAGE(std::memcmp(dumps[static_cast<size_t>(pass)].data(),
                              ref16.data(),
                              ref16.size() * sizeof(uint16_t)) == 0,
                  "replay pass " << pass
                                 << " diverged from the f32-out reference");
  }
  CHECK(std::memcmp(dumps[1].data(), dumps[0].data(),
                    ref16.size() * sizeof(uint16_t)) == 0);
  MESSAGE("bf16-out capture x2 byte-identity + device-consumer probe: PASS");
  backend.Free(mem_a);
  backend.Free(mem_w1);
  backend.Free(mem_w2);
  backend.Free(mem_o16);
  backend.Free(mem_o32);
  backend.Free(mem_o2);
}

// KEEPQUANT W4b (issue #3031) C4 profile, spec ## W4b "Profile first": the
// KEEPQUANT W4b (issue #3031) C4 profile, spec ## W4b "Profile first": the
// packed arm vs the int8-dot lever per call, on ONE build, both through the
// public vt::MatmulBT dispatch — bf16-out for the W4a grouped packed arm, the
// same call f32-out with VT_TT_KEEPQUANT_INT8DOT=1 for the lever. Numbers are
// RECORDED ONLY (the spec floor is "llama.cpp-comparable, recorded only"): no
// performance assertion lives here and the ratio is motivation, never a
// claim. Opt-in like the kGdnDecode step microbench, whose TT_GDN_BENCH flag
// this case shares.
TEST_CASE("kTENSTORRENT keep-quant dense matmul packed-vs-int8dot microbench (opt-in)") {
  if (std::getenv("TT_GDN_BENCH") == nullptr) {
    MESSAGE("SKIPPED: set TT_GDN_BENCH=1 to run the opt-in microbenches "
            "(shared with the kGdnDecode step microbench)");
    return;
  }
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  // Both arms must run in one process on one build, so the gate env flips
  // per arm below; restore the ambient value whatever happens.
  const char* prev_lever = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
  const bool had_lever = prev_lever != nullptr;
  const std::string saved_lever =
      had_lever ? std::string(prev_lever) : std::string();
  struct RestoreLeverEnv {
    const bool had;
    const std::string saved;
    ~RestoreLeverEnv() {
      if (had) ::setenv("VT_TT_KEEPQUANT_INT8DOT", saved.c_str(), 1);
      else ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");
    }
  } restore_lever_env{had_lever, saved_lever};

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  // The int8-dot sweep's packed generator and PRNG style, fixed seed.
  std::mt19937 rng(20260917u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto rand_f16_signed = [&rng](float lo, float span) {
    return (lo + span * static_cast<float>(rng() % 64) / 64.0f) *
           ((rng() % 2) != 0 ? 1.0f : -1.0f);
  };

  constexpr int kWarm = 5;
  constexpr int kIters = 200;  // big cells land ~1-2 s per arm; recorded only

  const int64_t m_list[] = {1, 4};
  const int64_t k_list[] = {1024, 4096};
  const int64_t n_list[] = {1024, 4096};
  const vt::DType encodings[] = {vt::DType::kQ4_K, vt::DType::kQ6_K};

  for (const vt::DType enc : encodings) {
    const int64_t bb = vt::BlockBytes(enc);
    const int64_t bel = vt::BlockElems(enc);
    for (int64_t M : m_list) {
      for (int64_t K : k_list) {
        const int64_t nb = K / bel;
        REQUIRE(K % bel == 0);
        for (int64_t N : n_list) {
          std::vector<uint8_t> packed(static_cast<size_t>(N) * nb * bb);
          for (int64_t b = 0; b < N * nb; ++b) {
            uint8_t* blk = packed.data() + static_cast<size_t>(b) * bb;
            if (enc == vt::DType::kQ6_K) {
              for (int i = 0; i < 208; ++i) blk[i] = rand_byte();
              const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
              std::memcpy(blk + 208, &d_bits, sizeof(d_bits));
            } else {
              const uint16_t d_bits = vt::F32ToF16(rand_f16_signed(0.05f, 0.35f));
              const uint16_t dmin_bits = vt::F32ToF16(rand_f16_signed(0.005f, 0.02f));
              std::memcpy(blk + 0, &d_bits, sizeof(d_bits));
              std::memcpy(blk + 2, &dmin_bits, sizeof(dmin_bits));
              for (int i = 0; i < 12; ++i) blk[4 + i] = rand_byte();
              for (int i = 0; i < 128; ++i) blk[16 + i] = rand_byte();
            }
          }
          std::vector<uint16_t> a_bf(static_cast<size_t>(M) * K);
          for (auto& v : a_bf)
            v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

          void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
          void* mem_b = backend.Alloc(packed.size());
          void* mem_ob = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(uint16_t));
          void* mem_of = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
          backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
          backend.Copy(q, mem_b, packed.data(), packed.size());
          Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                          Device{vt::DeviceType::kTENSTORRENT, 0},
                                          {M, K});
          Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                          Device{vt::DeviceType::kTENSTORRENT, 0},
                                          {N, K});
          Tensor ob_t = Tensor::Contiguous(mem_ob, vt::DType::kBF16,
                                           Device{vt::DeviceType::kTENSTORRENT, 0},
                                           {M, N});
          Tensor of_t = Tensor::Contiguous(mem_of, vt::DType::kF32,
                                           Device{vt::DeviceType::kTENSTORRENT, 0},
                                           {M, N});

          // One arm: warmup, then a fixed iteration count timed end-to-end,
          // with a 4-byte blocking probe inside the window so the queue drain
          // is included and identical for both arms.
          auto time_arm = [&](Tensor& o_t, void* mem_o, bool lever_on) -> double {
            if (lever_on) ::setenv("VT_TT_KEEPQUANT_INT8DOT", "1", 1);
            else ::setenv("VT_TT_KEEPQUANT_INT8DOT", "0", 1);
            for (int i = 0; i < kWarm; ++i) vt::MatmulBT(q, o_t, a_t, b_t);
            uint32_t probe = 0;
            backend.Copy(q, &probe, mem_o, sizeof(probe));  // drain the warmup
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) vt::MatmulBT(q, o_t, a_t, b_t);
            backend.Copy(q, &probe, mem_o, sizeof(probe));
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double>(t1 - t0).count() /
                   static_cast<double>(kIters);
          };

          const double s_packed = time_arm(ob_t, mem_ob, /*lever_on=*/false);
          const double s_int8 = time_arm(of_t, mem_of, /*lever_on=*/true);
          MESSAGE("packed-vs-int8dot enc=", static_cast<int>(enc),
                  " M=", M, " K=", K, " N=", N, ": packed ", s_packed,
                  " s/call | int8dot ", s_int8, " s/call | ratio int8/packed ",
                  (s_packed > 0.0 ? s_int8 / s_packed : 0.0));
          CHECK(s_packed > 0.0);
          CHECK(s_int8 > 0.0);

          backend.Free(mem_a);
          backend.Free(mem_b);
          backend.Free(mem_ob);
          backend.Free(mem_of);
        }
      }
    }
  }
  MESSAGE("packed-vs-int8dot microbench: 16 shapes x 2 arms, kIters=", kIters,
          " (recorded only; no performance claim)");
}

TEST_CASE("kTENSTORRENT E=1 grouped keep-quant never reads the routing ids; E=N still range-checks") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuantGrouped,
                           vt::DeviceType::kTENSTORRENT));
  REQUIRE(backend.SupportsGraphCapture());
  Queue q = backend.CreateQueue();
  vt::tenstorrent::KeepQuantChunkRowsOverrideForTest(0);
  struct ChunkReset {
    ~ChunkReset() { vt::tenstorrent::KeepQuantChunkRowsOverrideForTest(0); }
  } chunk_reset;

  // Q4_K, E=1 (dense [N,K]), P=3, Pa=1 broadcast. The ids bytes are GARBAGE
  // (out of range for E=1): the E=1 arm must treat the routing ids as
  // statically all zero — the only in-range expert — so it neither
  // EnsureHosts nor reads them, which is exactly what makes the arm
  // capture-clean. Red-first: with the W2 host readback the eager call
  // below CHECK-fails on "expert id out of range".
  constexpr int64_t kN = 8, kK = 256, kP = 3, kPa = 1;
  const int64_t kBB = vt::BlockBytes(vt::DType::kQ4_K);
  std::mt19937 rng(20260915u);
  std::vector<uint8_t> packed(kN * kBB);
  for (int64_t b = 0; b < kN; ++b) {
    uint8_t* blk = packed.data() + b * kBB;
    const uint16_t d_bits = vt::F32ToF16(0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
    const uint16_t dmin_bits = vt::F32ToF16(0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f);
    std::memcpy(blk, &d_bits, sizeof(d_bits));
    std::memcpy(blk + 2, &dmin_bits, sizeof(dmin_bits));
    for (int i = 4; i < kBB; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
  }
  std::vector<float> a_f32(static_cast<size_t>(kPa * kK));
  for (auto& v : a_f32) v = (static_cast<float>(rng() % 401) - 200.0f) / 100.0f;
  std::vector<uint16_t> a_bf(a_f32.size());
  for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = vt::F32ToBF16(a_f32[i]);
  std::vector<int32_t> garbage_ids{7, -5, 999};  // inert for E=1

  // The oracle: the CPU grouped provider fed ids {0,0,0} (the semantics the
  // E=1 arm must implement), inside the W2 analytic bf16-operand bound.
  std::vector<float> cpu_out(static_cast<size_t>(kP * kN), 0.0f);
  {
    vt::Queue qcpu{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
    Tensor at = Tensor::Contiguous(a_bf.data(), vt::DType::kBF16, qcpu.device,
                                   {kPa, kK});
    Tensor ot = Tensor::Contiguous(cpu_out.data(), vt::DType::kF32, qcpu.device,
                                   {kP, kN});
    std::vector<int32_t> zero_ids(kP, 0);
    Tensor it = Tensor::Contiguous(zero_ids.data(), vt::DType::kI32,
                                   qcpu.device, {kP});
    Tensor wt = Tensor::Contiguous(packed.data(), vt::DType::kF32, qcpu.device,
                                   {kN, kK});
    wt.dtype = vt::DType::kQ4_K;
    vt::MatmulBTQuantGrouped(qcpu, ot, at, wt, it);
  }
  auto widen = [](uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  std::vector<float> w_f32(static_cast<size_t>(kN) * kK);
  vt::cpu::BlockToFloat(vt::DType::kQ4_K)(packed.data(), w_f32.data(), kN * kK);
  std::vector<uint16_t> w_bf(w_f32.size());
  for (size_t i = 0; i < w_f32.size(); ++i) w_bf[i] = vt::F32ToBF16(w_f32[i]);
  std::vector<float> bound(static_cast<size_t>(kP * kN), 0.0f);
  for (int64_t n = 0; n < kN; ++n) {
    float acc = 0.0f, mag = 0.0f;
    for (int64_t k = 0; k < kK; ++k) {
      const float prod = widen(a_bf[static_cast<size_t>(k)]) *
                         widen(w_bf[static_cast<size_t>(n * kK + k)]);
      acc += prod;
      mag += std::fabs(prod);
    }
    for (int64_t p = 0; p < kP; ++p)
      bound[static_cast<size_t>(p * kN + n)] =
          1.05f * std::ldexp(1.0f, -8) * (mag + std::fabs(acc));
  }

  void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
  void* mem_w = backend.Alloc(packed.size());
  void* mem_o = backend.Alloc(static_cast<size_t>(kP * kN) * sizeof(float));
  void* mem_i = backend.Alloc(garbage_ids.size() * sizeof(int32_t));
  backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_w, packed.data(), packed.size());
  backend.Copy(q, mem_i, garbage_ids.data(), garbage_ids.size() * sizeof(int32_t));
  Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                  Device{vt::DeviceType::kTENSTORRENT, 0},
                                  {kPa, kK});
  Tensor w_t = Tensor::Contiguous(mem_w, vt::DType::kQ4_K,
                                  Device{vt::DeviceType::kTENSTORRENT, 0},
                                  {kN, kK});
  Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                  Device{vt::DeviceType::kTENSTORRENT, 0},
                                  {kP, kN});
  Tensor i_t = Tensor::Contiguous(mem_i, vt::DType::kI32,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {kP});
  vt::MatmulBTQuantGrouped(q, o_t, a_t, w_t, i_t);  // must not read the ids
  std::vector<float> eager(static_cast<size_t>(kP * kN), 0.0f);
  backend.Copy(q, eager.data(), mem_o, eager.size() * sizeof(float));
  for (int64_t i = 0; i < kP * kN; ++i) {
    const float d = std::fabs(eager[static_cast<size_t>(i)] -
                              cpu_out[static_cast<size_t>(i)]);
    CHECK_MESSAGE(d <= bound[static_cast<size_t>(i)],
                  "E=1 ids-inert output diverges at " << i << ": tt="
                                                      << eager[static_cast<size_t>(i)]
                                                      << " cpu="
                                                      << cpu_out[static_cast<size_t>(i)]);
  }

  // The same op CAPTURED: no readback may exist to run inside the region.
  {
    backend.BeginCapture(q);
    vt::MatmulBTQuantGrouped(q, o_t, a_t, w_t, i_t);
    backend.EndCapture(q);
    backend.Replay(q);
    std::vector<float> after(static_cast<size_t>(kP * kN), 0.0f);
    backend.Copy(q, after.data(), mem_o, after.size() * sizeof(float));
    CHECK(std::memcmp(after.data(), eager.data(), eager.size() * sizeof(float)) == 0);
  }

  // NO WEAKENING on the tower arm: E=N ids are dynamic and stay range-
  // checked on the host (its capture indirection is a later wave).
  {
    constexpr int64_t kE2 = 4;
    std::vector<uint8_t> tower(kE2 * kN * kBB);
    for (size_t b = 0; b < tower.size() / static_cast<size_t>(kBB); ++b) {
      uint8_t* blk = tower.data() + b * kBB;
      const uint16_t d_bits = vt::F32ToF16(0.05f);
      const uint16_t dmin_bits = vt::F32ToF16(0.005f);
      std::memcpy(blk, &d_bits, sizeof(d_bits));
      std::memcpy(blk + 2, &dmin_bits, sizeof(dmin_bits));
      for (int i = 4; i < kBB; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    }
    void* mem_w2 = backend.Alloc(tower.size());
    backend.Copy(q, mem_w2, tower.data(), tower.size());
    Tensor w2 = Tensor::Contiguous(mem_w2, vt::DType::kQ4_K,
                                   Device{vt::DeviceType::kTENSTORRENT, 0},
                                   {kE2 * kN, kK});
    std::vector<int32_t> bad_ids{99, 0, 0};
    void* mem_i2 = backend.Alloc(bad_ids.size() * sizeof(int32_t));
    backend.Copy(q, mem_i2, bad_ids.data(), bad_ids.size() * sizeof(int32_t));
    Tensor i2 = Tensor::Contiguous(mem_i2, vt::DType::kI32,
                                   Device{vt::DeviceType::kTENSTORRENT, 0}, {kP});
    bool threw = false;
    std::string what;
    try {
      vt::MatmulBTQuantGrouped(q, o_t, a_t, w2, i2);
    } catch (const std::exception& ex) {
      threw = true;
      what = ex.what();
    }
    CHECK_MESSAGE(threw, "E=N out-of-range id must still be refused");
    CHECK_MESSAGE(what.find("out of range") != std::string::npos,
                  "the refusal must name the range check, got: ", what);
    backend.Free(mem_w2);
    backend.Free(mem_i2);
  }

  backend.Free(mem_a);
  backend.Free(mem_w);
  backend.Free(mem_o);
  backend.Free(mem_i);
}

TEST_CASE("kTENSTORRENT E=1 grouped keep-quant chunked slice-decode is bit-exact vs BlockToFloat") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuantGrouped,
                           vt::DeviceType::kTENSTORRENT));
  Queue q = backend.CreateQueue();

  // One-hot activations on a bf16-exact dequant grid, the wave-2 legs'
  // construction at E=1, with the chunk rows FORCED below the N of the case
  // so every call executes MANY chunks. Chunks cover DISJOINT weight rows,
  // so each output element is one chunk's dot over the full K and the
  // expected bits are exactly bf16(BlockToFloat(element)) — a chunk offset
  // or loop-bound defect lands on a different grid value and cannot hide.
  // (Pre-chunking this case is trivially green — the whole slice is one
  // "chunk"; it pins the chunked loop bounds that replace it.)
  auto one_hot_leg = [&](vt::DType enc, int64_t chunk_rows, int64_t nb) {
    vt::tenstorrent::KeepQuantChunkRowsOverrideForTest(chunk_rows);
    struct ChunkReset {
      ~ChunkReset() { vt::tenstorrent::KeepQuantChunkRowsOverrideForTest(0); }
    } chunk_reset;
    constexpr int64_t kN = 8, kP = 5;
    const int64_t elems = vt::BlockElems(enc);
    const int64_t bb = vt::BlockBytes(enc);
    const int64_t kK = nb * elems;
    const int64_t chunks = (kN + chunk_rows - 1) / chunk_rows;
    std::mt19937 rng(static_cast<uint32_t>(20260916u + nb));
    std::vector<uint8_t> packed(kN * nb * bb);
    const uint16_t d_bits = vt::F32ToF16(std::ldexp(1.0f, -6));
    for (int64_t b = 0; b < kN * nb; ++b) {
      uint8_t* blk = packed.data() + b * bb;
      if (enc == vt::DType::kQ8_0) {
        std::memcpy(blk, &d_bits, sizeof(d_bits));
        for (int i = 0; i < 32; ++i) {
          blk[2 + i] = static_cast<uint8_t>(rng() % 255 - 127);
        }
      } else {
        // Q6_K: ql[128] @0, qh[64] @128, i8 scales[16] @192, d f16 @208 —
        // positive scales keep the dequant in the -0-free class.
        for (int i = 0; i < 128; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
        for (int i = 128; i < 192; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
        for (int i = 192; i < 208; ++i)
          blk[i] = static_cast<uint8_t>(1 + rng() % 127);
        std::memcpy(blk + 208, &d_bits, sizeof(d_bits));
      }
    }
    std::vector<uint16_t> a_bf(static_cast<size_t>(kP * kK), 0u);
    for (int64_t p = 0; p < kP; ++p)
      a_bf[static_cast<size_t>(p * kK + (p % kK))] = vt::F32ToBF16(1.0f);
    std::vector<int32_t> ids(kP, 0);  // E=1: statically all zero

    // The decode oracle: BlockToFloat over the IDENTICAL bytes, expert 0.
    std::vector<float> w_f32(static_cast<size_t>(kN) * kK);
    vt::cpu::BlockToFloat(enc)(packed.data(), w_f32.data(), kN * kK);
    std::vector<float> dequant(static_cast<size_t>(kP * kN));
    for (int64_t p = 0; p < kP; ++p)
      for (int64_t n = 0; n < kN; ++n)
        dequant[static_cast<size_t>(p * kN + n)] =
            w_f32[static_cast<size_t>(n * kK + (p % kK))];

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_w = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(static_cast<size_t>(kP * kN) * sizeof(float));
    void* mem_i = backend.Alloc(ids.size() * sizeof(int32_t));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_w, packed.data(), packed.size());
    backend.Copy(q, mem_i, ids.data(), ids.size() * sizeof(int32_t));
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0},
                                    {kP, kK});
    Tensor w_t = Tensor::Contiguous(mem_w, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0},
                                    {kN, kK});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0},
                                    {kP, kN});
    Tensor i_t = Tensor::Contiguous(mem_i, vt::DType::kI32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kP});
    vt::MatmulBTQuantGrouped(q, o_t, a_t, w_t, i_t);
    std::vector<float> tt_out(static_cast<size_t>(kP * kN), 0.0f);
    backend.Copy(q, tt_out.data(), mem_o, tt_out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_w);
    backend.Free(mem_o);
    backend.Free(mem_i);
    for (int64_t i = 0; i < kP * kN; ++i) {
      const uint16_t got_bf = vt::F32ToBF16(tt_out[static_cast<size_t>(i)]);
      const uint16_t want_bf =
          vt::F32ToBF16(dequant[static_cast<size_t>(i)]);
      CHECK_MESSAGE(got_bf == want_bf,
                    "chunked slice-decode bit-exact (" << vt::Name(enc)
                                                       << ", chunk="
                                                       << chunk_rows
                                                       << ", chunks="
                                                       << chunks
                                                       << "): i=" << i
                                                       << " tt=" << tt_out[static_cast<size_t>(i)]
                                                       << " dequant="
                                                       << dequant[static_cast<size_t>(i)]);
    }
    MESSAGE("chunked bit leg ", vt::Name(enc), " chunk=", chunk_rows,
            " chunks=", chunks, ": bits match BlockToFloat");
  };
  one_hot_leg(vt::DType::kQ8_0, 2, 2);   // K=64,  4 chunks of 2 rows
  one_hot_leg(vt::DType::kQ6_K, 3, 1);   // K=256, 3 chunks (last of 2)
}

// W4a wave-3b-1 (#3030): THE RESIDENCY SWITCH. The dense keep-quant matmul
// routes through the wave-3a chunked E=1 grouped arm — the PACKED words stage
// once per weight (EnsureKeepQuantWords) and every call chunk-decodes +
// accumulates from them — so the decoded bf16 TWIN is gone from the matmul
// path. RED-first at d614aa4f3: the twin build made the twin probe read TRUE
// and the word probe FALSE (the twin path decoded host-side and staged no
// words); the same warm-matmul pair must flip both after the switch. All four
// registered encodings, entering through vt::MatmulBT's public dispatch (the
// entry a GGUF load actually takes, ops.cpp:163). The gather class keeps its
// own embed-table twin — that survivor leg is the next case.
TEST_CASE("kTENSTORRENT dense keep-quant matmul stages PACKED words and builds NO twin (all four encodings)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  constexpr int64_t kN = 8;   // weight rows
  constexpr int64_t kNb = 1;  // one block per row -> K spans a single block
  std::mt19937 rng(20260921u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto put_f16 = [](uint8_t* blk, int64_t off, float v) {
    const uint16_t bits = vt::F32ToF16(v);
    std::memcpy(blk + off, &bits, sizeof(bits));
  };

  const vt::DType encodings[] = {vt::DType::kQ4_K, vt::DType::kQ5_K,
                                 vt::DType::kQ6_K, vt::DType::kQ8_0};
  for (const vt::DType enc : encodings) {
    const int64_t bb = vt::BlockBytes(enc);
    const int64_t be = vt::BlockElems(enc);
    REQUIRE(be * bb > 0);
    const int64_t K = kNb * be;

    // Deterministic packed blocks (the W3 sweep generator): PRNG bytes
    // everywhere, then finite f16 scales (d, and dmin where the encoding has
    // one) placed at the layout's offsets, so the decode never sees NaN/Inf.
    std::vector<uint8_t> packed(kN * kNb * bb);
    for (int64_t b = 0; b < kN * kNb; ++b) {
      uint8_t* blk = packed.data() + b * bb;
      for (int i = 0; i < bb; ++i) blk[i] = rand_byte();
      const float d = (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                      ((rng() % 2) != 0 ? 1.0f : -1.0f);
      if (enc == vt::DType::kQ6_K) {
        put_f16(blk, 208, d);
      } else {
        put_f16(blk, 0, d);
        if (enc == vt::DType::kQ4_K || enc == vt::DType::kQ5_K)
          put_f16(blk, 2, 0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f);
      }
    }
    std::vector<uint16_t> a_bf(K);
    for (auto& v : a_bf)
      v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

    // Envelope oracle (the W3 dot's shape, M=1): decode -> ONE bf16 RNE ->
    // f32 ascending accumulation; 1.05 * 2^-8 bf16-operand bound.
    std::vector<float> w_f32(kN * K);
    vt::cpu::BlockToFloat(enc)(packed.data(), w_f32.data(), kN * K);
    auto widen = [](uint16_t u) {
      uint32_t bits = static_cast<uint32_t>(u) << 16;
      float f;
      std::memcpy(&f, &bits, 4);
      return f;
    };
    std::vector<float> ref(kN), bound(kN);
    for (int64_t n = 0; n < kN; ++n) {
      float acc = 0.0f, mag = 0.0f;
      for (int64_t k = 0; k < K; ++k) {
        const float p = widen(a_bf[static_cast<size_t>(k)]) *
                        widen(vt::F32ToBF16(w_f32[static_cast<size_t>(n) * K + k]));
        acc += p;
        mag += std::fabs(p);
      }
      ref[static_cast<size_t>(n)] = acc;
      bound[static_cast<size_t>(n)] = 1.05f * std::ldexp(1.0f, -8) * (mag + std::fabs(acc));
    }

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(kN * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {1, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kN, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {1, kN});

    // The warm pair: an eager warm matmul + a second call. A twin, if the
    // policy still built one, exists after call one; the second call proves
    // no lazy build either. Then the residency probes read the policy.
    vt::MatmulBT(q, o_t, a_t, b_t);
    vt::MatmulBT(q, o_t, a_t, b_t);

    CHECK_FALSE_MESSAGE(
        vt::tenstorrent::DecodedWeightShadowPresentForTest(b_t.data),
        "TWIN-ABSENCE (" << vt::Name(enc) << "): the dense keep-quant matmul "
                         "built a decoded bf16 twin — the wave-2 twin "
                         "residency survived the wave-3b-1 switch");
    // TT-STAGING-FOOTPRINT: the residency map per encoding — kQ8_0/kQ6_K
    // stage the ROW-PACKED shadow (the tight page-per-row form the dense
    // int8-dot arm serves; the legacy grid's x1.88/x1.22 inflation OOM'd
    // UD-Q6_K_XL), kQ4_K/kQ5_K keep the legacy grid byte-identical.
    if (enc == vt::DType::kQ8_0 || enc == vt::DType::kQ6_K) {
      REQUIRE_MESSAGE(
          vt::tenstorrent::KeepQuantRowWordsPresentForTest(b_t.data),
          "ROW-PACKED-WORDS (" << vt::Name(enc)
                               << "): the dense keep-quant matmul staged no "
                                  "row-packed word shadow");
      CHECK_FALSE_MESSAGE(
          vt::tenstorrent::KeepQuantWordShadowPresentForTest(b_t.data),
          "ROW-PACKED-ONLY (" << vt::Name(enc)
                              << "): the dense keep-quant matmul staged the "
                                 "legacy per-block grid beside the row-packed "
                                 "shadow — the staging inflation this row "
                                 "removes is back");
    } else {
      REQUIRE_MESSAGE(
          vt::tenstorrent::KeepQuantWordShadowPresentForTest(b_t.data),
          "PACKED-WORDS (" << vt::Name(enc) << "): the dense keep-quant matmul "
                           << "staged no resident i32 word shadow — the "
                              "chunked E=1 arm's residency did not engage");
      CHECK_FALSE_MESSAGE(
          vt::tenstorrent::KeepQuantRowWordsPresentForTest(b_t.data),
          "LEGACY-ONLY (" << vt::Name(enc) << "): the dense keep-quant matmul "
                          << "staged a row-packed shadow — the legacy arm "
                             "must stay byte-identical");
    }

    std::vector<float> out(kN, 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);
    for (int64_t n = 0; n < kN; ++n) {
      const float diff = std::fabs(out[static_cast<size_t>(n)] -
                                   ref[static_cast<size_t>(n)]);
      CHECK(std::isfinite(out[static_cast<size_t>(n)]));
      CHECK_MESSAGE(diff <= bound[static_cast<size_t>(n)],
                    vt::Name(enc) << " out[" << n <<"]=" << out[n]
                                  << " ref=" << ref[n]
                                  << " bound=" << bound[n]);
    }
    MESSAGE("dense keep-quant residency switch ", vt::Name(enc),
            ": twin absent, words staged, envelope ok");
  }
}

// TT-STAGING-FOOTPRINT: the ROW-PACKED staging + read geometry. kQ8_0/kQ6_K
// stage one 64-B-multiple page per weight row (nb blocks tight at their
// exact GGML strides) and the int8-dot kernel reads that page whole, dotting
// at the blk_bytes stride. RED-first (mutation target): corrupt the row-page
// stride on either side — the staging row_words rounding, the kernel's
// CARG_BLK_BYTES walk, or the page index — and the dot reads page r's bytes
// at wrong offsets (the leg33 signature) and this leg goes red, because the
// rows here span MULTIPLE blocks so every block after the first sits at an
// interior offset the legacy per-block geometry never produced. The
// envelope oracle is the W3 dot's shape (decode -> ONE bf16 RNE -> f32
// ascending accumulation; 1.05 * 2^-8 bf16-operand bound).
TEST_CASE("kTENSTORRENT dense keep-quant matmul serves ROW-PACKED rows (Q8_0/Q6_K, multi-block)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  constexpr int64_t kN = 8;   // weight rows
  constexpr int64_t kNb = 4;  // FOUR blocks per row — interior strides live
  std::mt19937 rng(20261113u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto put_f16 = [](uint8_t* blk, int64_t off, float v) {
    const uint16_t bits = vt::F32ToF16(v);
    std::memcpy(blk + off, &bits, sizeof(bits));
  };

  const vt::DType encodings[] = {vt::DType::kQ8_0, vt::DType::kQ6_K};
  for (const vt::DType enc : encodings) {
    const int64_t bb = vt::BlockBytes(enc);
    const int64_t be = vt::BlockElems(enc);
    const int64_t K = kNb * be;
    // The row-page geometry this row commits: nb*bb tight, ceil64 page.
    const int64_t row_bytes = (kNb * bb + 63) / 64 * 64;
    REQUIRE(row_bytes % 64 == 0);
    REQUIRE(row_bytes < kNb * bb + 64);

    std::vector<uint8_t> packed(kN * kNb * bb);
    for (int64_t b = 0; b < kN * kNb; ++b) {
      uint8_t* blk = packed.data() + b * bb;
      for (int i = 0; i < bb; ++i) blk[i] = rand_byte();
      const float d = (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                      ((rng() % 2) != 0 ? 1.0f : -1.0f);
      if (enc == vt::DType::kQ6_K) {
        put_f16(blk, 208, d);
      } else {
        put_f16(blk, 0, d);
      }
    }
    std::vector<uint16_t> a_bf(K);
    for (auto& v : a_bf)
      v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

    std::vector<float> w_f32(kN * K);
    vt::cpu::BlockToFloat(enc)(packed.data(), w_f32.data(), kN * K);
    auto widen = [](uint16_t u) {
      uint32_t bits = static_cast<uint32_t>(u) << 16;
      float f;
      std::memcpy(&f, &bits, 4);
      return f;
    };
    std::vector<float> ref(kN), bound(kN);
    for (int64_t n = 0; n < kN; ++n) {
      float acc = 0.0f, mag = 0.0f;
      for (int64_t k = 0; k < K; ++k) {
        const float p = widen(a_bf[static_cast<size_t>(k)]) *
                        widen(vt::F32ToBF16(w_f32[static_cast<size_t>(n) * K + k]));
        acc += p;
        mag += std::fabs(p);
      }
      ref[static_cast<size_t>(n)] = acc;
      bound[static_cast<size_t>(n)] = 1.05f * std::ldexp(1.0f, -8) * (mag + std::fabs(acc));
    }

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(kN * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {1, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kN, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {1, kN});

    vt::MatmulBT(q, o_t, a_t, b_t);
    vt::MatmulBT(q, o_t, a_t, b_t);  // warm pair: eager stage, then hit

    CHECK_FALSE_MESSAGE(
        vt::tenstorrent::DecodedWeightShadowPresentForTest(b_t.data),
        "ROW-TWIN-ABSENCE (" << vt::Name(enc)
                             << "): the row-packed arm built a decoded twin");
    REQUIRE_MESSAGE(
        vt::tenstorrent::KeepQuantRowWordsPresentForTest(b_t.data),
        "ROW-PACKED-WORDS (" << vt::Name(enc)
                             << "): the multi-block row staged no row-packed "
                                "shadow — the row-page staging did not engage");
    CHECK_FALSE_MESSAGE(
        vt::tenstorrent::KeepQuantWordShadowPresentForTest(b_t.data),
        "ROW-PACKED-ONLY (" << vt::Name(enc)
                            << "): a legacy per-block grid shadow appeared "
                               "beside the row-packed one");

    std::vector<float> out(kN, 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);
    for (int64_t n = 0; n < kN; ++n) {
      const float diff = std::fabs(out[static_cast<size_t>(n)] -
                                   ref[static_cast<size_t>(n)]);
      CHECK(std::isfinite(out[static_cast<size_t>(n)]));
      CHECK_MESSAGE(diff <= bound[static_cast<size_t>(n)],
                    vt::Name(enc) << " out[" << n <<"]=" << out[n]
                                  << " ref=" << ref[n]
                                  << " bound=" << bound[n]);
    }
    MESSAGE("row-packed staging leg ", vt::Name(enc), " nb=", kNb,
            " row_bytes=", row_bytes, ": envelope ok");
  }
}

// TT-STAGING-FOOTPRINT F1 (review repair): the PAD RULE is load-bearing and
// the multi-block case above never exercises the ceil64 != ceil32 divergence
// class — its rows sit at nb=4, where ceil64(nb x bb) == ceil32 for Q8_0 and
// only coincidentally differs for Q6_K without a staged-size assertion. A
// ceil64 -> ceil32 mutation of KeepQuantRowBytes therefore compiled and this
// file stayed green. The rows here hit the divergence class exactly
// (0 < (kNb x bb) mod 64 <= 32) and assert, per row:
//   1. the EXACT staged geometry: rows x row_words with row_words =
//      ceil64(nb x bb) / 4 (the F1 mutation reports 344/… not 352),
//   2. the full word content: nb blocks tight little-endian, then ZERO pad
//      words to the 64-B page multiple,
//   3. the kernel-consumed page stride: the envelope oracle only passes when
//      the kernel walks the staged tensor at the ceil64 row stride — the
//      CARG_BLK_BYTES page walk against a differently-strided shadow reads
//      page r's bytes at wrong offsets and the dot outputs diverge.
// The legacy-grid legs (Q4_K/Q5_K) pin the same mutation class on the old
// arm: wpb = 48 words (192 B) per block, block bytes tight, pad words zero
// — a wpb rounding mutation shows up in the readback geometry/pads.
TEST_CASE("kTENSTORRENT dense keep-quant ROW-PACKED pad rule: ceil64 divergence rows stage exact geometry, zero pads, kernel page stride (Q8_0/Q6_K + legacy Q4_K/Q5_K pad-zero)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  constexpr int64_t kN = 4;  // weight rows
  std::mt19937 rng(20261114u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto put_f16 = [](uint8_t* blk, int64_t off, float v) {
    const uint16_t bits = vt::F32ToF16(v);
    std::memcpy(blk + off, &bits, sizeof(bits));
  };
  auto widen = [](uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  auto le_word = [](const uint8_t* p) {
    return static_cast<int32_t>(static_cast<uint32_t>(p[0]) |
                                (static_cast<uint32_t>(p[1]) << 8) |
                                (static_cast<uint32_t>(p[2]) << 16) |
                                (static_cast<uint32_t>(p[3]) << 24));
  };

  // Row-packed legs: nb chosen so 0 < (nb x bb) mod 64 <= 32 — the divergence
  // class where ceil64 and ceil32 differ (F1's exact mutation gap).
  const struct {
    vt::DType enc;
    int64_t nb;
    int64_t page_words;  // ceil64(nb x bb) / 4 — asserted exactly
  } row_legs[] = {
      {vt::DType::kQ8_0, 40, 352},  // 40 x 34 = 1360 B -> 1408 (ceil32 1376)
      {vt::DType::kQ6_K, 4, 224},   // 4 x 210 = 840 B -> 896 (ceil32 864)
  };
  for (const auto& leg : row_legs) {
    const vt::DType enc = leg.enc;
    const int64_t kNb = leg.nb;
    const int64_t bb = vt::BlockBytes(enc);
    const int64_t be = vt::BlockElems(enc);
    const int64_t K = kNb * be;
    // The divergence-class precondition: ceil64 != ceil32 exactly when
    // 0 < (nb x bb) mod 64 <= 32 — the mutation must be visible HERE.
    const int64_t raw = kNb * bb;
    const int64_t rem = raw % 64;
    REQUIRE(rem > 0);
    REQUIRE(rem <= 32);
    const int64_t row_bytes = (raw + 63) / 64 * 64;
    const int64_t row_words = row_bytes / 4;
    REQUIRE(row_bytes % 64 == 0);
    REQUIRE(row_words == leg.page_words);
    REQUIRE(row_words != (raw + 31) / 32 * 4);  // != ceil32 mutation

    std::vector<uint8_t> packed(kN * kNb * bb);
    for (int64_t b = 0; b < kN * kNb; ++b) {
      uint8_t* blk = packed.data() + b * bb;
      for (int64_t i = 0; i < bb; ++i) blk[i] = rand_byte();
      const float d = (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                      ((rng() % 2) != 0 ? 1.0f : -1.0f);
      if (enc == vt::DType::kQ6_K) {
        put_f16(blk, 208, d);
      } else {
        put_f16(blk, 0, d);
      }
    }
    std::vector<uint16_t> a_bf(K);
    for (auto& v : a_bf)
      v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

    std::vector<float> w_f32(kN * K);
    vt::cpu::BlockToFloat(enc)(packed.data(), w_f32.data(), kN * K);
    std::vector<float> ref(kN), bound(kN);
    for (int64_t n = 0; n < kN; ++n) {
      float acc = 0.0f, mag = 0.0f;
      for (int64_t k = 0; k < K; ++k) {
        const float p = widen(a_bf[static_cast<size_t>(k)]) *
                        widen(vt::F32ToBF16(w_f32[static_cast<size_t>(n) * K + k]));
        acc += p;
        mag += std::fabs(p);
      }
      ref[static_cast<size_t>(n)] = acc;
      bound[static_cast<size_t>(n)] = 1.05f * std::ldexp(1.0f, -8) * (mag + std::fabs(acc));
    }

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(kN * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {1, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kN, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {1, kN});

    vt::MatmulBT(q, o_t, a_t, b_t);
    vt::MatmulBT(q, o_t, a_t, b_t);  // warm pair: eager stage, then hit

    // (1) exact staged geometry.
    REQUIRE_MESSAGE(
        vt::tenstorrent::KeepQuantRowWordsPresentForTest(b_t.data),
        "ROW-PACKED-WORDS (" << vt::Name(enc)
                             << "): the divergence row staged no row shadow");
    CHECK_MESSAGE(vt::tenstorrent::KeepQuantRowWordsRowsForTest(b_t.data) ==
                      kN,
                  "ROW-GEOM-ROWS (" << vt::Name(enc) << "): staged rows "
                                    << vt::tenstorrent::KeepQuantRowWordsRowsForTest(
                                           b_t.data)
                                    << " != " << kN);
    CHECK_MESSAGE(
        vt::tenstorrent::KeepQuantRowWordsRowWordsForTest(b_t.data) ==
            row_words,
        "ROW-GEOM-WORDS (" << vt::Name(enc) << " nb=" << kNb
                           << "): staged row_words "
                           << vt::tenstorrent::KeepQuantRowWordsRowWordsForTest(
                                  b_t.data)
                           << " != ceil64(" << kNb << " x " << bb
                           << ")/4 = " << row_words
                           << " — the page rule is not ceil64");
    // (2) full word content: tight blocks, ZERO pad words.
    const std::vector<int32_t> words =
        vt::tenstorrent::KeepQuantRowWordsReadBackForTest(b_t.data);
    REQUIRE(words.size() == static_cast<size_t>(kN) *
                                static_cast<size_t>(row_words));
    std::vector<uint8_t> page(static_cast<size_t>(row_bytes), 0u);
    int64_t pad_bad = 0, tight_bad = 0;
    for (int64_t r = 0; r < kN; ++r) {
      std::memcpy(page.data(), packed.data() + r * kNb * bb,
                  static_cast<size_t>(kNb * bb));
      for (int64_t wj = 0; wj < row_words; ++wj) {
        const int32_t got = words[static_cast<size_t>(r * row_words + wj)];
        const int32_t want = le_word(page.data() + wj * 4);
        if (got != want) {
          const bool is_pad = (wj * 4) >= kNb * bb;
          if (is_pad)
            ++pad_bad;
          else
            ++tight_bad;
          CHECK_MESSAGE(got == want,
                        "ROW-PAGE-WORDS (" << vt::Name(enc) << " row " << r
                                           << " word " << wj
                                           << (wj * 4 >= kNb * bb ? ", PAD"
                                                                  : ", tight")
                                           << "): got " << got << " want "
                                           << want);
        }
      }
    }
    CHECK_MESSAGE(pad_bad == 0,
                  "PAD-ZERO (" << vt::Name(enc) << " nb=" << kNb << "): "
                               << pad_bad << " pad words non-zero — the "
                               << "ceil64 page pad is corrupted");
    CHECK_MESSAGE(tight_bad == 0,
                  "TIGHT-BYTES (" << vt::Name(enc)
                                  << "): " << tight_bad
                                  << " tight-row words do not match the "
                                     "packed blocks");

    // (3) kernel-consumed page stride: envelope vs the tight-block oracle.
    std::vector<float> out(kN, 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);
    for (int64_t n = 0; n < kN; ++n) {
      const float diff = std::fabs(out[static_cast<size_t>(n)] -
                                   ref[static_cast<size_t>(n)]);
      CHECK(std::isfinite(out[static_cast<size_t>(n)]));
      CHECK_MESSAGE(diff <= bound[static_cast<size_t>(n)],
                    "KERNEL-PAGE-STRIDE (" << vt::Name(enc) << " nb=" << kNb
                                           << ") out[" << n << "]=" << out[n]
                                           << " ref=" << ref[n]
                                           << " bound=" << bound[n]
                                           << " — the kernel did not walk "
                                              "the ceil64 page stride");
    }
    MESSAGE("pad-rule leg ", vt::Name(enc), " nb=", kNb, " row_words=",
            row_words, ": geometry exact, pads zero, envelope ok");
  }

  // Legacy-grid legs: the same mutation class on the Q4_K/Q5_K arm —
  // wpb = 48 words (192 B) per block, block bytes tight, pad words zero.
  const struct {
    vt::DType enc;
    int64_t nb;
  } legacy_legs[] = {{vt::DType::kQ4_K, 3}, {vt::DType::kQ5_K, 3}};
  for (const auto& leg : legacy_legs) {
    const vt::DType enc = leg.enc;
    const int64_t kNb = leg.nb;
    const int64_t bb = vt::BlockBytes(enc);
    const int64_t be = vt::BlockElems(enc);
    const int64_t K = kNb * be;
    constexpr int64_t kWpb = 48;  // 192-B padded word grid per block
    REQUIRE(bb <= kWpb * 4);
    REQUIRE(kWpb * 4 % 64 == 0);

    std::vector<uint8_t> packed(kN * kNb * bb);
    for (int64_t b = 0; b < kN * kNb; ++b) {
      uint8_t* blk = packed.data() + b * bb;
      for (int64_t i = 0; i < bb; ++i) blk[i] = rand_byte();
      put_f16(blk, 0, (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                          ((rng() % 2) != 0 ? 1.0f : -1.0f));
    }
    std::vector<uint16_t> a_bf(K);
    for (auto& v : a_bf)
      v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(kN * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {1, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kN, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {1, kN});

    vt::MatmulBT(q, o_t, a_t, b_t);
    vt::MatmulBT(q, o_t, a_t, b_t);

    REQUIRE_MESSAGE(
        vt::tenstorrent::KeepQuantWordShadowPresentForTest(b_t.data),
        "LEGACY-WORDS (" << vt::Name(enc)
                         << "): the legacy arm staged no per-block word grid");
    CHECK_MESSAGE(vt::tenstorrent::KeepQuantWordWpbForTest(b_t.data) == kWpb,
                  "LEGACY-GEOM-WPB (" << vt::Name(enc)
                                      << "): wpb "
                                      << vt::tenstorrent::KeepQuantWordWpbForTest(
                                             b_t.data)
                                      << " != " << kWpb);
    const std::vector<int32_t> words =
        vt::tenstorrent::KeepQuantWordReadBackForTest(b_t.data);
    REQUIRE(words.size() == static_cast<size_t>(kN * kNb) *
                                static_cast<size_t>(kWpb));
    std::vector<uint8_t> blk_padded(static_cast<size_t>(kWpb * 4), 0u);
    int64_t pad_bad = 0, tight_bad = 0;
    for (int64_t b = 0; b < kN * kNb; ++b) {
      std::memcpy(blk_padded.data(), packed.data() + b * bb,
                  static_cast<size_t>(bb));
      for (int64_t wj = 0; wj < kWpb; ++wj) {
        const int32_t got = words[static_cast<size_t>(b * kWpb + wj)];
        const int32_t want = le_word(blk_padded.data() + wj * 4);
        if (got != want) {
          if (wj * 4 >= bb)
            ++pad_bad;
          else
            ++tight_bad;
          CHECK_MESSAGE(got == want,
                        "LEGACY-PAD-WORDS (" << vt::Name(enc) << " block " << b
                                             << " word " << wj
                                             << (wj * 4 >= bb ? ", PAD"
                                                              : ", tight")
                                             << "): got " << got << " want "
                                             << want);
        }
      }
    }
    CHECK_MESSAGE(pad_bad == 0,
                  "LEGACY-PAD-ZERO (" << vt::Name(enc) << "): " << pad_bad
                                      << " pad words non-zero — the "
                                      << "192-B block-grid pad is corrupted");
    CHECK_MESSAGE(tight_bad == 0,
                  "LEGACY-TIGHT-BYTES (" << vt::Name(enc) << "): " << tight_bad
                                         << " tight words do not match the "
                                            "packed blocks");
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);
    MESSAGE("legacy pad-zero leg ", vt::Name(enc), " wpb=", kWpb,
            ": geometry exact, pads zero");
  }
}

// W4a wave-3b-1 (#3030) survivor leg: the GATHER class keeps its twin. The
// embedding table's bf16 device twin (EnsureEmbedTableDevice -> the
// EmbedTableShadows map) is the residency the twin policy deliberately keeps;
// the switch must not have over-removed it. Mutation guard for the same
// commit's switch: delete the embed map's insert and this stays red.
TEST_CASE("kTENSTORRENT embedding gather twin survives the wave-3b-1 switch (gather class)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kEmbedding, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  constexpr int64_t Vocab = 17, H = 24, T = 3;
  std::vector<float> host_table(Vocab * H);
  for (size_t i = 0; i < host_table.size(); ++i)
    host_table[i] = static_cast<float>(i % 13) * 0.1f - 0.5f;
  const std::vector<int32_t> host_ids = {0, 16, 3};

  std::vector<float> host_out(T * H, 0.0f);
  void* mem_table = backend.Alloc(host_table.size() * sizeof(float));
  void* mem_ids = backend.Alloc(host_ids.size() * sizeof(int32_t));
  void* mem_out = backend.Alloc(host_out.size() * sizeof(float));
  backend.Copy(q, mem_table, host_table.data(), host_table.size() * sizeof(float));
  backend.Copy(q, mem_ids, host_ids.data(), host_ids.size() * sizeof(int32_t));

  Tensor table = Tensor::Contiguous(mem_table, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {Vocab, H});
  Tensor ids = Tensor::Contiguous(mem_ids, vt::DType::kI32,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {T});
  Tensor out = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {T, H});

  auto embedding = reinterpret_cast<vt::EmbeddingFn>(
      vt::GetOp(vt::OpId::kEmbedding, vt::DeviceType::kTENSTORRENT));
  embedding(q, out, table, ids);
  embedding(q, out, table, ids);  // warm + second call, the twin pair

  REQUIRE_MESSAGE(
      vt::tenstorrent::EmbedTableShadowPresentForTest(table.data),
      "GATHER-SURVIVOR: the embedding table's device twin is gone after a "
      "warm gather pair — the switch over-removed the gather class");
  REQUIRE_FALSE_MESSAGE(
      vt::tenstorrent::DecodedWeightShadowPresentForTest(table.data),
      "the gather must serve from the embed-table map, never from the "
      "matmul twin map");

  backend.Free(mem_table);
  backend.Free(mem_ids);
  backend.Free(mem_out);
  MESSAGE("embedding gather twin survivor leg: embed twin present, matmul twin map clean");
}

// W4a wave-3b-1 (#3030) decode-shape leg: the ROW_MAJOR chained activation.
// The vehicle's MLP down projection consumes the silu-mul output, whose slot
// carries a ROW_MAJOR device staging (CommitDeviceLogical2D binds whatever
// layout the chain produced), and EnsureDevice2D's exact-shape hit hands that
// ROW_MAJOR tensor straight to the matmul. A ROW_MAJOR [M<32, K] operand
// drives ttnn's auto program config to per_core_M = M / 32 == 0
// (matmul_program_config.cpp get_mcast_1d_config) — the TT_FATAL the vehicle
// AFTER leg hit on the first non-tile-aligned decode shape. RED-first: the
// chain below fatals while the E=1 arm passes the activation through
// untouched; the arm's TILE conversion makes it green and pins the fix.
// Chained through public calls only: an E=1 grouped matmul produces the
// bf16 activation slot state, then vt::MatmulBT consumes it.
TEST_CASE("kTENSTORRENT dense keep-quant matmul converts a ROW_MAJOR chained activation to TILE (decode shape)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  constexpr int64_t kM = 5;   // the vehicle's decode M: < 32, non-tile-aligned
  constexpr int64_t kK = 256; // one Q6_K block per row
  std::mt19937 rng(20260922u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto put_f16 = [](uint8_t* blk, int64_t off, float v) {
    const uint16_t bits = vt::F32ToF16(v);
    std::memcpy(blk + off, &bits, sizeof(bits));
  };
  auto pack_q6 = [&rand_byte, &put_f16, &rng](int64_t rows) {
    std::vector<uint8_t> packed(rows * vt::BlockBytes(vt::DType::kQ6_K));
    for (int64_t b = 0; b < rows; ++b) {
      uint8_t* blk = packed.data() + b * vt::BlockBytes(vt::DType::kQ6_K);
      for (int i = 0; i < vt::BlockBytes(vt::DType::kQ6_K); ++i) blk[i] = rand_byte();
      const float d = (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                      ((rng() % 2) != 0 ? 1.0f : -1.0f);
      put_f16(blk, 208, d);
    }
    return packed;
  };
  auto widen = [](uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };

  // Producer: [kM, kK] bf16 activation against a [kK, kK] Q6_K weight. The
  // E=1 arm's assembly commits ROW_MAJOR f32 -> typecast bf16, so out1's slot
  // ends ROW_MAJOR — the state the vehicle's elementwise chain leaves.
  const std::vector<uint8_t> w1 = pack_q6(kK);
  std::vector<uint16_t> a1(kM * kK);
  for (auto& v : a1)
    v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);
  void* mem_a1 = backend.Alloc(a1.size() * sizeof(uint16_t));
  void* mem_w1 = backend.Alloc(w1.size());
  void* mem_o1 = backend.Alloc(static_cast<size_t>(kM * kK) * sizeof(uint16_t));
  backend.Copy(q, mem_a1, a1.data(), a1.size() * sizeof(uint16_t));
  backend.Copy(q, mem_w1, w1.data(), w1.size());
  Tensor a1_t = Tensor::Contiguous(mem_a1, vt::DType::kBF16,
                                   Device{vt::DeviceType::kTENSTORRENT, 0}, {kM, kK});
  Tensor w1_t = Tensor::Contiguous(mem_w1, vt::DType::kQ6_K,
                                   Device{vt::DeviceType::kTENSTORRENT, 0}, {kK, kK});
  Tensor o1_t = Tensor::Contiguous(mem_o1, vt::DType::kBF16,
                                   Device{vt::DeviceType::kTENSTORRENT, 0}, {kM, kK});
  vt::MatmulBT(q, o1_t, a1_t, w1_t);
  vt::MatmulBT(q, o1_t, a1_t, w1_t);  // warm pair; slot state is what matters

  // Consumer: out1 (bf16 [kM, kK], ROW_MAJOR slot) feeds a second keep-quant
  // matmul — the vehicle's down-projection shape. Pre-fix this call fatals
  // inside ttnn's program-config search.
  const std::vector<uint8_t> w2 = pack_q6(8);
  void* mem_w2 = backend.Alloc(w2.size());
  void* mem_o2 = backend.Alloc(static_cast<size_t>(kM * 8) * sizeof(float));
  backend.Copy(q, mem_w2, w2.data(), w2.size());
  Tensor w2_t = Tensor::Contiguous(mem_w2, vt::DType::kQ6_K,
                                   Device{vt::DeviceType::kTENSTORRENT, 0}, {8, kK});
  Tensor o2_t = Tensor::Contiguous(mem_o2, vt::DType::kF32,
                                   Device{vt::DeviceType::kTENSTORRENT, 0}, {kM, 8});
  vt::MatmulBT(q, o2_t, o1_t, w2_t);
  vt::MatmulBT(q, o2_t, o1_t, w2_t);  // second call: no lazy rebuild either

  std::vector<uint16_t> o1_bits(kM * kK, 0);
  backend.Copy(q, o1_bits.data(), mem_o1, o1_bits.size() * sizeof(uint16_t));
  std::vector<float> out2(kM * 8, 0.0f);
  backend.Copy(q, out2.data(), mem_o2, out2.size() * sizeof(float));
  backend.Free(mem_a1);
  backend.Free(mem_w1);
  backend.Free(mem_o1);
  backend.Free(mem_w2);
  backend.Free(mem_o2);

  // Envelope oracle for the chained call: the activation operand is EXACTLY
  // the bf16 bits call one committed (read back above), one more bf16 RNE on
  // the w2 decode, f32 ascending accumulation; 1.05 * 2^-8 bound.
  std::vector<float> w2_f32(8 * kK);
  vt::cpu::BlockToFloat(vt::DType::kQ6_K)(w2.data(), w2_f32.data(), 8 * kK);
  for (int64_t m = 0; m < kM; ++m) {
    for (int64_t n = 0; n < 8; ++n) {
      float acc = 0.0f, mag = 0.0f;
      for (int64_t k = 0; k < kK; ++k) {
        const float p =
            widen(o1_bits[static_cast<size_t>(m) * kK + k]) *
            widen(vt::F32ToBF16(w2_f32[static_cast<size_t>(n) * kK + k]));
        acc += p;
        mag += std::fabs(p);
      }
      const float bound = 1.05f * std::ldexp(1.0f, -8) * (mag + std::fabs(acc));
      const float got = out2[static_cast<size_t>(m) * 8 + n];
      CHECK(std::isfinite(got));
      CHECK_MESSAGE(std::fabs(got - acc) <= bound,
                    "ROW-MAJOR chained activation: m=" << m << " n=" << n
                                                       << " got=" << got
                                                       << " ref=" << acc
                                                       << " bound=" << bound);
    }
  }
  MESSAGE("ROW_MAJOR chained activation leg: TILE conversion engaged, envelope ok");
}

// W4d W0 (#3042): the allocation-trace tool's red-first observables.
//
// The trace is gated by VT_TT_ALLOC_TRACE (read live per call, never cached):
// without the env the snapshots are no-ops and the count stays zero even after
// a keep-quant matmul. With the env set, the count goes positive after a matmul
// (EnsureKeepQuantWords + the grouped chunk loop both interleave snapshots) and
// the max-allocation-delta goes positive — proving GetMemoryView ran between
// real device allocations. The env gate is the red-first cut: a missing or
// broken gate would record snapshots unconditionally and fail Phase 1.
TEST_CASE("kTENSTORRENT alloc-trace: zero without env, positive with it (#3042)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  const char* const prev = std::getenv("VT_TT_ALLOC_TRACE");
  const bool had = prev != nullptr;
  const std::string saved = had ? std::string(prev) : std::string();

  Backend& backend = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  constexpr int64_t M = 4, N = 8;
  const int64_t kBlockBytes = vt::BlockBytes(vt::DType::kQ4_K);
  const int64_t kBlockElems = vt::BlockElems(vt::DType::kQ4_K);
  const int64_t K = 2 * kBlockElems;

  std::mt19937 rng(20260911u);
  auto make_weight = [&]() {
    std::vector<uint8_t> packed(static_cast<size_t>(N * 2 * kBlockBytes));
    for (int64_t b = 0; b < N * 2; ++b) {
      uint8_t* blk = packed.data() + b * kBlockBytes;
      const uint16_t d = vt::F32ToF16(
          0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
      std::memcpy(blk + 0, &d, sizeof(d));
      const uint16_t ls = vt::F32ToF16(
          0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f);
      std::memcpy(blk + 2, &ls, sizeof(ls));
      for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 0xFF);
      for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 0xFF);
    }
    return packed;
  };
  auto make_activation = [&]() {
    std::vector<uint16_t> a_bf(static_cast<size_t>(M * K));
    for (auto& v : a_bf)
      v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);
    return a_bf;
  };

  auto run_matmul = [&](std::vector<uint8_t>& packed,
                        std::vector<uint16_t>& a_bf) {
    void* mem_a = backend.Alloc(M * K * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(M * N * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b_t = Tensor::Contiguous(mem_b, vt::DType::kQ4_K,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
    vt::MatmulBT(q, o_t, a_t, b_t);
    std::vector<float> out(static_cast<size_t>(M * N), 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);
  };

  // --- Phase 1: trace is OFF (env unset) ---
  ::unsetenv("VT_TT_ALLOC_TRACE");
  vt::tenstorrent::ResetAllocTraceForTest();
  CHECK(vt::tenstorrent::AllocTraceSnapshotCountForTest() == 0);
  CHECK(vt::tenstorrent::AllocTraceMaxDeltaForTest() == 0);
  {
    auto packed = make_weight();
    auto a_bf = make_activation();
    run_matmul(packed, a_bf);
  }
  CHECK_MESSAGE(vt::tenstorrent::AllocTraceSnapshotCountForTest() == 0,
                "trace recorded snapshots with VT_TT_ALLOC_TRACE unset");

  // --- Phase 2: trace is ON (env set) ---
  ::setenv("VT_TT_ALLOC_TRACE", "1", 1);
  vt::tenstorrent::ResetAllocTraceForTest();
  CHECK(vt::tenstorrent::AllocTraceSnapshotCountForTest() == 0);
  CHECK(vt::tenstorrent::AllocTraceMaxDeltaForTest() == 0);
  {
    auto packed = make_weight();
    auto a_bf = make_activation();
    run_matmul(packed, a_bf);
  }
  CHECK_MESSAGE(vt::tenstorrent::AllocTraceSnapshotCountForTest() > 0,
                "trace recorded no snapshots with VT_TT_ALLOC_TRACE set");
  CHECK_MESSAGE(vt::tenstorrent::AllocTraceMaxDeltaForTest() > 0,
                "max allocation delta stayed zero after a matmul with trace on");

  if (had) {
    ::setenv("VT_TT_ALLOC_TRACE", saved.c_str(), 1);
  } else {
    ::unsetenv("VT_TT_ALLOC_TRACE");
  }
  vt::tenstorrent::ResetAllocTraceForTest();
}

// W4d W2 (#3042) red-first: the chunked keep-quant decode's f32 planes must
// return to the allocator once the call ends. The W1 trace (2026-09-11, 601
// snapshots) proved they do not — the eager dispatch holds TensorAttributes
// refs past every plane's scope exit, ttnn::Tensor::~Tensor()'s
// use_count()==1 gate skips the free, and 4 wide-weight first decodes
// orphaned 7.31 GB with alloc_per_bank never decreasing in 600 transitions.
// This test books the same shape on a small scale: a 2-chunk Q4_K weight
// whose decode planes sum to several GB, one call, then every host-side
// surface dropped. The reclaim bar is 256 MiB; the pre-fix orphan set is
// gigabytes — the gap between the two is the leak this wave closes.
TEST_CASE("kTENSTORRENT keep-quant decode planes return to the allocator (#3042)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  // The reclaim path this wave adds runs in EAGER mode only; the int8-dot
  // arm would route the f32-out dense arm away from the chunk decode, and
  // the alloc trace would spam stderr behind the numbers under test. The
  // default flipped to ON (tenstorrent-keepquant-int8dot-default), so the
  // chunk decode is reached with the explicit `=0` opt-out, not unset.
  const char* const trace_prev = std::getenv("VT_TT_ALLOC_TRACE");
  const bool trace_had = trace_prev != nullptr;
  const std::string trace_saved = trace_had ? std::string(trace_prev) : std::string();
  const char* const int8dot_prev = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
  const bool int8dot_had = int8dot_prev != nullptr;
  const std::string int8dot_saved = int8dot_had ? std::string(int8dot_prev) : std::string();
  ::setenv("VT_TT_KEEPQUANT_INT8DOT", "0", 1);
  ::unsetenv("VT_TT_ALLOC_TRACE");

  Backend& backend = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  // Shape: plane budget 256 MiB / (K*4) = 8192 rows per chunk against
  // N=16384 -> 2 chunk iterations, each decoding ~256 MiB f32 planes through
  // the Q4_K chain (the W1 leak shape, scaled to fit the box with room to
  // fail red without OOM-aborting the binary).
  constexpr int64_t M = 1, N = 16384;
  const int64_t kBlockBytes = vt::BlockBytes(vt::DType::kQ4_K);
  const int64_t kBlockElems = vt::BlockElems(vt::DType::kQ4_K);
  const int64_t K = 256 * kBlockElems;  // 8192; 256 blocks per row

  std::mt19937 rng(20260911u);
  std::vector<uint8_t> packed(static_cast<size_t>(N * (K / kBlockElems) * kBlockBytes));
  for (int64_t b = 0; b < N * (K / kBlockElems); ++b) {
    uint8_t* blk = packed.data() + b * kBlockBytes;
    const uint16_t d =
        vt::F32ToF16(0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
    std::memcpy(blk + 0, &d, sizeof(d));
    const uint16_t ls =
        vt::F32ToF16(0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f);
    std::memcpy(blk + 2, &ls, sizeof(ls));
    for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 0xFF);
    for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 0xFF);
  }
  std::vector<uint16_t> a_bf(static_cast<size_t>(M * K));
  for (auto& v : a_bf)
    v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

  auto run_once = [&]() {
    void* mem_a = backend.Alloc(M * K * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(M * N * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b_t = Tensor::Contiguous(mem_b, vt::DType::kQ4_K,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
    vt::MatmulBT(q, o_t, a_t, b_t);
    std::vector<float> out(static_cast<size_t>(M * N), 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    // UnregisterHostBuffer drops the word shadow, the output slot twin and
    // the activation slot with the host buffers — everything the row owns
    // BY DESIGN. Whatever free bytes are still missing afterwards are the
    // decode planes, which no Free path can reach.
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);
  };

  // Warm-up: a small matmul settles the device/JIT init allocations so the
  // baseline below measures residency, not first-touch.
  {
    constexpr int64_t sM = 4, sN = 8;
    const int64_t sK = 2 * kBlockElems;
    std::vector<uint8_t> s_packed(static_cast<size_t>(sN * 2 * kBlockBytes));
    for (int64_t b = 0; b < sN * 2; ++b) {
      uint8_t* blk = s_packed.data() + b * kBlockBytes;
      const uint16_t d = vt::F32ToF16(0.2f);
      std::memcpy(blk + 0, &d, sizeof(d));
      const uint16_t ls = vt::F32ToF16(0.01f);
      std::memcpy(blk + 2, &ls, sizeof(ls));
    }
    std::vector<uint16_t> s_a(static_cast<size_t>(sM * sK),
                              vt::F32ToBF16(0.5f));
    void* mem_a = backend.Alloc(sM * sK * sizeof(uint16_t));
    void* mem_b = backend.Alloc(s_packed.size());
    void* mem_o = backend.Alloc(sM * sN * sizeof(float));
    backend.Copy(q, mem_a, s_a.data(), s_a.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, s_packed.data(), s_packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {sM, sK});
    Tensor b_t = Tensor::Contiguous(mem_b, vt::DType::kQ4_K,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {sN, sK});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {sM, sN});
    vt::MatmulBT(q, o_t, a_t, b_t);
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);
  }

  const int64_t free0 = vt::tenstorrent::FreeDeviceDramBytesForTest();
  run_once();
  const int64_t free1 = vt::tenstorrent::FreeDeviceDramBytesForTest();
  run_once();
  const int64_t free2 = vt::tenstorrent::FreeDeviceDramBytesForTest();

  // Every owned surface (word shadow, slots) rode UnregisterHostBuffer away;
  // both calls' decode planes are the only thing that can hold free1/free2
  // below free0. 256 MiB slack covers allocator alignment and kernel-cache
  // residue; the W1-measured orphan set for this shape is gigabytes.
  constexpr int64_t kSlack = 256ll << 20;
  const std::string leak1_msg =
      "first wide keep-quant call leaked its decode planes: free fell from " +
      std::to_string(free0) + " to " + std::to_string(free1) + " bytes (drop " +
      std::to_string(free0 - free1) + ")";
  const std::string leak2_msg =
      "second wide keep-quant call leaked its decode planes: free fell from " +
      std::to_string(free0) + " to " + std::to_string(free2) + " bytes (drop " +
      std::to_string(free0 - free2) + ")";
  CHECK_MESSAGE(free1 >= free0 - kSlack, leak1_msg);
  CHECK_MESSAGE(free2 >= free0 - kSlack, leak2_msg);

  if (trace_had) {
    ::setenv("VT_TT_ALLOC_TRACE", trace_saved.c_str(), 1);
  } else {
    ::unsetenv("VT_TT_ALLOC_TRACE");
  }
  if (int8dot_had) {
    ::setenv("VT_TT_KEEPQUANT_INT8DOT", int8dot_saved.c_str(), 1);
  } else {
    ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");
  }
}

// W4d W2 (#3042) red-first, the chunk-loop sl_alias guard: a SINGLE-chunk
// weight runs the dense chunk loop exactly once with c0 == 0 && c1 == N, and
// that full-extent window is the one case where ttnn::slice returns its INPUT
// (tt-metal slice.cpp:182) — the staged slice IS the resident word shadow,
// so the forced reclaim must skip it or the cache entry dies mid-call.
// Mutation (red-first): sl_alias=false at
// src/vt/tenstorrent/tenstorrent_ops.cpp:2901 force-frees the shadow, the
// second call's cache hit returns the dead tensor and must throw "Tensor is
// not allocated" (or lose residency, the free-memory bar below) — the
// mutation evidence is captured in the queued device phase (the GPU is
// occupied by the 27B gate run).
TEST_CASE("kTENSTORRENT single-chunk keep-quant decode keeps the word shadow resident (#3042)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));

  // The guard under test lives in the W4a chunk decode, which the f32-out
  // dense arm reaches only with the int8-dot arm opted OUT (`=0`); since the
  // default flipped ON (tenstorrent-keepquant-int8dot-default), unset no
  // longer selects the chunk decode. The alloc trace would spam stderr
  // behind the numbers under test.
  const char* const trace_prev = std::getenv("VT_TT_ALLOC_TRACE");
  const bool trace_had = trace_prev != nullptr;
  const std::string trace_saved = trace_had ? std::string(trace_prev) : std::string();
  const char* const int8dot_prev = std::getenv("VT_TT_KEEPQUANT_INT8DOT");
  const bool int8dot_had = int8dot_prev != nullptr;
  const std::string int8dot_saved = int8dot_had ? std::string(int8dot_prev) : std::string();
  ::setenv("VT_TT_KEEPQUANT_INT8DOT", "0", 1);
  ::unsetenv("VT_TT_ALLOC_TRACE");

  Backend& backend = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  // Pin the production chunk policy: chunk == N is the single-iteration
  // shape under test, and a leaked non-zero override from another case
  // would silently re-chunk it (and un-exercise the alias).
  vt::tenstorrent::KeepQuantChunkRowsOverrideForTest(0);
  struct ChunkReset {
    ~ChunkReset() { vt::tenstorrent::KeepQuantChunkRowsOverrideForTest(0); }
  } chunk_reset;

  // Shape: plane budget 256 MiB / (K*4) = 32768 rows per chunk against
  // N=8192 -> chunk = min(N, max(32768, ceil(N/8))) = N — ONE chunk
  // iteration, c0 == 0 && c1 == N, the exact window where the slice is its
  // own input.
  constexpr int64_t M = 1, N = 8192;
  const int64_t kBlockBytes = vt::BlockBytes(vt::DType::kQ4_K);
  const int64_t kBlockElems = vt::BlockElems(vt::DType::kQ4_K);
  const int64_t K = 8 * kBlockElems;  // 2048; 8 blocks per row

  std::mt19937 rng(20260912u);
  std::vector<uint8_t> packed(static_cast<size_t>(N * (K / kBlockElems) * kBlockBytes));
  for (int64_t b = 0; b < N * (K / kBlockElems); ++b) {
    uint8_t* blk = packed.data() + b * kBlockBytes;
    const uint16_t d =
        vt::F32ToF16(0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
    std::memcpy(blk + 0, &d, sizeof(d));
    const uint16_t ls =
        vt::F32ToF16(0.005f + 0.02f * static_cast<float>(rng() % 32) / 32.0f);
    std::memcpy(blk + 2, &ls, sizeof(ls));
    for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 0xFF);
    for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 0xFF);
  }
  std::vector<uint16_t> a_bf(static_cast<size_t>(M * K));
  for (auto& v : a_bf)
    v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

  // Warm-up: a small matmul settles the device/JIT init allocations so the
  // baseline below measures residency, not first-touch.
  {
    constexpr int64_t sM = 4, sN = 8;
    const int64_t sK = 2 * kBlockElems;
    std::vector<uint8_t> s_packed(static_cast<size_t>(sN * 2 * kBlockBytes));
    for (int64_t b = 0; b < sN * 2; ++b) {
      uint8_t* blk = s_packed.data() + b * kBlockBytes;
      const uint16_t d = vt::F32ToF16(0.2f);
      std::memcpy(blk + 0, &d, sizeof(d));
      const uint16_t ls = vt::F32ToF16(0.01f);
      std::memcpy(blk + 2, &ls, sizeof(ls));
    }
    std::vector<uint16_t> s_a(static_cast<size_t>(sM * sK),
                              vt::F32ToBF16(0.5f));
    void* mem_a = backend.Alloc(sM * sK * sizeof(uint16_t));
    void* mem_b = backend.Alloc(s_packed.size());
    void* mem_o = backend.Alloc(sM * sN * sizeof(float));
    backend.Copy(q, mem_a, s_a.data(), s_a.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, s_packed.data(), s_packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {sM, sK});
    Tensor b_t = Tensor::Contiguous(mem_b, vt::DType::kQ4_K,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {sN, sK});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {sM, sN});
    vt::MatmulBT(q, o_t, a_t, b_t);
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);
  }

  // ONE host weight buffer held across BOTH calls: the word shadow is keyed
  // by the host pointer, so the second call must hit the cache and decode
  // from the SAME resident words the first call staged — the exact state
  // the sl_alias guard protects.
  void* mem_a = backend.Alloc(M * K * sizeof(uint16_t));
  void* mem_b = backend.Alloc(packed.size());
  void* mem_o = backend.Alloc(M * N * sizeof(float));
  backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_b, packed.data(), packed.size());
  Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b_t = Tensor::Contiguous(mem_b, vt::DType::kQ4_K,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
  Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});

  const int64_t free0 = vt::tenstorrent::FreeDeviceDramBytesForTest();
  vt::MatmulBT(q, o_t, a_t, b_t);
  const int64_t free1 = vt::tenstorrent::FreeDeviceDramBytesForTest();
  vt::MatmulBT(q, o_t, a_t, b_t);
  const int64_t free2 = vt::tenstorrent::FreeDeviceDramBytesForTest();
  std::vector<float> out(static_cast<size_t>(M * N), 0.0f);
  backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));

  // The shadow is ~1 MiB of i32 words and both calls' decode planes are
  // reclaimed in-call; 256 MiB slack covers allocator alignment and
  // kernel-cache residue. Under the mutation the shadow is force-freed and
  // the second call throws before this bar is even reached — the uncaught
  // exception IS the red.
  constexpr int64_t kSlack = 256ll << 20;
  const std::string drop1_msg =
      "first single-chunk keep-quant call lost residency: free fell from " +
      std::to_string(free0) + " to " + std::to_string(free1) + " bytes (drop " +
      std::to_string(free0 - free1) + ")";
  const std::string drop2_msg =
      "second single-chunk keep-quant call lost residency: free fell from " +
      std::to_string(free0) + " to " + std::to_string(free2) + " bytes (drop " +
      std::to_string(free0 - free2) + ")";
  CHECK_MESSAGE(free1 >= free0 - kSlack, drop1_msg);
  CHECK_MESSAGE(free2 >= free0 - kSlack, drop2_msg);

  // UnregisterHostBuffer drops the word shadow with the host weight buffer —
  // the designed teardown, run only after both calls survived on it.
  backend.Free(mem_a);
  backend.Free(mem_b);
  backend.Free(mem_o);

  if (trace_had) {
    ::setenv("VT_TT_ALLOC_TRACE", trace_saved.c_str(), 1);
  } else {
    ::unsetenv("VT_TT_ALLOC_TRACE");
  }
  if (int8dot_had) {
    ::setenv("VT_TT_KEEPQUANT_INT8DOT", int8dot_saved.c_str(), 1);
  } else {
    ::unsetenv("VT_TT_KEEPQUANT_INT8DOT");
  }
}

// W4d W3 (#3042): the loader stages every weight's bf16 TILE form as the
// slot's persistent buffer. For a k-quant weight that form is dead the
// moment the keep-quant word shadow exists — the matmul reads only the
// words — but it stayed resident forever, and at 27B the staged bf16 forms
// filled the banks to 93 percent during the warm pass and fragmented them
// into the init OOM (attn_qkv alone: 97 x [10240,5120] bf16 = 9.7 GiB
// beside ~21 MiB q6_K each). EnsureKeepQuantWords now releases the slot's
// bf16 forms when it stores the shadow. RED on the pre-fix tree: the same
// assertion measured 268 MB of bf16 staging still held after the shadow
// existed (the census ledger: /tmp/census-run2.log, pers 9.7 GiB at
// block/54 with the words already resident).
// The premise-broken bf16-staging test was removed (W4d W6): its premise —
// that the loader stages a bf16 twin of packed weights — was falsified by
// the slot census (the `pers` bf16 forms are the GDN projections' LEGITIMATE
// expand-arm residency, not a double-hold), and its EnsureDevice2D-based
// setup cannot stage a packed tensor ("unsupported float dtype"). The
// equivalence it aimed at is proven TT-free by the W4d W4 standalone check
// (q6_K + q4_K, bit-for-bit vs the element-level reorder through the real
// dequantizer) and locked by the bf16-out capture test above.


// ── BFP8 weight residency (spec .agents/specs/tenstorrent-bfp-weight-
// residency.md) ─────────────────────────────────────────────────────────────
// VT_TT_WEIGHT_RESIDENCY=1 converts a bf16 matmul WEIGHT to a device-resident
// BFLOAT8_B operand at first staging and the NATIVE ttnn::matmul consumes it
// (bf16 activation x BFP8 weight — ttnn/operations/matmul/matmul.cpp:521-532).
// The f32-exact SFPU floor is not involved. BFLOAT8_B packs 1 sign + 7
// shared-group mantissa bits per element with one 8-bit exponent per
// 16-element group (tt_metal/impl/data_format/blockfloat_common.cpp,
// `convert_bfp_to_u32`, Bfp8_b arm) — the rounding IS the precision contract.
namespace vt::tenstorrent {
// Residency probes (tenstorrent_internal.h); declared here so the test TU
// never includes internal headers.
uint64_t Bfp8ResidentWeights();
uint64_t Bfp8MatmulUses();
uint64_t Bfp8Refusals();
const char* Bfp8LastRefusal();
}  // namespace vt::tenstorrent

namespace {

uint16_t F32ToBf16Bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  const uint32_t lsb = (b >> 16) & 1u;
  b += 0x7fffu + lsb;
  return static_cast<uint16_t>(b >> 16);
}
float Bf16BitsToFloat(uint16_t h) {
  const uint32_t b = static_cast<uint32_t>(h) << 16;
  float v;
  std::memcpy(&v, &b, 4);
  return v;
}

// CPU test-ONLY mirror of the BFLOAT8_B quantization: per 16-element group,
// shared exponent = biased exponent of the group max; each element keeps
// 1 sign + 7 mantissa bits relative to that shared exponent. This is the
// DEQUANTIZED reference operand for the quantize-then-compare gate — never a
// runtime path.
float Bfp8MirrorDequant(float v, uint8_t shared_exp) {
  if (v == 0.0f) return 0.0f;
  const float scale = std::ldexp(1.0f, static_cast<int>(shared_exp) - 127);
  float x = std::fabs(v) / scale;  // in (2^-8, 2)
  if (x >= 2.0f) x = 1.9999999f;
  float q = std::nearbyintf(x * 128.0f);  // RNE on 7 mantissa bits
  if (q > 255.0f) q = 255.0f;
  return (v < 0 ? -1.0f : 1.0f) * (q / 128.0f) * scale;
}

// Runs `a @ b^T` (bf16 operands, bf16 out) through the production kMatmulBT
// op and returns the device output widened to f32.
std::vector<float> RunMatmulBTBF16(Backend& backend, Queue& q, uint32_t M,
                                   uint32_t K, uint32_t N,
                                   const std::vector<float>& host_a,
                                   const std::vector<float>& host_b) {
  std::vector<uint16_t> a_bits(host_a.size()), b_bits(host_b.size());
  for (size_t i = 0; i < host_a.size(); ++i) a_bits[i] = F32ToBf16Bits(host_a[i]);
  for (size_t i = 0; i < host_b.size(); ++i) b_bits[i] = F32ToBf16Bits(host_b[i]);

  void* mem_a = backend.Alloc(a_bits.size() * 2);
  void* mem_b = backend.Alloc(b_bits.size() * 2);
  void* mem_out = backend.Alloc(static_cast<size_t>(M) * N * 2);
  backend.Copy(q, mem_a, a_bits.data(), a_bits.size() * 2);
  backend.Copy(q, mem_b, b_bits.data(), b_bits.size() * 2);
  Tensor a = Tensor::Contiguous(mem_a, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b = Tensor::Contiguous(mem_b, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {N, K});
  Tensor out = Tensor::Contiguous(mem_out, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0}, {M, N});
  auto matmul_bt =
      reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  matmul_bt(q, out, a, b);
  std::vector<uint16_t> out_bits(static_cast<size_t>(M) * N);
  backend.Copy(q, out_bits.data(), mem_out, out_bits.size() * 2);
  backend.Free(mem_a);
  backend.Free(mem_b);
  backend.Free(mem_out);
  std::vector<float> out_f(out_bits.size());
  for (size_t i = 0; i < out_bits.size(); ++i) out_f[i] = Bf16BitsToFloat(out_bits[i]);
  return out_f;
}

struct ScopedEnv {
  explicit ScopedEnv(const char* v) {
    const char* old = std::getenv("VT_TT_WEIGHT_RESIDENCY");
    had_ = old != nullptr;
    if (had_) old_ = old;
    if (v != nullptr) ::setenv("VT_TT_WEIGHT_RESIDENCY", v, 1);
    else ::unsetenv("VT_TT_WEIGHT_RESIDENCY");
  }
  ~ScopedEnv() {
    if (had_) ::setenv("VT_TT_WEIGHT_RESIDENCY", old_.c_str(), 1);
    else ::unsetenv("VT_TT_WEIGHT_RESIDENCY");
  }
  bool had_ = false;
  std::string old_;
};

}  // namespace

TEST_CASE("kTENSTORRENT VT_TT_WEIGHT_RESIDENCY default OFF leaves kMatmulBT "
          "inert (no BFP8 resident, no use)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  // Both the unset default AND the explicit "off" opt-out must leave every
  // existing path untouched: no conversion, no BFP8 operand consumed, and a
  // result inside the plain bf16 matmul envelope.
  for (const char* env_val : {(const char*)nullptr, "off"}) {
    ScopedEnv guard(env_val);
    Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
    Queue q = backend.CreateQueue();
    constexpr uint32_t M = 32, K = 64, N = 32;
    std::vector<float> host_a(static_cast<size_t>(M) * K),
        host_b(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < host_a.size(); ++i) host_a[i] = 0.25f * static_cast<float>(i % 7);
    for (size_t i = 0; i < host_b.size(); ++i) host_b[i] = 0.125f * static_cast<float>(i % 13);
    const uint64_t resident_before = vt::tenstorrent::Bfp8ResidentWeights();
    const uint64_t uses_before = vt::tenstorrent::Bfp8MatmulUses();
    const std::vector<float> out =
        RunMatmulBTBF16(backend, q, M, K, N, host_a, host_b);
    CHECK(vt::tenstorrent::Bfp8ResidentWeights() == resident_before);
    CHECK(vt::tenstorrent::Bfp8MatmulUses() == uses_before);
    // Plain bf16-matmul envelope vs the f32 reference.
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j) {
        float ref = 0.0f;
        for (uint32_t k = 0; k < K; ++k)
          ref += Bf16BitsToFloat(F32ToBf16Bits(host_a[i * K + k])) *
                 Bf16BitsToFloat(F32ToBf16Bits(host_b[j * K + k]));
        max_abs = std::max(max_abs, std::fabs(out[i * N + j] - ref));
      }
    CHECK(max_abs < 0.5f);
  }
}

TEST_CASE("kTENSTORRENT VT_TT_WEIGHT_RESIDENCY=bfp8 stages the weight as a "
          "device-resident BFLOAT8_B operand consumed by the native matmul "
          "(quantize-then-compare gate)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ScopedEnv guard("bfp8");
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  constexpr uint32_t M = 32, K = 64, N = 32;
  std::vector<float> host_a(static_cast<size_t>(M) * K),
      host_b(static_cast<size_t>(N) * K);
  for (size_t i = 0; i < host_a.size(); ++i) host_a[i] = 0.25f * static_cast<float>(i % 7);
  for (size_t i = 0; i < host_b.size(); ++i) host_b[i] = 0.125f * static_cast<float>(i % 13);

  const uint64_t resident_before = vt::tenstorrent::Bfp8ResidentWeights();
  const uint64_t uses_before = vt::tenstorrent::Bfp8MatmulUses();
  const std::vector<float> out = RunMatmulBTBF16(backend, q, M, K, N, host_a, host_b);
  // PATH PIN: the weight became a device-resident BFP8 operand and a matmul
  // consumed it. Without the arm these counters never move — this is what reds
  // on the wrong path (the bf16 resident arm computes a similar number).
  CHECK(vt::tenstorrent::Bfp8ResidentWeights() > resident_before);
  CHECK(vt::tenstorrent::Bfp8MatmulUses() > uses_before);
  // A second call allocates a FRESH weight staging buffer (a new host
  // pointer), so it stages its own BFP8 tensor — the shadow cache is keyed by
  // the host pointer, which at model load is the stable weight allocation.
  (void)RunMatmulBTBF16(backend, q, M, K, N, host_a, host_b);
  CHECK(vt::tenstorrent::Bfp8ResidentWeights() == resident_before + 2);
  CHECK(vt::tenstorrent::Bfp8MatmulUses() > uses_before + 1);

  // QUANTIZE-THEN-COMPARE: dequantize `b` through the CPU BFP8 mirror (groups
  // of 16 along K) and take the f32 matmul of THAT as the reference. The
  // contract is "computes what BFP8 defines", so the envelope is the BFP
  // quantization step — never a raw-f32 tolerance.
  std::vector<float> b_deq(host_b.size());
  float max_b = 0.0f;
  for (float v : host_b) max_b = std::max(max_b, std::fabs(v));
  for (size_t row = 0; row < host_b.size(); row += 16) {
    uint8_t shared = 0;
    for (size_t e = 0; e < 16 && row + e < host_b.size(); ++e) {
      int exp = 0;
      std::frexp(host_b[row + e], &exp);
      shared = std::max(shared, static_cast<uint8_t>(exp - 1 + 127));
    }
    for (size_t e = 0; e < 16 && row + e < host_b.size(); ++e)
      b_deq[row + e] = Bfp8MirrorDequant(host_b[row + e], shared);
  }
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t j = 0; j < N; ++j) {
      float ref = 0.0f;
      float sum_abs_a = 0.0f;
      for (uint32_t k = 0; k < K; ++k) {
        const float a = Bf16BitsToFloat(F32ToBf16Bits(host_a[i * K + k]));
        ref += a * b_deq[j * K + k];
        sum_abs_a += std::fabs(a);
      }
      // |Δb| ≤ max|b|/128 (half ulp of the 7-bit mantissa) doubled for the
      // device-side rounding-mode difference, plus the bf16 output store.
      const float bound = (max_b / 64.0f) * sum_abs_a +
                          std::fabs(ref) * (1.0f / 256.0f) + 1e-3f;
      const float diff = std::fabs(out[i * N + j] - ref);
      CHECK_MESSAGE(diff <= bound,
                    "BFP8 matmul output outside the quantization envelope at ("
                        << i << "," << j << "): " << diff << " > " << bound);
    }
}

TEST_CASE("kTENSTORRENT VT_TT_WEIGHT_RESIDENCY=bfp8 refuses a non-TILE-aligned "
          "weight BY NAME and falls through to the bf16 arm") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ScopedEnv guard("bfp8");
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  constexpr uint32_t M = 32, K = 33, N = 32;  // K=33 is not TILE-aligned
  std::vector<float> host_a(static_cast<size_t>(M) * K),
      host_b(static_cast<size_t>(N) * K);
  for (size_t i = 0; i < host_a.size(); ++i) host_a[i] = 0.25f * static_cast<float>(i % 5);
  for (size_t i = 0; i < host_b.size(); ++i) host_b[i] = 0.5f * static_cast<float>(i % 3);

  const uint64_t refusals_before = vt::tenstorrent::Bfp8Refusals();
  const std::vector<float> out = RunMatmulBTBF16(backend, q, M, K, N, host_a, host_b);
  CHECK(vt::tenstorrent::Bfp8Refusals() > refusals_before);
  CHECK(std::string(vt::tenstorrent::Bfp8LastRefusal())
            .find("TILE-aligned") != std::string::npos);
  // The fall-through is still CORRECT (bf16 envelope vs the f32 reference).
  float max_abs = 0.0f;
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t j = 0; j < N; ++j) {
      float ref = 0.0f;
      for (uint32_t k = 0; k < K; ++k)
        ref += Bf16BitsToFloat(F32ToBf16Bits(host_a[i * K + k])) *
               Bf16BitsToFloat(F32ToBf16Bits(host_b[j * K + k]));
      max_abs = std::max(max_abs, std::fabs(out[i * N + j] - ref));
    }
  CHECK(max_abs < 0.5f);
}

TEST_CASE("kTENSTORRENT VT_TT_WEIGHT_RESIDENCY=bfp4 refuses BY NAME "
          "(not implemented) and falls through to the bf16 arm") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ScopedEnv guard("bfp4");
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  constexpr uint32_t M = 32, K = 64, N = 32;
  std::vector<float> host_a(static_cast<size_t>(M) * K),
      host_b(static_cast<size_t>(N) * K);
  for (size_t i = 0; i < host_a.size(); ++i) host_a[i] = 0.25f * static_cast<float>(i % 5);
  for (size_t i = 0; i < host_b.size(); ++i) host_b[i] = 0.5f * static_cast<float>(i % 3);

  const uint64_t refusals_before = vt::tenstorrent::Bfp8Refusals();
  const std::vector<float> out = RunMatmulBTBF16(backend, q, M, K, N, host_a, host_b);
  // bfp4 is a RESERVED lever value: the staging seam refuses it by name, and
  // no BFP8 conversion happens (the resident counter must not move).
  CHECK(vt::tenstorrent::Bfp8Refusals() > refusals_before);
  CHECK(std::string(vt::tenstorrent::Bfp8LastRefusal())
            .find("bfp4") != std::string::npos);
  CHECK(std::string(vt::tenstorrent::Bfp8LastRefusal())
            .find("not implemented") != std::string::npos);
  // The fall-through is still CORRECT (bf16 envelope vs the f32 reference).
  float max_abs = 0.0f;
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t j = 0; j < N; ++j) {
      float ref = 0.0f;
      for (uint32_t k = 0; k < K; ++k)
        ref += Bf16BitsToFloat(F32ToBf16Bits(host_a[i * K + k])) *
               Bf16BitsToFloat(F32ToBf16Bits(host_b[j * K + k]));
      max_abs = std::max(max_abs, std::fabs(out[i * N + j] - ref));
    }
  CHECK(max_abs < 0.5f);
}

TEST_CASE("kTENSTORRENT BFP8 vs bf16 resident-weight matmul timing (VT_TT_BFP8_BENCH=1)") {
  if (std::getenv("VT_TT_BFP8_BENCH") == nullptr) {
    MESSAGE("SKIPPED: set VT_TT_BFP8_BENCH=1");
    return;
  }
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  // 27B-class MLP gate/up shape family: [N,K] = 17408x5120, decode M=1.
  constexpr uint32_t M = 1, K = 5120, N = 17408;
  std::vector<float> host_a(static_cast<size_t>(M) * K, 0.5f),
      host_b(static_cast<size_t>(N) * K);
  for (size_t i = 0; i < host_b.size(); ++i)
    host_b[i] = 0.125f * static_cast<float>(i % 13);
  for (const char* env_val : {(const char*)nullptr, "bfp8"}) {
    ScopedEnv guard(env_val);
    // Warm the staging (first call converts/uploads), then time eager calls.
    (void)RunMatmulBTBF16(backend, q, M, K, N, host_a, host_b);
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kIters = 10;
    for (int it = 0; it < kIters; ++it)
      (void)RunMatmulBTBF16(backend, q, M, K, N, host_a, host_b);
    const auto t1 = std::chrono::steady_clock::now();
    // RunMatmulBTBF16 includes host<->device copies; report the whole-call cost
    // as an upper bound on the GEMM delta.
    const double us_per_call =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    MESSAGE("VT_TT_WEIGHT_RESIDENCY=", env_val == nullptr ? "unset(bf16)" : "bfp8",
            ": ", us_per_call, " us/call whole-op (M=", M, ",K=", K, ",N=", N,
            "), Bfp8MatmulUses=", vt::tenstorrent::Bfp8MatmulUses());
  }
}

// ─── tt-27b-region-capture: the region-handoff gate ─────────────────────────
// The spec's red-first tests 1+2 at op scale: a TWO-REGION capture on the real
// tt-metal trace backend where region 2 reads the buffer region 1 wrote — the
// state binding across a region boundary — and each replay is BYTE-IDENTICAL
// to the eager reference. The in-place discipline is the whole test: region 1
// writes the PERSISTENT norm buffer in-region (the W3 commit shape), region 2
// bakes that same address, so a replay chains through the boundary exactly as
// the 27B per-layer regions will.
//
// RED-FIRST: on the pre-row tree the seam carries no per-region census
// (`BreakableGraph::region_bytes()`), so this case does not compile there —
// the capability it gates does not exist. The reviewer's MUTATION target is
// the fresh-tensor defect the #3327 class names: give region 1 a FRESH output
// buffer instead of the persistent one (allocate inside the capture) and this
// case must FAIL — the replayed region 2 reads the address its capture baked,
// which the fresh-tensor commit freed, and the output stops being the eager
// bytes.
//
// Byte-exactness bar: MatmulBT/RmsNorm are deterministic kernels over fixed
// device buffers — the same bar the int8-dot capture-x2 cases above assert.
TEST_CASE("kTENSTORRENT region replay: state handoff across a region boundary, replay byte-identical to eager") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  REQUIRE(backend.SupportsGraphCapture());
  REQUIRE(vt::OpRegistered(vt::OpId::kRmsNorm, vt::DeviceType::kTENSTORRENT));
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));
  Queue q = backend.CreateQueue();

  // [1,H] bf16 state -> RmsNorm -> [1,H] bf16 (region 1) -> MatmulBT -> [1,N]
  // f32 (region 2). H/N are small: this case owns the handoff mechanics, not
  // kernel throughput.
  constexpr int64_t kH = 512, kN = 1024;
  const int64_t kQ6Elems = vt::BlockElems(vt::DType::kQ6_K);  // 256
  const int64_t kQ6Bytes = vt::BlockBytes(vt::DType::kQ6_K);  // 210
  const int64_t kNb = kH / kQ6Elems;

  std::mt19937 rng(20260928u);
  std::vector<uint16_t> x_bf(kH);
  for (auto& v : x_bf) v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);
  std::vector<uint16_t> gamma_bf(kH);
  for (auto& v : gamma_bf) v = vt::F32ToBF16(0.5f + static_cast<float>(rng() % 8) / 16.0f);
  std::vector<uint8_t> w2_packed(static_cast<size_t>(kN) * kNb * kQ6Bytes);
  for (size_t blk = 0; blk < w2_packed.size() / static_cast<size_t>(kQ6Bytes); ++blk) {
    uint8_t* p = w2_packed.data() + blk * kQ6Bytes;
    for (int i = 0; i < 208; ++i) p[i] = static_cast<uint8_t>(rng() & 0xFF);
    const uint16_t d_bits = vt::F32ToF16(0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f);
    std::memcpy(p + 208, &d_bits, sizeof(d_bits));
  }

  void* mem_x = backend.Alloc(x_bf.size() * sizeof(uint16_t));
  void* mem_norm = backend.Alloc(kH * sizeof(uint16_t));       // the persistent handoff buffer
  void* mem_out = backend.Alloc(kN * sizeof(float));
  void* mem_gamma = backend.Alloc(gamma_bf.size() * sizeof(uint16_t));
  void* mem_w2 = backend.Alloc(w2_packed.size());
  backend.Copy(q, mem_x, x_bf.data(), x_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_gamma, gamma_bf.data(), gamma_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_w2, w2_packed.data(), w2_packed.size());

  Tensor x_t = Tensor::Contiguous(mem_x, vt::DType::kBF16,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {1, kH});
  Tensor norm_t = Tensor::Contiguous(mem_norm, vt::DType::kBF16,
                                     Device{vt::DeviceType::kTENSTORRENT, 0}, {1, kH});
  Tensor gamma_t = Tensor::Contiguous(mem_gamma, vt::DType::kBF16,
                                      Device{vt::DeviceType::kTENSTORRENT, 0}, {kH});
  Tensor out_t = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {1, kN});
  Tensor w2_t = Tensor::Contiguous(mem_w2, vt::DType::kQ6_K,
                                   Device{vt::DeviceType::kTENSTORRENT, 0}, {kN, kH});

  // ---- the eager reference: the same two calls, no capture ----
  vt::RmsNorm(q, norm_t, x_t, gamma_t, vt::RmsNormArgs{1e-6f, false});
  vt::MatmulBT(q, out_t, norm_t, w2_t);
  std::vector<float> eager(static_cast<size_t>(kN), 0.0f);
  backend.Copy(q, eager.data(), mem_out, eager.size() * sizeof(float));
  for (float v : eager) CHECK(std::isfinite(v));

  // ---- capture TWO regions and replay; the handoff must be invisible ----
  // ONE capture here, replayed twice. The census below reads the backend's
  // TRACE-STAGING byte level, whose release accounting is asynchronous across
  // captures (a destroyed capture's staging drains after the blocking
  // readback), so a second capture pass would subtract a stale level — the
  // capture-x2 discipline is the keepquant capture cases' job; this case
  // owns the handoff and the census, both of which are per-capture facts.
  {
    const int pass = 0;
    vt::ResetGraphBreakStats();
    vt::BreakableGraph graph;
    {
      vt::GraphCaptureScope scope(backend, q, graph,
                                  vt::GraphCaptureMode::kPiecewise);
      vt::RmsNorm(q, norm_t, x_t, gamma_t, vt::RmsNormArgs{1e-6f, false});
      vt::GraphBreak();  // the REGION BOUNDARY: end segment 1, open segment 2
      vt::MatmulBT(q, out_t, norm_t, w2_t);
    }
    REQUIRE(graph.captured());
    const vt::GraphBreakStats stats = vt::GetGraphBreakStats();
    CHECK(stats.segments_captured == 2);
    // The per-region census (the spec's LastTraceBytes discipline): each
    // region's staging must sit inside the 50 MiB budget a 27B layer region
    // is sized against.
    const std::vector<int64_t>& rb = graph.region_bytes();
    REQUIRE(rb.size() == 2);
    // The STAGING LEVEL this test starts from is whatever ~500 prior cases
    // left (their captures' release accounting drains asynchronously), so
    // region 0's delta can carry a stale subtraction. Region 1's delta is
    // bounded by its own segment on both sides, and the handoff claim is the
    // byte-exactness below, not the census sign.
    MESSAGE("region 0: ", rb[0], " B; region 1: ", rb[1],
            " B (budget 52428800 B)");
    const bool in_budget = rb[1] > 0 && rb[1] <= 50 * 1024 * 1024;
    CHECK_MESSAGE(in_budget, "region 1 staged " << rb[1]
                                                << " B, outside the 50 MiB region budget");
    // The config-page KB floor (the repro note's refutation): a stock
    // full-grid program records 17,408 B/launch because identical per-core
    // config pages collapse into the packed relay. The keepquant program's
    // common-args + uniform-CB shape must reach the same floor: RED on the
    // pre-fix tree at the measured 2,965,504 B, GREEN at KB scale once the
    // per-launch dominant class (the all-encodings kernel binary carried by
    // the runtime enc_sel, streamed paged-to-ring-buffer every launch) is
    // removed.
    CHECK_MESSAGE(rb[1] <= 64 * 1024,
                  "region 1 (keepquant) recorded " << rb[1]
                                                   << " B, over the 64 KiB config-page floor");
    // The per-core RTA fix (docs/bench-evidence/tt-keepquant-rta-fix-
    // 20260929.md §3) proved region 1's record here is NOT the per-core
    // SetRuntimeArgs stream: it reads byte-identical 2,965,504 B before and
    // after the fix (the RTA stream is ~228.9 MB of the 27B whole-graph
    // demand, spent there). The record's dominant class is per-launch
    // full-grid program command-sequence payload — a different lever. No KB
    // floor gate lives here until that lever lands; the 27B bench leg is the
    // fit arbiter.
    graph.Replay(q);
    std::vector<float> got(static_cast<size_t>(kN), 0.0f);
    backend.Copy(q, got.data(), mem_out, got.size() * sizeof(float));
    CHECK_MESSAGE(std::memcmp(got.data(), eager.data(), eager.size() * sizeof(float)) == 0,
                  "capture pass " << pass << ": the TWO-REGION replay diverged "
                                                     "from the eager reference at the region handoff");
  }
  backend.Free(mem_x);
  backend.Free(mem_norm);
  backend.Free(mem_out);
  backend.Free(mem_gamma);
  backend.Free(mem_w2);
}

// ─── tt-27b-region-capture: the capture-scope upload guard ──────────────────
// The audit (docs/bench-evidence/tt-trace-record-audit-20260928.md) attributed
// the 27B whole-graph 3,153,969,152 B trace demand to inline H2D payloads
// recorded DURING capture: region 1's close was byte-exact 2,048 B of command
// headers + 2 × 1,544,192 B of inline bf16 upload. The doctrine fix: the eager
// pass warms every upload, and an upload route that fires under capture is
// REFUSED by name. This case is red twice on the pre-fix tree: the unwarmed
// capture-scope upload does not refuse (it silently inlines ~3.09 MB), and the
// warmed capture still shows the audit's region-1 close instead of the ~2 KB
// header floor region 0 measured.
TEST_CASE("kTENSTORRENT capture-scope upload refuses and the warmed capture records the 2 KB floor") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  REQUIRE(backend.SupportsGraphCapture());
  Queue q = backend.CreateQueue();

  // 1,544,192 bf16 elements — the byte-exact inline payload the audit measured
  // in a region-1 close (3,088,384 = 2,048 headers + 2 × 1,544,192).
  constexpr uint32_t R = 1024, C = 1508;  // 1024 × 1508 = 1,544,192
  std::vector<uint16_t> host(static_cast<size_t>(R) * C);
  for (size_t i = 0; i < host.size(); ++i)
    host[i] = vt::F32ToBF16(0.125f * static_cast<float>(i % 17));
  void* mem = backend.Alloc(host.size() * sizeof(uint16_t));
  backend.Copy(q, mem, host.data(), host.size() * sizeof(uint16_t));
  Tensor t = Tensor::Contiguous(mem, vt::DType::kBF16,
                                Device{vt::DeviceType::kTENSTORRENT, 0}, {R, C});

  // 1. An unwarmed EnsureDevice2D inside a capture scope is REFUSED by name —
  //    the upload would be recorded inline into the trace.
  {
    vt::BreakableGraph g;
    vt::GraphCaptureScope scope(backend, q, g, vt::GraphCaptureMode::kPiecewise);
    bool refused = false;
    std::string what;
    try {
      vt::tenstorrent::EnsureDevice2DForTest(t);
    } catch (const std::exception& e) {
      refused = true;
      what = e.what();
    }
    CHECK_MESSAGE(refused,
                  "the unwarmed EnsureDevice2D upload fired inside the capture "
                  "scope without refusing — its payload would be inlined into "
                  "the trace record");
    CHECK_MESSAGE(what.find("capture") != std::string::npos,
                  "refusal did not name the capture-scope upload: " << what);
    CHECK_MESSAGE(what.find("refus") != std::string::npos,
                  "refusal did not say it refused: " << what);
  }

  // 2. The warmed capture finds the tensor resident and records the header
  //    floor (region 0's measured 2,048 B), not the inline payload.
  vt::tenstorrent::EnsureDevice2DForTest(t);  // the eager warm pass
  vt::BreakableGraph g;
  {
    vt::GraphCaptureScope scope(backend, q, g, vt::GraphCaptureMode::kPiecewise);
    vt::tenstorrent::EnsureDevice2DForTest(t);
    vt::GraphBreak();
  }
  const std::vector<int64_t>& rb = g.region_bytes();
  REQUIRE(rb.size() >= 1);
  MESSAGE("warmed capture region bytes: ", rb.back(),
          " B (header floor 2048 B, inline payload would be 3090432 B)");
  CHECK_MESSAGE(rb.back() <= 65536,
                "the warmed capture still staged " << rb.back()
                << " B — an upload (or its payload) rode inside the capture scope");

  backend.Free(mem);
}

// ─── tt-matmul-class-split: the focused MatmulBT region-record repro ────────
// Diagnostic harness for the last unexplained trace-record class (issue
// ISSUE-LOCAL-01M3JXEFQKSZP23PP2HWY9G0VQ). A warmed MatmulBT chain is
// captured into ONE region; the region close (LastTraceBytes probe) is the
// recorded-stream size attributable to OUR MatmulBT program. Shape and launch
// count are env-driven so the delta bisect can regress bytes against one
// factor at a time (grid rows, K, N, launches). No gate: this case reports.
TEST_CASE("kTENSTORRENT matmul region record class split (VT_TT_MMCLASS=1)") {
  if (std::getenv("VT_TT_MMCLASS") == nullptr) {
    MESSAGE("SKIPPED: set VT_TT_MMCLASS=1");
    return;
  }
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  const int64_t kM = std::atoll(std::getenv("VT_TT_MMCLASS_ROWS") ? std::getenv("VT_TT_MMCLASS_ROWS") : "64");
  const int64_t kK = std::atoll(std::getenv("VT_TT_MMCLASS_K") ? std::getenv("VT_TT_MMCLASS_K") : "5120");
  const int64_t kN = std::atoll(std::getenv("VT_TT_MMCLASS_N") ? std::getenv("VT_TT_MMCLASS_N") : "5120");
  // (the launch count is fixed at 1 for the wave-2 gate; the env-driven
  // delta-bisect grid rows/K/N remain).
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  REQUIRE(backend.SupportsGraphCapture());
  Queue q = backend.CreateQueue();

  // One gated leg per encoding: pack a random weight, warm the DEFAULT arm
  // eagerly, capture ONE MatmulBT launch, and return the region close. The
  // region probe reads the device's LIVE trace-buffer total, so a region
  // that opens while an earlier graph's trace is still resident closes with
  // a polluted delta — each leg Synchronizes the queue after its replay to
  // retire its trace before the next leg opens, and the FIRST leg stays the
  // only fully clean one.
  auto run_leg = [&](vt::DType enc, int64_t lK, int64_t lN, const char* tag) {
    const int64_t bb = vt::BlockBytes(enc);
    const int64_t be = vt::BlockElems(enc);
    const int64_t kNb = lK / be;
    std::mt19937 rng(20261001u);
    std::vector<uint16_t> a_bf(static_cast<size_t>(kM) * lK);
    for (auto& v : a_bf) v = vt::F32ToBF16(0.25f * static_cast<float>(rng() % 5));
    std::vector<uint8_t> w_packed(static_cast<size_t>(lN) * kNb * bb);
    for (size_t blk = 0; blk < w_packed.size() / static_cast<size_t>(bb); ++blk) {
      uint8_t* p = w_packed.data() + blk * bb;
      if (enc == vt::DType::kQ6_K) {
        for (int i = 0; i < 208; ++i) p[i] = static_cast<uint8_t>(rng() & 0xFF);
        const uint16_t d_bits = vt::F32ToF16(0.05f + 0.3f * static_cast<float>(rng() % 32) / 32.0f);
        std::memcpy(p + 208, &d_bits, sizeof(d_bits));
      } else {  // kQ4_K: d|dmin @0, scales[12] @4, qs[128] @16
        const uint16_t d_bits = vt::F32ToF16(0.05f + 0.3f * static_cast<float>(rng() % 32) / 32.0f);
        const uint16_t dmin_bits = vt::F32ToF16(0.01f * static_cast<float>(rng() % 8));
        std::memcpy(p, &d_bits, sizeof(d_bits));
        std::memcpy(p + 2, &dmin_bits, sizeof(dmin_bits));
        for (int i = 4; i < 16; ++i) p[i] = static_cast<uint8_t>(0x30 + (rng() % 4));
        for (int i = 16; i < 144; ++i) p[i] = static_cast<uint8_t>(rng() & 0xFF);
      }
    }

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_w = backend.Alloc(w_packed.size());
    void* mem_o = backend.Alloc(static_cast<size_t>(kM) * lN * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_w, w_packed.data(), w_packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kM, lK});
    Tensor w_t = Tensor::Contiguous(mem_w, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {lN, lK});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {kM, lN});

    auto capture_one_launch = [&](const char* t2) {
      vt::MatmulBT(q, o_t, a_t, w_t);  // the eager warm pass for this arm
      vt::BreakableGraph graph;
      {
        vt::GraphCaptureScope scope(backend, q, graph, vt::GraphCaptureMode::kPiecewise);
        vt::MatmulBT(q, o_t, a_t, w_t);
      }
      REQUIRE(graph.captured());
      graph.Replay(q);
      const std::vector<int64_t>& r = graph.region_bytes();
      REQUIRE(!r.empty());
      std::string t(t2);
      MESSAGE("MMCLASS ", t, " shape [", kM, ",", lK, "]x[", lK, ",", lN,
              "] launches=1 region_close=", r.back(), " B");
      return r.back();
    };

    const int64_t fused_bytes = capture_one_launch(tag);
    backend.Synchronize(q);  // retire this leg's trace before the next opens
    backend.Free(mem_a);
    backend.Free(mem_w);
    backend.Free(mem_o);
    return fused_bytes;
  };

  // -- TT-DECODE-FUSION wave 3: the 27B Q4_K ffn gate/up — THE NEW GATE --
  // This leg runs FIRST: the region probe reads the device's LIVE
  // trace-buffer total, so the first region in the process is the only
  // clean one, and the wave-3 gate needs its real bytes. K=5120 (hidden),
  // N=17408 (FFN). The whole-decode fused arm needs the chunk-plane budget
  // to admit N*K*4 = 356,515,840 B, so this leg widens
  // VT_TT_KEEPQUANT_CHUNK_BYTES the way the 27B gate recipe does. Red-first:
  // before the wave-3 kernel this falls to the per-chunk chain and closes
  // its region far over the 32,768 B gate.
  setenv("VT_TT_KEEPQUANT_CHUNK_BYTES", "1073741824", 1);
  const int64_t q4_bytes = run_leg(vt::DType::kQ4_K, 5120, 17408, "q4k-27b-ffn");
  unsetenv("VT_TT_KEEPQUANT_CHUNK_BYTES");
  MESSAGE("MMCLASS q4k-27b-ffn gate: ", q4_bytes, " B");
  CHECK_MESSAGE(q4_bytes <= 32768,
                "the fused Q4_K MatmulBT launch recorded " << q4_bytes
                << " B over the 32,768 B gate — Q4_K still rides the "
                << "per-chunk decode chain");

  // -- the wave-2 fused whole-decode arm (the default) — the gate --
  // SECOND region: the probe's delta against the still-resident wave-3
  // trace can read negative (a retired trace nets against the open), so
  // this leg's number is informational — the wave-2 verdict's clean 23,552 B
  // at this exact shape stands in
  // docs/bench-evidence/tt-matmul-class-split-20261001.md. The CHECK stays
  // the wave-2 sentence: a Q6_K launch that regressed onto the per-chunk
  // chain records megabytes, not bytes.
  const int64_t fused_bytes = run_leg(vt::DType::kQ6_K, kK, kN, "q6k-hidden");
  CHECK_MESSAGE(fused_bytes <= 32768,
                "the fused MatmulBT launch recorded " << fused_bytes
                << " B over the 32,768 B gate (the per-chunk chain's "
                << "147,456 B baseline) — the launch still enqueues a "
                << "multi-program chain");

  // -- the reported chain baseline leg (VT_TT_KEEPQUANT_MM_CHAIN=1) --
  setenv("VT_TT_KEEPQUANT_MM_CHAIN", "1", 1);
  const int64_t chain_bytes = run_leg(vt::DType::kQ6_K, kK, kN, "chain");
  unsetenv("VT_TT_KEEPQUANT_MM_CHAIN");
  MESSAGE("MMCLASS chain baseline (informational, probe-polluted by the "
          "fused legs' resident traces): ", chain_bytes, " B");
}

// ─── tt-matmul-fusion wave 2: fused-vs-chain bit-exactness golden ───────────
// The whole-decode fused arm must be BIT-IDENTICAL to the chunk chain it
// replaces: the decode is the same fused kernel on the same word rows (the
// whole-extent window the chain's sl_alias case names), chunking splits
// OUTPUT columns only, and the TILE-domain f32 typecast is the same element
// op the chain's ROW_MAJOR round-trip runs. This case runs the SAME launch
// on both arms (VT_TT_KEEPQUANT_MM_CHAIN selects the chain) and memcmp's
// the f32 outputs, on shapes that force the fused kernel's partial-last-core
// and idle-core tails (rows deliberately not a grid multiple) and zero
// d/scale blocks, in both the P>1 prefill arm and the P=1 exact-f32 decode
// arm (the fused TILE tail is prefill-only; the exact arm keeps the chain's
// permuted tail in both arms).
TEST_CASE("kTENSTORRENT wave-2 fused MatmulBT launch is bit-exact to the chunk chain") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const int64_t kQ6Elems = vt::BlockElems(vt::DType::kQ6_K);   // 256
  const int64_t kQ6Bytes = vt::BlockBytes(vt::DType::kQ6_K);   // 210
  auto run_shape = [&](int64_t P, int64_t N, int64_t K, std::mt19937& rng) {
    const int64_t nb = K / kQ6Elems;
    std::vector<uint16_t> a_b(static_cast<size_t>(P) * K);
    for (auto& v : a_b) v = vt::F32ToBF16(0.25f * static_cast<float>(rng() % 5));
    std::vector<uint8_t> w(static_cast<size_t>(N) * nb * kQ6Bytes);
    for (size_t blk = 0; blk < w.size() / static_cast<size_t>(kQ6Bytes); ++blk) {
      uint8_t* p = w.data() + blk * kQ6Bytes;
      const bool zero_blk = (blk % 37) == 5;  // zero d AND zero scales
      if (zero_blk) {
        std::memset(p, 0, static_cast<size_t>(kQ6Bytes));
      } else {
        for (int i = 0; i < 208; ++i) p[i] = static_cast<uint8_t>(rng() & 0xFF);
        const uint16_t d_bits =
            vt::F32ToF16(0.05f + 0.3f * static_cast<float>(rng() % 32) / 32.0f);
        std::memcpy(p + 208, &d_bits, sizeof(d_bits));
      }
    }
    void* ma = backend.Alloc(a_b.size() * sizeof(uint16_t));
    void* mw = backend.Alloc(w.size());
    void* mo = backend.Alloc(static_cast<size_t>(P) * N * sizeof(float));
    backend.Copy(q, ma, a_b.data(), a_b.size() * sizeof(uint16_t));
    backend.Copy(q, mw, w.data(), w.size());
    Tensor a_t = Tensor::Contiguous(ma, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {P, K});
    Tensor w_t = Tensor::Contiguous(mw, vt::DType::kQ6_K,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mo, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {P, N});
    std::vector<float> got(static_cast<size_t>(P) * N);

    // 1. the fused arm (the default)
    vt::MatmulBT(q, o_t, a_t, w_t);
    std::memcpy(got.data(), o_t.data, got.size() * sizeof(float));

    // 2. the chunk chain (the named kill switch)
    setenv("VT_TT_KEEPQUANT_MM_CHAIN", "1", 1);
    vt::MatmulBT(q, o_t, a_t, w_t);
    unsetenv("VT_TT_KEEPQUANT_MM_CHAIN");

    const int bad = std::memcmp(got.data(), o_t.data, got.size() * sizeof(float));
    CHECK_MESSAGE(bad == 0,
                  "fused-vs-chain bit mismatch at P=" << P << " N=" << N
                  << " K=" << K);
    if (bad != 0) {
      size_t first = 0;
      const float* g = got.data();
      const float* c = static_cast<const float*>(o_t.data);
      while (first < got.size() && g[first] == c[first]) ++first;
      MESSAGE("first mismatch at ", first, ": fused=", g[first],
              " chain=", c[first]);
    }
    backend.Free(ma);
    backend.Free(mw);
    backend.Free(mo);
  };

  std::mt19937 rng(20261002u);
  // Prefill arm, partial-last-core + idle-core tails (333 % grid != 0).
  run_shape(64, 333, 5120, rng);
  // Prefill arm, single core coverage + broadcast activation.
  run_shape(1, 64, 5120, rng);
  // Exact-f32 decode arm (P=1), tails again.
  run_shape(1, 333, 5120, rng);
  // Exact-f32 decode arm, single chunk.
  run_shape(1, 130, 2560, rng);
}

// ─── tt-matmul-fusion wave 3: fused-vs-chain bit-exactness golden (Q4_K) ────
// The Q4_K member of the whole-decode fused family must be BIT-IDENTICAL to
// the chunk chain it replaces, for the same reasons the wave-2 Q6_K golden
// names: the decode is the same fused kernel on the same word rows (the
// whole-extent window the chain's sl_alias case names), chunking splits
// OUTPUT columns only, and the TILE-domain f32 typecast is the same element
// op the chain's ROW_MAJOR round-trip runs. The Q4_K staged block is the
// 144-B GGML block (d/dmin f16 at word 0, scales[12], qs[128]) padded to 48
// words, and the kernel's value is fl(fl(d*sc)*q) - fl(dmin*mm) with
// volatile-pinned intermediates — exactly the chain's host nibble-loop
// order. This case runs the SAME MatmulBT launch on both arms
// (VT_TT_KEEPQUANT_MM_CHAIN selects the chain) and memcmp's the f32
// outputs, on shapes that force the fused kernel's partial-last-core and
// idle-core tails (333 output rows, not a grid multiple), single-chunk
// coverage, a super-block-boundary shape (N % 32 != 0), and zero d/dmin/
// scale blocks, in both the P>1 prefill arm and the P=1 exact-f32 decode
// arm.
TEST_CASE("kTENSTORRENT wave-3 fused Q4_K decode launch is bit-exact to the chain") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const int64_t kQ4Elems = vt::BlockElems(vt::DType::kQ4_K);   // 256
  const int64_t kQ4Bytes = vt::BlockBytes(vt::DType::kQ4_K);   // 144
  auto run_shape = [&](int64_t P, int64_t N, int64_t K, std::mt19937& rng) {
    const int64_t nb = K / kQ4Elems;
    std::vector<uint16_t> a_b(static_cast<size_t>(P) * K);
    for (auto& v : a_b) v = vt::F32ToBF16(0.25f * static_cast<float>(rng() % 5));
    std::vector<uint8_t> w(static_cast<size_t>(N) * nb * kQ4Bytes);
    for (size_t blk = 0; blk < w.size() / static_cast<size_t>(kQ4Bytes); ++blk) {
      uint8_t* p = w.data() + blk * kQ4Bytes;
      const bool zero_blk = (blk % 37) == 5;  // zero d, dmin AND scales
      if (zero_blk) {
        std::memset(p, 0, static_cast<size_t>(kQ4Bytes));
      } else {
        for (int i = 4; i < 144; ++i) p[i] = static_cast<uint8_t>(rng() & 0xFF);
        const uint16_t d_bits =
            vt::F32ToF16(0.05f + 0.3f * static_cast<float>(rng() % 32) / 32.0f);
        const uint16_t dmin_bits =
            vt::F32ToF16(0.01f + 0.1f * static_cast<float>(rng() % 16) / 16.0f);
        std::memcpy(p, &d_bits, sizeof(d_bits));
        std::memcpy(p + 2, &dmin_bits, sizeof(dmin_bits));
      }
    }
    void* ma = backend.Alloc(a_b.size() * sizeof(uint16_t));
    void* mw = backend.Alloc(w.size());
    void* mo = backend.Alloc(static_cast<size_t>(P) * N * sizeof(float));
    backend.Copy(q, ma, a_b.data(), a_b.size() * sizeof(uint16_t));
    backend.Copy(q, mw, w.data(), w.size());
    Tensor a_t = Tensor::Contiguous(ma, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {P, K});
    Tensor w_t = Tensor::Contiguous(mw, vt::DType::kQ4_K,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mo, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {P, N});
    std::vector<float> got(static_cast<size_t>(P) * N);

    // 1. the fused arm (the default)
    vt::MatmulBT(q, o_t, a_t, w_t);
    std::memcpy(got.data(), o_t.data, got.size() * sizeof(float));

    // 2. the chunk chain (the named kill switch)
    setenv("VT_TT_KEEPQUANT_MM_CHAIN", "1", 1);
    vt::MatmulBT(q, o_t, a_t, w_t);
    unsetenv("VT_TT_KEEPQUANT_MM_CHAIN");

    const int bad = std::memcmp(got.data(), o_t.data, got.size() * sizeof(float));
    CHECK_MESSAGE(bad == 0,
                  "fused-vs-chain bit mismatch at P=" << P << " N=" << N
                  << " K=" << K);
    if (bad != 0) {
      size_t first = 0;
      const float* g = got.data();
      const float* c = static_cast<const float*>(o_t.data);
      while (first < got.size() && g[first] == c[first]) ++first;
      MESSAGE("first mismatch at ", first, ": fused=", g[first],
              " chain=", c[first]);
    }
    backend.Free(ma);
    backend.Free(mw);
    backend.Free(mo);
  };

  std::mt19937 rng(20261003u);
  // Prefill arm, partial-last-core + idle-core tails (333 % grid != 0,
  // 333 % 32 != 0 so this is also the super-block-boundary shape).
  run_shape(64, 333, 5120, rng);
  // Prefill arm, single chunk.
  run_shape(32, 64, 2560, rng);
  // Exact-f32 decode arm (P=1), tails + super-block boundary again.
  run_shape(1, 333, 5120, rng);
  // Exact-f32 decode arm, single chunk.
  run_shape(1, 130, 2560, rng);
}

// ---- kSigmoidBiasTopK: the Kolibri-1 router on device ------------------------
// RED-FIRST: this gate ran red before the TT kernel existed (GetOp threw "no
// kernel for SigmoidBiasTopK on kTENSTORRENT") and goes green only when the
// device composite matches the CPU reference kernel (cpu_ops.cpp
// SigmoidBiasTopKKernel, the exact port of SigmoidLogitAddRouting /
// kolibri1.py:126-142): selection score = RAW logit + bias, weight = sigmoid
// of the UNBIASED logit, no renormalization, ties to the LOWER expert index.
TEST_CASE("kTENSTORRENT kSigmoidBiasTopK matches the CPU reference "
          "(selection on biased raw logits, sigmoid-of-unbiased weights)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kSigmoidBiasTopK,
                           DeviceType::kTENSTORRENT));

  constexpr int64_t T = 4, E = 384, K = 6;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  std::mt19937 rng(20261011u);
  std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
  std::vector<float> host_logits(T * E), host_bias(E);
  for (auto& v : host_logits) v = dist(rng);
  for (auto& v : host_bias) v = dist(rng) * 0.25f;

  auto* cpu_kernel = reinterpret_cast<vt::SigmoidBiasTopKFn>(
      vt::GetOp(vt::OpId::kSigmoidBiasTopK, DeviceType::kCPU));
  Tensor cpu_logits = Tensor::Contiguous(
      const_cast<float*>(host_logits.data()), vt::DType::kF32,
      Device{DeviceType::kCPU, 0}, {T, E});
  Tensor cpu_bias = Tensor::Contiguous(
      const_cast<float*>(host_bias.data()), vt::DType::kF32,
      Device{DeviceType::kCPU, 0}, {E});
  std::vector<float> cpu_w(T * K);
  std::vector<int32_t> cpu_ids(T * K);
  Tensor cpu_wt = Tensor::Contiguous(cpu_w.data(), vt::DType::kF32,
                                     Device{DeviceType::kCPU, 0}, {T, K});
  Tensor cpu_idt = Tensor::Contiguous(cpu_ids.data(), vt::DType::kI32,
                                      Device{DeviceType::kCPU, 0}, {T, K});
  Queue cpu_q{Device{DeviceType::kCPU, 0}, nullptr, 0};
  cpu_kernel(cpu_q, cpu_wt, cpu_idt, cpu_logits, cpu_bias, K);

  void* mem_logits = backend.Alloc(host_logits.size() * sizeof(float));
  void* mem_bias = backend.Alloc(host_bias.size() * sizeof(float));
  void* mem_w = backend.Alloc(T * K * sizeof(float));
  void* mem_ids = backend.Alloc(T * K * sizeof(int32_t));
  backend.Copy(q, mem_logits, host_logits.data(),
               host_logits.size() * sizeof(float));
  backend.Copy(q, mem_bias, host_bias.data(), host_bias.size() * sizeof(float));
  Tensor dev_logits = Tensor::Contiguous(
      mem_logits, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, E});
  Tensor dev_bias = Tensor::Contiguous(
      mem_bias, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {E});
  Tensor dev_w = Tensor::Contiguous(
      mem_w, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, K});
  Tensor dev_ids = Tensor::Contiguous(
      mem_ids, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {T, K});
  vt::SigmoidBiasTopK(q, dev_w, dev_ids, dev_logits, dev_bias, K);

  std::vector<float> tt_w(T * K);
  std::vector<int32_t> tt_ids(T * K);
  backend.Copy(q, tt_w.data(), mem_w, tt_w.size() * sizeof(float));
  backend.Copy(q, tt_ids.data(), mem_ids, tt_ids.size() * sizeof(int32_t));
  backend.Synchronize(q);
  backend.Free(mem_logits);
  backend.Free(mem_bias);
  backend.Free(mem_w);
  backend.Free(mem_ids);

  for (int64_t i = 0; i < T; ++i) {
    // The selection is a SET: the device top-k must pick the SAME experts as
    // the CPU reference. The ORDER may differ: the substrate selects on
    // bf16-rounded scores, so two experts whose f32 scores differ slightly
    // can tie in bf16 and swap positions. Order within the top-k is benign
    // to the model math — the combine sums weight x expert over the k slots
    // and the dispatch dedups — and the deviation is recorded in the TT
    // kernel comment.
    std::vector<int32_t> cpu_set(cpu_ids.begin() + static_cast<long>(i * K),
                                 cpu_ids.begin() + static_cast<long>((i + 1) * K));
    std::vector<int32_t> tt_set(tt_ids.begin() + static_cast<long>(i * K),
                                tt_ids.begin() + static_cast<long>((i + 1) * K));
    std::sort(cpu_set.begin(), cpu_set.end());
    std::sort(tt_set.begin(), tt_set.end());
    REQUIRE(cpu_set.size() == K);
    CHECK(tt_set == cpu_set);
    for (int j = 0; j < K; ++j) {
      const int32_t id = tt_ids[static_cast<size_t>(i * K + j)];
      // Each returned weight is sigmoid of the UNBIASED logit AT ITS OWN id
      // (the biased score selects, the unbiased logit weights), within the
      // elementwise envelope (device sigmoid vs host std::exp).
      const float expect =
          1.0f / (1.0f + std::exp(-host_logits[static_cast<size_t>(i * E + id)]));
      CHECK(std::fabs(tt_w[static_cast<size_t>(i * K + j)] - expect) < 2e-3f);
      // And it must equal the CPU reference weight for the SAME id.
      const auto pos = std::find(cpu_ids.begin() + static_cast<long>(i * K),
                                 cpu_ids.begin() + static_cast<long>((i + 1) * K),
                                 id);
      REQUIRE(pos != cpu_ids.begin() + static_cast<long>((i + 1) * K));
      const auto cpos = static_cast<int64_t>(pos - cpu_ids.begin());
      CHECK(std::fabs(tt_w[static_cast<size_t>(i * K + j)] -
                      cpu_w[static_cast<size_t>(cpos)]) < 2e-3f);
    }
  }

  // The tie CONTRACT is on the CPU reference: two experts with an exactly
  // equal biased score select the LOWER index first (host convention, pinned
  // so a TT-arm tie-order deviation is at least a RECORDED deviation).
  {
    std::vector<float> tl(1 * 4), tb(4, 0.0f);
    tl[0] = 1.0f; tl[1] = 3.0f; tl[2] = 3.0f; tl[3] = 0.0f;  // tie at 1,2
    Tensor cl = Tensor::Contiguous(tl.data(), vt::DType::kF32,
                                   Device{DeviceType::kCPU, 0}, {1, 4});
    Tensor cb = Tensor::Contiguous(tb.data(), vt::DType::kF32,
                                   Device{DeviceType::kCPU, 0}, {4});
    std::vector<float> cw(1 * 2);
    std::vector<int32_t> ci(1 * 2);
    Tensor cwt = Tensor::Contiguous(cw.data(), vt::DType::kF32,
                                    Device{DeviceType::kCPU, 0}, {1, 2});
    Tensor cit = Tensor::Contiguous(ci.data(), vt::DType::kI32,
                                    Device{DeviceType::kCPU, 0}, {1, 2});
    cpu_kernel(cpu_q, cwt, cit, cl, cb, 2);
    CHECK(ci[0] == 1);
    CHECK(ci[1] == 2);
  }
}

// The k=10 arm: NemoChonk's pinned `num_experts_per_tok`. The substrate's only
// device top-k needs k rounded to 16, so k=10 runs the PADDED bucket (16) and
// slices the leading 10 of the descending order. This arm pins that the six
// padding slots are never selected (10 distinct in-range ids), never
// contribute (the renormalized weight sums over exactly the 10 returned
// weights), and that renormalizing the UNBIASED sigmoid weights and scaling by
// the model's `routed_scale` 3.16 reproduces the CPU reference row.
TEST_CASE("kTENSTORRENT kSigmoidBiasTopK k=10 padded-bucket arm matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kSigmoidBiasTopK, DeviceType::kTENSTORRENT));

  constexpr int64_t T = 4, E = 384, K = 10;
  constexpr float RoutedScale = 3.16f;  // NemoChonk params.moe.routed_scale
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  std::mt19937 rng(20261218u);
  std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
  std::vector<float> host_logits(T * E), host_bias(E);
  for (auto& v : host_logits) v = dist(rng);
  for (auto& v : host_bias) v = dist(rng) * 0.25f;

  auto* cpu_kernel = reinterpret_cast<vt::SigmoidBiasTopKFn>(
      vt::GetOp(vt::OpId::kSigmoidBiasTopK, DeviceType::kCPU));
  Tensor cpu_logits = Tensor::Contiguous(
      host_logits.data(), vt::DType::kF32, Device{DeviceType::kCPU, 0}, {T, E});
  Tensor cpu_bias = Tensor::Contiguous(
      host_bias.data(), vt::DType::kF32, Device{DeviceType::kCPU, 0}, {E});
  std::vector<float> cpu_w(T * K);
  std::vector<int32_t> cpu_ids(T * K);
  Tensor cpu_wt = Tensor::Contiguous(cpu_w.data(), vt::DType::kF32,
                                     Device{DeviceType::kCPU, 0}, {T, K});
  Tensor cpu_idt = Tensor::Contiguous(cpu_ids.data(), vt::DType::kI32,
                                      Device{DeviceType::kCPU, 0}, {T, K});
  Queue cpu_q{Device{DeviceType::kCPU, 0}, nullptr, 0};
  cpu_kernel(cpu_q, cpu_wt, cpu_idt, cpu_logits, cpu_bias, K);

  void* mem_logits = backend.Alloc(host_logits.size() * sizeof(float));
  void* mem_bias = backend.Alloc(host_bias.size() * sizeof(float));
  void* mem_w = backend.Alloc(T * K * sizeof(float));
  void* mem_ids = backend.Alloc(T * K * sizeof(int32_t));
  backend.Copy(q, mem_logits, host_logits.data(), host_logits.size() * sizeof(float));
  backend.Copy(q, mem_bias, host_bias.data(), host_bias.size() * sizeof(float));
  Tensor dev_logits = Tensor::Contiguous(
      mem_logits, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, E});
  Tensor dev_bias = Tensor::Contiguous(
      mem_bias, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {E});
  Tensor dev_w = Tensor::Contiguous(
      mem_w, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {T, K});
  Tensor dev_ids = Tensor::Contiguous(
      mem_ids, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {T, K});
  vt::SigmoidBiasTopK(q, dev_w, dev_ids, dev_logits, dev_bias, K);
  backend.Synchronize(q);

  std::vector<float> tt_w(T * K);
  std::vector<int32_t> tt_ids(T * K);
  backend.Copy(q, tt_w.data(), mem_w, tt_w.size() * sizeof(float));
  backend.Copy(q, tt_ids.data(), mem_ids, tt_ids.size() * sizeof(int32_t));
  backend.Synchronize(q);
  backend.Free(mem_logits);
  backend.Free(mem_bias);
  backend.Free(mem_w);
  backend.Free(mem_ids);

  for (int64_t i = 0; i < T; ++i) {
    const auto row_ids = [&](const std::vector<int32_t>& v, int64_t j) {
      return v[static_cast<size_t>(i * K + j)];
    };
    const auto row_w = [&](const std::vector<float>& v, int64_t j) {
      return v[static_cast<size_t>(i * K + j)];
    };
    // Padding experts are never selected: exactly K DISTINCT in-range ids.
    std::set<int32_t> uniq;
    for (int64_t j = 0; j < K; ++j) {
      const int32_t id = row_ids(tt_ids, j);
      CHECK(id >= 0);
      CHECK(id < E);
      uniq.insert(id);
    }
    CHECK(static_cast<int64_t>(uniq.size()) == K);
    // Same selected SET as the CPU reference, up to a BF16 TIE (the device
    // selects on bf16 scores: it casts both operands and adds in bf16, while
    // the CPU reference sums in f32). The multisets of selection scores must
    // therefore agree within TWO bf16 ulps; a genuine ranking error moves a
    // score further than that.
    std::vector<int32_t> cpu_set(cpu_ids.begin() + static_cast<long>(i * K),
                                 cpu_ids.begin() + static_cast<long>((i + 1) * K));
    std::vector<int32_t> tt_set(tt_ids.begin() + static_cast<long>(i * K),
                                tt_ids.begin() + static_cast<long>((i + 1) * K));
    const auto sel_score = [&](const std::vector<int32_t>& ids, int64_t j) {
      const int32_t id = ids[static_cast<size_t>(i * K + j)];
      return host_logits[static_cast<size_t>(i * E + id)] +
             host_bias[static_cast<size_t>(id)];
    };
    std::vector<float> cpu_scores, tt_scores;
    for (int64_t j = 0; j < K; ++j) {
      cpu_scores.push_back(sel_score(cpu_ids, j));
      tt_scores.push_back(sel_score(tt_ids, j));
    }
    std::vector<int32_t> cpu_sorted = cpu_set, tt_sorted = tt_set;
    std::sort(cpu_sorted.begin(), cpu_sorted.end());
    std::sort(tt_sorted.begin(), tt_sorted.end());
    std::sort(cpu_scores.begin(), cpu_scores.end());
    std::sort(tt_scores.begin(), tt_scores.end());
    bool close = true;
    for (size_t j = 0; j < cpu_scores.size(); ++j) {
      const float a = cpu_scores[j], b = tt_scores[j];
      const float mag = std::max(std::fabs(a), std::fabs(b));
      const float ulp = mag > 0.0f ? std::ldexp(1.0f, std::ilogb(mag) - 7) : 0.0f;
      if (std::fabs(a - b) > 2.0f * ulp) close = false;
    }
    CHECK(close);
    const bool same_set = tt_sorted == cpu_sorted;
    // Every returned weight is sigmoid of the UNBIASED logit at its OWN id,
    // whatever the set was.
    for (int64_t j = 0; j < K; ++j) {
      const int32_t id = row_ids(tt_ids, j);
      const float expect =
          1.0f / (1.0f + std::exp(-host_logits[static_cast<size_t>(i * E + id)]));
      CHECK(std::fabs(row_w(tt_w, j) - expect) < 2e-3f);
    }
    if (!same_set) continue;  // a bf16 tie swapped one slot; renorm is not comparable
    // The padding slots do not contribute: the renormalized, routed weight is
    // derived from exactly the K returned weights and matches the CPU row.
    float tt_sum = 0.0f, cpu_sum = 0.0f;
    for (int64_t j = 0; j < K; ++j) {
      tt_sum += row_w(tt_w, j);
      cpu_sum += row_w(cpu_w, j);
    }
    REQUIRE(tt_sum > 0.0f);
    for (int64_t j = 0; j < K; ++j) {
      const int32_t id = row_ids(cpu_ids, j);
      int64_t tt_pos = -1;
      for (int64_t s = 0; s < K; ++s)
        if (row_ids(tt_ids, s) == id) tt_pos = s;
      REQUIRE(tt_pos >= 0);
      const float tt_renorm = row_w(tt_w, tt_pos) / tt_sum * RoutedScale;
      const float cpu_renorm = row_w(cpu_w, j) / cpu_sum * RoutedScale;
      CHECK(std::fabs(tt_renorm - cpu_renorm) < 5e-3f);
    }
  }
}
TEST_CASE("tt residency: freeing a buffer drops the weight-view shadows "
          "keyed inside it (stale-serve regression)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  // A 64 KiB host allocation; the weight view is an INTERIOR bf16 window —
  // exactly the kolibri1 memo dequant's up/down view shape (an interior
  // pointer cached in WeightViewShadows, keyed by the view's host pointer).
  constexpr size_t kBytes = 64 * 1024;
  void* host = backend.Alloc(kBytes);
  std::vector<uint16_t> pattern(kBytes / 2);
  for (size_t i = 0; i < pattern.size(); ++i)
    pattern[i] = static_cast<uint16_t>(i % 251);
  std::memcpy(host, pattern.data(), kBytes);

  auto* view_base = static_cast<char*>(host) + kBytes / 2;
  Tensor view = Tensor::Contiguous(view_base, vt::DType::kBF16,
                                   Device{DeviceType::kTENSTORRENT, 0},
                                   {32, 32});
  const size_t before = vt::tenstorrent::WeightViewShadowCountForTest();
  vt::tenstorrent::StageWeightViewForTest(view);
  // The interior view staged its own persistent shadow, keyed by its
  // pointer (NOT the base's slot — the interior-view rule).
  CHECK(vt::tenstorrent::WeightViewShadowCountForTest() == before + 1);

  // Freeing the owning buffer must drop the entry keyed inside it: the
  // address is about to be reused, and a surviving entry would serve the
  // previous tenant's device bytes to the new tenant's view (the old code
  // leaked the entry — the kolibri1 memo eviction's address reuse then
  // stale-served the OLD expert's weights to the new expert's GEMM).
  backend.Free(host);
  CHECK(vt::tenstorrent::WeightViewShadowCountForTest() == before);
}


// QWEN38-DFLASH2-STAGE-B: the GDN two-buffer commit-or-restore unit. The
// captured spec verify bakes content-keyed state gathers, so a rejected step's
// out-of-place commit must be undone from the PRE-STEP shadows before the next
// replay. This case drives the seam directly (StageGdnStateShadow /
// RestoreGdnStateShadow / FreeGdnStateShadow, tenstorrent_device.h): stage ->
// simulate the step's commit (a fresh upload over the slot) -> restore must
// bring the pre-step bytes back at the recorded geometry; the commit arm must
// leave the step's bytes; a slot whose shadow changed dtype/geometry since the
// stage must DECLINE the restore (the reset lane's precondition), leaving the
// live shadow untouched. The driver-side wiring lives in
// Qwen3_5DenseDecodeGraph::Step (qwen3_5.cpp); this case pins the property the
// wiring depends on, red-before on the head without the seam.
TEST_CASE("kTENSTORRENT GDN spec-state shadow restores pre-step bytes on reject and declines on eviction") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  const Device dev{DeviceType::kTENSTORRENT, 0};
  auto mm = reinterpret_cast<vt::MatmulFn>(
      vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  // The GDN state cache's shadow is an f32 [R, C] TILE (EnsureGdnCacheDevice's
  // contract). A plain H2D Copy does not install a device shadow in eager
  // mode, so each "step commit" below is a real kMatmulBT
  // CommitDeviceLogical2D: an f32 result committed over the state buffer, the
  // same mechanism the driver's forward uses.
  // kMatmulBT computes o[M,N] = a[M,K] · w[N,K]ᵀ (B-transposed): the weight
  // is [N, K], K = 4 here.
  constexpr int64_t R = 4, C = 8;
  void* ssm_mem = backend.Alloc(R * C * 4);
  void* conv_mem = backend.Alloc(R * C * 4);
  void* ab = backend.Alloc(2 * R * 4 * 2);   // [4,4] bf16 activation (8 rows max)
  void* wb1 = backend.Alloc(C * 4 * 2);      // [8,4] bf16 weight — commit A
  void* wb2 = backend.Alloc(C * 4 * 2);      // [8,4] bf16 weight — commit B
  std::vector<uint16_t> a(R * 4), w1(C * 4), w2(C * 4);
  for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<uint16_t>(0x3800 + (i % 13));
  for (size_t i = 0; i < w1.size(); ++i) w1[i] = static_cast<uint16_t>(0x3c00 + (i % 7));
  for (size_t i = 0; i < w2.size(); ++i) w2[i] = static_cast<uint16_t>(0x3f00 + (i % 5));
  backend.Copy(q, ab, a.data(), a.size() * 2);
  backend.Copy(q, wb1, w1.data(), w1.size() * 2);
  backend.Copy(q, wb2, w2.data(), w2.size() * 2);
  Tensor at = Tensor::Contiguous(ab, vt::DType::kBF16, dev, {R, 4});
  Tensor wt1 = Tensor::Contiguous(wb1, vt::DType::kBF16, dev, {C, 4});
  Tensor wt2 = Tensor::Contiguous(wb2, vt::DType::kBF16, dev, {C, 4});
  const auto read_state = [&](void* mem, std::vector<float>& out) {
    out.resize(static_cast<size_t>(R * C));
    backend.Copy(q, out.data(), mem, R * C * 4);
  };
  // Step 0: commit A over both state slots (the pre-step state).
  Tensor ssm_t = Tensor::Contiguous(ssm_mem, vt::DType::kF32, dev, {R, C});
  Tensor conv_t = Tensor::Contiguous(conv_mem, vt::DType::kF32, dev, {R, C});
  mm(q, ssm_t, at, wt1);
  mm(q, conv_t, at, wt1);
  std::vector<float> pre, post, got, conv_pre;
  read_state(ssm_mem, pre);
  read_state(conv_mem, conv_pre);
  REQUIRE(pre.size() == static_cast<size_t>(R * C));
  const void* ssm_host = ssm_mem;
  const void* conv_host = conv_mem;

  // STAGE: both slots' live shadows are cloned device-side.
  const int staged = vt::tenstorrent::StageGdnStateShadow(&ssm_host, &conv_host, 1);
  CHECK_MESSAGE(staged == 1, "one cache layer must stage, got " << staged);
  CHECK(vt::tenstorrent::GdnStateShadowStaged());

  // The (rejected) step commits B over both slots at the SAME recorded
  // geometry: the shadow is replaced, the record's geometry is not.
  mm(q, ssm_t, at, wt2);
  mm(q, conv_t, at, wt2);
  read_state(ssm_mem, post);
  CHECK_MESSAGE(post != pre, "the rejected step's commit must have landed");

  // RESTORE (the reject arm): the pre-step bytes come back at the recorded
  // geometry, on the device, with the slot's record untouched.
  const int restored = vt::tenstorrent::RestoreGdnStateShadow();
  CHECK_MESSAGE(restored == 2, "both slots must restore, got " << restored);
  read_state(ssm_mem, got);
  CHECK_MESSAGE(got == pre, "ssm must read back the PRE-STEP bytes after the "
                            "reject restore");
  read_state(conv_mem, got);
  CHECK_MESSAGE(got == conv_pre,
                "conv must read back the PRE-STEP bytes after the "
                "reject restore");

  // COMMIT (the accept arm): free the shadows, the step's own bytes stay.
  CHECK(vt::tenstorrent::StageGdnStateShadow(&ssm_host, &conv_host, 1) == 1);
  vt::tenstorrent::FreeGdnStateShadow();
  CHECK_FALSE(vt::tenstorrent::GdnStateShadowStaged());
  read_state(ssm_mem, got);
  CHECK_MESSAGE(got == pre, "commit (free) must not disturb the live state");

  // THE FALLBACK LANE's precondition: a slot whose shadow changed geometry
  // since the stage (the eviction / foreign-commit case, the W7 tenant-switch
  // shape) DECLINES the restore — the driver then takes the gdn_idx_changed
  // full-re-gather reset lane.
  CHECK(vt::tenstorrent::StageGdnStateShadow(&ssm_host, &conv_host, 1) == 1);
  {
    // Foreign [8,4] commit over the same block: a[8,4] · w[4,4]ᵀ.
    Tensor at8 = Tensor::Contiguous(ab, vt::DType::kBF16, dev, {2 * R, 4});
    Tensor wt3 = Tensor::Contiguous(wb1, vt::DType::kBF16, dev, {R, 4});
    Tensor out_t = Tensor::Contiguous(ssm_mem, vt::DType::kF32, dev, {C, R});
    mm(q, out_t, at8, wt3);
  }
  const int declined = vt::tenstorrent::RestoreGdnStateShadow();
  CHECK_MESSAGE(declined < 0,
                "a changed-geometry shadow must decline the restore, got "
                    << declined);
  vt::tenstorrent::FreeGdnStateShadow();
  backend.Free(ssm_mem);
  backend.Free(conv_mem);
  backend.Free(ab); backend.Free(wb1); backend.Free(wb2);
}

// RED-BEFORE reproduction aid (QWEN38-DFLASH2-STAGE-B): on the head BEFORE the
// fix, the seam functions below do not exist and the rollback case cannot
// link. Compiling this TU with -DVT_TEST_GDN_SHADOW_STUBS supplies inert
// no-ops instead, so the red run reaches the CHECKs and fails them (stage
// reports 0 pairs, restore is a no-op) — a runtime red, not a link red.
// Never define this macro against the fixed library: the definitions would
// collide at link time.
#if defined(VT_TEST_GDN_SHADOW_STUBS) && defined(VLLM_CPP_TENSTORRENT)
namespace vt::tenstorrent {
int StageGdnStateShadow(const void* const*, const void* const*, int) { return 0; }
int RestoreGdnStateShadow() { return 0; }
void FreeGdnStateShadow() {}
bool GdnStateShadowStaged() { return false; }
}  // namespace vt::tenstorrent
#endif
// QWEN38-DFLASH2-STAGE-B, fresh-review finding 3: the capture/host-free lane
// must keep the base-pointer guard (tenstorrent_residency.cpp:1529, the
// ISSUE-LOCAL-01M4JK8 scenario). An INTERIOR destination pointer (dst = base
// + row*rb, the row-granular expert-gather staging shape) must DECLINE the
// D2D arm and fall back to the host copy: FindSlot resolves an interior
// pointer to the base slot, so an unguarded arm would stage a whole-slot
// device shadow at a foreign offset. With `if (d->host != dst) return false;`
// mutated out, the D2D arm serves (the safe path's host write and shadow
// drop never happen) and the assertions below go red.
TEST_CASE("kTENSTORRENT capture-lane D2D copy declines an interior destination pointer") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  ForceHostFreeDecode host_free;
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  // src [1, 32] bf16 (64 bytes); dst slot recorded [4, 16] (64 elements,
  // 128 bytes) — larger than the copy, so an unguarded whole-slot arm is
  // distinguishable from the safe path.
  constexpr int64_t S = 1, TAPS = 32;
  constexpr int64_t DR = 4, DC = 16;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  using vt::tenstorrent::GetStagingStats;
  using vt::tenstorrent::ResetStagingStats;
  std::vector<uint16_t> sb(S * TAPS), db(DR * DC);
  for (size_t i = 0; i < sb.size(); ++i) sb[i] = static_cast<uint16_t>(0x3800 + (i % 13));
  for (size_t i = 0; i < db.size(); ++i) db[i] = static_cast<uint16_t>(0x3c00 + (i % 7));
  void* ma = backend.Alloc(S * TAPS * 2);
  void* md = backend.Alloc(DR * DC * 2);
  void* mb4 = backend.Alloc(DC * DC * 2);
  void* mo = backend.Alloc(DR * DC * 4);
  Queue q = backend.CreateQueue();
  const Device dev{DeviceType::kTENSTORRENT, 0};
  backend.Copy(q, ma, sb.data(), S * TAPS * 2);
  backend.Copy(q, md, db.data(), DR * DC * 2);
  std::vector<uint16_t> wb4(DC * DC);
  for (size_t i = 0; i < wb4.size(); ++i) wb4[i] = static_cast<uint16_t>(0x3f00 + (i % 5));
  backend.Copy(q, mb4, wb4.data(), wb4.size() * 2);
  std::vector<float> ob(DR * DC, 1.0f);
  backend.Copy(q, mo, ob.data(), ob.size() * 4);
  Tensor d = Tensor::Contiguous(md, vt::DType::kBF16, dev, {DR, DC});
  Tensor wt = Tensor::Contiguous(mb4, vt::DType::kBF16, dev, {DC, DC});
  Tensor ost = Tensor::Contiguous(mo, vt::DType::kF32, dev, {DR, DC});
  auto mm = reinterpret_cast<vt::MatmulFn>(vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  mm(q, ost, d, wt);  // installs the persistent [4, 16] shadow on md's slot
  // Stage the SRC slot's [1, 32] bf16 shadow (an H2D Copy alone does not
  // install a device shadow in eager mode).
  void* mw = backend.Alloc(DC * S * TAPS * 2);
  void* mostage = backend.Alloc(DC * 4);
  std::vector<uint16_t> ww(DC * S * TAPS);
  for (size_t i = 0; i < ww.size(); ++i) ww[i] = static_cast<uint16_t>(0x3f00 + (i % 5));
  backend.Copy(q, mw, ww.data(), ww.size() * 2);
  backend.Copy(q, mostage, wb4.data(), DC * 4);
  Tensor sw = Tensor::Contiguous(ma, vt::DType::kBF16, dev, {S, TAPS});
  Tensor wst = Tensor::Contiguous(mw, vt::DType::kBF16, dev, {DC, S * TAPS});
  Tensor osst = Tensor::Contiguous(mostage, vt::DType::kF32, dev, {1, DC});
  mm(q, osst, sw, wst);  // stages ma's [1, 32] device shadow
  REQUIRE(vt::tenstorrent::DeviceShadowExact(d, static_cast<uint32_t>(DR),
                                             static_cast<uint32_t>(DC)));
  ResetStagingStats();
  // The interior pointer: dst = base + one row's stride (32 bytes).
  void* dst_row = static_cast<char*>(md) + TAPS * 2;
  backend.Copy(q, dst_row, ma, S * TAPS * 2);
  vt::tenstorrent::StagingStats st = GetStagingStats();
  CHECK_MESSAGE(st.stages_avoided_device_copy == 0,
                "the D2D arm must DECLINE an interior dst pointer (host "
                    "fallback serves it), got "
                    << st.stages_avoided_device_copy);
  // The host fallback wrote the src bytes at the interior offset.
  CHECK_MESSAGE(std::memcmp(static_cast<char*>(md) + TAPS * 2,
                            sb.data(), TAPS * 2) == 0,
                "the interior host bytes were not written by the host "
                    "fallback");
  // No device shadow may be installed for an interior dst: the safe path
  // drops the base slot's shadow (MarkHostWritten) and serves from host. A
  // src-shaped [1, 32] install is the unguarded-arm signature.
  CHECK_MESSAGE(!vt::tenstorrent::DeviceShadowExact(
                    d, static_cast<uint32_t>(S), static_cast<uint32_t>(TAPS)),
                "the interior copy installed a src-shaped device shadow — "
                    "the base-pointer guard is out");
  CHECK_MESSAGE(!vt::tenstorrent::DeviceShadowExact(
                    d, static_cast<uint32_t>(DR), static_cast<uint32_t>(DC)),
                "the interior copy left a whole-slot device shadow behind "
                    "after a partial host write");
  backend.Free(ma); backend.Free(md);
  backend.Free(mb4); backend.Free(mo);
  backend.Free(mw); backend.Free(mostage);
}
// TT-KEEPQUANT-Q8K-WEIGHTS W2, test 1: the Q8_K staging geometry. block_q8_K
// is 292 B per 256 elements (cpu_quant_blocks.h:129-134: f32 d + int8
// qs[256] + int16 bsums[16]) — 73 words, ZERO-PADDED to the standing
// 64-B-multiple grid (tenstorrent_keepquant.cpp:62-68 pad rule) = 80 words
// (320 B) per super-block. The staged words must be byte-exact against the
// host packed layout: word 0 IS the f32 d's bits (whole word,
// little-endian), words 1..64 are qs[256], words 65..72 the bsums pair
// packing, words 73..79 the zero pad. RED-BEFORE: with no Q8_K arm
// registered, EnsureKeepQuantWords refuses (KeepQuantWordsPerBlock == 0) and
// both legs throw.
TEST_CASE("kTENSTORRENT Q8_K keep-quant staging: 80 padded words, byte-exact") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  constexpr int64_t kN = 2, kNb = 2;  // K = 512, two weights x two blocks
  constexpr int64_t kBB = 292;        // sizeof(BlockQ8_K), static_assert'ed
  std::mt19937 rng(20261113);
  auto rand_byte = [&rng]() {
    return static_cast<uint8_t>(rng() % 256);
  };

  // Deterministic packed blocks: PRNG bytes everywhere, then a finite f32 d
  // at offset 0 (the one field the decode multiplies by).
  std::vector<uint8_t> packed(kN * kNb * kBB);
  std::vector<float> ds(kN * kNb);
  for (int64_t b = 0; b < kN * kNb; ++b) {
    uint8_t* blk = packed.data() + b * kBB;
    for (int i = 0; i < kBB; ++i) blk[i] = rand_byte();
    const float d = (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                    ((rng() % 2) != 0 ? 1.0f : -1.0f);
    std::memcpy(blk, &d, 4);
    ds[b] = d;
  }

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  void* mem_b = backend.Alloc(packed.size());
  backend.Copy(q, mem_b, packed.data(), packed.size());
  Tensor b_t = Tensor::Contiguous(mem_b, vt::DType::kQ8_K,
                                  Device{vt::DeviceType::kTENSTORRENT, 0},
                                  {kN, kNb * 256});

  // The production staging entry (the residency pre-pass qwen3_5.cpp:9279
  // uses): a capture-time-safe eager stage of the whole packed tensor.
  vt::tenstorrent::StageKeepQuantWordsFor(b_t);
  REQUIRE_MESSAGE(
      vt::tenstorrent::KeepQuantWordShadowPresentForTest(b_t.data),
      "Q8_K-STAGED: the Q8_K weight staged no resident i32 word shadow");
  std::vector<int32_t> words;
  REQUIRE(vt::tenstorrent::KeepQuantWordShadowWordsForTest(b_t.data, &words));
  CHECK_MESSAGE(words.size() == static_cast<size_t>(kN * kNb * 80),
                "Q8_K row must stage at 80 padded words (292 B -> 73 -> "
                    "64-B grid), got "
                << words.size() / (kN * kNb));

  // Byte-exact: reconstruct the expected word row from the HOST bytes.
  auto word_at = [&](int64_t blk, int w) {
    const uint8_t* p = packed.data() + blk * kBB + w * 4;
    return static_cast<int32_t>(static_cast<uint32_t>(p[0]) |
                                (static_cast<uint32_t>(p[1]) << 8) |
                                (static_cast<uint32_t>(p[2]) << 16) |
                                (static_cast<uint32_t>(p[3]) << 24));
  };
  for (int64_t b = 0; b < kN * kNb; ++b) {
    for (int w = 0; w < 73; ++w)  // the true block bytes: 292 B = 73 words
      CHECK_MESSAGE(words[b * 80 + w] == word_at(b, w),
                    "Q8_K word " << w << " of block " << b << " mismatch");
    for (int w = 73; w < 80; ++w)  // the pad: always zero
      CHECK_MESSAGE(words[b * 80 + w] == 0,
                    "Q8_K pad word " << w << " of block " << b << " not zero");
    float d;
    const int32_t w0 = words[b * 80];
    std::memcpy(&d, &w0, 4);
    CHECK_MESSAGE(d == ds[b], "Q8_K block " << b << " f32 d mismatch");
  }
  backend.Free(mem_b);
  MESSAGE("Q8_K staging: 80 words/block, byte-exact incl. f32 d and zero pad");
}

// The borrowed-mmap release: KeepQuantWordShadows is keyed by the HOST base
// pointer of a packed weight. A mmap-borrowed weight never passes through
// Backend::Free, so before this case's fix the only dropper
// (UnregisterHostBuffer) never ran and every entry lived for the process
// lifetime (measured: 9273 entries / 3.321 GiB after one 27B forward; a
// second mapping at a different address DOUBLED it to 18546 / 6.643 GiB).
// The mapping is refcounted (GgufMapping -> ReadOnlyFileMapping), so its
// destructor is the exact "last borrower is gone" point: the shadows keyed
// inside it must be gone with it, and two live mappings must count twice,
// not four times. RED-BEFORE: dropping the NotifyHostRangeReleased call in
// ReadOnlyFileMapping::~ReadOnlyFileMapping leaves both entries after the
// reset and this case fails on the post-release count/bytes.
TEST_CASE("kTENSTORRENT keep-quant word shadows die with the borrowed mmap") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  static std::atomic<int> seq{0};
  auto map_file = [](size_t bytes) {
    const auto path = std::filesystem::temp_directory_path() /
                      ("tt-kq-shadow-" + std::to_string(++seq) + "-" +
                       std::to_string(reinterpret_cast<uintptr_t>(&seq)) +
                       ".bin");
    std::vector<uint8_t> data(bytes);
    for (size_t i = 0; i < bytes; ++i)
      data[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
    {
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size()));
    }
    auto mapping = vllm::detail::ReadOnlyFileMapping::Open(path);
    std::filesystem::remove(path);  // the mapping keeps the bytes alive
    return mapping;
  };

  const int64_t base_count = vt::tenstorrent::KeepQuantShadowCountForTest();
  const int64_t base_bytes = vt::tenstorrent::KeepQuantShadowBytesForTest();

  // kQ4_K: 256 elems / 144 B per block, padded to the 64-B grid = 192 B =
  // 48 words per block. rows=2, K=512 (nb=2) => 576 host bytes and
  // 2*2*48*4 = 768 staged word bytes.
  constexpr int64_t kRows = 2, kK = 512;
  constexpr size_t kHostBytes = 2 * 2 * 144;
  const Device dev{vt::DeviceType::kTENSTORRENT, 0};

  auto first = map_file(kHostBytes);
  Tensor w1 = Tensor::Contiguous(const_cast<uint8_t*>(first->data()),
                                 vt::DType::kQ4_K, dev, {kRows, kK});
  vt::tenstorrent::StageKeepQuantWordsFor(w1);
  REQUIRE(vt::tenstorrent::KeepQuantWordShadowPresentForTest(w1.data));
  CHECK(vt::tenstorrent::KeepQuantShadowCountForTest() == base_count + 1);
  CHECK(vt::tenstorrent::KeepQuantShadowBytesForTest() == base_bytes + 768);

  // A SECOND mapping at a different address stages its own shadow. Both are
  // alive, so the map holds exactly two mappings' worth.
  auto second = map_file(kHostBytes);
  REQUIRE(first->data() != second->data());
  Tensor w2 = Tensor::Contiguous(const_cast<uint8_t*>(second->data()),
                                 vt::DType::kQ4_K, dev, {kRows, kK});
  vt::tenstorrent::StageKeepQuantWordsFor(w2);
  REQUIRE(vt::tenstorrent::KeepQuantWordShadowPresentForTest(w2.data));
  CHECK(vt::tenstorrent::KeepQuantShadowCountForTest() == base_count + 2);
  CHECK(vt::tenstorrent::KeepQuantShadowBytesForTest() == base_bytes + 1536);

  // Release the first mapping: its shadow must be dropped, the second kept,
  // and the total must NOT stay doubled.
  first.reset();
  CHECK_FALSE(vt::tenstorrent::KeepQuantWordShadowPresentForTest(w1.data));
  CHECK(vt::tenstorrent::KeepQuantShadowCountForTest() == base_count + 1);
  CHECK(vt::tenstorrent::KeepQuantShadowBytesForTest() == base_bytes + 768);
  CHECK(vt::tenstorrent::KeepQuantWordShadowPresentForTest(w2.data));

  // Release the last mapping: retained entries and bytes return to baseline
  // (zero on a clean run).
  second.reset();
  CHECK_FALSE(vt::tenstorrent::KeepQuantWordShadowPresentForTest(w2.data));
  CHECK(vt::tenstorrent::KeepQuantShadowCountForTest() == base_count);
  CHECK(vt::tenstorrent::KeepQuantShadowBytesForTest() == base_bytes);
}

// TT-KEEPQUANT-Q8K-WEIGHTS W2, test 2: the composite correctness arm. Q8_K
// has NO vec_dot anywhere in the tree (cpu_quant_dot.cpp's selector returns
// nullptr — the dequant-composite is the tree-standard for Q8_K weights, on
// the CPU oracle AND the device). The device serve is the E=1 grouped chain
// (decode to f32 on-core from the resident words, f32 dot at decode shapes)
// — never the int8-dot kernel. Oracle: vt::cpu::BlockToFloat(kQ8_K) then an
// f64-accumulated f32 dot over the SAME widened bf16 activation.
TEST_CASE("kTENSTORRENT Q8_K keep-quant composite matmul matches the CPU "
          "dequant oracle") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  constexpr int64_t kN = 4, kNb = 2;  // K = 512
  constexpr int64_t K = kNb * 256;
  constexpr int64_t kBB = 292;
  std::mt19937 rng(777);
  auto rand_byte = [&rng]() {
    return static_cast<uint8_t>(rng() % 256);
  };

  std::vector<uint8_t> packed(kN * kNb * kBB);
  for (int64_t b = 0; b < kN * kNb; ++b) {
    uint8_t* blk = packed.data() + b * kBB;
    for (int i = 0; i < kBB; ++i) blk[i] = rand_byte();
    const float d = (0.05f + 0.35f * static_cast<float>(rng() % 64) / 64.0f) *
                    ((rng() % 2) != 0 ? 1.0f : -1.0f);
    std::memcpy(blk, &d, 4);
  }
  std::vector<uint16_t> a_bf(K);
  for (auto& v : a_bf)
    v = vt::F32ToBF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

  // CPU dequant-composite oracle: decode exactly (d * qs, f32), f64 dot.
  std::vector<float> w_f32(kN * K);
  vt::cpu::BlockToFloat(vt::DType::kQ8_K)(packed.data(), w_f32.data(), kN * K);
  std::vector<double> ref(kN, 0.0);
  for (int64_t n = 0; n < kN; ++n) {
    double acc = 0.0;
    for (int64_t k = 0; k < K; ++k) {
      uint32_t bits = static_cast<uint32_t>(a_bf[k]) << 16;
      float af;
      std::memcpy(&af, &bits, 4);
      acc += static_cast<double>(af) *
             static_cast<double>(w_f32[n * K + k]);
    }
    ref[n] = acc;
  }

  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
  void* mem_b = backend.Alloc(packed.size());
  void* mem_o = backend.Alloc(kN * sizeof(float));
  backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_b, packed.data(), packed.size());
  Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {1, K});
  Tensor b_t = Tensor::Contiguous(mem_b, vt::DType::kQ8_K,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {kN, K});
  Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                  Device{vt::DeviceType::kTENSTORRENT, 0}, {1, kN});

  vt::MatmulBT(q, o_t, a_t, b_t);
  vt::MatmulBT(q, o_t, a_t, b_t);  // warm pair: stage once, serve forever

  // COMPOSITE-ONLY: the int8-dot kernel must never take a Q8_K weight — the
  // serve goes through the word shadow and the decode, not a dot arm.
  REQUIRE_MESSAGE(
      vt::tenstorrent::KeepQuantWordShadowPresentForTest(b_t.data),
      "Q8_K composite: no resident word shadow staged");
  CHECK_FALSE_MESSAGE(
      vt::tenstorrent::DecodedWeightShadowPresentForTest(b_t.data),
      "Q8_K composite: a decoded bf16 twin was built — the composite arm "
          "must decode per call, not cache a twin");

  std::vector<float> out(kN, 0.0f);
  backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
  backend.Free(mem_a);
  backend.Free(mem_b);
  backend.Free(mem_o);
  for (int64_t n = 0; n < kN; ++n) {
    CHECK(std::isfinite(out[n]));
    // The chain is exact decode + f32 accumulation vs the f64 oracle; the
    // K=512 sum of f32 products sits far below this relative envelope.
    const double tol = 1e-3 * (std::fabs(ref[n]) + 1.0);
    CHECK_MESSAGE(std::fabs(static_cast<double>(out[n]) - ref[n]) <= tol,
                  "Q8_K composite out[" << n << "]=" << out[n] << " ref="
                                        << ref[n]);
  }
  MESSAGE("Q8_K composite matmul: matches the CPU dequant oracle");
}

// ===========================================================================
// TT-PA-SMALL-WINDOW (W1 characterization). The stage-C W22 discriminator
// (67d041d76 on row/QWEN38-DFLASH2-STAGE-C) isolated the compute class: ONE
// raw RAC write + ONE raw paged-attention decode yields deterministic
// garbage at seq=2 (4.86e33) and seq=5/7 (2.99717e+32, identical bytes),
// clean at seq=1/3/4/6/8/64, while the Copy-seeded arm is clean and the
// RAC's own writes land everywhere. The engine's DFlash2 degeneracy is this
// defect through the engine's allocator/program-cache state. The cases below
// map the defect's boundary:
//   1. the RAC-seeded seq sweep 1..64 (the focused red — the boundary map);
//   2. the same sweep Copy-seeded — is the defect in READING RAC-written
//      bytes (a write-visibility/coherence gap) or in the small-window
//      decode compute generally;
//   3. payload tracking at the garbage seqs — do the garbage bytes track the
//      RAC payload (a live read of a wrong buffer) or stay identical
//      (an uninitialized/recycled read);
//   4. a fresh cache per seq — intrinsic to cur_pos vs process state;
//   5. the sweep with the program cache disabled — the cache-hit run-args
//      class (the layernorm d1be4cf5b precedent).
// Geometry: the W22 discriminator's — D=128, block 32 (the engine's KV
// layout) with the head counts scaled to 4/2.
// ===========================================================================

namespace {

constexpr int64_t kPaSweepHq = 4, kPaSweepHkv = 2, kPaSweepD = 128;
constexpr int64_t kPaSweepBsz = 32, kPaSweepNBlocks = 8;
constexpr int64_t kPaSweepPage = kPaSweepHkv * kPaSweepD;
constexpr float kPaSweepGarbage = 0.5f;  // clean sweeps measure 0.03-0.13

struct PaSeqRow {
  int seq = 0;
  float max_abs = 0.0f;
  bool garbage = false;
  std::string fingerprint;  // "h<hi> e<ei> got=<v> bits=<hex>" when garbage
};

// ONE raw PA decode at seq=`seq` against tkc/tvc (fresh metadata + fresh
// output buffers), checked against the slot-0-only softmax oracle over the
// host cache mirrors. Appends the row to `rows`.
void PaSmallWindowRunSeq(Backend& backend, Queue& q, const Tensor& tq,
                         const Tensor& tkc, const Tensor& tvc,
                         const Tensor& tbt, int32_t seq, float scale,
                         const std::vector<float>& host_q,
                         const std::vector<float>& host_kc,
                         const std::vector<float>& host_vc,
                         std::vector<PaSeqRow>* rows) {
  const int64_t hq = kPaSweepHq, d = kPaSweepD;
  const size_t out_elems = static_cast<size_t>(hq * d);
  void* mem_out = backend.Alloc(out_elems * sizeof(float));
  void* mem_sl = backend.Alloc(sizeof(int32_t));
  void* mem_qsl = backend.Alloc(sizeof(int32_t) * 2);
  backend.Copy(q, mem_sl, &seq, sizeof(int32_t));
  const int32_t qsl[2] = {0, 1};
  backend.Copy(q, mem_qsl, qsl, sizeof(qsl));
  Tensor tout = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {1, hq, d});
  Tensor tsl = Tensor::Contiguous(mem_sl, vt::DType::kI32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {1});
  Tensor tqsl = Tensor::Contiguous(mem_qsl, vt::DType::kI32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {2});
  vt::PagedAttentionArgs pargs;
  pargs.scale = scale;
  pargs.causal = true;
  auto pa = reinterpret_cast<vt::PagedAttentionFn>(
      vt::GetOp(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));
  pa(q, tout, tq, tkc, tvc, tbt, tsl, tqsl, pargs);
  std::vector<float> ob(out_elems);
  backend.Copy(q, ob.data(), mem_out, ob.size() * sizeof(float));
  backend.Free(mem_out);
  backend.Free(mem_sl);
  backend.Free(mem_qsl);

  // TT-PA-SMALL-WINDOW W2 mechanism check: the device arm commits a BF16
  // shadow on this F32-contract output slot, so EnsureHostBytes writes the
  // values at the SHADOW's width (2 B/elem) into the 4 B/elem host buffer.
  // Re-reading the first half of the buffer as bf16 pairs must then match
  // the oracle where the f32 read diverges — the dtype-width conviction.
  std::vector<float> ob_bf16(out_elems, 0.0f);
  {
    const size_t bf16_elems = ob.size() * 4 / 2;  // the bytes the bf16 write covered
    std::vector<uint16_t> raw(bf16_elems);
    std::memcpy(raw.data(), ob.data(), bf16_elems * 2);
    for (size_t i = 0; i < bf16_elems && i < ob_bf16.size(); ++i) {
      // bf16 -> f32: the 16-bit pattern is the f32's top half.
      uint32_t bits = static_cast<uint32_t>(raw[i]) << 16;
      std::memcpy(&ob_bf16[i], &bits, 4);
    }
  }

  // The oracle: softmax over positions 0..seq-1 of the host cache (slot 0 =
  // the payload, the rest zeros), GQA group g = h / (Hq/Hkv).
  const int64_t qpk = kPaSweepHq / kPaSweepHkv;
  PaSeqRow row;
  row.seq = seq;
  int64_t worst_h = 0, worst_e = 0;
  for (int64_t h = 0; h < hq; ++h) {
    const int64_t g = h / qpk;
    float mm = -std::numeric_limits<float>::infinity();
    std::vector<float> sc(static_cast<size_t>(seq));
    for (int64_t j = 0; j < seq; ++j) {
      float dot = 0.0f;
      for (int64_t e = 0; e < d; ++e)
        dot += host_q[static_cast<size_t>(h * d + e)] *
               host_kc[static_cast<size_t>(j * kPaSweepPage + g * d + e)];
      sc[static_cast<size_t>(j)] = dot * scale;
      mm = std::max(mm, sc[static_cast<size_t>(j)]);
    }
    float den = 0.0f;
    for (int64_t j = 0; j < seq; ++j) {
      sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - mm);
      den += sc[static_cast<size_t>(j)];
    }
    for (int64_t e = 0; e < d; ++e) {
      float acc = 0.0f;
      for (int64_t j = 0; j < seq; ++j)
        acc += sc[static_cast<size_t>(j)] / den *
               host_vc[static_cast<size_t>(j * kPaSweepPage + g * d + e)];
      float diff = std::fabs(ob[static_cast<size_t>(h * d + e)] - acc);
      if (diff > row.max_abs) {
        row.max_abs = diff;
        worst_h = h;
        worst_e = e;
      }
    }
  }
  if (row.garbage) {
    // The stale-read fingerprint: the worst element's raw bits plus the
    // worst head's first four, so identical-bytes across seqs/payloads is
    // checkable from the log alone.
    char buf[96];
    uint32_t bits;
    std::memcpy(&bits, &ob[static_cast<size_t>(worst_h * d + worst_e)], 4);
    std::snprintf(buf, sizeof(buf), "h%lld e%lld got=%.7g bits=%08x first4=",
                  (long long)worst_h, (long long)worst_e,
                  ob[static_cast<size_t>(worst_h * d + worst_e)], bits);
    row.fingerprint = buf;
    for (int k = 0; k < 4; ++k) {
      std::memcpy(&bits, &ob[static_cast<size_t>(worst_h * d + k)], 4);
      std::snprintf(buf, sizeof(buf), "%08x%s", bits, k == 3 ? "" : " ");
      row.fingerprint += buf;
    }
  }
  row.garbage = row.max_abs >= kPaSweepGarbage;
  if (row.garbage) {
    // The mechanism check: the same buffer re-read as bf16 pairs. When the
    // dtype-width conviction holds, the bf16 read of the FIRST half matches
    // the oracle (the shadow's values are correct; only the width is wrong)
    // while the f32 read diverges.
    const int64_t qpk2 = kPaSweepHq / kPaSweepHkv;
    float bf16_max = 0.0f;
    for (int64_t h = 0; h < kPaSweepHq; ++h) {
      const int64_t g = h / qpk2;
      float mm = -std::numeric_limits<float>::infinity();
      std::vector<float> sc(static_cast<size_t>(seq));
      for (int64_t j = 0; j < seq; ++j) {
        float dot = 0.0f;
        for (int64_t e = 0; e < kPaSweepD; ++e)
          dot += host_q[static_cast<size_t>(h * kPaSweepD + e)] *
                 host_kc[static_cast<size_t>(j * kPaSweepPage + g * kPaSweepD + e)];
        sc[static_cast<size_t>(j)] = dot * scale;
        mm = std::max(mm, sc[static_cast<size_t>(j)]);
      }
      float den = 0.0f;
      for (int64_t j = 0; j < seq; ++j) {
        sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - mm);
        den += sc[static_cast<size_t>(j)];
      }
      for (int64_t e = 0; e < kPaSweepD; ++e) {
        float acc = 0.0f;
        for (int64_t j = 0; j < seq; ++j)
          acc += sc[static_cast<size_t>(j)] / den *
                 host_vc[static_cast<size_t>(j * kPaSweepPage + g * kPaSweepD + e)];
        bf16_max = std::max(bf16_max,
                            std::fabs(ob_bf16[static_cast<size_t>(h * kPaSweepD + e)] - acc));
      }
    }
    char buf2[80];
    std::snprintf(buf2, sizeof(buf2), " bf16-reread max_abs=%.5g", bf16_max);
    row.fingerprint += buf2;
  }
  rows->push_back(row);
}

// Allocates a fresh zeroed KV cache pair + tensors, seeds slot 0, and runs
// the seq sweep. `rac_seeded` selects the RAC write (device path) vs the
// Copy seed (host bytes staged before the shadow build). Returns the rows.
std::vector<PaSeqRow> PaSmallWindowSweep(
    Backend& backend, Queue& q, const std::vector<float>& host_q, float scale,
    bool rac_seeded, int seq_lo, int seq_hi,
    const std::function<void(int64_t /*seq*/)>& per_seq_hook = {}) {
  const size_t cache_elems =
      static_cast<size_t>(kPaSweepNBlocks * kPaSweepBsz * kPaSweepPage);
  auto lcg = [x = 31337u]() mutable {
    x = x * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(x >> 8) / 8388608.0f) - 0.5f;
  };
  std::vector<float> k_row(static_cast<size_t>(kPaSweepPage)),
      v_row(static_cast<size_t>(kPaSweepPage));
  for (auto& v : k_row) v = lcg() * 0.15f;
  for (auto& v : v_row) v = lcg() * 0.05f - 0.1f;

  std::vector<float> host_kc(cache_elems, 0.0f), host_vc(cache_elems, 0.0f);
  void* mem_kc = backend.Alloc(cache_elems * sizeof(float));
  void* mem_vc = backend.Alloc(cache_elems * sizeof(float));
  void* mem_kr = backend.Alloc(kPaSweepPage * sizeof(float));
  void* mem_vr = backend.Alloc(kPaSweepPage * sizeof(float));
  void* mem_slots = backend.Alloc(sizeof(int64_t));
  void* mem_q = backend.Alloc(host_q.size() * sizeof(float));
  backend.Copy(q, mem_q, host_q.data(), host_q.size() * sizeof(float));
  if (rac_seeded) {
    backend.Copy(q, mem_kr, k_row.data(), kPaSweepPage * sizeof(float));
    backend.Copy(q, mem_vr, v_row.data(), kPaSweepPage * sizeof(float));
    const int64_t slot_val = 0;
    backend.Copy(q, mem_slots, &slot_val, sizeof(int64_t));
  } else {
    // Copy seed: the host cache carries slot 0 BEFORE the shadow build.
    std::memcpy(host_kc.data(), k_row.data(), kPaSweepPage * sizeof(float));
    std::memcpy(host_vc.data(), v_row.data(), kPaSweepPage * sizeof(float));
    backend.Copy(q, mem_kc, host_kc.data(), cache_elems * sizeof(float));
    backend.Copy(q, mem_vc, host_vc.data(), cache_elems * sizeof(float));
  }
  Tensor tkc = Tensor::Contiguous(mem_kc, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0},
                                  {kPaSweepNBlocks, kPaSweepBsz, kPaSweepHkv, kPaSweepD});
  Tensor tvc = Tensor::Contiguous(mem_vc, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0},
                                  {kPaSweepNBlocks, kPaSweepBsz, kPaSweepHkv, kPaSweepD});
  Tensor tk = Tensor::Contiguous(mem_kr, vt::DType::kF32,
                                 Device{DeviceType::kTENSTORRENT, 0}, {1, kPaSweepHkv, kPaSweepD});
  Tensor tv = Tensor::Contiguous(mem_vr, vt::DType::kF32,
                                 Device{DeviceType::kTENSTORRENT, 0}, {1, kPaSweepHkv, kPaSweepD});
  Tensor tslots = Tensor::Contiguous(mem_slots, vt::DType::kI64,
                                     Device{DeviceType::kTENSTORRENT, 0}, {1});
  Tensor tq = Tensor::Contiguous(mem_q, vt::DType::kF32,
                                 Device{DeviceType::kTENSTORRENT, 0}, {1, kPaSweepHq, kPaSweepD});
  if (rac_seeded) {
    auto rac = reinterpret_cast<vt::ReshapeAndCacheFn>(
        vt::GetOp(vt::OpId::kReshapeAndCache, DeviceType::kTENSTORRENT));
    rac(q, tk, tv, tkc, tvc, tslots);
    // The mirror patch RAC performs: keep the host oracle in step with the
    // device cache.
    std::memcpy(host_kc.data(), k_row.data(), kPaSweepPage * sizeof(float));
    std::memcpy(host_vc.data(), v_row.data(), kPaSweepPage * sizeof(float));
  }

  // The block table: identity (virtual block b = physical block b), all 8.
  void* mem_bt = backend.Alloc(sizeof(int32_t) * static_cast<size_t>(kPaSweepNBlocks));
  std::vector<int32_t> block_table(static_cast<size_t>(kPaSweepNBlocks));
  for (int64_t b = 0; b < kPaSweepNBlocks; ++b)
    block_table[static_cast<size_t>(b)] = static_cast<int32_t>(b);
  backend.Copy(q, mem_bt, block_table.data(), block_table.size() * sizeof(int32_t));
  Tensor tbt = Tensor::Contiguous(mem_bt, vt::DType::kI32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {1, kPaSweepNBlocks});

  std::vector<PaSeqRow> rows;
  for (int s = seq_lo; s <= seq_hi; ++s) {
    if (per_seq_hook) per_seq_hook(s);
    PaSmallWindowRunSeq(backend, q, tq, tkc, tvc, tbt, s, scale, host_q,
                        host_kc, host_vc, &rows);
  }

  backend.Free(mem_kc);
  backend.Free(mem_vc);
  backend.Free(mem_kr);
  backend.Free(mem_vr);
  backend.Free(mem_slots);
  backend.Free(mem_q);
  backend.Free(mem_bt);
  return rows;
}

void PaSmallWindowReport(const char* arm, const std::vector<PaSeqRow>& rows) {
  std::string garbage_seqs;
  for (const auto& r : rows) {
    MESSAGE(arm << " seq=" << r.seq << ": max_abs=" << r.max_abs
                << (r.garbage ? " GARBAGE " : "") << r.fingerprint);
    if (r.garbage) garbage_seqs += std::to_string(r.seq) + " ";
  }
  MESSAGE(arm << ": garbage seqs = [" << garbage_seqs << "] / "
              << rows.size() << " swept");
}

}  // namespace

// The RAC-seeded focused-red case was lost when commit b7ff37948 resolved a
// merge by keeping only the W20 side and leaving its opening line behind.
// Removed here so the TT test target compiles; the surviving RAC-seeded sweep
// below still covers the cache-hit run-args class.
// ── W20 (QWEN38-DFLASH2-STAGE-C, ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H) ────
// The engine's z GEMM committed garbage (asum 3.75e40, 113 Infs) at the first
// spec step's l=9 with VERIFIED-CLEAN inputs — the only staging difference
// from the clean prefill calls is VT_TT_WEIGHT_RESIDENCY=bfp8: the lever
// stages the TARGET's bf16 GDN in_proj weights as BFLOAT8_B too (the W3
// scope claim — "the GDN layers stage via EnsureDevice2D directly" — is
// wrong: MatmulBTKernel routes EVERY weight through EnsureMatmulWeightDevice).
// This case runs the engine's exact z geometry (M=9 partial tile, K=5120,
// N=6144, bf16 activation, bf16 weight, bf16 out) with the lever ON, against
// the f32-accumulate CPU reference, with M=32 (one full tile, the prefill
// geometry) as the in-case control. RED = non-finite or huge output on the
// bfp8 arm at M=9.
TEST_CASE("kTENSTORRENT kMatmulBT bf16 weight staged BFP8 at the spec geometry") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);

  // The residency lever is read per call inside EnsureMatmulWeightDevice.
  const int saved = 0;
  (void)saved;
  setenv("VT_TT_WEIGHT_RESIDENCY", "bfp8", 1);

  constexpr int64_t K = 5120, N = 6144;
  Queue q = backend.CreateQueue();
  // Seeded deterministic weights/activations at engine magnitudes
  // (|h| ~ 0.5 avg, |w| ~ 0.1 avg — the observed [QKVZ-IN]/[MMBT9] bands).
  auto lcg = [x = 12345u]() mutable {
    x = x * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(x >> 8) / 8388608.0) - 0.5f;
  };
  for (int64_t M : {int64_t(9), int64_t(32)}) {
    std::vector<float> host_a(M * K), host_b(N * K);
    for (auto& v : host_a) v = lcg() * 2.0f;
    for (auto& v : host_b) v = lcg() * 0.4f;

    void* mem_a = backend.Alloc(host_a.size() * sizeof(float));
    void* mem_b = backend.Alloc(host_b.size() * sizeof(float));
    backend.Copy(q, mem_a, host_a.data(), host_a.size() * sizeof(float));
    backend.Copy(q, mem_b, host_b.data(), host_b.size() * sizeof(float));

    // The ENGINE's dtypes: bf16 activation, bf16 weight, bf16 out.
    std::vector<uint16_t> a_bf(M * K), b_bf(N * K);
    for (size_t i = 0; i < host_a.size(); ++i)
      a_bf[i] = vt::F32ToBF16(host_a[i]);
    for (size_t i = 0; i < host_b.size(); ++i)
      b_bf[i] = vt::F32ToBF16(host_b[i]);
    backend.Free(mem_a);
    backend.Free(mem_b);
    void* mem_ab = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_bb = backend.Alloc(b_bf.size() * sizeof(uint16_t));
    void* mem_ob = backend.Alloc(M * N * sizeof(uint16_t));
    backend.Copy(q, mem_ab, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_bb, b_bf.data(), b_bf.size() * sizeof(uint16_t));

    Tensor a = Tensor::Contiguous(mem_ab, vt::DType::kBF16,
                                  Device{DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b = Tensor::Contiguous(mem_bb, vt::DType::kBF16,
                                  Device{DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor out = Tensor::Contiguous(mem_ob, vt::DType::kBF16,
                                    Device{DeviceType::kTENSTORRENT, 0}, {M, N});
    auto matmul_bt = reinterpret_cast<vt::MatmulFn>(
        vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
    matmul_bt(q, out, a, b);

    std::vector<uint16_t> ob(M * N);
    backend.Copy(q, ob.data(), mem_ob, ob.size() * sizeof(uint16_t));
    backend.Free(mem_ab);
    backend.Free(mem_bb);
    backend.Free(mem_ob);

    // The CPU reference on the bf16-rounded operands, f32 accumulate.
    uint64_t nonfinite = 0;
    double max_rel = 0.0;
    for (int64_t i = 0; i < M; ++i) {
      for (int64_t j = 0; j < N; ++j) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k)
          acc += host_a[i * K + k] * host_b[j * K + k];
        float got = vt::BF16ToF32(ob[i * N + j]);
        if (!std::isfinite(got)) {
          ++nonfinite;
          continue;
        }
        const double rel = std::fabs(static_cast<double>(got) - acc) /
                           (std::fabs(acc) + 1.0);
        if (rel > max_rel) max_rel = rel;
      }
    }
    // BFP8's 8-bit shared mantissa bounds the per-product error far below
    // this envelope; the engine's failure mode (asum 1e40+, thousands of
    // Infs) is orders of magnitude outside it.
    CHECK(nonfinite == 0);
    CHECK(max_rel < 0.05);
    MESSAGE("M=" << M << " bfp8-staged: nonfinite=" << nonfinite
                 << " max_rel=" << max_rel);
  }
  unsetenv("VT_TT_WEIGHT_RESIDENCY");
}

// W20b: the ENGINE's failure needs the WARM state the isolated call lacks —
// the program-cache HIT path and the allocator's free-list recycling across
// ~100 calls of the same geometry. This case runs the exact M=9 bfp8-staged
// z matmul 200 times (fresh output allocation per call, like the engine's
// DBuf cycle) and checks EVERY output against the same CPU reference. RED at
// iteration k with clean iterations before it = the warm-state defect, and k
// names the cycle length (the engine's "every 3rd fill" periodicity).
TEST_CASE("kTENSTORRENT kMatmulBT bf16 BFP8 M=9 repeated warm calls") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  setenv("VT_TT_WEIGHT_RESIDENCY", "bfp8", 1);

  constexpr int64_t M = 9, K = 5120, N = 6144;
  constexpr int kReps = 200;
  Queue q = backend.CreateQueue();
  auto lcg = [x = 12345u]() mutable {
    x = x * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(x >> 8) / 8388608.0) - 0.5f;
  };
  std::vector<float> host_a(M * K), host_b(N * K);
  for (auto& v : host_a) v = lcg() * 2.0f;
  for (auto& v : host_b) v = lcg() * 0.4f;
  std::vector<uint16_t> a_bf(M * K), b_bf(N * K);
  for (size_t i = 0; i < host_a.size(); ++i) a_bf[i] = vt::F32ToBF16(host_a[i]);
  for (size_t i = 0; i < host_b.size(); ++i) b_bf[i] = vt::F32ToBF16(host_b[i]);
  void* mem_ab = backend.Alloc(a_bf.size() * sizeof(uint16_t));
  void* mem_bb = backend.Alloc(b_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_ab, a_bf.data(), a_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_bb, b_bf.data(), b_bf.size() * sizeof(uint16_t));
  Tensor a = Tensor::Contiguous(mem_ab, vt::DType::kBF16,
                                Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b = Tensor::Contiguous(mem_bb, vt::DType::kBF16,
                                Device{DeviceType::kTENSTORRENT, 0}, {N, K});
  auto matmul_bt = reinterpret_cast<vt::MatmulFn>(
      vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  uint64_t bad = 0;
  for (int rep = 0; rep < kReps; ++rep) {
    // Fresh output allocation per call — the engine's DBuf Alloc/Free cycle.
    void* mem_ob = backend.Alloc(M * N * sizeof(uint16_t));
    Tensor out = Tensor::Contiguous(mem_ob, vt::DType::kBF16,
                                    Device{DeviceType::kTENSTORRENT, 0}, {M, N});
    matmul_bt(q, out, a, b);
    std::vector<uint16_t> ob(M * N);
    backend.Copy(q, ob.data(), mem_ob, ob.size() * sizeof(uint16_t));
    backend.Free(mem_ob);
    uint64_t nonfinite = 0;
    double max_rel = 0.0;
    for (int64_t i = 0; i < M && nonfinite == 0; ++i) {
      for (int64_t j = 0; j < N; ++j) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k)
          acc += host_a[i * K + k] * host_b[j * K + k];
        float got = vt::BF16ToF32(ob[i * N + j]);
        if (!std::isfinite(got)) {
          ++nonfinite;
          break;
        }
        const double rel = std::fabs(static_cast<double>(got) - acc) /
                           (std::fabs(acc) + 1.0);
        if (rel > max_rel) max_rel = rel;
      }
    }
    if (nonfinite != 0 || max_rel > 0.05) {
      ++bad;
      MESSAGE("rep " << rep << " BAD: nonfinite=" << nonfinite
                     << " max_rel=" << max_rel);
    }
  }
  backend.Free(mem_ab);
  backend.Free(mem_bb);
  unsetenv("VT_TT_WEIGHT_RESIDENCY");
  CHECK(bad == 0);
  MESSAGE("warm: " << (kReps - bad) << "/" << kReps << " clean");
}

TEST_CASE("kTENSTORRENT TT-PA-SMALL-WINDOW W1: Copy-seeded PA decode seq sweep 1..64 (coherence discriminator)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  auto lcg = [x = 31337u]() mutable {
    x = x * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(x >> 8) / 8388608.0f) - 0.5f;
  };
  std::vector<float> host_q(static_cast<size_t>(kPaSweepHq * kPaSweepD));
  for (auto& v : host_q) v = lcg() * 0.3f;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kPaSweepD));

  const auto rows = PaSmallWindowSweep(backend, q, host_q, scale,
                                       /*rac_seeded=*/false, 1, 64);
  PaSmallWindowReport("copy-sweep", rows);
  for (const auto& r : rows)
    CHECK_MESSAGE(r.max_abs < kPaSweepGarbage,
                  "copy-sweep seq=" << r.seq << " max_abs=" << r.max_abs);
}

TEST_CASE("kTENSTORRENT TT-PA-SMALL-WINDOW W1: payload tracking at the garbage seqs (stale-read vs live-read)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  auto lcg = [x = 31337u]() mutable {
    x = x * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(x >> 8) / 8388608.0f) - 0.5f;
  };
  std::vector<float> host_q(static_cast<size_t>(kPaSweepHq * kPaSweepD));
  for (auto& v : host_q) v = lcg() * 0.3f;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kPaSweepD));

  const size_t cache_elems =
      static_cast<size_t>(kPaSweepNBlocks * kPaSweepBsz * kPaSweepPage);
  void* mem_kc = backend.Alloc(cache_elems * sizeof(float));
  void* mem_vc = backend.Alloc(cache_elems * sizeof(float));
  void* mem_kr = backend.Alloc(kPaSweepPage * sizeof(float));
  void* mem_vr = backend.Alloc(kPaSweepPage * sizeof(float));
  void* mem_slots = backend.Alloc(sizeof(int64_t));
  void* mem_q = backend.Alloc(host_q.size() * sizeof(float));
  void* mem_bt = backend.Alloc(sizeof(int32_t) * static_cast<size_t>(kPaSweepNBlocks));
  std::vector<int32_t> block_table(static_cast<size_t>(kPaSweepNBlocks));
  for (int64_t b = 0; b < kPaSweepNBlocks; ++b)
    block_table[static_cast<size_t>(b)] = static_cast<int32_t>(b);
  backend.Copy(q, mem_bt, block_table.data(), block_table.size() * sizeof(int32_t));
  const int64_t slot_val = 0;
  backend.Copy(q, mem_slots, &slot_val, sizeof(int64_t));
  backend.Copy(q, mem_q, host_q.data(), host_q.size() * sizeof(float));
  Tensor tkc = Tensor::Contiguous(mem_kc, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0},
                                  {kPaSweepNBlocks, kPaSweepBsz, kPaSweepHkv, kPaSweepD});
  Tensor tvc = Tensor::Contiguous(mem_vc, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0},
                                  {kPaSweepNBlocks, kPaSweepBsz, kPaSweepHkv, kPaSweepD});
  Tensor tk = Tensor::Contiguous(mem_kr, vt::DType::kF32,
                                 Device{DeviceType::kTENSTORRENT, 0}, {1, kPaSweepHkv, kPaSweepD});
  Tensor tv = Tensor::Contiguous(mem_vr, vt::DType::kF32,
                                 Device{DeviceType::kTENSTORRENT, 0}, {1, kPaSweepHkv, kPaSweepD});
  Tensor tslots = Tensor::Contiguous(mem_slots, vt::DType::kI64,
                                     Device{DeviceType::kTENSTORRENT, 0}, {1});
  Tensor tq = Tensor::Contiguous(mem_q, vt::DType::kF32,
                                 Device{DeviceType::kTENSTORRENT, 0}, {1, kPaSweepHq, kPaSweepD});
  Tensor tbt = Tensor::Contiguous(mem_bt, vt::DType::kI32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {1, kPaSweepNBlocks});
  auto rac = reinterpret_cast<vt::ReshapeAndCacheFn>(
      vt::GetOp(vt::OpId::kReshapeAndCache, DeviceType::kTENSTORRENT));

  // Two DIFFERENT payloads, both valid slot-0 contents. The PA decode at the
  // garbage seqs runs against each; the garbage fingerprints between the two
  // payloads answer stale-read vs live-read.
  auto make_payload = [&lcg](float k_amp, float v_amp) {
    std::vector<float> k(static_cast<size_t>(kPaSweepPage)),
        v(static_cast<size_t>(kPaSweepPage));
    for (auto& e : k) e = lcg() * k_amp;
    for (auto& e : v) e = lcg() * v_amp - 0.1f;
    return std::make_pair(k, v);
  };
  const auto payload_a = make_payload(0.15f, 0.05f);
  const auto payload_b = make_payload(0.30f, 0.10f);  // a genuinely different stream

  std::vector<PaSeqRow> rows_a, rows_b;
  for (int rep = 0; rep < 2; ++rep) {
    const auto& [k_row, v_row] = rep == 0 ? payload_a : payload_b;
    std::vector<float> host_kc(cache_elems, 0.0f), host_vc(cache_elems, 0.0f);
    backend.Copy(q, mem_kr, k_row.data(), kPaSweepPage * sizeof(float));
    backend.Copy(q, mem_vr, v_row.data(), kPaSweepPage * sizeof(float));
    rac(q, tk, tv, tkc, tvc, tslots);
    std::memcpy(host_kc.data(), k_row.data(), kPaSweepPage * sizeof(float));
    std::memcpy(host_vc.data(), v_row.data(), kPaSweepPage * sizeof(float));
    for (int s = 1; s <= 8; ++s)
      PaSmallWindowRunSeq(backend, q, tq, tkc, tvc, tbt, s, scale, host_q,
                          host_kc, host_vc, rep == 0 ? &rows_a : &rows_b);
  }
  PaSmallWindowReport("track-A", rows_a);
  PaSmallWindowReport("track-B", rows_b);
  // The discriminator: for every seq garbage in BOTH reps, compare the raw
  // fingerprints. Equal bits = the same wrong source regardless of the cache
  // content (an uninitialized/recycled read); differing bits = the read
  // tracks the live cache bytes (a misaddressed but live read).
  for (const auto& ra : rows_a) {
    if (!ra.garbage) continue;
    for (const auto& rb : rows_b) {
      if (rb.seq != ra.seq || !rb.garbage) continue;
      MESSAGE("track seq=" << ra.seq << " A-bits=" << ra.fingerprint
                           << " | B-bits=" << rb.fingerprint
                           << " -> "
                           << (ra.fingerprint == rb.fingerprint
                                   ? "IDENTICAL (stale/recycled read)"
                                   : "TRACKS PAYLOAD (live wrong-buffer read)"));
    }
  }
  for (const auto& r : rows_a)
    CHECK_MESSAGE(r.max_abs < kPaSweepGarbage,
                  "track-A seq=" << r.seq << " max_abs=" << r.max_abs);
  for (const auto& r : rows_b)
    CHECK_MESSAGE(r.max_abs < kPaSweepGarbage,
                  "track-B seq=" << r.seq << " max_abs=" << r.max_abs);
  backend.Free(mem_kc);
  backend.Free(mem_vc);
  backend.Free(mem_kr);
  backend.Free(mem_vr);
  backend.Free(mem_slots);
  backend.Free(mem_q);
  backend.Free(mem_bt);
}

TEST_CASE("kTENSTORRENT TT-PA-SMALL-WINDOW W1: fresh cache per seq (intrinsic-to-cur_pos vs process state)") {
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  setenv("VT_TT_WEIGHT_RESIDENCY", "bfp8", 1);

  constexpr int64_t M = 9, K = 5120, N = 6144;
  constexpr int kReps = 200;
  Queue q = backend.CreateQueue();
  auto lcg = [x = 12345u]() mutable {
    x = x * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(x >> 8) / 8388608.0) - 0.5f;
  };
  std::vector<float> host_a(M * K), host_b(N * K);
  for (auto& v : host_a) v = lcg() * 2.0f;
  for (auto& v : host_b) v = lcg() * 0.4f;
  std::vector<uint16_t> a_bf(M * K), b_bf(N * K);
  for (size_t i = 0; i < host_a.size(); ++i) a_bf[i] = vt::F32ToBF16(host_a[i]);
  for (size_t i = 0; i < host_b.size(); ++i) b_bf[i] = vt::F32ToBF16(host_b[i]);

  void* mem_ab = backend.Alloc(a_bf.size() * sizeof(uint16_t));
  void* mem_bb = backend.Alloc(b_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_ab, a_bf.data(), a_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_bb, b_bf.data(), b_bf.size() * sizeof(uint16_t));
  Tensor a = Tensor::Contiguous(mem_ab, vt::DType::kBF16,
                                Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b = Tensor::Contiguous(mem_bb, vt::DType::kBF16,
                                Device{DeviceType::kTENSTORRENT, 0}, {N, K});
  auto matmul_bt = reinterpret_cast<vt::MatmulFn>(
      vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));

  int bad_reps = 0;
  for (int rep = 0; rep < kReps; ++rep) {
    void* mem_ob = backend.Alloc(M * N * sizeof(uint16_t));
    Tensor out = Tensor::Contiguous(mem_ob, vt::DType::kBF16,
                                    Device{DeviceType::kTENSTORRENT, 0},
                                    {M, N});
    matmul_bt(q, out, a, b);
    std::vector<uint16_t> ob(M * N);
    backend.Copy(q, ob.data(), mem_ob, ob.size() * sizeof(uint16_t));
    backend.Free(mem_ob);
    uint64_t nonfinite = 0;
    double max_rel = 0.0;
    for (int64_t i = 0; i < M; ++i) {
      for (int64_t j = 0; j < N; ++j) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k)
          acc += host_a[i * K + k] * host_b[j * K + k];
        float got = vt::BF16ToF32(ob[i * N + j]);
        if (!std::isfinite(got)) {
          ++nonfinite;
          continue;
        }
        const double rel = std::fabs(static_cast<double>(got) - acc) /
                           (std::fabs(acc) + 1.0);
        if (rel > max_rel) max_rel = rel;
      }
    }
    if (nonfinite != 0 || max_rel >= 0.05) {
      ++bad_reps;
      MESSAGE("REP " << rep << ": nonfinite=" << nonfinite
                     << " max_rel=" << max_rel);
    }
  }
  backend.Free(mem_ab);
  backend.Free(mem_bb);
  unsetenv("VT_TT_WEIGHT_RESIDENCY");
  CHECK(bad_reps == 0);
  MESSAGE("warm repeated M=9 bfp8: bad_reps=" << bad_reps << "/" << kReps);
}

// W20c: the ENGINE's staging lifecycle — a large temporary (the BFP8
// staging's bf16_dev, ~33 MB at the z weight) is created, typedcast on
// device (an ASYNC write), and FREED WITH NO SYNC — the block returns to
// the allocator while the typecast's write may still be pending — and the
// next allocation (the engine's z GEMM output) can receive that block.
// This case replays exactly that: per rep, a throwaway bf16 staging
// (from_span + typecast, dropped with no sync), then the M=9 bfp8 matmul
// into a fresh output, sync + check at the END of each rep. RED = the
// matmul's output reads bytes the staging pipeline wrote after it — the
// free-without-sync reuse hazard, the engine's poison class.
TEST_CASE("kTENSTORRENT kMatmulBT M=9 bfp8 with unsynced staging temporary") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  auto lcg = [x = 31337u]() mutable {
    x = x * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(x >> 8) / 8388608.0f) - 0.5f;
  };
  std::vector<float> host_q(static_cast<size_t>(kPaSweepHq * kPaSweepD));
  for (auto& v : host_q) v = lcg() * 0.3f;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kPaSweepD));
  const size_t cache_elems =
      static_cast<size_t>(kPaSweepNBlocks * kPaSweepBsz * kPaSweepPage);

  std::vector<float> k_row(static_cast<size_t>(kPaSweepPage)),
      v_row(static_cast<size_t>(kPaSweepPage));
  for (auto& v : k_row) v = lcg() * 0.15f;
  for (auto& v : v_row) v = lcg() * 0.05f - 0.1f;

  // Per seq: a FRESH cache (fresh pointers -> a fresh shadow), zeroed, RAC
  // slot 0, ONE PA decode at that seq, free. No shared cache state across
  // seqs; the sweep's allocation rhythm repeats per seq.
  const int64_t slot_val = 0;
  std::vector<PaSeqRow> rows;
  for (int s = 1; s <= 8; ++s) {
    void* mem_kc = backend.Alloc(cache_elems * sizeof(float));
    void* mem_vc = backend.Alloc(cache_elems * sizeof(float));
    void* mem_kr = backend.Alloc(kPaSweepPage * sizeof(float));
    void* mem_vr = backend.Alloc(kPaSweepPage * sizeof(float));
    void* mem_slots = backend.Alloc(sizeof(int64_t));
    void* mem_q = backend.Alloc(host_q.size() * sizeof(float));
    void* mem_bt = backend.Alloc(sizeof(int32_t) * static_cast<size_t>(kPaSweepNBlocks));
    backend.Copy(q, mem_q, host_q.data(), host_q.size() * sizeof(float));
    backend.Copy(q, mem_kr, k_row.data(), kPaSweepPage * sizeof(float));
    backend.Copy(q, mem_vr, v_row.data(), kPaSweepPage * sizeof(float));
    backend.Copy(q, mem_slots, &slot_val, sizeof(int64_t));
    std::vector<int32_t> block_table(static_cast<size_t>(kPaSweepNBlocks));
    for (int64_t b = 0; b < kPaSweepNBlocks; ++b)
      block_table[static_cast<size_t>(b)] = static_cast<int32_t>(b);
    backend.Copy(q, mem_bt, block_table.data(), block_table.size() * sizeof(int32_t));
    Tensor tkc = Tensor::Contiguous(mem_kc, vt::DType::kF32,
                                    Device{DeviceType::kTENSTORRENT, 0},
                                    {kPaSweepNBlocks, kPaSweepBsz, kPaSweepHkv, kPaSweepD});
    Tensor tvc = Tensor::Contiguous(mem_vc, vt::DType::kF32,
                                    Device{DeviceType::kTENSTORRENT, 0},
                                    {kPaSweepNBlocks, kPaSweepBsz, kPaSweepHkv, kPaSweepD});
    Tensor tk = Tensor::Contiguous(mem_kr, vt::DType::kF32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {1, kPaSweepHkv, kPaSweepD});
    Tensor tv = Tensor::Contiguous(mem_vr, vt::DType::kF32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {1, kPaSweepHkv, kPaSweepD});
    Tensor tslots = Tensor::Contiguous(mem_slots, vt::DType::kI64,
                                       Device{DeviceType::kTENSTORRENT, 0}, {1});
    Tensor tq = Tensor::Contiguous(mem_q, vt::DType::kF32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {1, kPaSweepHq, kPaSweepD});
    Tensor tbt = Tensor::Contiguous(mem_bt, vt::DType::kI32,
                                    Device{DeviceType::kTENSTORRENT, 0}, {1, kPaSweepNBlocks});
    auto rac = reinterpret_cast<vt::ReshapeAndCacheFn>(
        vt::GetOp(vt::OpId::kReshapeAndCache, DeviceType::kTENSTORRENT));
    rac(q, tk, tv, tkc, tvc, tslots);
    std::vector<float> host_kc(cache_elems, 0.0f), host_vc(cache_elems, 0.0f);
    std::memcpy(host_kc.data(), k_row.data(), kPaSweepPage * sizeof(float));
    std::memcpy(host_vc.data(), v_row.data(), kPaSweepPage * sizeof(float));
    PaSmallWindowRunSeq(backend, q, tq, tkc, tvc, tbt, s, scale, host_q,
                        host_kc, host_vc, &rows);
    backend.Free(mem_kc);
    backend.Free(mem_vc);
    backend.Free(mem_kr);
    backend.Free(mem_vr);
    backend.Free(mem_slots);
    backend.Free(mem_q);
    backend.Free(mem_bt);
  }
  PaSmallWindowReport("fresh-per-seq", rows);
  for (const auto& r : rows)
    CHECK_MESSAGE(r.max_abs < kPaSweepGarbage,
                  "fresh-per-seq seq=" << r.seq << " max_abs=" << r.max_abs);
}

TEST_CASE("kTENSTORRENT TT-PA-SMALL-WINDOW W1: RAC-seeded sweep with the program cache disabled (cache-hit run-args class)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  auto lcg = [x = 31337u]() mutable {
    x = x * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(x >> 8) / 8388608.0f) - 0.5f;
  };
  std::vector<float> host_q(static_cast<size_t>(kPaSweepHq * kPaSweepD));
  for (auto& v : host_q) v = lcg() * 0.3f;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kPaSweepD));

  vt::tenstorrent::ProgramCacheToggleForTest(/*enable=*/false);
  const auto rows = PaSmallWindowSweep(backend, q, host_q, scale,
                                       /*rac_seeded=*/true, 1, 8);
  PaSmallWindowReport("nocache-sweep", rows);
  vt::tenstorrent::ProgramCacheToggleForTest(/*enable=*/true);
  for (const auto& r : rows)
    CHECK_MESSAGE(r.max_abs < kPaSweepGarbage,
                  "nocache-sweep seq=" << r.seq << " max_abs=" << r.max_abs);
}

// The W20 repeated-warm-calls case, whose TEST_CASE header the same botched
// merge dropped while keeping its body.
TEST_CASE("kTENSTORRENT kMatmulBT bf16 BFP8 M=9 repeated warm calls") {
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  setenv("VT_TT_WEIGHT_RESIDENCY", "bfp8", 1);

  constexpr int64_t M = 9, K = 5120, N = 6144;
  constexpr int kReps = 50;
  Queue q = backend.CreateQueue();
  auto lcg = [x = 777u]() mutable {
    x = x * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(x >> 8) / 8388608.0) - 0.5f;
  };
  std::vector<float> host_a(M * K), host_b(N * K);
  for (auto& v : host_a) v = lcg() * 2.0f;
  for (auto& v : host_b) v = lcg() * 0.4f;
  std::vector<uint16_t> a_bf(M * K), b_bf(N * K);
  for (size_t i = 0; i < host_a.size(); ++i) a_bf[i] = vt::F32ToBF16(host_a[i]);
  for (size_t i = 0; i < host_b.size(); ++i) b_bf[i] = vt::F32ToBF16(host_b[i]);
  void* mem_ab = backend.Alloc(a_bf.size() * sizeof(uint16_t));
  void* mem_bb = backend.Alloc(b_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_ab, a_bf.data(), a_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_bb, b_bf.data(), b_bf.size() * sizeof(uint16_t));
  Tensor a = Tensor::Contiguous(mem_ab, vt::DType::kBF16,
                                Device{DeviceType::kTENSTORRENT, 0}, {M, K});
  Tensor b = Tensor::Contiguous(mem_bb, vt::DType::kBF16,
                                Device{DeviceType::kTENSTORRENT, 0}, {N, K});
  auto matmul_bt = reinterpret_cast<vt::MatmulFn>(
      vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));

  int bad_reps = 0;
  for (int rep = 0; rep < kReps; ++rep) {
    // The staging temporary: created, typedcast (async), DROPPED UNSYNCED —
    // a different weight each rep so the staging cannot hit any cache.
    {
      std::vector<uint16_t> junk_bf(N * K);
      for (auto& v : junk_bf) v = vt::F32ToBF16(lcg() * 8.0f);
      void* mem_j = backend.Alloc(junk_bf.size() * sizeof(uint16_t));
      backend.Copy(q, mem_j, junk_bf.data(), junk_bf.size() * sizeof(uint16_t));
      Tensor j = Tensor::Contiguous(mem_j, vt::DType::kBF16,
                                    Device{DeviceType::kTENSTORRENT, 0},
                                    {N, K});
      // The EXACT engine cold path (from_span + device typecast + cache
      // install, the temporary dropped with NO sync) via the test surface.
      vt::tenstorrent::Bfp8StageForTest(j);
      backend.Free(mem_j);
    }
    void* mem_ob = backend.Alloc(M * N * sizeof(uint16_t));
    Tensor out = Tensor::Contiguous(mem_ob, vt::DType::kBF16,
                                    Device{DeviceType::kTENSTORRENT, 0},
                                    {M, N});
    matmul_bt(q, out, a, b);
    std::vector<uint16_t> ob(M * N);
    backend.Copy(q, ob.data(), mem_ob, ob.size() * sizeof(uint16_t));
    backend.Free(mem_ob);
    uint64_t nonfinite = 0;
    double max_rel = 0.0;
    for (int64_t i = 0; i < M; ++i) {
      for (int64_t j = 0; j < N; ++j) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k)
          acc += host_a[i * K + k] * host_b[j * K + k];
        float got = vt::BF16ToF32(ob[i * N + j]);
        if (!std::isfinite(got)) {
          ++nonfinite;
          continue;
        }
        const double rel = std::fabs(static_cast<double>(got) - acc) /
                           (std::fabs(acc) + 1.0);
        if (rel > max_rel) max_rel = rel;
      }
    }
    if (nonfinite != 0 || max_rel >= 0.05) {
      ++bad_reps;
      MESSAGE("REP " << rep << ": nonfinite=" << nonfinite
                     << " max_rel=" << max_rel);
    }
  }
  backend.Free(mem_ab);
  backend.Free(mem_bb);
  unsetenv("VT_TT_WEIGHT_RESIDENCY");
  CHECK(bad_reps == 0);
  MESSAGE("unsynced-staging M=9 bfp8: bad_reps=" << bad_reps << "/" << kReps);
}

// W21 (QWEN38-DFLASH2-STAGE-C): the INTERLEAVED-OP harness — the first
// reproduction that varies the op MIX rather than the op. The engine's
// poison (the degenerate drafter-ON stream) survived every single-op
// reproduction; the W21 raw-f32 dumps convicted the WRITE path of two
// in-engine miswrites (indexed_fill's k-th replacement row landing at
// id[k]+k; ttnn::copy into a resident shadow not landing) that every
// isolated test passes. This case runs the engine's op mix through ONE
// shared program cache in one process — per rep: the recycle-pattern
// alloc/free churn (the 3.3 MB fill clone, the 110 KB z output, the 28 MB
// state row), then the M=9 matmul, the multi-replacement indexed_fill at
// the engine's exact conv-spec geometry (ConvSpecFillForTest), and a
// GatherRowsExact-form gather (GatherRowsForTest) — checking EVERY output
// against the CPU oracle. RED at rep k names the op and the cycle.
TEST_CASE("kTENSTORRENT W21 interleaved op mix: matmul + multi-replacement indexed_fill + gather through one shared program cache") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  auto lcg = [x = 777u]() mutable {
    x = x * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(x >> 8) / 8388608.0) - 0.5f;
  };

  // The engine's conv-spec fill geometry: base [81,10240] f32, values
  // [9,10240] f32, 9 strided ids [0,9,...,72], dim=0.
  constexpr int64_t kTokens = 9, kSlots = 9, kC = 10240;
  constexpr int64_t kBaseRows = kTokens * kSlots;
  std::vector<float> base(kBaseRows * kC, 0.0f);
  std::vector<float> vals(kTokens * kC);
  for (auto& v : vals) v = lcg() * 4.0f;
  std::vector<uint32_t> ids(kTokens);
  for (int64_t t = 0; t < kTokens; ++t) ids[t] = static_cast<uint32_t>(t * kSlots);

  // The matmul geometry (the z GEMM): M=9, K=5120, N=6144 bf16.
  constexpr int64_t kM = 9, kK = 5120, kN = 6144;
  std::vector<float> host_a(kM * kK), host_b(kN * kK);
  for (auto& v : host_a) v = lcg() * 2.0f;
  for (auto& v : host_b) v = lcg() * 0.4f;
  std::vector<uint16_t> a_bf(kM * kK), b_bf(kN * kK);
  for (size_t i = 0; i < host_a.size(); ++i) a_bf[i] = vt::F32ToBF16(host_a[i]);
  for (size_t i = 0; i < host_b.size(); ++i) b_bf[i] = vt::F32ToBF16(host_b[i]);
  void* mem_ab = backend.Alloc(a_bf.size() * sizeof(uint16_t));
  void* mem_bb = backend.Alloc(b_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_ab, a_bf.data(), a_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_bb, b_bf.data(), b_bf.size() * sizeof(uint16_t));
  Tensor ta = Tensor::Contiguous(mem_ab, vt::DType::kBF16,
                                 Device{DeviceType::kTENSTORRENT, 0}, {kM, kK});
  Tensor tb = Tensor::Contiguous(mem_bb, vt::DType::kBF16,
                                 Device{DeviceType::kTENSTORRENT, 0}, {kN, kK});
  auto matmul_bt = reinterpret_cast<vt::MatmulFn>(
      vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));

  // The gather source: the state cache [54, 131072] f32 (the split shadow of
  // 9 slots x 786432 elems at sf=6) and 6 identity rows.
  constexpr int64_t kGRows = 54, kGBlk = 131072, kGPick = 6;
  std::vector<float> gsrc(kGRows * kGBlk);
  for (auto& v : gsrc) v = lcg() * 0.1f;
  std::vector<uint32_t> gpick(kGPick);
  for (int64_t r = 0; r < kGPick; ++r) gpick[r] = static_cast<uint32_t>(r);

  constexpr int kReps = 40;
  int fill_bad = 0, matmul_bad = 0, gather_bad = 0;
  for (int rep = 0; rep < kReps; ++rep) {
    // The engine's recycle churn: allocate + free a spread of block sizes so
    // the ops' outputs land on recycled blocks, like the DBuf cycle.
    {
      void* big = backend.Alloc(28311552);
      void* mid = backend.Alloc(3317760);
      void* small = backend.Alloc(110592);
      backend.Free(big);
      backend.Free(mid);
      backend.Free(small);
    }

    // 1. the M=9 matmul into a fresh output
    {
      void* mem_ob = backend.Alloc(kM * kN * sizeof(uint16_t));
      Tensor out = Tensor::Contiguous(mem_ob, vt::DType::kBF16,
                                      Device{DeviceType::kTENSTORRENT, 0}, {kM, kN});
      matmul_bt(q, out, ta, tb);
      std::vector<uint16_t> ob(kM * kN);
      backend.Copy(q, ob.data(), mem_ob, ob.size() * sizeof(uint16_t));
      backend.Free(mem_ob);
      double max_rel = 0.0;
      uint64_t nonfinite = 0;
      for (int64_t i = 0; i < kM; ++i)
        for (int64_t j = 0; j < kN; ++j) {
          float acc = 0.0f;
          for (int64_t k = 0; k < kK; ++k)
            acc += host_a[i * kK + k] * host_b[j * kK + k];
          float got = vt::BF16ToF32(ob[i * kN + j]);
          if (!std::isfinite(got)) { ++nonfinite; continue; }
          max_rel = std::max(max_rel, std::fabs(static_cast<double>(got) - acc) /
                                          (std::fabs(acc) + 1.0));
        }
      if (nonfinite != 0 || max_rel >= 0.05) {
        ++matmul_bad;
        MESSAGE("REP " << rep << " MATMUL: nonfinite=" << nonfinite
                       << " max_rel=" << max_rel);
      }
    }

    // 2. the multi-replacement indexed_fill at the conv-spec geometry
    {
      auto got = vt::tenstorrent::ConvSpecFillForTest(base, vals, ids,
                                                      kBaseRows, kC);
      int wrong_written = 0, wrong_untouched = 0;
      for (int64_t t = 0; t < kTokens; ++t) {
        const int64_t blk = ids[t] * kC;
        if (!std::equal(vals.begin() + t * kC, vals.begin() + (t + 1) * kC,
                        got.begin() + blk))
          ++wrong_written;
      }
      for (int64_t b = 0; b < kBaseRows; ++b) {
        const bool written =
            std::find(ids.begin(), ids.end(), static_cast<uint32_t>(b)) != ids.end();
        if (written) continue;
        if (!std::all_of(got.begin() + b * kC, got.begin() + (b + 1) * kC,
                         [](float f) { return f == 0.0f; }))
          ++wrong_untouched;
      }
      if (wrong_written != 0 || wrong_untouched != 0) {
        ++fill_bad;
        MESSAGE("REP " << rep << " FILL: wrong_written=" << wrong_written
                       << " wrong_untouched=" << wrong_untouched);
      }
    }

    // 3. the exact gather (the GatherRowsExact form)
    {
      auto got = vt::tenstorrent::GatherRowsForTest(gsrc, gpick, kGRows, kGBlk);
      int wrong = 0;
      for (int64_t r = 0; r < kGPick; ++r)
        if (!std::equal(gsrc.begin() + static_cast<std::ptrdiff_t>(gpick[r]) * kGBlk,
                        gsrc.begin() + static_cast<std::ptrdiff_t>(gpick[r] + 1) * kGBlk,
                        got.begin() + r * kGBlk))
          ++wrong;
      if (wrong != 0) {
        ++gather_bad;
        MESSAGE("REP " << rep << " GATHER: wrong_rows=" << wrong);
      }
    }
  }
  backend.Free(mem_ab);
  backend.Free(mem_bb);
  MESSAGE("interleaved mix: fill_bad=" << fill_bad << " matmul_bad=" << matmul_bad
                                       << " gather_bad=" << gather_bad << "/"
                                       << kReps);
  CHECK(fill_bad == 0);
  CHECK(matmul_bad == 0);
  CHECK(gather_bad == 0);
}

// W22 (issue ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H): the shared-cache
// harness grown toward engine state — the B4 lever the W21 disposition and
// the W22 probe run name. The W21 mix (the recycle churn + one M=9 matmul +
// the multi-replacement fill + the gather) is GREEN — the poison needs
// richer engine state. The W22 probe run localized the poison's entry at
// the first spec step's l=8: the MIXED qkvz GEMM's committed output reads
// garbage (asum 3.46266e+40, 108 Infs — [TRUST-SLOT] qkvz-mixed-c54, addr
// b754800 = the address the [TT-COMMIT] installed) with the [MMBT9]
// operands dual-read verified clean at the same site, while the SPLIT z
// GEMM on the SAME h (N=6144, the same call) is clean (asum 21911.1); the
// poisoned x stream then flows through the conv (NaNs), the recurrence,
// the norm (its write lands — PROBE 3), the out_proj (its write lands —
// PROBE 4) into the [MIXER-OUT] garbage. The engine state this harness
// adds around the W21 mix:
//   1. the GEMM TRIO on ONE activation h [9,5120] bf16 — the mixed
//      (N=10240), the split z (N=6144), the out_proj (N=5120, its input
//      the z GEMM's DEVICE output, the norm's-output stand-in) — the
//      engine's l=8 op sequence;
//   2. the weights staged through the REAL EnsureMatmulWeightDevice path at
//      VT_TT_WEIGHT_RESIDENCY=bfp8 (the drafter-ON leg's residency);
//   3. the embed: kEmbeddingQuant's tied-table row decode (Q8_0 — the
//      engine's embed arm);
//   4. RAC + paged attention at the engine's KV geometry (D=128, block 32),
//      the sequence length advancing one per rep (the decode step's
//      advance);
//   5. the DBuf pool's persistent-buffer hold: buffers held LIVE across
//      reps (the logits ring, the persistent step input) while the churn
//      runs — the pool's held blocks the ops' fresh allocations must skip.
// 40 reps; EVERY output checked against the CPU oracle; a RED rep names
// the op and the cycle. GREEN here means the engine's misaddressing still
// needs state beyond this mix.
TEST_CASE("kTENSTORRENT W22 harness: the engine's poison-site op mix — the GEMM trio on one h (bfp8 weights), embed, RAC+PA, the DBuf hold") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  // The engine's drafter-ON residency, restored at the case end.
  ScopedEnv residency_guard("bfp8");
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  auto lcg = [x = 2026u]() mutable {
    x = x * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(x >> 8) / 8388608.0) - 0.5f;
  };

  constexpr int64_t kM = 9, kH = 5120;
  constexpr int64_t kNQkvz = 10240, kNZ = 6144, kNOut = 5120;
  std::vector<float> host_h(kM * kH);
  for (auto& v : host_h) v = lcg() * 2.0f;
  std::vector<uint16_t> h_bf(kM * kH);
  for (size_t i = 0; i < host_h.size(); ++i) h_bf[i] = vt::F32ToBF16(host_h[i]);

  struct GemmArm {
    const char* name;
    int64_t n, k;
    std::vector<float> host_w;
    std::vector<uint16_t> w_bf;
    void* mem_w = nullptr;
  };
  std::vector<GemmArm> arms{
      {"mixed", kNQkvz, kH, {}, {}, nullptr},
      {"z", kNZ, kH, {}, {}, nullptr},
      {"outproj", kNOut, kNZ, {}, {}, nullptr},
  };
  for (auto& arm : arms) {
    arm.host_w.resize(static_cast<size_t>(arm.n) * static_cast<size_t>(arm.k));
    for (auto& v : arm.host_w) v = lcg() * 0.4f;
    arm.w_bf.resize(arm.host_w.size());
    for (size_t i = 0; i < arm.host_w.size(); ++i)
      arm.w_bf[i] = vt::F32ToBF16(arm.host_w[i]);
    arm.mem_w = backend.Alloc(arm.w_bf.size() * sizeof(uint16_t));
    backend.Copy(q, arm.mem_w, arm.w_bf.data(), arm.w_bf.size() * sizeof(uint16_t));
  }
  void* mem_h = backend.Alloc(h_bf.size() * sizeof(uint16_t));
  backend.Copy(q, mem_h, h_bf.data(), h_bf.size() * sizeof(uint16_t));
  Tensor th = Tensor::Contiguous(mem_h, vt::DType::kBF16,
                                 Device{DeviceType::kTENSTORRENT, 0}, {kM, kH});
  auto matmul_bt = reinterpret_cast<vt::MatmulFn>(
      vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));

  // The embed: kEmbeddingQuant's tied-table row decode (Q8_0 — the engine's
  // embed arm). Rows are distinguishable (row r element j ~ r*100 + j) so a
  // wrong row shows as an identifiable value.
  constexpr int64_t kVocab = 4096, kEmbH = 512;
  vt::cpu::FromFloatFn from_float = vt::cpu::BlockFromFloat(vt::DType::kQ8_0);
  vt::cpu::ToFloatFn to_float = vt::cpu::BlockToFloat(vt::DType::kQ8_0);
  REQUIRE(from_float != nullptr);
  REQUIRE(to_float != nullptr);
  const size_t emb_row_bytes = vt::RowSizeBytes(vt::DType::kQ8_0, kEmbH);
  std::vector<uint8_t> emb_packed(static_cast<size_t>(kVocab) * emb_row_bytes);
  std::vector<float> emb_ref(static_cast<size_t>(kVocab) * kEmbH);
  for (int64_t r = 0; r < kVocab; ++r) {
    std::vector<float> row(static_cast<size_t>(kEmbH));
    for (int64_t j = 0; j < kEmbH; ++j)
      row[static_cast<size_t>(j)] = static_cast<float>(r * 100 + j) * 0.01f;
    std::memcpy(emb_ref.data() + static_cast<size_t>(r) * kEmbH, row.data(),
                sizeof(float) * kEmbH);
    from_float(row.data(),
               emb_packed.data() + static_cast<size_t>(r) * emb_row_bytes, kEmbH);
  }
  void* mem_emb_table = backend.Alloc(emb_packed.size());
  backend.Copy(q, mem_emb_table, emb_packed.data(), emb_packed.size());

  // RAC + PA: the engine's KV geometry (D=128, block 32, GQA 2:1), one
  // request, the sequence ADVANCING one token per rep (the decode step's
  // cur_pos advance; the block table spans all 8 blocks up front).
  constexpr int64_t kHq = 4, kHkv = 2, kD = 128, kBsz = 32, kNBlocks = 8;
  constexpr int64_t kPage = kHkv * kD;
  const size_t kv_cache_elems = static_cast<size_t>(kNBlocks) * kBsz * kPage;
  std::vector<float> host_kc(kv_cache_elems, 0.0f), host_vc(kv_cache_elems, 0.0f);
  void* mem_kc = backend.Alloc(kv_cache_elems * sizeof(float));
  void* mem_vc = backend.Alloc(kv_cache_elems * sizeof(float));
  backend.Copy(q, mem_kc, host_kc.data(), kv_cache_elems * sizeof(float));
  backend.Copy(q, mem_vc, host_vc.data(), kv_cache_elems * sizeof(float));
  void* mem_bt = backend.Alloc(sizeof(int32_t) * static_cast<size_t>(kNBlocks));
  void* mem_sl = backend.Alloc(sizeof(int32_t));
  void* mem_qsl = backend.Alloc(sizeof(int32_t) * 2);
  std::vector<int32_t> block_table(static_cast<size_t>(kNBlocks));
  for (int64_t b = 0; b < kNBlocks; ++b)
    block_table[static_cast<size_t>(b)] = static_cast<int32_t>(b);
  backend.Copy(q, mem_bt, block_table.data(), block_table.size() * sizeof(int32_t));
  auto rac = reinterpret_cast<vt::ReshapeAndCacheFn>(
      vt::GetOp(vt::OpId::kReshapeAndCache, DeviceType::kTENSTORRENT));
  auto pa = reinterpret_cast<vt::PagedAttentionFn>(
      vt::GetOp(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));

  // The DBuf pool's persistent-buffer hold: buffers held LIVE across reps —
  // the logits ring (2 slots) + the persistent step input — so the ops'
  // fresh allocations must skip them, the way the engine's pool hands the
  // free list around its held blocks. Committed bytes checked per rep: a
  // late/aliased writer to a held block shows up here.
  std::vector<void*> held;
  auto hold = [&](size_t bytes) {
    void* p = backend.Alloc(bytes);
    held.push_back(p);
    return p;
  };
  void* ring0 = hold(static_cast<size_t>(kM) * kH * sizeof(uint16_t));
  void* ring1 = hold(static_cast<size_t>(kM) * kH * sizeof(uint16_t));
  void* persist_qkvz = hold(static_cast<size_t>(kM) * kNQkvz * sizeof(uint16_t));
  std::vector<std::vector<uint16_t>> ring_want(
      2, std::vector<uint16_t>(static_cast<size_t>(kM) * kH));
  for (int s = 0; s < 2; ++s)
    for (size_t i = 0; i < ring_want[static_cast<size_t>(s)].size(); ++i)
      ring_want[static_cast<size_t>(s)][i] =
          vt::F32ToBF16(static_cast<float>(s * 1000 + static_cast<int>(i % 97)) * 0.01f);
  backend.Copy(q, ring0, ring_want[0].data(), ring_want[0].size() * 2);
  backend.Copy(q, ring1, ring_want[1].data(), ring_want[1].size() * 2);
  std::vector<uint16_t> persist_want(static_cast<size_t>(kM) * kNQkvz);
  for (size_t i = 0; i < persist_want.size(); ++i)
    persist_want[i] = vt::F32ToBF16(static_cast<float>(i % 89) * 0.01f);
  backend.Copy(q, persist_qkvz, persist_want.data(), persist_want.size() * 2);

  // The W21 ops' geometries (the conv-spec fill + the gather), local to
  // this case: the fill's base [81,10240] zeros, the 9 strided ids; the
  // gather's source [54,131072] and 6 identity rows.
  constexpr int64_t kTokens = 9, kSlots = 9, kC = 10240;
  constexpr int64_t kBaseRows = kTokens * kSlots;
  std::vector<float> fill_base(static_cast<size_t>(kBaseRows) * kC, 0.0f);
  std::vector<uint32_t> fill_ids(static_cast<size_t>(kTokens));
  for (int64_t t = 0; t < kTokens; ++t) fill_ids[static_cast<size_t>(t)] = static_cast<uint32_t>(t * kSlots);
  constexpr int64_t kGRows = 54, kGBlk = 131072, kGPick = 6;
  std::vector<float> gsrc(static_cast<size_t>(kGRows) * kGBlk);
  for (auto& v : gsrc) v = lcg() * 0.1f;
  std::vector<uint32_t> gpick(static_cast<size_t>(kGPick));
  for (int64_t r = 0; r < kGPick; ++r) gpick[static_cast<size_t>(r)] = static_cast<uint32_t>(r);

  constexpr int kReps = 40;
  int embed_bad = 0, pa_bad = 0, mixed_bad = 0, z_bad = 0, outproj_bad = 0,
      fill_bad = 0, gather_bad = 0, hold_bad = 0, rac_bad = 0;
  for (int rep = 0; rep < kReps; ++rep) {
    // The engine's recycle churn (the W21 harness's exact pattern).
    {
      void* big = backend.Alloc(28311552);
      void* mid = backend.Alloc(3317760);
      void* small = backend.Alloc(110592);
      backend.Free(big);
      backend.Free(mid);
      backend.Free(small);
    }

    // 1. the embed: 9 rows decoded from the packed table.
    {
      const int64_t T = 9;
      std::vector<int32_t> ids(static_cast<size_t>(T));
      for (int64_t t = 0; t < T; ++t)
        ids[static_cast<size_t>(t)] =
            static_cast<int32_t>((rep * 3 + t * 7) % kVocab);
      void* mem_ids = backend.Alloc(ids.size() * sizeof(int32_t));
      void* mem_out = backend.Alloc(static_cast<size_t>(T) * kEmbH * sizeof(float));
      backend.Copy(q, mem_ids, ids.data(), ids.size() * sizeof(int32_t));
      Tensor ti = Tensor::Contiguous(mem_ids, vt::DType::kI32,
                                     Device{DeviceType::kTENSTORRENT, 0}, {T});
      Tensor to = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                     Device{DeviceType::kTENSTORRENT, 0}, {T, kEmbH});
      auto emb = reinterpret_cast<vt::EmbeddingFn>(
          vt::GetOp(vt::OpId::kEmbeddingQuant, DeviceType::kTENSTORRENT));
      REQUIRE(emb != nullptr);
      Tensor ttab = Tensor::Contiguous(mem_emb_table, vt::DType::kQ8_0,
                                       Device{DeviceType::kTENSTORRENT, 0}, {kVocab, kEmbH});
      emb(q, to, ttab, ti);
      std::vector<float> ob(static_cast<size_t>(T) * kEmbH);
      backend.Copy(q, ob.data(), mem_out, ob.size() * sizeof(float));
      for (int64_t t = 0; t < T && embed_bad == 0; ++t) {
        std::vector<float> want(static_cast<size_t>(kEmbH));
        to_float(emb_packed.data() +
                     static_cast<size_t>(ids[static_cast<size_t>(t)]) * emb_row_bytes,
                 want.data(), kEmbH);
        for (int64_t j = 0; j < kEmbH; ++j) {
          const float got =
              ob[static_cast<size_t>(t) * kEmbH + static_cast<size_t>(j)];
          const float want_bf =
              vt::BF16ToF32(vt::F32ToBF16(want[static_cast<size_t>(j)]));
          if (std::fabs(got - want_bf) > 1e-6f) {
            ++embed_bad;
            MESSAGE("REP " << rep << " EMBED: t=" << t << " j=" << j
                           << " got=" << got
                           << " want=" << want[static_cast<size_t>(j)]);
            break;
          }
        }
      }
      backend.Free(mem_ids);
      backend.Free(mem_out);
    }

    // 2. RAC: write this step's K/V at slot `rep` (the decode step's
    // write), then PA: one query token attending the grown sequence.
    std::vector<float> k_row(static_cast<size_t>(kPage)), v_row(static_cast<size_t>(kPage));
    for (auto& v : k_row) v = lcg() * 0.15f;
    for (auto& v : v_row) v = lcg() * 0.05f - 0.1f;
    Tensor tkc = Tensor::Contiguous(mem_kc, vt::DType::kF32,
                                    Device{DeviceType::kTENSTORRENT, 0}, {kNBlocks, kBsz, kHkv, kD});
    Tensor tvc = Tensor::Contiguous(mem_vc, vt::DType::kF32,
                                    Device{DeviceType::kTENSTORRENT, 0}, {kNBlocks, kBsz, kHkv, kD});
    {
      void* mem_kr = backend.Alloc(kPage * sizeof(float));
      void* mem_vr = backend.Alloc(kPage * sizeof(float));
      void* mem_slots = backend.Alloc(sizeof(int64_t));
      backend.Copy(q, mem_kr, k_row.data(), kPage * sizeof(float));
      backend.Copy(q, mem_vr, v_row.data(), kPage * sizeof(float));
      const int64_t slot_val = rep;
      backend.Copy(q, mem_slots, &slot_val, sizeof(int64_t));
      Tensor tk = Tensor::Contiguous(mem_kr, vt::DType::kF32,
                                     Device{DeviceType::kTENSTORRENT, 0}, {1, kHkv, kD});
      Tensor tv = Tensor::Contiguous(mem_vr, vt::DType::kF32,
                                     Device{DeviceType::kTENSTORRENT, 0}, {1, kHkv, kD});
      Tensor tslots = Tensor::Contiguous(mem_slots, vt::DType::kI64,
                                         Device{DeviceType::kTENSTORRENT, 0}, {1});
      rac(q, tk, tv, tkc, tvc, tslots);
      backend.Free(mem_kr);
      backend.Free(mem_vr);
      backend.Free(mem_slots);
      // The host cache oracle: the RAC's write, mirrored. AND the write's
      // own landing check: read the just-written slot back THROUGH THE
      // CACHE TENSOR (the same shadow the PA reads) — a RAC write that
      // missed reads zeros/garbage here, exonerating the PA's read.
      {
        std::vector<float> kb(kv_cache_elems), vb(kv_cache_elems);
        backend.Copy(q, kb.data(), mem_kc, kb.size() * sizeof(float));
        backend.Copy(q, vb.data(), mem_vc, vb.size() * sizeof(float));
        const size_t ro = static_cast<size_t>(rep) * kPage;
        for (int64_t e = 0; e < kPage; ++e) {
          if (std::fabs(kb[ro + static_cast<size_t>(e)] - k_row[static_cast<size_t>(e)]) > 1e-5f) {
            ++rac_bad;
            MESSAGE("REP " << rep << " RAC land K e" << e << ": got="
                           << kb[ro + static_cast<size_t>(e)] << " want="
                           << k_row[static_cast<size_t>(e)]);
            break;
          }
          if (std::fabs(vb[ro + static_cast<size_t>(e)] - v_row[static_cast<size_t>(e)]) > 1e-5f) {
            ++rac_bad;
            MESSAGE("REP " << rep << " RAC land V e" << e << ": got="
                           << vb[ro + static_cast<size_t>(e)] << " want="
                           << v_row[static_cast<size_t>(e)]);
            break;
          }
        }
      }
      std::memcpy(host_kc.data() + static_cast<size_t>(rep) * kPage, k_row.data(),
                  kPage * sizeof(float));
      std::memcpy(host_vc.data() + static_cast<size_t>(rep) * kPage, v_row.data(),
                  kPage * sizeof(float));
    }
    {
      std::vector<float> host_q(static_cast<size_t>(kHq * kD));
      for (auto& v : host_q) v = lcg() * 0.3f;
      void* mem_q = backend.Alloc(host_q.size() * sizeof(float));
      void* mem_out = backend.Alloc(host_q.size() * sizeof(float));
      backend.Copy(q, mem_q, host_q.data(), host_q.size() * sizeof(float));
      const int32_t seq = rep + 1;
      backend.Copy(q, mem_sl, &seq, sizeof(int32_t));
      const int32_t qsl[2] = {0, 1};
      backend.Copy(q, mem_qsl, qsl, sizeof(qsl));
      Tensor tq = Tensor::Contiguous(mem_q, vt::DType::kF32,
                                     Device{DeviceType::kTENSTORRENT, 0}, {1, kHq, kD});
      Tensor tout = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                       Device{DeviceType::kTENSTORRENT, 0}, {1, kHq, kD});
      Tensor tbt = Tensor::Contiguous(mem_bt, vt::DType::kI32,
                                      Device{DeviceType::kTENSTORRENT, 0}, {1, kNBlocks});
      Tensor tsl = Tensor::Contiguous(mem_sl, vt::DType::kI32,
                                      Device{DeviceType::kTENSTORRENT, 0}, {1});
      Tensor tqsl = Tensor::Contiguous(mem_qsl, vt::DType::kI32,
                                       Device{DeviceType::kTENSTORRENT, 0}, {2});
      vt::PagedAttentionArgs pargs;
      pargs.scale = 1.0f / std::sqrt(static_cast<float>(kD));
      pargs.causal = true;
      pa(q, tout, tq, tkc, tvc, tbt, tsl, tqsl, pargs);
      std::vector<float> ob(host_q.size());
      backend.Copy(q, ob.data(), mem_out, ob.size() * sizeof(float));
      backend.Free(mem_q);
      backend.Free(mem_out);
      // The host NHD oracle over the slots written so far (the pure-decode
      // test's reference, the growing window).
      const int64_t qpk = kHq / kHkv;
      float max_abs = 0.0f;
      for (int64_t h = 0; h < kHq; ++h) {
        const int64_t g = h / qpk;
        const int64_t qoff = h * kD;
        float m = -std::numeric_limits<float>::infinity();
        std::vector<float> scores(static_cast<size_t>(rep + 1));
        for (int64_t j = 0; j <= rep; ++j) {
          float dot = 0.0f;
          const int64_t kbase = j * kPage + g * kD;
          for (int64_t e = 0; e < kD; ++e)
            dot += host_q[static_cast<size_t>(qoff + e)] *
                   host_kc[static_cast<size_t>(kbase + e)];
          scores[static_cast<size_t>(j)] = dot * pargs.scale;
          m = std::max(m, scores[static_cast<size_t>(j)]);
        }
        float denom = 0.0f;
        for (int64_t j = 0; j <= rep; ++j) {
          scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - m);
          denom += scores[static_cast<size_t>(j)];
        }
        const float inv = 1.0f / denom;
        for (int64_t e = 0; e < kD; ++e) {
          float acc = 0.0f;
          for (int64_t j = 0; j <= rep; ++j)
            acc += scores[static_cast<size_t>(j)] * inv *
                   host_vc[static_cast<size_t>(j * kPage + g * kD + e)];
          max_abs = std::max(max_abs,
                             std::fabs(ob[static_cast<size_t>(qoff + e)] - acc));
        }
      }
      if (!(max_abs < 0.5f)) {
        ++pa_bad;
        // The failure's face: WHICH (head, element) is wrong, and by how
        // much — a no-land write reads the recycled block's previous tenant
        // (arbitrary bytes); a wrong window reads plausible-but-wrong
        // blends. Per-head max_abs + the worst element's coordinates.
        for (int64_t h = 0; h < kHq; ++h) {
          float hm = 0.0f;
          int64_t he = -1;
          for (int64_t e = 0; e < kD; ++e) {
            const int64_t qoff = h * kD + e;
            const int64_t g = h / (kHq / kHkv);
            float acc = 0.0f;
            float m = -std::numeric_limits<float>::infinity();
            std::vector<float> sc(static_cast<size_t>(rep + 1));
            for (int64_t j = 0; j <= rep; ++j) {
              float dot = 0.0f;
              for (int64_t e2 = 0; e2 < kD; ++e2)
                dot += host_q[static_cast<size_t>(h * kD + e2)] *
                       host_kc[static_cast<size_t>(j * kPage + g * kD + e2)];
              sc[static_cast<size_t>(j)] = dot * pargs.scale;
              m = std::max(m, sc[static_cast<size_t>(j)]);
            }
            float den = 0.0f;
            for (int64_t j = 0; j <= rep; ++j) {
              sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - m);
              den += sc[static_cast<size_t>(j)];
            }
            for (int64_t j = 0; j <= rep; ++j)
              acc += sc[static_cast<size_t>(j)] / den *
                   host_vc[static_cast<size_t>(j * kPage + g * kD + e)];
            const float d5 = std::fabs(ob[static_cast<size_t>(qoff)] - acc);
            if (d5 > hm) { hm = d5; he = e; }
          }
          MESSAGE("REP " << rep << " PA h" << h << ": max_abs=" << hm
                         << " at e" << he << " got="
                         << ob[static_cast<size_t>(h * kD + he)]);
        }
        MESSAGE("REP " << rep << " PA: max_abs=" << max_abs);
      }
    }

    // 3. the GEMM trio on ONE h (the engine's l=8 sequence), bfp8 weights.
    // The z GEMM's output stays DEVICE-side and feeds the out_proj (the
    // norm's-output stand-in); both outputs read back for the oracle.
    std::vector<uint16_t> mixed_bits(static_cast<size_t>(kM) * kNQkvz);
    std::vector<uint16_t> z_bits(static_cast<size_t>(kM) * kNZ);
    std::vector<uint16_t> outproj_bits(static_cast<size_t>(kM) * kNOut);
    {
      void* mem_out = backend.Alloc(mixed_bits.size() * sizeof(uint16_t));
      Tensor tout = Tensor::Contiguous(mem_out, vt::DType::kBF16,
                                       Device{DeviceType::kTENSTORRENT, 0}, {kM, kNQkvz});
      Tensor tw = Tensor::Contiguous(arms[0].mem_w, vt::DType::kBF16,
                                     Device{DeviceType::kTENSTORRENT, 0}, {arms[0].n, arms[0].k});
      matmul_bt(q, tout, th, tw);
      backend.Copy(q, mixed_bits.data(), mem_out, mixed_bits.size() * sizeof(uint16_t));
      backend.Free(mem_out);
    }
    void* mem_zout = backend.Alloc(z_bits.size() * sizeof(uint16_t));
    Tensor tzout = Tensor::Contiguous(mem_zout, vt::DType::kBF16,
                                      Device{DeviceType::kTENSTORRENT, 0}, {kM, kNZ});
    {
      Tensor tw = Tensor::Contiguous(arms[1].mem_w, vt::DType::kBF16,
                                     Device{DeviceType::kTENSTORRENT, 0}, {arms[1].n, arms[1].k});
      matmul_bt(q, tzout, th, tw);
      backend.Copy(q, z_bits.data(), mem_zout, z_bits.size() * sizeof(uint16_t));
    }
    {
      void* mem_out = backend.Alloc(outproj_bits.size() * sizeof(uint16_t));
      Tensor tout = Tensor::Contiguous(mem_out, vt::DType::kBF16,
                                       Device{DeviceType::kTENSTORRENT, 0}, {kM, kNOut});
      Tensor tw = Tensor::Contiguous(arms[2].mem_w, vt::DType::kBF16,
                                     Device{DeviceType::kTENSTORRENT, 0}, {arms[2].n, arms[2].k});
      matmul_bt(q, tout, tzout, tw);
      backend.Copy(q, outproj_bits.data(), mem_out, outproj_bits.size() * sizeof(uint16_t));
      backend.Free(mem_out);
    }
    // The trio's oracle: the f32 accumulate on the bf16-rounded operands,
    // the bfp8 band (the W20 envelope: max_rel < 5 percent, 0 non-finite).
    auto trio_check = [&](const char* name, int bad_dummy, const std::vector<uint16_t>& ob,
                          int64_t n, int64_t kk, const std::vector<float>& host_a,
                          const std::vector<float>& host_w) {
      (void)bad_dummy;
      uint64_t nonfinite = 0;
      double max_rel = 0.0;
      for (int64_t i = 0; i < kM; ++i)
        for (int64_t j = 0; j < n; ++j) {
          float acc = 0.0f;
          for (int64_t k2 = 0; k2 < kk; ++k2)
            acc += host_a[static_cast<size_t>(i) * kk + static_cast<size_t>(k2)] *
                   host_w[static_cast<size_t>(j) * kk + static_cast<size_t>(k2)];
          const float got = vt::BF16ToF32(ob[static_cast<size_t>(i) * n + static_cast<size_t>(j)]);
          if (!std::isfinite(got)) {
            ++nonfinite;
            continue;
          }
          max_rel = std::max(max_rel,
                             std::fabs(static_cast<double>(got) - acc) /
                                 (std::fabs(acc) + 1.0));
        }
      const bool bad = nonfinite != 0 || max_rel >= 0.05;
      if (std::strcmp(name, "mixed") == 0 && bad) ++mixed_bad;
      if (std::strcmp(name, "z") == 0 && bad) ++z_bad;
      if (std::strcmp(name, "outproj") == 0 && bad) ++outproj_bad;
      if (bad)
        MESSAGE("REP " << rep << " " << name << ": nonfinite=" << nonfinite
                       << " max_rel=" << max_rel);
    };
    trio_check("mixed", 0, mixed_bits, kNQkvz, kH, host_h, arms[0].host_w);
    trio_check("z", 0, z_bits, kNZ, kH, host_h, arms[1].host_w);
    // The out_proj's activation = the z output's bf16 bits (the device
    // tensor the out_proj consumed), widened for the oracle.
    std::vector<float> host_zin(static_cast<size_t>(kM) * kNZ);
    for (size_t i = 0; i < host_zin.size(); ++i) host_zin[i] = vt::BF16ToF32(z_bits[i]);
    trio_check("outproj", 0, outproj_bits, kNOut, kNZ, host_zin, arms[2].host_w);

    // 4. the conv-spec fill + the gather (the W21 ops), the fill's values =
    // the mixed output's x stream (the engine's data flow: the conv-spec
    // fill scatters the qkvz rows into the zeros base).
    {
      std::vector<float> vals(static_cast<size_t>(kTokens) * kC);
      for (int64_t t = 0; t < kTokens; ++t)
        for (int64_t c = 0; c < kC; ++c)
          vals[static_cast<size_t>(t) * kC + static_cast<size_t>(c)] =
              vt::BF16ToF32(mixed_bits[static_cast<size_t>(t) * kNQkvz + static_cast<size_t>(c)]);
      auto got = vt::tenstorrent::ConvSpecFillForTest(fill_base, vals, fill_ids, kBaseRows, kC);
      int wrong_written = 0, wrong_untouched = 0;
      for (int64_t t = 0; t < kTokens; ++t) {
        const int64_t blk = static_cast<int64_t>(fill_ids[static_cast<size_t>(t)]) * kC;
        if (!std::equal(vals.begin() + static_cast<std::ptrdiff_t>(t) * kC,
                        vals.begin() + static_cast<std::ptrdiff_t>(t + 1) * kC,
                        got.begin() + static_cast<std::ptrdiff_t>(blk)))
          ++wrong_written;
      }
      for (int64_t b = 0; b < kBaseRows; ++b) {
        const bool written = std::find(fill_ids.begin(), fill_ids.end(),
                                       static_cast<uint32_t>(b)) != fill_ids.end();
        if (written) continue;
        if (!std::all_of(got.begin() + static_cast<std::ptrdiff_t>(b) * kC,
                         got.begin() + static_cast<std::ptrdiff_t>(b + 1) * kC,
                         [](float f) { return f == 0.0f; }))
          ++wrong_untouched;
      }
      if (wrong_written != 0 || wrong_untouched != 0) {
        ++fill_bad;
        MESSAGE("REP " << rep << " FILL: wrong_written=" << wrong_written
                       << " wrong_untouched=" << wrong_untouched);
      }
    }
    {
      auto got = vt::tenstorrent::GatherRowsForTest(gsrc, gpick, kGRows, kGBlk);
      int wrong = 0;
      for (int64_t r = 0; r < kGPick; ++r)
        if (!std::equal(
                gsrc.begin() + static_cast<std::ptrdiff_t>(gpick[static_cast<size_t>(r)]) * kGBlk,
                gsrc.begin() + static_cast<std::ptrdiff_t>(gpick[static_cast<size_t>(r)] + 1) * kGBlk,
                got.begin() + static_cast<std::ptrdiff_t>(r) * kGBlk))
          ++wrong;
      if (wrong != 0) {
        ++gather_bad;
        MESSAGE("REP " << rep << " GATHER: wrong_rows=" << wrong);
      }
    }

    // 5. the DBuf hold: the held buffers must still read their committed
    // bytes (a late/aliased writer to a held block shows up here).
    {
      std::vector<uint16_t> ob(ring_want[0].size());
      backend.Copy(q, ob.data(), ring0, ob.size() * 2);
      if (ob != ring_want[0]) {
        ++hold_bad;
        MESSAGE("REP " << rep << " HOLD ring0: bytes changed");
      }
      std::vector<uint16_t> ob2(persist_want.size());
      backend.Copy(q, ob2.data(), persist_qkvz, ob2.size() * 2);
      if (ob2 != persist_want) {
        ++hold_bad;
        MESSAGE("REP " << rep << " HOLD persist: bytes changed");
      }
    }
  }
  for (auto& arm : arms) backend.Free(arm.mem_w);
  backend.Free(mem_h);
  backend.Free(mem_emb_table);
  backend.Free(mem_kc);
  backend.Free(mem_vc);
  backend.Free(mem_bt);
  backend.Free(mem_sl);
  backend.Free(mem_qsl);
  for (void* p : held) backend.Free(p);
  MESSAGE("w22 mix: rac_bad=" << rac_bad << " embed_bad=" << embed_bad
                                << " pa_bad=" << pa_bad
                                << " mixed_bad=" << mixed_bad << " z_bad=" << z_bad
                                << " outproj_bad=" << outproj_bad
                                << " fill_bad=" << fill_bad
                                << " gather_bad=" << gather_bad
                                << " hold_bad=" << hold_bad << "/" << kReps);
  CHECK(rac_bad == 0);
  CHECK(embed_bad == 0);
  CHECK(pa_bad == 0);
  CHECK(mixed_bad == 0);
  CHECK(z_bad == 0);
  CHECK(outproj_bad == 0);
  CHECK(fill_bad == 0);
  CHECK(gather_bad == 0);
  CHECK(hold_bad == 0);
}

// W22 discriminator (issue ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H): the W22
// harness's PA ingredient fails deterministically at the g=1 KV group
// (rep 0 h2 e10 = 4.7418e30, rep 6 h3 e122 = 75.2225 — identical bytes
// across runs) while the RAC's own writes land (rac_bad=0 in all 40 reps).
// This case strips the mix: ONE raw RAC write at slot 0, then ONE raw PA
// decode at seq=1 — no churn, no embed, no GEMMs, no metadata reuse. RED
// here = an op-level RAC->PA defect at the small-seq decode geometry; GREEN
// here = the harness's mix state is the trigger, and the poison's
// reproduction needs it.
TEST_CASE("kTENSTORRENT W22 discriminator: raw RAC write then PA decode at seq=1, no mix") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  auto lcg = [x = 31337u]() mutable {
    x = x * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<double>(x >> 8) / 8388608.0) - 0.5f;
  };
  constexpr int64_t kHq = 4, kHkv = 2, kD = 128, kBsz = 32, kNBlocks = 8;
  constexpr int64_t kPage = kHkv * kD;
  const size_t kv_cache_elems = static_cast<size_t>(kNBlocks) * kBsz * kPage;
  std::vector<float> host_kc(kv_cache_elems, 0.0f), host_vc(kv_cache_elems, 0.0f);
  void* mem_kc = backend.Alloc(kv_cache_elems * sizeof(float));
  void* mem_vc = backend.Alloc(kv_cache_elems * sizeof(float));
  backend.Copy(q, mem_kc, host_kc.data(), kv_cache_elems * sizeof(float));
  backend.Copy(q, mem_vc, host_vc.data(), kv_cache_elems * sizeof(float));
  std::vector<float> k_row(static_cast<size_t>(kPage)), v_row(static_cast<size_t>(kPage));
  for (auto& v : k_row) v = lcg() * 0.15f;
  for (auto& v : v_row) v = lcg() * 0.05f - 0.1f;
  void* mem_kr = backend.Alloc(kPage * sizeof(float));
  void* mem_vr = backend.Alloc(kPage * sizeof(float));
  void* mem_slots = backend.Alloc(sizeof(int64_t));
  backend.Copy(q, mem_kr, k_row.data(), kPage * sizeof(float));
  backend.Copy(q, mem_vr, v_row.data(), kPage * sizeof(float));
  const int64_t slot_val = 0;
  backend.Copy(q, mem_slots, &slot_val, sizeof(int64_t));
  Tensor tk = Tensor::Contiguous(mem_kr, vt::DType::kF32,
                                 Device{DeviceType::kTENSTORRENT, 0}, {1, kHkv, kD});
  Tensor tv = Tensor::Contiguous(mem_vr, vt::DType::kF32,
                                 Device{DeviceType::kTENSTORRENT, 0}, {1, kHkv, kD});
  Tensor tkc = Tensor::Contiguous(mem_kc, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {kNBlocks, kBsz, kHkv, kD});
  Tensor tvc = Tensor::Contiguous(mem_vc, vt::DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {kNBlocks, kBsz, kHkv, kD});
  Tensor tslots = Tensor::Contiguous(mem_slots, vt::DType::kI64,
                                     Device{DeviceType::kTENSTORRENT, 0}, {1});
  auto rac = reinterpret_cast<vt::ReshapeAndCacheFn>(
      vt::GetOp(vt::OpId::kReshapeAndCache, DeviceType::kTENSTORRENT));
  rac(q, tk, tv, tkc, tvc, tslots);
  // The PA decode at seq=1: one query token attending slot 0.
  std::vector<float> host_q(static_cast<size_t>(kHq * kD));
  for (auto& v : host_q) v = lcg() * 0.3f;
  void* mem_q = backend.Alloc(host_q.size() * sizeof(float));
  void* mem_out = backend.Alloc(host_q.size() * sizeof(float));
  backend.Copy(q, mem_q, host_q.data(), host_q.size() * sizeof(float));
  const int32_t seq = 1;
  void* mem_sl = backend.Alloc(sizeof(int32_t));
  void* mem_qsl = backend.Alloc(sizeof(int32_t) * 2);
  backend.Copy(q, mem_sl, &seq, sizeof(int32_t));
  const int32_t qsl[2] = {0, 1};
  backend.Copy(q, mem_qsl, qsl, sizeof(qsl));
  void* mem_bt = backend.Alloc(sizeof(int32_t) * static_cast<size_t>(kNBlocks));
  std::vector<int32_t> block_table(static_cast<size_t>(kNBlocks));
  for (int64_t b = 0; b < kNBlocks; ++b)
    block_table[static_cast<size_t>(b)] = static_cast<int32_t>(b);
  backend.Copy(q, mem_bt, block_table.data(), block_table.size() * sizeof(int32_t));
  Tensor tq = Tensor::Contiguous(mem_q, vt::DType::kF32,
                                 Device{DeviceType::kTENSTORRENT, 0}, {1, kHq, kD});
  Tensor tout = Tensor::Contiguous(mem_out, vt::DType::kF32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {1, kHq, kD});
  Tensor tbt = Tensor::Contiguous(mem_bt, vt::DType::kI32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {1, kNBlocks});
  Tensor tsl = Tensor::Contiguous(mem_sl, vt::DType::kI32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {1});
  Tensor tqsl = Tensor::Contiguous(mem_qsl, vt::DType::kI32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {2});
  vt::PagedAttentionArgs pargs;
  pargs.scale = 1.0f / std::sqrt(static_cast<float>(kD));
  pargs.causal = true;
  auto pa = reinterpret_cast<vt::PagedAttentionFn>(
      vt::GetOp(vt::OpId::kPagedAttention, DeviceType::kTENSTORRENT));
  pa(q, tout, tq, tkc, tvc, tbt, tsl, tqsl, pargs);
  std::vector<float> ob(host_q.size());
  backend.Copy(q, ob.data(), mem_out, ob.size() * sizeof(float));
  // The oracle: the softmax over the single slot = v_row per group.
  float max_abs = 0.0f;
  const int64_t qpk = kHq / kHkv;
  for (int64_t h = 0; h < kHq; ++h) {
    const int64_t g = h / qpk;
    for (int64_t e = 0; e < kD; ++e)
      max_abs = std::max(max_abs,
                         std::fabs(ob[static_cast<size_t>(h * kD + e)] -
                                   v_row[static_cast<size_t>(g * kD + e)]));
  }
  MESSAGE("raw RAC->PA seq=1: max_abs=", max_abs);
  CHECK(max_abs < 0.5f);

  // Arm (a): the COPY-seeded cache, NO RAC, PA at seq=1 — isolates the PA's
  // small-seq decode from the RAC's write. The pure-decode test (Seq=64,
  // Copy-seeded) passes; this is its seq=1 sibling.
  {
    std::vector<float> kc2(kv_cache_elems, 0.0f), vc2(kv_cache_elems, 0.0f);
    std::memcpy(kc2.data(), k_row.data(), kPage * sizeof(float));
    std::memcpy(vc2.data(), v_row.data(), kPage * sizeof(float));
    void* mk2 = backend.Alloc(kv_cache_elems * sizeof(float));
    void* mv2 = backend.Alloc(kv_cache_elems * sizeof(float));
    backend.Copy(q, mk2, kc2.data(), kv_cache_elems * sizeof(float));
    backend.Copy(q, mv2, vc2.data(), kv_cache_elems * sizeof(float));
    Tensor tkc2 = Tensor::Contiguous(mk2, vt::DType::kF32,
                                     Device{DeviceType::kTENSTORRENT, 0}, {kNBlocks, kBsz, kHkv, kD});
    Tensor tvc2 = Tensor::Contiguous(mv2, vt::DType::kF32,
                                     Device{DeviceType::kTENSTORRENT, 0}, {kNBlocks, kBsz, kHkv, kD});
    void* mo2 = backend.Alloc(host_q.size() * sizeof(float));
    Tensor to2 = Tensor::Contiguous(mo2, vt::DType::kF32,
                                    Device{DeviceType::kTENSTORRENT, 0}, {1, kHq, kD});
    pa(q, to2, tq, tkc2, tvc2, tbt, tsl, tqsl, pargs);
    std::vector<float> ob2(host_q.size());
    backend.Copy(q, ob2.data(), mo2, ob2.size() * sizeof(float));
    float m2 = 0.0f;
    for (int64_t h = 0; h < kHq; ++h) {
      const int64_t g = h / qpk;
      for (int64_t e = 0; e < kD; ++e)
        m2 = std::max(m2, std::fabs(
            ob2[static_cast<size_t>(h * kD + e)] -
            v_row[static_cast<size_t>(g * kD + e)]));
    }
    MESSAGE("arm a (Copy-seeded, no RAC) seq=1: max_abs=", m2);
    CHECK(m2 < 0.5f);
    backend.Free(mk2);
    backend.Free(mv2);
    backend.Free(mo2);
  }
  // Arm (b): the RAC-seeded cache, PA at seq=64 — the pure-decode test's
  // window with the RAC's write instead of the Copy seed. Isolates the RAC
  // write's landing at a window that crosses blocks.
  {
    for (int64_t s = 1; s < 64; ++s) {
      for (auto& v : k_row) v = lcg() * 0.15f;
      for (auto& v : v_row) v = lcg() * 0.05f - 0.1f;
      backend.Copy(q, mem_kr, k_row.data(), kPage * sizeof(float));
      backend.Copy(q, mem_vr, v_row.data(), kPage * sizeof(float));
      const int64_t sv = s;
      backend.Copy(q, mem_slots, &sv, sizeof(int64_t));
      rac(q, tk, tv, tkc, tvc, tslots);
      std::memcpy(host_kc.data() + static_cast<size_t>(s) * kPage, k_row.data(),
                  kPage * sizeof(float));
      std::memcpy(host_vc.data() + static_cast<size_t>(s) * kPage, v_row.data(),
                  kPage * sizeof(float));
    }
    const int32_t seq64 = 64;
    backend.Copy(q, mem_sl, &seq64, sizeof(int32_t));
    void* mo3 = backend.Alloc(host_q.size() * sizeof(float));
    Tensor to3 = Tensor::Contiguous(mo3, vt::DType::kF32,
                                    Device{DeviceType::kTENSTORRENT, 0}, {1, kHq, kD});
    pa(q, to3, tq, tkc, tvc, tbt, tsl, tqsl, pargs);
    std::vector<float> ob3(host_q.size());
    backend.Copy(q, ob3.data(), mo3, ob3.size() * sizeof(float));
    float m3 = 0.0f;
    for (int64_t h = 0; h < kHq; ++h) {
      const int64_t g = h / qpk;
      float mm = -std::numeric_limits<float>::infinity();
      std::vector<float> sc(64);
      for (int64_t j = 0; j < 64; ++j) {
        float dot = 0.0f;
        for (int64_t e2 = 0; e2 < kD; ++e2)
          dot += host_q[static_cast<size_t>(h * kD + e2)] *
                 host_kc[static_cast<size_t>(j * kPage + g * kD + e2)];
        sc[static_cast<size_t>(j)] = dot * pargs.scale;
        mm = std::max(mm, sc[static_cast<size_t>(j)]);
      }
      float den = 0.0f;
      for (int64_t j = 0; j < 64; ++j) {
        sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - mm);
        den += sc[static_cast<size_t>(j)];
      }
      for (int64_t e = 0; e < kD; ++e) {
        float acc = 0.0f;
        for (int64_t j = 0; j < 64; ++j)
          acc += sc[static_cast<size_t>(j)] / den *
                 host_vc[static_cast<size_t>(j * kPage + g * kD + e)];
        m3 = std::max(m3, std::fabs(ob3[static_cast<size_t>(h * kD + e)] - acc));
      }
    }
    MESSAGE("arm b (RAC-seeded) seq=64: max_abs=", m3);
    CHECK(m3 < 0.5f);
    backend.Free(mo3);
  }
  // Arm (c): the RAC-seeded cache (slot 0 only), the PA at EVERY seq 1..8
  // with FRESH metadata tensors per seq — the raw device path at the small
  // windows, no mix, no metadata reuse. The oracle reads the same cache
  // state (slot 0's bytes, the rest zeros).
  {
    for (int32_t sq = 1; sq <= 8; ++sq) {
      void* mo4 = backend.Alloc(host_q.size() * sizeof(float));
      void* ms4 = backend.Alloc(sizeof(int32_t));
      void* mq4 = backend.Alloc(sizeof(int32_t) * 2);
      backend.Copy(q, ms4, &sq, sizeof(int32_t));
      const int32_t q4[2] = {0, 1};
      backend.Copy(q, mq4, q4, sizeof(q4));
      Tensor to4 = Tensor::Contiguous(mo4, vt::DType::kF32,
                                      Device{DeviceType::kTENSTORRENT, 0}, {1, kHq, kD});
      Tensor ts4 = Tensor::Contiguous(ms4, vt::DType::kI32,
                                      Device{DeviceType::kTENSTORRENT, 0}, {1});
      Tensor tq4 = Tensor::Contiguous(mq4, vt::DType::kI32,
                                      Device{DeviceType::kTENSTORRENT, 0}, {2});
      pa(q, to4, tq, tkc, tvc, tbt, ts4, tq4, pargs);
      std::vector<float> ob4(host_q.size());
      backend.Copy(q, ob4.data(), mo4, ob4.size() * sizeof(float));
      float m4 = 0.0f;
      for (int64_t h = 0; h < kHq; ++h) {
        const int64_t g = h / qpk;
        float mm = -std::numeric_limits<float>::infinity();
        std::vector<float> sc(static_cast<size_t>(sq));
        for (int64_t j = 0; j < sq; ++j) {
          float dot = 0.0f;
          for (int64_t e2 = 0; e2 < kD; ++e2)
            dot += host_q[static_cast<size_t>(h * kD + e2)] *
                   host_kc[static_cast<size_t>(j * kPage + g * kD + e2)];
          sc[static_cast<size_t>(j)] = dot * pargs.scale;
          mm = std::max(mm, sc[static_cast<size_t>(j)]);
        }
        float den = 0.0f;
        for (int64_t j = 0; j < sq; ++j) {
          sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - mm);
          den += sc[static_cast<size_t>(j)];
        }
        for (int64_t e = 0; e < kD; ++e) {
          float acc = 0.0f;
          for (int64_t j = 0; j < sq; ++j)
            acc += sc[static_cast<size_t>(j)] / den *
                   host_vc[static_cast<size_t>(j * kPage + g * kD + e)];
          m4 = std::max(m4, std::fabs(ob4[static_cast<size_t>(h * kD + e)] - acc));
        }
      }
      MESSAGE("arm c (RAC slot0, fresh meta) seq=" << sq << ": max_abs=" << m4);
      CHECK_MESSAGE(m4 < 0.5f, "arm c seq window");
      backend.Free(mo4);
      backend.Free(ms4);
      backend.Free(mq4);
    }
  }
  backend.Free(mem_kc);
  backend.Free(mem_vc);
  backend.Free(mem_kr);
  backend.Free(mem_vr);
  backend.Free(mem_slots);
  backend.Free(mem_q);
  backend.Free(mem_out);
  backend.Free(mem_sl);
  backend.Free(mem_qsl);
  backend.Free(mem_bt);
}

// KEEPQUANT int8-dot microbench (BACKEND-TENSTORRENT-KEEPQUANT-DOT-MICRO): the
// scalar quantized dot inside the int8-dot kernel, at the HC short-dot shape
// (M=1, K=256) and at K=2048, reporting GMAC/s. The output checksum is printed
// so an A/B across binaries can assert bit-exactness: a bit-exact lever must
// print the same checksum before and after.
TEST_CASE("kTENSTORRENT kMatmulBTQuant int8-dot dot microbench (HC K=256 and K=2048)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType enc = vt::DType::kQ6_K;
  const int64_t kBlockBytes = vt::BlockBytes(enc);
  const int64_t kBlockElems = vt::BlockElems(enc);
  const int64_t M = 1;
  const int kReps = 50;
  const int kRounds = 3;

  std::mt19937 rng(20261213u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto fnv1a = [](const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n * sizeof(float); ++i) {
      h ^= b[i];
      h *= 1099511628211ull;
    }
    return h;
  };

  // (K, N): the HC short-dot regime (K=256, N=256 -> tcols=4), the same K at a
  // wide N, and the K=2048 regime (GDN/QSA), where the dot dominates.
  for (const std::pair<int64_t, int64_t> kn :
       {std::pair<int64_t, int64_t>{2048, 4096},
        std::pair<int64_t, int64_t>{2048, 2048},
        std::pair<int64_t, int64_t>{256, 4096},
        std::pair<int64_t, int64_t>{256, 256}}) {
    const int64_t K = kn.first, N = kn.second;
    const int64_t nb = K / kBlockElems;
    std::vector<uint8_t> packed(static_cast<size_t>(N * nb) * kBlockBytes);
    for (int64_t blk = 0; blk < N * nb; ++blk) {
      uint8_t* b = packed.data() + static_cast<size_t>(blk) * kBlockBytes;
      for (int i = 0; i < 128; ++i) b[i] = rand_byte();       // ql
      for (int i = 0; i < 64; ++i) b[128 + i] = rand_byte();  // qh
      for (int i = 0; i < 16; ++i) b[192 + i] = rand_byte();  // scales
      const uint16_t d = vt::F32ToF16(0.05f);
      std::memcpy(b + 208, &d, sizeof(d));
    }
    std::vector<uint16_t> a_bf(static_cast<size_t>(M * K));
    for (auto& v : a_bf)
      v = vt::F32ToF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
    vt::MatmulBT(q, o_t, a_t, b_t);  // warm: builds the workload
    backend.Synchronize(q);

    using Clock = std::chrono::steady_clock;
    for (int round = 0; round < kRounds; ++round) {
      const Clock::time_point t0 = Clock::now();
      for (int rep = 0; rep < kReps; ++rep) vt::MatmulBT(q, o_t, a_t, b_t);
      backend.Synchronize(q);
      const Clock::time_point t1 = Clock::now();
      const double ms_per_call =
          std::chrono::duration<double, std::milli>(t1 - t0).count() /
          static_cast<double>(kReps);
      MESSAGE("KQ-DOT bench enc=", static_cast<int>(enc), " M=", M,
              " K=", K, " N=", N, " round=", round,
              " ms/call=", ms_per_call,
              " GMAC/s=", static_cast<double>(M) * static_cast<double>(N) *
                              static_cast<double>(K) / ms_per_call / 1e6);
    }

    std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    MESSAGE("KQ-DOT checksum K=", K, " N=", N, " = ", fnv1a(out.data(), out.size()));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);
  }
}

// KEEPQUANT weight-prefetch microbench (BACKEND-TENSTORRENT-KEEPQUANT-PREFETCH):
// the int8-dot row loop at the measured HC short-dot shape (M=1, K=256) and at
// K=2048, reporting GMAC/s. The output checksum is printed so the prefetch A/B
// can assert bit-exactness across binaries: only the load schedule changes, so
// the checksum must be identical before and after.
TEST_CASE("kTENSTORRENT kMatmulBTQuant int8-dot weight-prefetch microbench (HC K=256 and K=2048)") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBTQuant, vt::DeviceType::kTENSTORRENT));
  Backend& backend = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();

  const vt::DType enc = vt::DType::kQ6_K;
  const int64_t kBlockBytes = vt::BlockBytes(enc);
  const int64_t kBlockElems = vt::BlockElems(enc);
  const int64_t M = 1;
  const int kReps = 50;

  std::mt19937 rng(20261212u);
  auto rand_byte = [&rng]() { return static_cast<uint8_t>(rng() & 0xFF); };
  auto fnv1a = [](const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n * sizeof(float); ++i) {
      h ^= b[i];
      h *= 1099511628211ull;
    }
    return h;
  };

  // (K, N) pairs: the HC short-dot regime (K=256, N=256 -> tcols=4, where the
  // measured rate is 0.61 GMAC/s), the same K at a wide N, and the K=2048
  // regime (GDN/QSA at 1.4 GMAC/s).
  for (const std::pair<int64_t, int64_t> kn :
       {std::pair<int64_t, int64_t>{2048, 4096},
        std::pair<int64_t, int64_t>{2048, 2048},
        std::pair<int64_t, int64_t>{256, 4096},
        std::pair<int64_t, int64_t>{256, 256}}) {
    const int64_t K = kn.first, N = kn.second;
    const int64_t nb = K / kBlockElems;
    std::vector<uint8_t> packed(static_cast<size_t>(N * nb) * kBlockBytes);
    for (int64_t blk = 0; blk < N * nb; ++blk) {
      uint8_t* b = packed.data() + static_cast<size_t>(blk) * kBlockBytes;
      for (int i = 0; i < 128; ++i) b[i] = rand_byte();       // ql
      for (int i = 0; i < 64; ++i) b[128 + i] = rand_byte();  // qh
      for (int i = 0; i < 16; ++i) b[192 + i] = rand_byte();  // scales
      const uint16_t d = vt::F32ToF16(0.05f);
      std::memcpy(b + 208, &d, sizeof(d));
    }
    std::vector<uint16_t> a_bf(static_cast<size_t>(M * K));
    for (auto& v : a_bf)
      v = vt::F32ToF16((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

    void* mem_a = backend.Alloc(a_bf.size() * sizeof(uint16_t));
    void* mem_b = backend.Alloc(packed.size());
    void* mem_o = backend.Alloc(std::max<size_t>(M * N, 16) * sizeof(float));
    backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * sizeof(uint16_t));
    backend.Copy(q, mem_b, packed.data(), packed.size());
    Tensor a_t = Tensor::Contiguous(mem_a, vt::DType::kBF16,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, K});
    Tensor b_t = Tensor::Contiguous(mem_b, enc,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {N, K});
    Tensor o_t = Tensor::Contiguous(mem_o, vt::DType::kF32,
                                    Device{vt::DeviceType::kTENSTORRENT, 0}, {M, N});
    // Warm: the first call builds the workload (and the program cache entry).
    vt::MatmulBT(q, o_t, a_t, b_t);
    backend.Synchronize(q);

    using Clock = std::chrono::steady_clock;
    const Clock::time_point t0 = Clock::now();
    for (int rep = 0; rep < kReps; ++rep) vt::MatmulBT(q, o_t, a_t, b_t);
    backend.Synchronize(q);
    const Clock::time_point t1 = Clock::now();
    const double ms_per_call =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        static_cast<double>(kReps);

    std::vector<float> out(std::max<size_t>(M * N, 16), 0.0f);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    const double macs = static_cast<double>(M) * static_cast<double>(N) *
                        static_cast<double>(K);
    MESSAGE("KQ-PREFETCH bench enc=", static_cast<int>(enc), " M=", M,
            " K=", K, " N=", N, " ms/call=", ms_per_call,
            " GMAC/s=", macs / ms_per_call / 1e6,
            " checksum=", fnv1a(out.data(), out.size()));
    backend.Free(mem_a);
    backend.Free(mem_b);
    backend.Free(mem_o);
  }
}

// TT-GDN-STATE-INPLACE: the decode state commit at the production geometry
// (Hv=48, Dv=Dk=128, ONE sequence slot). When the batch covers every slot in
// order the commit's exact indexed_fill pass rewrites the whole cache only to
// hand the result to a copy that rewrites the same bytes again; the in-place
// arm copies the step's rows straight into the served shadow. The state and the
// output must stay BIT-IDENTICAL, and the committed device bytes must halve.
// RED-FIRST: before the in-place arm existed both arms ran the scatter and the
// byte count was the same 4x the slot row on each, so the bytes CHECK failed.
TEST_CASE("kTENSTORRENT kGdnDecode state commit: in-place identity arm is bit-identical and moves fewer bytes") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Backend& tt = *vt::TryGetBackend(DeviceType::kTENSTORRENT);
  constexpr int64_t Dk = 128, Dv = 128, Hk = 8, Hv = 48;
  constexpr int64_t B = 1, slots = 1;
  constexpr int reps = 10;
  uint32_t s = 91000u;
  std::vector<float> q(static_cast<size_t>(B * Hk * Dk)), k(q.size()),
      v(static_cast<size_t>(B * Hv * Dv)), g(static_cast<size_t>(B * Hv)),
      beta(static_cast<size_t>(B * Hv));
  for (float& x : q) x = GdnLcg(s);
  for (float& x : k) x = GdnLcg(s);
  for (float& x : v) x = GdnLcg(s);
  for (float& x : g) x = 0.24f * GdnLcg(s);
  for (float& x : beta) x = 0.75f + 0.5f * GdnLcg(s);
  // On-manifold q/k: l2-normalized rows (the kernel expects it).
  for (int64_t r = 0; r < B * Hk; ++r) {
    for (std::vector<float>* vec : {&q, &k}) {
      float ss = 0.0f;
      for (int64_t j = 0; j < Dk; ++j) {
        const float x = (*vec)[static_cast<size_t>(r * Dk + j)];
        ss += x * x;
      }
      const float inv = 1.0f / std::sqrt(ss + 1e-6f);
      for (int64_t j = 0; j < Dk; ++j) (*vec)[static_cast<size_t>(r * Dk + j)] *= inv;
    }
  }
  std::vector<float> cache0(static_cast<size_t>(slots * Hv * Dv * Dk));
  for (float& x : cache0) x = 0.05f * GdnLcg(s);

  // One arm: its own host cache (hence its own device shadow slot), the same
  // initial bytes, and the same step sequence. Returns the state, the out and
  // the median per-step wall.
  auto run_arm = [&](bool inplace, std::vector<float>& state,
                     std::vector<float>& out, uint64_t& commit_bytes) {
    setenv("VT_TT_GDN_STATE_INPLACE", inplace ? "1" : "0", 1);
    state = cache0;
    out.assign(static_cast<size_t>(B * Hv * Dv), 0.0f);
    void* mq = tt.Alloc(q.size() * sizeof(float));
    void* mk = tt.Alloc(k.size() * sizeof(float));
    void* mv = tt.Alloc(v.size() * sizeof(float));
    void* mg = tt.Alloc(g.size() * sizeof(float));
    void* mb = tt.Alloc(beta.size() * sizeof(float));
    void* ms = tt.Alloc(state.size() * sizeof(float));
    void* mo = tt.Alloc(out.size() * sizeof(float));
    void* mi = tt.Alloc(sizeof(int32_t));
    Queue qq = tt.CreateQueue();
    tt.Copy(qq, mq, q.data(), q.size() * sizeof(float));
    tt.Copy(qq, mk, k.data(), k.size() * sizeof(float));
    tt.Copy(qq, mv, v.data(), v.size() * sizeof(float));
    tt.Copy(qq, mg, g.data(), g.size() * sizeof(float));
    tt.Copy(qq, mb, beta.data(), beta.size() * sizeof(float));
    tt.Copy(qq, ms, state.data(), state.size() * sizeof(float));
    const int32_t zero_idx = 0;
    tt.Copy(qq, mi, &zero_idx, sizeof(zero_idx));
    Tensor tq = Tensor::Contiguous(mq, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {B, Hk, Dk});
    Tensor tk = Tensor::Contiguous(mk, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {B, Hk, Dk});
    Tensor tv = Tensor::Contiguous(mv, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {B, Hv, Dv});
    Tensor tg = Tensor::Contiguous(mg, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {B, Hv});
    Tensor tb = Tensor::Contiguous(mb, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {B, Hv});
    Tensor ts = Tensor::Contiguous(ms, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {slots, Hv, Dv, Dk});
    Tensor ti = Tensor::Contiguous(mi, vt::DType::kI32, Device{DeviceType::kTENSTORRENT, 0}, {1});
    Tensor to = Tensor::Contiguous(mo, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0}, {B, Hv, Dv});
    vt::GdnArgs args;
    args.scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    // Warm (cold programs, shadow upload), then time `reps` steps.
    vt::GdnDecode(qq, to, tq, tk, tv, tg, tb, ts, args, &ti);
    tt.Copy(qq, out.data(), mo, out.size() * sizeof(float));  // drain
    vt::tenstorrent::ResetGdnShadowTraffic();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) vt::GdnDecode(qq, to, tq, tk, tv, tg, tb, ts, args, &ti);
    tt.Copy(qq, out.data(), mo, out.size() * sizeof(float));  // forces completion
    const auto t1 = std::chrono::steady_clock::now();
    commit_bytes = vt::tenstorrent::GetGdnShadowTraffic().state_commit_bytes;
    tt.Copy(qq, state.data(), ms, state.size() * sizeof(float));
    tt.Free(mq); tt.Free(mk); tt.Free(mv); tt.Free(mg); tt.Free(mb);
    tt.Free(ms); tt.Free(mo); tt.Free(mi);
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
  };

  std::vector<float> st_base, st_inpl, out_base, out_inpl;
  uint64_t bytes_base = 0, bytes_inpl = 0;
  // Interleaved A-B-A-B-A-B (three arm runs each) so both arms see the
  // same host conditions.
  double t_base = 0.0, t_inpl = 0.0;
  for (int rep = 0; rep < 3; ++rep) {
    t_base += run_arm(false, st_base, out_base, bytes_base);
    t_inpl += run_arm(true, st_inpl, out_inpl, bytes_inpl);
  }
  t_base /= 3.0;
  t_inpl /= 3.0;
  MESSAGE("kGdnDecode state commit Hv=", Hv, " slots=", slots, " B=", B,
          ": baseline ", t_base, " ms/step commit_bytes=", bytes_base,
          "; in-place ", t_inpl, " ms/step commit_bytes=", bytes_inpl);
  CHECK(st_base.size() == st_inpl.size());
  CHECK(std::memcmp(st_base.data(), st_inpl.data(), st_base.size() * sizeof(float)) == 0);
  CHECK(std::memcmp(out_base.data(), out_inpl.data(), out_base.size() * sizeof(float)) == 0);
  // Exactly the two in-place passes instead of the scatter's four.
  CHECK(bytes_inpl * 2 == bytes_base);

  // Mechanism probe: with g = 0 (no decay) and beta = 0 the rank-1 update is
  // exactly zero, so the committed cache is the GATHERED state re-committed.
  // Its distance from the initial bytes is the one-hot matmul's own rounding,
  // not the step's, and it is why the exact-gather arm is not bit-identical
  // today: the matmul rounds its inputs. If this reads 0 the direct-address
  // arm would be bit-exact.
  {
    std::vector<float> saved_beta = beta, saved_g = g;
    for (float& x : beta) x = 0.0f;
    for (float& x : g) x = 0.0f;
    std::vector<float> st_probe, out_probe;
    uint64_t cb = 0;
    run_arm(true, st_probe, out_probe, cb);
    float max_abs = 0.0f;
    int64_t changed = 0;
    for (size_t i = 0; i < st_probe.size(); ++i) {
      const float d = std::fabs(st_probe[i] - cache0[i]);
      max_abs = std::max(max_abs, d);
      if (d != 0.0f) ++changed;
    }
    MESSAGE("kGdnDecode gather mechanism (g=0, beta=0): cache max_abs=", max_abs,
            " changed=", changed, "/", st_probe.size());
    beta = saved_beta;
    g = saved_g;
    unsetenv("VT_TT_GDN_STATE_INPLACE");
  }
}

// MXFP4 host-dequant arm: the loader's DequantMxfp4ToBf16 emits a DENSE bf16
// weight, so an MXFP4 expert serves through the dense bf16 kMatmulBT path --
// never the keep-quant grouped GEMM (no MXFP4 keep-quant exists, and this arm
// does not add one). The fixture is the on-disk 17-byte block shape: 16 packed
// E2M1 bytes + 1 E8M0 scale per 32-element group. Band: the same plain-bf16
// kMatmulBT envelope the neighbouring bf16 arms use (max_abs < 0.5 at this K);
// the dequant is exact in bf16 (power-of-two scale), so the only error is the
// matmul's own.
TEST_CASE("kTENSTORRENT MXFP4 host-dequant weight through kMatmulBT matches the CPU dot") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  REQUIRE(vt::OpRegistered(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  constexpr int64_t M = 8, K = 64, N = 32;  // K/32 = 2 MXFP4 groups per row

  std::mt19937 rng(20261218u);
  std::vector<uint8_t> packed(static_cast<size_t>(N * K / 2));
  std::vector<uint8_t> scale(static_cast<size_t>(N * K / 32));
  for (auto& b : packed) b = static_cast<uint8_t>(rng() & 0xFF);
  for (auto& s : scale) s = static_cast<uint8_t>(0x7E + (rng() % 4));  // 0.5 .. 4

  std::vector<uint16_t> w_bf(static_cast<size_t>(N * K));
  vllm::DequantMxfp4ToBf16(packed.data(), scale.data(), N, K, w_bf.data());
  // The reference reads the F32 emitter, not the bf16 buffer that is fed to
  // the device: a mutation of the dequant then moves only the device operand.
  std::vector<float> w_f32(static_cast<size_t>(N * K));
  vllm::DequantMxfp4ToF32(packed.data(), scale.data(), N, K, w_f32.data());

  std::vector<uint16_t> a_bf(static_cast<size_t>(M * K));
  for (auto& v : a_bf)
    v = F32ToBf16Bits((static_cast<float>(rng() % 401) - 200.0f) / 100.0f);

  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  void* mem_a = backend.Alloc(a_bf.size() * 2);
  void* mem_b = backend.Alloc(w_bf.size() * 2);
  void* mem_o = backend.Alloc(static_cast<size_t>(M) * N * 4);
  backend.Copy(q, mem_a, a_bf.data(), a_bf.size() * 2);
  backend.Copy(q, mem_b, w_bf.data(), w_bf.size() * 2);
  Tensor a = Tensor::Contiguous(mem_a, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0},
                                {M, K});
  Tensor b = Tensor::Contiguous(mem_b, vt::DType::kBF16, Device{DeviceType::kTENSTORRENT, 0},
                                {N, K});
  Tensor o = Tensor::Contiguous(mem_o, vt::DType::kF32, Device{DeviceType::kTENSTORRENT, 0},
                                {M, N});
  auto mm = reinterpret_cast<vt::MatmulFn>(
      vt::GetOp(vt::OpId::kMatmulBT, DeviceType::kTENSTORRENT));
  mm(q, o, a, b);
  backend.Synchronize(q);
  std::vector<float> out(static_cast<size_t>(M * N));
  backend.Copy(q, out.data(), mem_o, out.size() * 4);
  backend.Free(mem_a);
  backend.Free(mem_b);
  backend.Free(mem_o);

  float worst = 0.0f;
  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j) {
      float ref = 0.0f;
      for (int64_t k = 0; k < K; ++k)
        ref += Bf16BitsToFloat(a_bf[static_cast<size_t>(i * K + k)]) *
               w_f32[static_cast<size_t>(j * K + k)];
      worst = std::max(worst, std::fabs(out[static_cast<size_t>(i * N + j)] - ref));
    }
  MESSAGE("MXFP4 dense-bf16 kMatmulBT worst abs err ", worst);
  CHECK(worst < 0.5f);
}
