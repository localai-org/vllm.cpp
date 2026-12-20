// Qwen4-EXP on Tenstorrent, W1 (BACKEND-TENSTORRENT-QWEN4-EXP): the three cheap
// elementwise/permutation ops the forward needs first.
//
//   kMulScalar     qwen4_exp_ple_block.cpp:587
//   kAttnGateSplit qwen4_exp_qsa_block.cpp:718
//   kVHeadPermute  qwen3_5.cpp:3928 (shared GDN block)
//
// Every case calls the PUBLIC vt:: wrapper on both a Tenstorrent queue and a CPU
// queue, so the TT arm is compared with the registered CPU reference through the
// production dispatch, never with a copy of the reference written here. The
// host-path cases are bit-exact by construction. The device-path cases prime the
// input with a device op (kRelu) so the op takes its device arm, and use
// bf16-grid inputs (a power-of-two scalar for the multiply) so the bf16 device
// envelope is exact too: any mismatch there is a layout/indexing defect, not
// rounding.
//
// Each case SKIPS (reports, does not fail) when the build has the backend but
// the box has no Blackhole card, the same contract test_tenstorrent_backend
// uses.
#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "vt/backend.h"
#include "vt/dtype.h"
#include "vt/ops.h"
#include "vt/tensor.h"
#include "vt/tenstorrent/tenstorrent_device.h"  // DebugSlotStateOf

using vt::Backend;
using vt::Device;
using vt::DeviceType;
using vt::DType;
using vt::Queue;
using vt::Tensor;

namespace {

bool TenstorrentPresent() {
  return vt::TryGetBackend(DeviceType::kTENSTORRENT) != nullptr;
}

// A value that bf16 represents exactly: the device envelope is bf16, so an
// input off this grid would be rounded at upload and the comparison would be
// measuring that rounding instead of the op.
float Bf16Grid(float v) { return vt::BF16ToF32(vt::F32ToBF16(v)); }

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  REQUIRE(a.size() == b.size());
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i)
    m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

Tensor HostTensor(std::vector<float>& v, DType dt,
                  std::initializer_list<int64_t> shape) {
  return Tensor::Contiguous(v.data(), dt, Device{DeviceType::kCPU, 0}, shape);
}

// Copy a TT result back at its OWN element size (a bf16 buffer read as f32
// would take twice its bytes and report the padding as values), then widen.
std::vector<float> ReadBack(Backend& backend, Queue& q, void* mem, int64_t n,
                            DType dt) {
  std::vector<float> out(static_cast<size_t>(n), 0.0f);
  if (dt == DType::kBF16) {
    std::vector<uint16_t> raw(static_cast<size_t>(n), 0);
    backend.Copy(q, raw.data(), mem, raw.size() * sizeof(uint16_t));
    for (size_t i = 0; i < raw.size(); ++i) out[i] = vt::BF16ToF32(raw[i]);
  } else {
    backend.Copy(q, out.data(), mem, out.size() * sizeof(float));
  }
  return out;
}

// The device-arm engagement probe: after a priming device op, read the shadow at
// its OWN width and check it holds the input. The width is the slot's real
// device dtype (DebugSlotStateOf), never an assumption: a committed shadow
// carries its op's destination dtype, and kRelu on an f32 tensor has left an f32
// shadow since its widening (ISSUE-LOCAL-01MA3VX6HBM5DV0ZATE5S6EAD0). If the op
// did not install a device shadow, the readback is the untouched host bytes and
// the case must not pass as if the device arm ran: a missing shadow is read at
// bf16 width, which those f32 bytes do not reproduce.
void RequireDeviceShadow(Backend& backend, Queue& q, const Tensor& t, void* mem,
                         const std::vector<float>& expect) {
  const vt::tenstorrent::DebugSlotState slot =
      vt::tenstorrent::DebugSlotStateOf(t);
  // dev_dtype is int(ttnn::DataType): BFLOAT16 = 0, FLOAT32 = 1.
  const bool f32_shadow = slot.device_current && slot.dev_dtype == 1;
  MESSAGE("device-shadow probe: dev_dtype=" << slot.dev_dtype
          << " device_current=" << (slot.device_current ? "yes" : "no")
          << ", read at " << (f32_shadow ? "f32" : "bf16"));
  const std::vector<float> got =
      ReadBack(backend, q, mem, static_cast<int64_t>(expect.size()),
               f32_shadow ? DType::kF32 : DType::kBF16);
  CHECK(MaxAbsDiff(got, expect) == 0.0f);
}

}  // namespace

// ─── kMulScalar ─────────────────────────────────────────────────────────────
TEST_CASE("kTENSTORRENT kMulScalar matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  // CHECK, not REQUIRE: with the registration removed, the case must go on to
  // the dispatch and report the op's NAME, not stop at a boolean.
  CHECK(vt::OpRegistered(vt::OpId::kMulScalar, DeviceType::kTENSTORRENT));

  constexpr int64_t Rows = 4, D = 40;
  constexpr double Scalar = 0.25;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};

  std::vector<float> host_x(Rows * D);
  for (size_t i = 0; i < host_x.size(); ++i)
    host_x[i] = static_cast<float>(i % 17) * 0.125f - 1.0f;
  std::vector<float> ref(host_x.size(), 0.0f);
  {
    Tensor cx = HostTensor(host_x, DType::kF32, {Rows, D});
    Tensor co = HostTensor(ref, DType::kF32, {Rows, D});
    vt::MulScalar(qcpu, co, cx, Scalar);
  }

  SUBCASE("host path, out of place, f32") {
    std::vector<float> out(host_x.size(), 0.0f);
    void* mem_x = backend.Alloc(host_x.size() * sizeof(float));
    void* mem_o = backend.Alloc(out.size() * sizeof(float));
    backend.Copy(q, mem_x, host_x.data(), host_x.size() * sizeof(float));
    Tensor tx = Tensor::Contiguous(mem_x, DType::kF32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
    Tensor to = Tensor::Contiguous(mem_o, DType::kF32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
    vt::MulScalar(q, to, tx, Scalar);
    backend.Copy(q, out.data(), mem_o, out.size() * sizeof(float));
    backend.Free(mem_x);
    backend.Free(mem_o);
    CHECK(MaxAbsDiff(out, ref) == 0.0f);
  }

  SUBCASE("host path, in place (the production PLE shape)") {
    std::vector<float> out(host_x.size(), 0.0f);
    void* mem_x = backend.Alloc(host_x.size() * sizeof(float));
    backend.Copy(q, mem_x, host_x.data(), host_x.size() * sizeof(float));
    Tensor tx = Tensor::Contiguous(mem_x, DType::kF32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
    vt::MulScalar(q, tx, tx, Scalar);
    backend.Copy(q, out.data(), mem_x, out.size() * sizeof(float));
    backend.Free(mem_x);
    CHECK(MaxAbsDiff(out, ref) == 0.0f);
  }

  SUBCASE("device path, bf16 envelope exact for a power-of-two scalar") {
    std::vector<float> x(host_x.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = Bf16Grid(std::fabs(host_x[i]) + 0.5f);
    std::vector<float> out(x.size(), 0.0f);
    std::vector<float> dev_ref(x.size());
    for (size_t i = 0; i < x.size(); ++i)
      dev_ref[i] = Bf16Grid(x[i] * static_cast<float>(Scalar));

    void* mem_x = backend.Alloc(x.size() * sizeof(float));
    void* mem_o = backend.Alloc(out.size() * sizeof(float));
    backend.Copy(q, mem_x, x.data(), x.size() * sizeof(float));
    Tensor tx = Tensor::Contiguous(mem_x, DType::kF32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
    Tensor to = Tensor::Contiguous(mem_o, DType::kBF16,
                                   Device{DeviceType::kTENSTORRENT, 0}, {Rows, D});
    // kRelu installs a device shadow, f32 because its destination is f32;
    // positive input => it is the identity.
    vt::Relu(q, tx, tx);
    vt::MulScalar(q, to, tx, Scalar);
    out = ReadBack(backend, q, mem_o, Rows * D, DType::kBF16);
    backend.Free(mem_x);
    backend.Free(mem_o);
    CHECK(MaxAbsDiff(out, dev_ref) == 0.0f);
  }
}

// ─── kAttnGateSplit ────────────────────────────────────────────────────────
namespace {

void RunAttnGateSplit(bool device_path, DType q_dtype, DType in_dtype) {
  constexpr int64_t T = 3, Hq = 2, Dh = 32;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};

  std::vector<float> qgate(static_cast<size_t>(T * Hq * 2 * Dh));
  for (size_t i = 0; i < qgate.size(); ++i) {
    const float v = static_cast<float>(i % 23) * 0.0625f - 0.5f;
    qgate[i] = device_path ? Bf16Grid(std::fabs(v) + 0.25f) : v;
  }
  std::vector<float> q_ref(static_cast<size_t>(T * Hq * Dh), 0.0f);
  std::vector<float> g_ref(static_cast<size_t>(T * Hq * Dh), 0.0f);
  {
    // The reference runs at f32 and is narrowed afterwards: a bf16 Tensor over
    // a float vector would write 2-byte elements into 4-byte slots.
    Tensor cin = HostTensor(qgate, in_dtype, {T, Hq * 2 * Dh});
    Tensor cq = HostTensor(q_ref, DType::kF32, {T, Hq, Dh});
    Tensor cg = HostTensor(g_ref, DType::kF32, {T, Hq, Dh});
    vt::AttnGateSplit(qcpu, cq, cg, cin);
  }
  if (q_dtype == DType::kBF16)
    for (float& v : q_ref) v = Bf16Grid(v);

  std::vector<float> q_out(static_cast<size_t>(T * Hq * Dh), 0.0f);
  std::vector<float> g_out(static_cast<size_t>(T * Hq * Dh), 0.0f);
  void* mem_in = backend.Alloc(qgate.size() * sizeof(float));
  void* mem_q = backend.Alloc(q_out.size() * sizeof(float));
  void* mem_g = backend.Alloc(g_out.size() * sizeof(float));
  backend.Copy(q, mem_in, qgate.data(), qgate.size() * sizeof(float));
  Tensor tin = Tensor::Contiguous(mem_in, in_dtype,
                                  Device{DeviceType::kTENSTORRENT, 0},
                                  {T, Hq * 2 * Dh});
  Tensor tq = Tensor::Contiguous(mem_q, q_dtype,
                                 Device{DeviceType::kTENSTORRENT, 0}, {T, Hq, Dh});
  Tensor tg = Tensor::Contiguous(mem_g, DType::kF32,
                                 Device{DeviceType::kTENSTORRENT, 0}, {T, Hq, Dh});
  if (device_path) vt::Relu(q, tin, tin);  // installs a device shadow
  vt::AttnGateSplit(q, tq, tg, tin);
  q_out = ReadBack(backend, q, mem_q, T * Hq * Dh, q_dtype);
  g_out = ReadBack(backend, q, mem_g, T * Hq * Dh, DType::kF32);
  backend.Free(mem_in);
  backend.Free(mem_q);
  backend.Free(mem_g);

  CHECK(MaxAbsDiff(q_out, q_ref) == 0.0f);
  CHECK(MaxAbsDiff(g_out, g_ref) == 0.0f);
}

}  // namespace

TEST_CASE("kTENSTORRENT kAttnGateSplit matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kAttnGateSplit, DeviceType::kTENSTORRENT));

  SUBCASE("host path, bf16 q / f32 gate") {
    RunAttnGateSplit(false, DType::kBF16, DType::kF32);
  }
  SUBCASE("host path, f32 q and qgate") {
    RunAttnGateSplit(false, DType::kF32, DType::kF32);
  }
  SUBCASE("device path, bf16 q / f32 gate") {
    RunAttnGateSplit(true, DType::kBF16, DType::kF32);
  }
}

// ─── kVHeadPermute ────────────────────────────────────────────────────────
namespace {

// K = 2, R = 3: neither the identity (K = 1) nor its own inverse (K == R),
// which is the released 16-vs-48 ratio's class. The defaults are that class;
// the BA production geometry (T = 1 or 36, K = 16, R = 2, W = 1, prefix 0) is
// passed explicitly by its subcases.
void RunVHeadPermute(bool device_path, bool inverse, int64_t prefix,
                     int64_t T = 3, int64_t K = 2, int64_t R = 3,
                     int64_t W = 8) {
  const int64_t N = prefix + K * R * W;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};

  std::vector<float> src(static_cast<size_t>(T * N));
  for (size_t i = 0; i < src.size(); ++i) {
    const float v = static_cast<float>(i % 29) * 0.25f - 2.0f;
    src[i] = device_path ? Bf16Grid(std::fabs(v) + 0.5f) : v;
  }
  std::vector<float> ref(static_cast<size_t>(T * N), 0.0f);
  {
    Tensor cin = HostTensor(src, DType::kF32, {T, N});
    Tensor cout = HostTensor(ref, DType::kF32, {T, N});
    vt::VHeadPermute(qcpu, cout, cin,
                     vt::VHeadPermuteArgs{prefix, K, R, W, inverse});
  }

  std::vector<float> out(static_cast<size_t>(T * N), 0.0f);
  void* mem_in = backend.Alloc(src.size() * sizeof(float));
  void* mem_o = backend.Alloc(out.size() * sizeof(float));
  backend.Copy(q, mem_in, src.data(), src.size() * sizeof(float));
  Tensor tin = Tensor::Contiguous(mem_in, DType::kF32,
                                  Device{DeviceType::kTENSTORRENT, 0}, {T, N});
  Tensor tout = Tensor::Contiguous(mem_o, DType::kF32,
                                   Device{DeviceType::kTENSTORRENT, 0}, {T, N});
  if (device_path) {
    vt::Relu(q, tin, tin);  // installs a device shadow
    // (b) width from the slot: kRelu's f32 destination leaves an f32 shadow.
    // The shadow must hold the input.
    RequireDeviceShadow(backend, q, tin, mem_in, src);
  }
  vt::VHeadPermute(q, tout, tin,
                   vt::VHeadPermuteArgs{prefix, K, R, W, inverse});
  out = ReadBack(backend, q, mem_o, T * N, DType::kF32);
  CHECK(MaxAbsDiff(out, ref) == 0.0f);
  if (device_path) {
    // The fixed cost this case exists to expose: host dispatch per call at
    // the production geometry. Measured over 8 enqueues with the queue
    // already drained, so it is dispatch, not device wait (the [1,32]
    // permutation is dominated by dispatch).
    backend.Synchronize(q);
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < 8; ++rep)
      vt::VHeadPermute(q, tout, tin,
                       vt::VHeadPermuteArgs{prefix, K, R, W, inverse});
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count() / 8.0;
    backend.Synchronize(q);
    MESSAGE("VHeadPermute device path [T=" << T << ", N=" << N
            << "] host dispatch per call: " << ms << " ms");
  }
  backend.Free(mem_in);
  backend.Free(mem_o);
}

}  // namespace

TEST_CASE("kTENSTORRENT kVHeadPermute matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kVHeadPermute, DeviceType::kTENSTORRENT));

  SUBCASE("host path, tiled -> grouped") { RunVHeadPermute(false, false, 0); }
  SUBCASE("host path, grouped -> tiled with a prefix") {
    RunVHeadPermute(false, true, 5);
  }
  SUBCASE("device path, tiled -> grouped") { RunVHeadPermute(true, false, 0); }
  SUBCASE("device path, grouped -> tiled") { RunVHeadPermute(true, true, 0); }
  SUBCASE("device path, grouped -> tiled with a prefix") {
    RunVHeadPermute(true, true, 5);
  }
  // The production BA geometry: [T, 32] with 16 key heads, head width 1 and
  // no prefix. T = 1 is the decode step, T = 36 the prefill step.
  SUBCASE("device path, BA production shape, decode T=1") {
    RunVHeadPermute(true, false, 0, 1, 16, 2, 1);
  }
  SUBCASE("device path, BA production shape, prefill T=36") {
    RunVHeadPermute(true, false, 0, 36, 16, 2, 1);
  }
}
