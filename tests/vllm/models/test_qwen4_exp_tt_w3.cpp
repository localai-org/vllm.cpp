// Qwen4-EXP on Tenstorrent, W3 (BACKEND-TENSTORRENT-QWEN4-EXP): the PLE group
// and the batched dot.
//
//   kBatchedMatmul        qwen4_exp_ple_block.cpp:549
//   kQwen4ExpPleGate      qwen4_exp_ple_block.cpp:560
//   kQwen4ExpPleConv      qwen4_exp_ple_block.cpp:609
//
// Every case calls the PUBLIC vt:: wrapper on both a Tenstorrent queue and a CPU
// queue, so each TT arm is compared with the REGISTERED CPU reference through
// the production dispatch, never with a copy of the reference written here.
//
// Device-path cases prime their input with a device op (kRelu) and then READ THE
// SHADOW BACK before the op under test, the engagement probe W1's review asked
// for. Inputs are bf16-grid values, so the staging rounding is not what the
// comparison measures. The gate and the dot run transcendental/associative
// device reductions, so they are checked within a tight band; the conv's state
// ring is host arithmetic and is checked exactly.
//
// Each case SKIPS (reports, does not fail) when the build has the backend but
// the box has no card, the same contract test_tenstorrent_backend uses.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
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

// A value that bf16 represents exactly: the device staging is bf16, so an input
// off this grid would be rounded at upload and the comparison would measure
// that rounding instead of the op.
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

Tensor DeviceTensor(void* mem, DType dt, std::initializer_list<int64_t> shape) {
  return Tensor::Contiguous(mem, dt, Device{DeviceType::kTENSTORRENT, 0}, shape);
}

}  // namespace

// ─── kBatchedMatmul ────────────────────────────────────────────────────────
namespace {

// The PLE dot: [G,1,K] x [G,K,1] -> [G,1,1]. K is a whole tile so the row sum
// is exact over the logical columns.
void RunBatchedDot(bool device_path) {
  constexpr int64_t G = 8, K = 64;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};

  std::vector<float> a(static_cast<size_t>(G * K));
  std::vector<float> b(static_cast<size_t>(G * K));
  for (size_t i = 0; i < a.size(); ++i) {
    const float v = static_cast<float>(i % 23) * 0.03125f - 0.25f;
    a[i] = device_path ? Bf16Grid(std::fabs(v) + 0.125f) : v;
  }
  for (size_t i = 0; i < b.size(); ++i) {
    const float v = static_cast<float>(i % 17) * 0.0625f - 0.5f;
    b[i] = device_path ? Bf16Grid(std::fabs(v) + 0.25f) : v;
  }

  std::vector<float> ref(static_cast<size_t>(G), 0.0f);
  {
    Tensor ca = HostTensor(a, DType::kF32, {G, 1, K});
    Tensor cb = HostTensor(b, DType::kF32, {G, K, 1});
    Tensor co = HostTensor(ref, DType::kF32, {G, 1, 1});
    vt::BatchedMatmul(qcpu, co, ca, cb);
  }

  void* mem_a = backend.Alloc(a.size() * sizeof(float));
  void* mem_b = backend.Alloc(b.size() * sizeof(float));
  void* mem_o = backend.Alloc(ref.size() * sizeof(float));
  backend.Copy(q, mem_a, a.data(), a.size() * sizeof(float));
  backend.Copy(q, mem_b, b.data(), b.size() * sizeof(float));
  Tensor ta = DeviceTensor(mem_a, DType::kF32, {G, 1, K});
  Tensor tb = DeviceTensor(mem_b, DType::kF32, {G, K, 1});
  Tensor to = DeviceTensor(mem_o, DType::kF32, {G, 1, 1});
  if (device_path) {
    // kRelu is rank-2 only: prime the [G,K] view the arm actually serves.
    Tensor ta2 = DeviceTensor(mem_a, DType::kF32, {G, K});
    Tensor tb2 = DeviceTensor(mem_b, DType::kF32, {G, K});
    vt::Relu(q, ta2, ta2);
    vt::Relu(q, tb2, tb2);
    // (b) width from the slot: kRelu's f32 destination leaves an f32 shadow.
    RequireDeviceShadow(backend, q, ta2, mem_a, a);
  }
  vt::BatchedMatmul(q, to, ta, tb);
  const std::vector<float> got =
      ReadBack(backend, q, mem_o, G, DType::kF32);
  backend.Free(mem_a);
  backend.Free(mem_b);
  backend.Free(mem_o);
  // The device sums a K-long row in f32 with a tree reduction; the host
  // reference adds sequentially in f32. The band is far below any layout defect.
  CHECK(MaxAbsDiff(got, ref) < 1e-4f);
}

// A general bmm shape (M > 1, N > 1) takes the host arm and is bit-exact. No
// device-shadow priming here: the probe's bf16 readback writes the SHADOW's
// dtype into the f32 host master (the W1 finding,
// ISSUE-LOCAL-01M9GJ9HTN0WWRN8X7S07DAGJ2), so a host arm consuming those bytes
// afterwards would compare against corrupted input rather than the op.
void RunBatchedGeneral() {
  constexpr int64_t G = 2, M = 2, K = 64, N = 3;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};

  std::vector<float> a(static_cast<size_t>(G * M * K));
  std::vector<float> b(static_cast<size_t>(G * K * N));
  for (size_t i = 0; i < a.size(); ++i)
    a[i] = Bf16Grid(std::fabs(static_cast<float>(i % 19) * 0.0625f - 0.5f) + 0.25f);
  for (size_t i = 0; i < b.size(); ++i)
    b[i] = Bf16Grid(std::fabs(static_cast<float>(i % 13) * 0.03125f - 0.125f) + 0.125f);

  std::vector<float> ref(static_cast<size_t>(G * M * N), 0.0f);
  {
    Tensor ca = HostTensor(a, DType::kF32, {G, M, K});
    Tensor cb = HostTensor(b, DType::kF32, {G, K, N});
    Tensor co = HostTensor(ref, DType::kF32, {G, M, N});
    vt::BatchedMatmul(qcpu, co, ca, cb);
  }

  void* mem_a = backend.Alloc(a.size() * sizeof(float));
  void* mem_b = backend.Alloc(b.size() * sizeof(float));
  void* mem_o = backend.Alloc(ref.size() * sizeof(float));
  backend.Copy(q, mem_a, a.data(), a.size() * sizeof(float));
  backend.Copy(q, mem_b, b.data(), b.size() * sizeof(float));
  Tensor ta = DeviceTensor(mem_a, DType::kF32, {G, M, K});
  Tensor tb = DeviceTensor(mem_b, DType::kF32, {G, K, N});
  Tensor to = DeviceTensor(mem_o, DType::kF32, {G, M, N});
  vt::BatchedMatmul(q, to, ta, tb);
  const std::vector<float> got =
      ReadBack(backend, q, mem_o, G * M * N, DType::kF32);
  backend.Free(mem_a);
  backend.Free(mem_b);
  backend.Free(mem_o);
  CHECK(MaxAbsDiff(got, ref) == 0.0f);
}

}  // namespace

TEST_CASE("kTENSTORRENT kBatchedMatmul matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kBatchedMatmul, DeviceType::kTENSTORRENT));

  SUBCASE("host path, PLE dot") { RunBatchedDot(false); }
  SUBCASE("device path, PLE dot") { RunBatchedDot(true); }
  SUBCASE("general bmm (host arm)") { RunBatchedGeneral(); }
}

// ─── kQwen4ExpPleGate ──────────────────────────────────────────────────────
namespace {

void RunPleGate(bool device_path, DType out_dtype) {
  constexpr int64_t T = 3, Hc = 4, H = 64;
  const int64_t W = Hc * H;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};
  vt::Qwen4ExpPleGateArgs args;
  args.gate_divisor = 8.0f;  // sqrt(64)
  args.clamp_min = 1e-6f;

  std::vector<float> score(static_cast<size_t>(T * Hc));
  for (size_t i = 0; i < score.size(); ++i) {
    const float v = static_cast<float>(i % 9) * 0.25f - 1.0f;
    // f32 operand: bf16-grid values still keep the comparison about the op.
    score[i] = Bf16Grid(v);
  }
  std::vector<float> value(static_cast<size_t>(T * H));
  for (size_t i = 0; i < value.size(); ++i) {
    const float v = static_cast<float>(i % 11) * 0.0625f - 0.25f;
    value[i] = device_path ? Bf16Grid(std::fabs(v) + 0.125f) : v;
  }

  std::vector<float> ref(static_cast<size_t>(T * W), 0.0f);
  {
    Tensor cs = HostTensor(score, DType::kF32, {T, Hc});
    Tensor cv = HostTensor(value, DType::kF32, {T, H});
    Tensor co = HostTensor(ref, DType::kF32, {T, W});
    vt::Qwen4ExpPleGate(qcpu, co, cs, cv, args);
  }

  void* mem_s = backend.Alloc(score.size() * sizeof(float));
  void* mem_v = backend.Alloc(value.size() * sizeof(float));
  void* mem_o = backend.Alloc(ref.size() * sizeof(float));
  void* mem_z = backend.Alloc(score.size() * sizeof(float));
  backend.Copy(q, mem_s, score.data(), score.size() * sizeof(float));
  backend.Copy(q, mem_v, value.data(), value.size() * sizeof(float));
  std::vector<float> zeros(score.size(), 0.0f);
  backend.Copy(q, mem_z, zeros.data(), zeros.size() * sizeof(float));
  Tensor ts = DeviceTensor(mem_s, DType::kF32, {T, Hc});
  Tensor tv = DeviceTensor(mem_v, DType::kF32, {T, H});
  Tensor to = DeviceTensor(mem_o, out_dtype, {T, W});
  Tensor tz = DeviceTensor(mem_z, DType::kF32, {T, Hc});
  if (device_path) {
    // kRelu would clamp the negative scores the sign branch must see, so the
    // shadow is installed by an exact identity add (x + 0). The add commits an
    // F32 shadow on this f32 slot (the class-A destination widening), so the
    // probe reads at f32; the score values are bf16-grid, so the round trip is
    // identity at either width. The kRelu-primed probes below still read bf16.
    vt::Add(q, ts, ts, tz);
    // (b) width from the slot: the probe reads whatever dtype the priming
    // add commits; the class-A widening on this branch makes it f32.
    RequireDeviceShadow(backend, q, ts, mem_s, score);
  }
  vt::Qwen4ExpPleGate(q, to, ts, tv, args);
  std::vector<float> got = ReadBack(backend, q, mem_o, T * W, out_dtype);
  backend.Free(mem_s);
  backend.Free(mem_v);
  backend.Free(mem_o);
  backend.Free(mem_z);

  if (out_dtype == DType::kBF16)
    for (float& v : ref) v = Bf16Grid(v);
  // sqrt and sigmoid run on the device's SFPU; the band is a value band, not a
  // layout one.
  CHECK(MaxAbsDiff(got, ref) < 2e-3f);
}

}  // namespace

TEST_CASE("kTENSTORRENT kQwen4ExpPleGate matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kQwen4ExpPleGate, DeviceType::kTENSTORRENT));

  SUBCASE("host path, f32 out") { RunPleGate(false, DType::kF32); }
  SUBCASE("device path, f32 out") { RunPleGate(true, DType::kF32); }
  SUBCASE("device path, bf16 out") { RunPleGate(true, DType::kBF16); }
}

// ─── kQwen4ExpPleConv ──────────────────────────────────────────────────────
namespace {

struct ConvGeo {
  int64_t T = 0, C = 0, K = 4, dilation = 3, N = 1;
  std::vector<int32_t> qsl;
  std::vector<int32_t> rows;  // empty: no conv_state_indices
};

void RunPleConv(bool device_path, const ConvGeo& geo) {
  const int64_t S = (geo.K - 1) * geo.dilation;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};
  vt::Qwen4ExpPleConvArgs args;
  args.dilation = geo.dilation;

  std::vector<float> x(static_cast<size_t>(geo.T * geo.C));
  for (size_t i = 0; i < x.size(); ++i) {
    const float v = static_cast<float>(i % 29) * 0.0625f - 1.0f;
    x[i] = device_path ? Bf16Grid(std::fabs(v) + 0.125f) : v;
  }
  std::vector<float> w(static_cast<size_t>(geo.C * geo.K));
  for (size_t i = 0; i < w.size(); ++i)
    w[i] = Bf16Grid(static_cast<float>(i % 7) * 0.125f - 0.375f);
  std::vector<float> state0(static_cast<size_t>(geo.N * geo.C * S));
  for (size_t i = 0; i < state0.size(); ++i)
    state0[i] = Bf16Grid(static_cast<float>(i % 5) * 0.25f - 0.5f);

  std::vector<float> out_ref(static_cast<size_t>(geo.T * geo.C), 0.0f);
  std::vector<float> state_ref = state0;
  std::vector<int32_t> qsl = geo.qsl;
  std::vector<int32_t> rows = geo.rows;
  {
    Tensor cx = HostTensor(x, DType::kF32, {geo.T, geo.C});
    Tensor cw = HostTensor(w, DType::kF32, {geo.C, geo.K});
    Tensor cs = HostTensor(state_ref, DType::kF32, {geo.N, geo.C, S});
    // qsl is i32: build it through an i32 host buffer.
    std::vector<int32_t> qsl_copy = qsl;
    Tensor cqi = Tensor::Contiguous(qsl_copy.data(), DType::kI32,
                                    Device{DeviceType::kCPU, 0},
                                    {static_cast<int64_t>(qsl_copy.size())});
    Tensor co = HostTensor(out_ref, DType::kF32, {geo.T, geo.C});
    if (rows.empty()) {
      vt::Qwen4ExpPleConv(qcpu, co, cx, cw, cs, cqi, nullptr, args);
    } else {
      Tensor ci = Tensor::Contiguous(rows.data(), DType::kI32,
                                     Device{DeviceType::kCPU, 0},
                                     {static_cast<int64_t>(rows.size())});
      vt::Qwen4ExpPleConv(qcpu, co, cx, cw, cs, cqi, &ci, args);
    }
  }

  void* mem_x = backend.Alloc(x.size() * sizeof(float));
  void* mem_w = backend.Alloc(w.size() * sizeof(float));
  void* mem_s = backend.Alloc(state0.size() * sizeof(float));
  void* mem_o = backend.Alloc(out_ref.size() * sizeof(float));
  std::vector<int32_t> qsl_copy = qsl;
  void* mem_q = backend.Alloc(qsl_copy.size() * sizeof(int32_t));
  backend.Copy(q, mem_x, x.data(), x.size() * sizeof(float));
  backend.Copy(q, mem_w, w.data(), w.size() * sizeof(float));
  backend.Copy(q, mem_s, state0.data(), state0.size() * sizeof(float));
  backend.Copy(q, mem_q, qsl_copy.data(), qsl_copy.size() * sizeof(int32_t));
  Tensor tx = DeviceTensor(mem_x, DType::kF32, {geo.T, geo.C});
  Tensor tw = DeviceTensor(mem_w, DType::kF32, {geo.C, geo.K});
  Tensor ts = DeviceTensor(mem_s, DType::kF32, {geo.N, geo.C, S});
  Tensor to = DeviceTensor(mem_o, DType::kF32, {geo.T, geo.C});
  Tensor tq = Tensor::Contiguous(mem_q, DType::kI32,
                                 Device{DeviceType::kTENSTORRENT, 0},
                                 {static_cast<int64_t>(qsl_copy.size())});
  void* mem_i = nullptr;
  Tensor ti;
  if (!rows.empty()) {
    mem_i = backend.Alloc(rows.size() * sizeof(int32_t));
    backend.Copy(q, mem_i, rows.data(), rows.size() * sizeof(int32_t));
    ti = DeviceTensor(mem_i, DType::kI32,
                      {static_cast<int64_t>(rows.size())});
  }
  if (device_path) {
    vt::Relu(q, tx, tx);
    // (b) width from the slot: kRelu's f32 destination leaves an f32 shadow.
    RequireDeviceShadow(backend, q, tx, mem_x, x);
  }
  vt::Qwen4ExpPleConv(q, to, tx, tw, ts, tq, rows.empty() ? nullptr : &ti, args);
  const std::vector<float> out =
      ReadBack(backend, q, mem_o, geo.T * geo.C, DType::kF32);
  const std::vector<float> state =
      ReadBack(backend, q, mem_s, geo.N * geo.C * S, DType::kF32);
  backend.Free(mem_x);
  backend.Free(mem_w);
  backend.Free(mem_s);
  backend.Free(mem_o);
  backend.Free(mem_q);
  if (mem_i != nullptr) backend.Free(mem_i);

  // The MAC runs f32 on the device (the host reference accumulates in double),
  // so out is a tight band. The state ring is host arithmetic on both arms and
  // is exact.
  CHECK(MaxAbsDiff(out, out_ref) < 2e-3f);
  CHECK(MaxAbsDiff(state, state_ref) == 0.0f);
}

}  // namespace

TEST_CASE("kTENSTORRENT kQwen4ExpPleConv matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kQwen4ExpPleConv, DeviceType::kTENSTORRENT));

  ConvGeo one;
  one.T = 6;
  one.C = 64;
  one.N = 1;
  one.qsl = {0, 6};

  // Two sequences sharing one cache: the second reads the state the first
  // advanced, which is the batch contract the host reference implements.
  ConvGeo two;
  two.T = 6;
  two.C = 64;
  two.N = 2;
  two.qsl = {0, 2, 6};
  two.rows = {0, 1};

  SUBCASE("host path, one sequence") { RunPleConv(false, one); }
  SUBCASE("device path, one sequence") { RunPleConv(true, one); }
  SUBCASE("host path, two sequences") { RunPleConv(false, two); }
  SUBCASE("device path, two indexed sequences") { RunPleConv(true, two); }
}
