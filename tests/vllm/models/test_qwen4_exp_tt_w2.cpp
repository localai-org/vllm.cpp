// Qwen4-EXP on Tenstorrent, W2 (BACKEND-TENSTORRENT-QWEN4-EXP): the
// hyper-connection pair and the grouped norm.
//
//   kRmsNormGroup                    qwen4_exp_ple_block.cpp:518
//   kQwen4ExpGatedResidual           qwen4_exp_forward.cpp:630
//   kQwen4ExpGatedResidualWriteBack   qwen4_exp_forward.cpp:681
//
// Every case calls the PUBLIC vt:: wrapper on both a Tenstorrent queue and a CPU
// queue, so the TT arm is compared with the REGISTERED CPU reference through the
// production dispatch, never with a copy of the reference written here.
//
// Device-path cases prime their input with a device op (kRelu) and then READ THE
// SHADOW BACK to prove the op really took its device arm (the W1 review finding:
// kMulScalar/kAttnGateSplit primed without proving the shadow existed, so a host
// arm could have passed the case). Inputs are bf16-grid values, so the staging
// rounding is not what the comparison measures. The grouped norm and the
// write-back compose from exact f32 elementwise ops and are checked EXACTLY; the
// hyper-connection mix runs two ttnn matmuls, whose fp32-accumulated result is
// checked against a small tolerance instead.
//
// Each case SKIPS (reports, does not fail) when the build has the backend but
// the box has no Blackhole card, the same contract test_tenstorrent_backend uses.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "vt/backend.h"
#include "vt/dtype.h"
#include "vt/ops.h"
#include "vt/tensor.h"
#include "vt/tenstorrent/tenstorrent_device.h"  // HcDecodedF32ViewsForTest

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

// ─── kRmsNormGroup ──────────────────────────────────────────────────────────
namespace {

void RunRmsNormGroup(bool device_path, bool gemma, DType out_dtype) {
  // Both extents are whole tiles: the device arm reshapes [T, D] to
  // [T*groups, group_size], which is a metadata view only then.
  constexpr int64_t T = 3, D = 128, G = 64;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};
  const vt::RmsNormGroupArgs args{1e-5f, gemma, G};

  std::vector<float> x(static_cast<size_t>(T * D));
  for (size_t i = 0; i < x.size(); ++i) {
    const float v = static_cast<float>(i % 19) * 0.125f - 1.0f;
    x[i] = device_path ? Bf16Grid(std::fabs(v) + 0.25f) : v;
  }
  std::vector<float> w(static_cast<size_t>(D));
  for (size_t i = 0; i < w.size(); ++i) w[i] = Bf16Grid(static_cast<float>(i % 7) * 0.0625f);

  std::vector<float> ref(static_cast<size_t>(T * D), 0.0f);
  {
    Tensor cx = HostTensor(x, DType::kF32, {T, D});
    Tensor cw = HostTensor(w, DType::kF32, {D});
    Tensor co = HostTensor(ref, DType::kF32, {T, D});
    vt::RmsNormGroup(qcpu, co, cx, cw, args);
  }

  std::vector<float> out(static_cast<size_t>(T * D), 0.0f);
  void* mem_x = backend.Alloc(x.size() * sizeof(float));
  void* mem_w = backend.Alloc(w.size() * sizeof(float));
  void* mem_o = backend.Alloc(out.size() * sizeof(float));
  backend.Copy(q, mem_x, x.data(), x.size() * sizeof(float));
  backend.Copy(q, mem_w, w.data(), w.size() * sizeof(float));
  Tensor tx = DeviceTensor(mem_x, DType::kF32, {T, D});
  Tensor tw = DeviceTensor(mem_w, DType::kF32, {D});
  Tensor to = DeviceTensor(mem_o, out_dtype, {T, D});
  if (device_path) {
    vt::Relu(q, tx, tx);  // installs a device shadow
    // (b) width from the slot: kRelu's f32 destination leaves an f32 shadow.
    RequireDeviceShadow(backend, q, tx, mem_x, x);
  }
  vt::RmsNormGroup(q, to, tx, tw, args);
  out = ReadBack(backend, q, mem_o, T * D, out_dtype);
  backend.Free(mem_x);
  backend.Free(mem_w);
  backend.Free(mem_o);

  if (out_dtype == DType::kBF16)
    for (float& v : ref) v = Bf16Grid(v);
  CHECK(MaxAbsDiff(out, ref) == 0.0f);
}

}  // namespace

TEST_CASE("kTENSTORRENT kRmsNormGroup matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kRmsNormGroup, DeviceType::kTENSTORRENT));

  SUBCASE("host path, gemma") { RunRmsNormGroup(false, true, DType::kF32); }
  SUBCASE("host path, plain") { RunRmsNormGroup(false, false, DType::kF32); }
  SUBCASE("device path, gemma, f32 out") { RunRmsNormGroup(true, true, DType::kF32); }
  SUBCASE("device path, plain, bf16 out") {
    RunRmsNormGroup(true, false, DType::kBF16);
  }
}

// ─── kQwen4ExpGatedResidual ────────────────────────────────────────────────
namespace {

struct HcCase {
  static constexpr int64_t T = 4, Hc = 4, H = 64, R = 32;
  static constexpr int64_t Flat = Hc * H;

  std::vector<float> hyper, gamma, down, up, inject;
  std::vector<float> mixed_ref, inj_ref;

  void Fill(bool device_path) {
    const auto grid = [device_path](float v) {
      return device_path ? Bf16Grid(v) : v;
    };
    hyper.resize(T * Flat);
    for (size_t i = 0; i < hyper.size(); ++i) {
      const float v = static_cast<float>(i % 13) * 0.0625f - 0.375f;
      // The device priming op is kRelu, so the device arm's input is positive.
      hyper[i] = device_path ? Bf16Grid(std::fabs(v) + 0.125f) : v;
    }
    gamma.resize(Flat);
    for (size_t i = 0; i < gamma.size(); ++i)
      gamma[i] = grid(static_cast<float>(i % 5) * 0.03125f - 0.0625f);
    down.resize(R * Flat);
    for (size_t i = 0; i < down.size(); ++i)
      down[i] = grid(static_cast<float>(i % 7) * 0.03125f - 0.09375f);
    up.resize(Flat * R);
    for (size_t i = 0; i < up.size(); ++i)
      up[i] = grid(static_cast<float>(i % 9) * 0.015625f - 0.0625f);
    inject.resize(Hc * Flat);
    for (size_t i = 0; i < inject.size(); ++i)
      inject[i] = grid(static_cast<float>(i % 11) * 0.03125f - 0.15625f);
    mixed_ref.assign(static_cast<size_t>(T * H), 0.0f);
    inj_ref.assign(static_cast<size_t>(T * Hc), 0.0f);
  }

  vt::Qwen4ExpGatedResidualArgs Args() const {
    vt::Qwen4ExpGatedResidualArgs a;
    a.hc_count = Hc;
    a.hidden_size = H;
    a.lowrank = R;
    a.eps = 1e-5f;
    return a;
  }
};

void RunGatedResidual(bool device_path, bool with_inject) {
  HcCase c;
  c.Fill(device_path);
  const vt::Qwen4ExpGatedResidualArgs args = c.Args();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};
  {
    Tensor ch = HostTensor(c.hyper, DType::kF32, {HcCase::T, HcCase::Flat});
    Tensor cg = HostTensor(c.gamma, DType::kF32, {HcCase::Flat});
    Tensor cd = HostTensor(c.down, DType::kF32, {HcCase::R, HcCase::Flat});
    Tensor cu = HostTensor(c.up, DType::kF32, {HcCase::Flat, HcCase::R});
    Tensor cm = HostTensor(c.mixed_ref, DType::kF32, {HcCase::T, HcCase::H});
    Tensor ci = HostTensor(c.inj_ref, DType::kF32, {HcCase::T, HcCase::Hc});
    Tensor cinj = HostTensor(c.inject, DType::kF32, {HcCase::Hc, HcCase::Flat});
    if (with_inject)
      vt::Qwen4ExpGatedResidual(qcpu, cm, &ci, ch, cg, cd, cu, &cinj, args);
    else
      vt::Qwen4ExpGatedResidual(qcpu, cm, nullptr, ch, cg, cd, cu, nullptr, args);
  }

  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  void* mem_h = backend.Alloc(c.hyper.size() * sizeof(float));
  void* mem_g = backend.Alloc(c.gamma.size() * sizeof(float));
  void* mem_d = backend.Alloc(c.down.size() * sizeof(float));
  void* mem_u = backend.Alloc(c.up.size() * sizeof(float));
  void* mem_m = backend.Alloc(c.mixed_ref.size() * sizeof(float));
  void* mem_i = backend.Alloc(c.inj_ref.size() * sizeof(float));
  void* mem_j = backend.Alloc(c.inject.size() * sizeof(float));
  backend.Copy(q, mem_h, c.hyper.data(), c.hyper.size() * sizeof(float));
  backend.Copy(q, mem_g, c.gamma.data(), c.gamma.size() * sizeof(float));
  backend.Copy(q, mem_d, c.down.data(), c.down.size() * sizeof(float));
  backend.Copy(q, mem_u, c.up.data(), c.up.size() * sizeof(float));
  backend.Copy(q, mem_j, c.inject.data(), c.inject.size() * sizeof(float));

  Tensor th = DeviceTensor(mem_h, DType::kF32, {HcCase::T, HcCase::Flat});
  Tensor tg = DeviceTensor(mem_g, DType::kF32, {HcCase::Flat});
  Tensor td = DeviceTensor(mem_d, DType::kF32, {HcCase::R, HcCase::Flat});
  Tensor tu = DeviceTensor(mem_u, DType::kF32, {HcCase::Flat, HcCase::R});
  Tensor tm = DeviceTensor(mem_m, DType::kF32, {HcCase::T, HcCase::H});
  Tensor ti = DeviceTensor(mem_i, DType::kF32, {HcCase::T, HcCase::Hc});
  Tensor tj = DeviceTensor(mem_j, DType::kF32, {HcCase::Hc, HcCase::Flat});

  if (device_path) {
    vt::Relu(q, th, th);  // installs a device shadow
    // (b) width from the slot: kRelu's f32 destination leaves an f32 shadow.
    RequireDeviceShadow(backend, q, th, mem_h, c.hyper);
  }
  if (with_inject)
    vt::Qwen4ExpGatedResidual(q, tm, &ti, th, tg, td, tu, &tj, args);
  else
    vt::Qwen4ExpGatedResidual(q, tm, nullptr, th, tg, td, tu, nullptr, args);

  const std::vector<float> mixed =
      ReadBack(backend, q, mem_m, HcCase::T * HcCase::H, DType::kF32);
  backend.Free(mem_h);
  backend.Free(mem_g);
  backend.Free(mem_d);
  backend.Free(mem_u);
  backend.Free(mem_m);
  backend.Free(mem_j);

  // The matmuls run with fp32 destination accumulation but bf16-staged weights,
  // so this is a tight band, not bit-exactness: a layout or indexing defect is
  // orders of magnitude larger than it.
  CHECK(MaxAbsDiff(mixed, c.mixed_ref) < 2e-3f);
  if (with_inject) {
    const std::vector<float> inj =
        ReadBack(backend, q, mem_i, HcCase::T * HcCase::Hc, DType::kF32);
    CHECK(MaxAbsDiff(inj, c.inj_ref) < 2e-3f);
  }
  backend.Free(mem_i);
}

}  // namespace

TEST_CASE("kTENSTORRENT kQwen4ExpGatedResidual matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kQwen4ExpGatedResidual,
                         DeviceType::kTENSTORRENT));

  SUBCASE("host path, no injection") { RunGatedResidual(false, false); }
  SUBCASE("host path, with injection") { RunGatedResidual(false, true); }
  SUBCASE("device path, no injection") { RunGatedResidual(true, false); }
  SUBCASE("device path, with injection") { RunGatedResidual(true, true); }
}

// ─── kQwen4ExpGatedResidualWriteBack ────────────────────────────────────────
namespace {

void RunWriteBack(bool device_path) {
  constexpr int64_t T = 4, Hc = 4, H = 64, Flat = Hc * H;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};
  vt::Qwen4ExpGatedResidualArgs args;
  args.hc_count = Hc;
  args.hidden_size = H;
  args.lowrank = 8;
  args.eps = 1e-5f;

  std::vector<float> hyper(static_cast<size_t>(T * Flat));
  std::vector<float> block(static_cast<size_t>(T * H));
  std::vector<float> inj(static_cast<size_t>(T * Hc));
  for (size_t i = 0; i < hyper.size(); ++i) {
    const float v = static_cast<float>(i % 17) * 0.0625f - 0.5f;
    hyper[i] = device_path ? Bf16Grid(std::fabs(v) + 0.125f) : v;
  }
  for (size_t i = 0; i < block.size(); ++i) {
    const float v = static_cast<float>(i % 11) * 0.03125f - 0.25f;
    block[i] = device_path ? Bf16Grid(std::fabs(v) + 0.125f) : v;
  }
  for (size_t i = 0; i < inj.size(); ++i) {
    const float v = static_cast<float>(i % 7) * 0.0625f - 0.125f;
    inj[i] = device_path ? Bf16Grid(std::fabs(v) + 0.25f) : v;
  }

  std::vector<float> ref = hyper;
  {
    Tensor ch = HostTensor(ref, DType::kF32, {T, Flat});
    Tensor cb = HostTensor(block, DType::kF32, {T, H});
    Tensor ci = HostTensor(inj, DType::kF32, {T, Hc});
    vt::Qwen4ExpGatedResidualWriteBack(qcpu, ch, cb, ci, args);
  }

  void* mem_h = backend.Alloc(hyper.size() * sizeof(float));
  void* mem_b = backend.Alloc(block.size() * sizeof(float));
  void* mem_i = backend.Alloc(inj.size() * sizeof(float));
  backend.Copy(q, mem_h, hyper.data(), hyper.size() * sizeof(float));
  backend.Copy(q, mem_b, block.data(), block.size() * sizeof(float));
  backend.Copy(q, mem_i, inj.data(), inj.size() * sizeof(float));
  Tensor th = DeviceTensor(mem_h, DType::kF32, {T, Flat});
  Tensor tb = DeviceTensor(mem_b, DType::kF32, {T, H});
  Tensor ti = DeviceTensor(mem_i, DType::kF32, {T, Hc});
  if (device_path) {
    vt::Relu(q, th, th);
    vt::Relu(q, tb, tb);
    vt::Relu(q, ti, ti);
    // (b) width from the slot: kRelu's f32 destination leaves an f32 shadow.
    RequireDeviceShadow(backend, q, th, mem_h, hyper);
  }
  // IN PLACE: `hyper` is both the read and the written stream, the production
  // shape at qwen4_exp_forward.cpp:681.
  vt::Qwen4ExpGatedResidualWriteBack(q, th, tb, ti, args);
  const std::vector<float> out = ReadBack(backend, q, mem_h, T * Flat, DType::kF32);
  backend.Free(mem_h);
  backend.Free(mem_b);
  backend.Free(mem_i);
  CHECK(MaxAbsDiff(out, ref) == 0.0f);
}

}  // namespace

TEST_CASE("kTENSTORRENT kQwen4ExpGatedResidualWriteBack matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kQwen4ExpGatedResidualWriteBack,
                         DeviceType::kTENSTORRENT));

  SUBCASE("host path") { RunWriteBack(false); }
  SUBCASE("device path, in place") { RunWriteBack(true); }
}

// ─── kQwen4ExpGatedResidual, BLOCK-ENCODED mix weights ──────────────────────
// The W6 arm: a block-encoded mix weight is decoded on device through the
// existing keep-quant chain and consumed by the same float matmul. The weights
// are EXACT Q8_0 (a f16-exact power-of-two scale times an integer code), so the
// logical f32 values are known bit-for-bit and the only difference between the
// arms is accumulation order, not quantization error. Same shape as the CPU
// case in test_qwen4_exp_hc_device.cpp, on a TT queue.
namespace {

struct Lcg {
  uint32_t s;
  uint32_t Next() {
    s = s * 1664525u + 1013904223u;
    return s;
  }
  int Code() { return static_cast<int>(Next() % 255u) - 127; }
};

struct ExactQ8_0 {
  std::vector<float> f32;
  std::vector<uint8_t> blocks;
};

ExactQ8_0 MakeExactQ8_0(int64_t n, int64_t k, uint32_t seed) {
  REQUIRE(k % 32 == 0);
  static const float kScales[4] = {1.0f / 256.0f, 1.0f / 512.0f, 1.0f / 1024.0f,
                                   1.0f / 2048.0f};
  const int64_t nblocks = n * (k / 32);
  ExactQ8_0 out;
  out.f32.resize(static_cast<size_t>(n * k));
  out.blocks.assign(static_cast<size_t>(nblocks) * 34, 0);
  Lcg rng{seed};
  for (int64_t b = 0; b < nblocks; ++b) {
    const float d = kScales[b % 4];
    const uint16_t half = vt::F32ToF16(d);
    REQUIRE(vt::F16ToF32(half) == d);
    std::memcpy(out.blocks.data() + static_cast<size_t>(b) * 34, &half, 2);
    for (int64_t i = 0; i < 32; ++i) {
      const int code = rng.Code();
      out.blocks[static_cast<size_t>(b) * 34 + 2 + static_cast<size_t>(i)] =
          static_cast<uint8_t>(static_cast<int8_t>(code));
      out.f32[static_cast<size_t>(b * 32 + i)] = d * static_cast<float>(code);
    }
  }
  return out;
}

}  // namespace

TEST_CASE("kTENSTORRENT kQwen4ExpGatedResidual runs Q8_0 mix weights") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kQwen4ExpGatedResidual,
                         DeviceType::kTENSTORRENT));
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};

  // T = 32 so every matmul is at least one whole tile: the HC device arm's
  // ttnn matmuls have no sub-tile M arm (the full-forward finding).
  constexpr int64_t H = 32, HC = 2, R = 32, T = 32;
  constexpr int64_t kFlat = HC * H;  // 64
  constexpr float kEps = 1e-6f;

  ExactQ8_0 down = MakeExactQ8_0(R, kFlat, 0x1234u);
  ExactQ8_0 up = MakeExactQ8_0(kFlat, R, 0x5678u);
  ExactQ8_0 inject = MakeExactQ8_0(HC, kFlat, 0x9abcu);

  std::vector<float> hyper(static_cast<size_t>(T * kFlat));
  std::vector<float> gamma(static_cast<size_t>(kFlat));
  {
    Lcg rng{0xdeadbeefu};
    // Non-negative: the device priming op below is kRelu, so the TT arm
    // reads exactly the values the CPU arm does.
    for (auto& v : hyper)
      v = std::fabs(1.7f * (static_cast<float>(rng.Next() % 2001u) / 1000.0f - 1.0f));
    for (auto& v : gamma)
      v = 0.25f * (static_cast<float>(rng.Next() % 2001u) / 1000.0f - 1.0f);
  }

  vt::Qwen4ExpGatedResidualArgs args;
  args.hc_count = HC;
  args.hidden_size = H;
  args.lowrank = R;
  args.eps = kEps;

  std::vector<float> cpu_mixed(static_cast<size_t>(T * H), 0.0f);
  std::vector<float> cpu_inj(static_cast<size_t>(T * HC), 0.0f);
  {
    Tensor t_hyper = HostTensor(hyper, DType::kF32, {T, kFlat});
    Tensor t_g = HostTensor(gamma, DType::kF32, {kFlat});
    Tensor t_down = HostTensor(down.f32, DType::kQ8_0, {R, kFlat});
    Tensor t_up = HostTensor(up.f32, DType::kQ8_0, {kFlat, R});
    Tensor t_inject = HostTensor(inject.f32, DType::kQ8_0, {HC, kFlat});
    Tensor t_mixed = HostTensor(cpu_mixed, DType::kF32, {T, H});
    Tensor t_inj = HostTensor(cpu_inj, DType::kF32, {T, HC});
    // The CPU arm reads the PACKED bytes through the same Q8_0 tensors.
    std::vector<uint8_t> qd(down.blocks), qu(up.blocks), qb(inject.blocks);
    t_down.data = qd.data();
    t_up.data = qu.data();
    t_inject.data = qb.data();
    vt::Qwen4ExpGatedResidual(qcpu, t_mixed, &t_inj, t_hyper, t_g, t_down, t_up,
                              &t_inject, args);
  }

  std::vector<float> tt_mixed(static_cast<size_t>(T * H), 0.0f);
  std::vector<float> tt_inj(static_cast<size_t>(T * HC), 0.0f);
  {
    auto alloc_copy = [&](const void* src, size_t bytes) {
      void* mem = backend.Alloc(bytes);
      backend.Copy(q, mem, src, bytes);
      return mem;
    };
    void* m_hyper = alloc_copy(hyper.data(), hyper.size() * sizeof(float));
    void* m_g = alloc_copy(gamma.data(), gamma.size() * sizeof(float));
    void* m_down = alloc_copy(down.blocks.data(), down.blocks.size());
    void* m_up = alloc_copy(up.blocks.data(), up.blocks.size());
    void* m_inject = alloc_copy(inject.blocks.data(), inject.blocks.size());
    void* m_mixed = backend.Alloc(tt_mixed.size() * sizeof(float));
    void* m_inj = backend.Alloc(tt_inj.size() * sizeof(float));
    Tensor t_hyper = DeviceTensor(m_hyper, DType::kF32, {T, kFlat});
    Tensor t_g = DeviceTensor(m_g, DType::kF32, {kFlat});
    Tensor t_down = DeviceTensor(m_down, DType::kQ8_0, {R, kFlat});
    Tensor t_up = DeviceTensor(m_up, DType::kQ8_0, {kFlat, R});
    Tensor t_inject = DeviceTensor(m_inject, DType::kQ8_0, {HC, kFlat});
    Tensor t_mixed = DeviceTensor(m_mixed, DType::kF32, {T, H});
    Tensor t_inj = DeviceTensor(m_inj, DType::kF32, {T, HC});
    // DECODE-ONCE: the three block-encoded mix matrices are decoded on the
    // first call and kept, so a second call re-decodes nothing. The count is
    // the positive signal -- a reverted cache reads the SAME logits and would
    // leave this green, so it is the entry count, not the output, that is
    // asserted.
    // Install a device shadow on the hyper-connection stream, or the kernel
    // takes its host arm (DeviceShadowExact is false) and this case would
    // compare the CPU reference against itself -- which it did, green, before
    // the twin probe below made the difference visible. kRelu is the priming
    // op the f32 case above uses, and the values are non-negative, so it is
    // the identity on them.
    vt::Relu(q, t_hyper, t_hyper);
    const int64_t twins_before = vt::tenstorrent::HcDecodedF32ViewsForTest();
    vt::Qwen4ExpGatedResidual(q, t_mixed, &t_inj, t_hyper, t_g, t_down, t_up,
                              &t_inject, args);
    CHECK(vt::tenstorrent::HcDecodedF32ViewsForTest() == twins_before + 3);
    vt::Qwen4ExpGatedResidual(q, t_mixed, &t_inj, t_hyper, t_g, t_down, t_up,
                              &t_inject, args);
    CHECK(vt::tenstorrent::HcDecodedF32ViewsForTest() == twins_before + 3);
    tt_mixed = ReadBack(backend, q, m_mixed, T * H, DType::kF32);
    tt_inj = ReadBack(backend, q, m_inj, T * HC, DType::kF32);
    backend.Free(m_hyper);
    backend.Free(m_g);
    backend.Free(m_down);
    backend.Free(m_up);
    backend.Free(m_inject);
    backend.Free(m_mixed);
    backend.Free(m_inj);
  }

  // The decode itself is exact, but the DEVICE arm's operands travel through
  // the backend's BF16 staging buffer (`EnsureDevice2D`: "staging buffer
  // (BFLOAT16/TILE)"), so the f32 hyper-connection stream and the f32 matmul
  // tiles are rounded to bf16 before the MACs, while the CPU reference reads
  // the f32 values. bf16's unit roundoff is 2^-9 = 1.95e-3, so the measured
  // device-vs-CPU separation (see the MESSAGE) is the input-rounding floor and
  // not an accumulation-order wedge; a layout or indexing defect is orders of
  // magnitude larger. The band is a relative 1e-2 for that reason, and it is
  // NOT a token-level tolerance: the full forward keeps its own W6 band.
  float scale = 0.0f;
  for (float v : cpu_mixed) scale = std::max(scale, std::fabs(v));
  for (float v : cpu_inj) scale = std::max(scale, std::fabs(v));
  MESSAGE("HC Q8_0 TT vs CPU: mixed max|d| = " << MaxAbsDiff(tt_mixed, cpu_mixed)
          << ", injection max|d| = " << MaxAbsDiff(tt_inj, cpu_inj)
          << ", scale = " << scale);
  CHECK(MaxAbsDiff(tt_mixed, cpu_mixed) <= 1e-2f * std::max(1.0f, scale));
  CHECK(MaxAbsDiff(tt_inj, cpu_inj) <= 1e-2f * std::max(1.0f, scale));
}
