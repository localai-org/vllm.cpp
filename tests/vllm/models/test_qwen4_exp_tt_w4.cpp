// Qwen4-EXP on Tenstorrent, W4 (BACKEND-TENSTORRENT-QWEN4-EXP): the QSA group,
// as far as composition allows.
//
//   kQwen4ExpQsaCompress        qwen4_exp_qsa_block.cpp:306
//   kDsaIndexerLogits           qwen4_exp_qsa_block.cpp:391
//   kDsaTopkSelect              qwen4_exp_qsa_block.cpp:403
//   kQwen4ExpQsaGatherAttention qwen4_exp_qsa_block.cpp:484  -- NOT landed
//
// Every case calls the PUBLIC vt:: wrapper on both a Tenstorrent queue and a
// CPU queue, so each TT arm is compared with the REGISTERED CPU reference
// through the production dispatch, never with a copy of the reference written
// here.
//
// Device-path cases prime their input with a device op (an exact identity add,
// which keeps the sign of every value) and READ THE SHADOW BACK before the op
// under test, the engagement probe W1's review asked for. Inputs are bf16-grid
// values, so the staging rounding is not what the comparison measures. The
// host arms are bit-exact; the device arms run f32 device reductions and are
// checked within a tight band. The top-k selection is host-staged at this pin
// (see the kernel's note), so it is exact.
//
// The gather consumer is deliberately absent: no primitive at this pin
// expresses it, and the spec's W4 Outcome records that NEEDS_DECISION.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "vt/backend.h"
#include "vt/dtype.h"
#include "vt/ops.h"
#include "vt/tensor.h"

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

Tensor HostI32(std::vector<int32_t>& v, std::initializer_list<int64_t> shape) {
  return Tensor::Contiguous(v.data(), DType::kI32, Device{DeviceType::kCPU, 0},
                            shape);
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

std::vector<int32_t> ReadBackI32(Backend& backend, Queue& q, void* mem,
                                int64_t n) {
  std::vector<int32_t> out(static_cast<size_t>(n), 0);
  backend.Copy(q, out.data(), mem, out.size() * sizeof(int32_t));
  return out;
}

// The device-arm engagement probe: after a priming device op, read the shadow
// at its own width and check it holds the input. If the op did not install a
// device shadow, the readback is the untouched host bytes and the case must not
// pass as if the device arm ran.
void RequireDeviceShadow(Backend& backend, Queue& q, void* mem,
                         const std::vector<float>& expect, DType shadow_dt) {
  const std::vector<float> got =
      ReadBack(backend, q, mem, static_cast<int64_t>(expect.size()), shadow_dt);
  CHECK(MaxAbsDiff(got, expect) == 0.0f);
}

Tensor DeviceTensor(void* mem, DType dt, std::initializer_list<int64_t> shape) {
  return Tensor::Contiguous(mem, dt, Device{DeviceType::kTENSTORRENT, 0}, shape);
}

// Prime a rank-2 TT buffer with an exact identity add (x + 0), which installs a
// device shadow without changing any value's sign.
void PrimeIdentity(Queue& q, Tensor& t, Tensor& zero) {
  vt::Add(q, t, t, zero);
}

}  // namespace

// ─── kQwen4ExpQsaCompress ──────────────────────────────────────────────────
namespace {

struct CompressGeo {
  int64_t CR = 4, D = 128, num_keys = 8, rot = 64;
  bool round = false;
  DType out_dt = DType::kF32;
};

void RunCompress(bool device_path, const CompressGeo& geo) {
  const int64_t nb = geo.num_keys / geo.CR;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};
  vt::Qwen4ExpQsaCompressArgs args;
  args.compress_ratio = geo.CR;
  args.rotary_dim = geo.rot;
  args.eps = 1e-6f;
  args.round_intermediates_to_bf16 = geo.round;

  std::vector<float> raw(static_cast<size_t>(geo.num_keys * geo.D));
  for (size_t i = 0; i < raw.size(); ++i) {
    const float v = static_cast<float>(i % 23) * 0.0625f - 0.75f;
    raw[i] = device_path ? Bf16Grid(v) : v;
  }
  std::vector<float> w(static_cast<size_t>(geo.D));
  for (size_t i = 0; i < w.size(); ++i)
    w[i] = Bf16Grid(static_cast<float>(i % 7) * 0.125f - 0.25f);
  std::vector<float> cos(static_cast<size_t>(geo.num_keys * geo.rot));
  std::vector<float> sin(static_cast<size_t>(geo.num_keys * geo.rot));
  for (size_t i = 0; i < cos.size(); ++i) {
    cos[i] = std::cos(0.017f * static_cast<float>(i));
    sin[i] = std::sin(0.017f * static_cast<float>(i));
  }

  std::vector<float> ref(static_cast<size_t>(nb * geo.D), 0.0f);
  {
    Tensor cr = HostTensor(raw, DType::kF32, {geo.num_keys, geo.D});
    Tensor cw = HostTensor(w, DType::kF32, {geo.D});
    Tensor cc = HostTensor(cos, DType::kF32, {geo.num_keys, geo.rot});
    Tensor cs = HostTensor(sin, DType::kF32, {geo.num_keys, geo.rot});
    Tensor co = HostTensor(ref, DType::kF32, {nb, geo.D});
    vt::Qwen4ExpQsaCompress(qcpu, co, cr, cw, cc, cs, args);
  }

  void* mem_r = backend.Alloc(raw.size() * sizeof(float));
  void* mem_w = backend.Alloc(w.size() * sizeof(float));
  void* mem_c = backend.Alloc(cos.size() * sizeof(float));
  void* mem_s = backend.Alloc(sin.size() * sizeof(float));
  void* mem_o = backend.Alloc(ref.size() * sizeof(float));
  void* mem_z = backend.Alloc(raw.size() * sizeof(float));
  backend.Copy(q, mem_r, raw.data(), raw.size() * sizeof(float));
  backend.Copy(q, mem_w, w.data(), w.size() * sizeof(float));
  backend.Copy(q, mem_c, cos.data(), cos.size() * sizeof(float));
  backend.Copy(q, mem_s, sin.data(), sin.size() * sizeof(float));
  std::vector<float> zeros(raw.size(), 0.0f);
  backend.Copy(q, mem_z, zeros.data(), zeros.size() * sizeof(float));

  Tensor tr = DeviceTensor(mem_r, DType::kF32, {geo.num_keys, geo.D});
  Tensor tw = DeviceTensor(mem_w, DType::kF32, {geo.D});
  Tensor tc = DeviceTensor(mem_c, DType::kF32, {geo.num_keys, geo.rot});
  Tensor ts = DeviceTensor(mem_s, DType::kF32, {geo.num_keys, geo.rot});
  Tensor to = DeviceTensor(mem_o, geo.out_dt, {nb, geo.D});
  Tensor tz = DeviceTensor(mem_z, DType::kF32, {geo.num_keys, geo.D});
  if (device_path) {
    PrimeIdentity(q, tr, tz);
    RequireDeviceShadow(backend, q, mem_r, raw, DType::kBF16);
  }
  vt::Qwen4ExpQsaCompress(q, to, tr, tw, tc, ts, args);
  const std::vector<float> got = ReadBack(backend, q, mem_o, nb * geo.D, geo.out_dt);
  backend.Free(mem_r);
  backend.Free(mem_w);
  backend.Free(mem_c);
  backend.Free(mem_s);
  backend.Free(mem_o);
  backend.Free(mem_z);

  if (geo.out_dt == DType::kBF16)
    for (float& v : ref) v = Bf16Grid(v);
  // Measured bit-exact on the device: the pool accumulates the taps in the
  // reference's order, the norm chain is the accurate f32 SFPU path, and the
  // rope tables are staged FLOAT32 (staging them through UploadRows, which is
  // BF16, moved a result by 0.6%). The bf16 flag's round trips reproduce the
  // reference's own rounding points, so they are exact too.
  CHECK(MaxAbsDiff(got, ref) == 0.0f);
}

}  // namespace

TEST_CASE("kTENSTORRENT kQwen4ExpQsaCompress matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kQwen4ExpQsaCompress, DeviceType::kTENSTORRENT));

  SUBCASE("host path, f32 out") { RunCompress(false, CompressGeo{}); }
  SUBCASE("device path, f32 out") { RunCompress(true, CompressGeo{}); }
  SUBCASE("device path, bf16 out") {
    CompressGeo g;
    g.out_dt = DType::kBF16;
    RunCompress(true, g);
  }
  SUBCASE("device path, bf16 intermediate rounding") {
    CompressGeo g;
    g.round = true;
    RunCompress(true, g);
  }
  SUBCASE("device path, RoPE on a leading span") {
    CompressGeo g;
    g.rot = 64;  // D is 128: the NoPE tail is concatenated back untouched
    RunCompress(true, g);
  }
  SUBCASE("host arm, rotary half off a tile boundary") {
    // rot 32 => half 16, which this pin cannot serve as an exact last-dim
    // window: the arm falls back to the registered CPU reference.
    CompressGeo g;
    g.rot = 32;
    RunCompress(false, g);
  }
}

// ─── kDsaIndexerLogits ─────────────────────────────────────────────────────
namespace {

struct LogitsGeo {
  int64_t T = 2, H = 4, D = 128, S = 6;
  bool use_q_scale = false;
};

void RunIndexerLogits(bool device_path, const LogitsGeo& geo) {
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};
  vt::DsaIndexerLogitsArgs args;
  args.softmax_scale = 1.0f / std::sqrt(static_cast<float>(geo.D));
  args.n_head_scale = 1.0f;

  std::vector<float> qv(static_cast<size_t>(geo.T * geo.H * geo.D));
  for (size_t i = 0; i < qv.size(); ++i) {
    const float v = static_cast<float>(i % 19) * 0.03125f - 0.25f;
    qv[i] = device_path ? Bf16Grid(v) : v;
  }
  std::vector<float> kv(static_cast<size_t>(geo.S * geo.D));
  for (size_t i = 0; i < kv.size(); ++i) {
    const float v = static_cast<float>(i % 13) * 0.0625f - 0.375f;
    kv[i] = device_path ? Bf16Grid(v) : v;
  }
  std::vector<float> wv(static_cast<size_t>(geo.T * geo.H));
  for (size_t i = 0; i < wv.size(); ++i)
    wv[i] = Bf16Grid(0.25f + 0.125f * static_cast<float>(i % 5));
  std::vector<float> qsv(static_cast<size_t>(geo.T * geo.H), 1.0f);
  if (geo.use_q_scale)
    for (size_t i = 0; i < qsv.size(); ++i) qsv[i] = 0.5f + 0.25f * static_cast<float>(i % 3);
  std::vector<int32_t> ws{0, 2};
  std::vector<int32_t> we{static_cast<int32_t>(geo.S), 5};

  std::vector<float> ref(static_cast<size_t>(geo.T * geo.S), 0.0f);
  {
    Tensor cq = HostTensor(qv, DType::kF32, {geo.T, geo.H, geo.D});
    Tensor ck = HostTensor(kv, DType::kF32, {geo.S, geo.D});
    Tensor cw = HostTensor(wv, DType::kF32, {geo.T, geo.H});
    Tensor cws = HostI32(ws, {geo.T});
    Tensor cwe = HostI32(we, {geo.T});
    Tensor cl = HostTensor(ref, DType::kF32, {geo.T, geo.S});
    Tensor cqs = HostTensor(qsv, DType::kF32, {geo.T, geo.H});
    args.q_scale = geo.use_q_scale ? &cqs : nullptr;
    vt::DsaIndexerLogits(qcpu, cl, cq, ck, cw, cws, cwe, args);
  }

  void* mem_q = backend.Alloc(qv.size() * sizeof(float));
  void* mem_k = backend.Alloc(kv.size() * sizeof(float));
  void* mem_w = backend.Alloc(wv.size() * sizeof(float));
  void* mem_qs = backend.Alloc(qsv.size() * sizeof(float));
  void* mem_ws = backend.Alloc(ws.size() * sizeof(int32_t));
  void* mem_we = backend.Alloc(we.size() * sizeof(int32_t));
  void* mem_o = backend.Alloc(ref.size() * sizeof(float));
  void* mem_z = backend.Alloc(qv.size() * sizeof(float));
  void* mem_zk = backend.Alloc(kv.size() * sizeof(float));
  backend.Copy(q, mem_q, qv.data(), qv.size() * sizeof(float));
  backend.Copy(q, mem_k, kv.data(), kv.size() * sizeof(float));
  backend.Copy(q, mem_w, wv.data(), wv.size() * sizeof(float));
  backend.Copy(q, mem_qs, qsv.data(), qsv.size() * sizeof(float));
  backend.Copy(q, mem_ws, ws.data(), ws.size() * sizeof(int32_t));
  backend.Copy(q, mem_we, we.data(), we.size() * sizeof(int32_t));
  std::vector<float> zeros(qv.size(), 0.0f);
  backend.Copy(q, mem_z, zeros.data(), zeros.size() * sizeof(float));
  std::vector<float> zeros_k(kv.size(), 0.0f);
  backend.Copy(q, mem_zk, zeros_k.data(), zeros_k.size() * sizeof(float));

  Tensor tq = DeviceTensor(mem_q, DType::kF32, {geo.T, geo.H, geo.D});
  Tensor tk = DeviceTensor(mem_k, DType::kF32, {geo.S, geo.D});
  Tensor tw = DeviceTensor(mem_w, DType::kF32, {geo.T, geo.H});
  Tensor tqs = DeviceTensor(mem_qs, DType::kF32, {geo.T, geo.H});
  Tensor tws = DeviceTensor(mem_ws, DType::kI32, {geo.T});
  Tensor twe = DeviceTensor(mem_we, DType::kI32, {geo.T});
  Tensor to = DeviceTensor(mem_o, DType::kF32, {geo.T, geo.S});
  Tensor tz = DeviceTensor(mem_z, DType::kF32, {geo.T * geo.H, geo.D});
  if (device_path) {
    // kRelu is rank-2 only: prime the [T*H, D] view the arm actually serves.
    Tensor tq2 = DeviceTensor(mem_q, DType::kF32, {geo.T * geo.H, geo.D});
    PrimeIdentity(q, tq2, tz);
    RequireDeviceShadow(backend, q, mem_q, qv, DType::kBF16);
    Tensor tk2 = DeviceTensor(mem_k, DType::kF32, {geo.S, geo.D});
    Tensor tzk = DeviceTensor(mem_zk, DType::kF32, {geo.S, geo.D});
    PrimeIdentity(q, tk2, tzk);
    RequireDeviceShadow(backend, q, mem_k, kv, DType::kBF16);
  }
  args.q_scale = geo.use_q_scale ? &tqs : nullptr;
  vt::DsaIndexerLogits(q, to, tq, tk, tw, tws, twe, args);
  const std::vector<float> got =
      ReadBack(backend, q, mem_o, geo.T * geo.S, DType::kF32);
  backend.Free(mem_q);
  backend.Free(mem_k);
  backend.Free(mem_w);
  backend.Free(mem_qs);
  backend.Free(mem_ws);
  backend.Free(mem_we);
  backend.Free(mem_o);
  backend.Free(mem_z);
  backend.Free(mem_zk);

  // Outside its window a row is exactly -inf, as the reference pre-fills it.
  for (int64_t t = 0; t < geo.T; ++t) {
    for (int64_t s = 0; s < geo.S; ++s) {
      const bool in = s >= std::max<int64_t>(0, ws[t]) &&
                      s < std::min<int64_t>(geo.S, we[t]);
      const float v = got[static_cast<size_t>(t * geo.S + s)];
      if (in) {
        CHECK(std::isfinite(v));
      } else {
        CHECK(v == -std::numeric_limits<float>::infinity());
      }
    }
  }
  CHECK(MaxAbsDiff(got, ref) < 1e-3f);
}

}  // namespace

TEST_CASE("kTENSTORRENT kDsaIndexerLogits matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kDsaIndexerLogits, DeviceType::kTENSTORRENT));

  SUBCASE("host path") { RunIndexerLogits(false, LogitsGeo{}); }
  SUBCASE("device path") { RunIndexerLogits(true, LogitsGeo{}); }
  SUBCASE("device path, q_scale") {
    LogitsGeo g;
    g.use_q_scale = true;
    RunIndexerLogits(true, g);
  }
}

// ─── kDsaTopkSelect ───────────────────────────────────────────────────────
namespace {

void RunTopk(bool device_path) {
  constexpr int64_t T = 3, S = 8, K = 3, D = 32;
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};

  // Exact ties are ordinary (the ReLU makes 0.0 a value): row 0 ties at 0.0
  // below the cutoff, row 2 is all-zero so every slot is a tie and the
  // ties-to-lower-index rule decides the whole selection.
  std::vector<float> lg{1.0f, 0.0f, 0.0f, 2.0f, 0.0f, -1.0f, 3.0f, 0.0f,
                        0.5f, 0.0f, 2.0f, 0.0f, -2.0f, 1.5f, 0.0f, 0.0f,
                        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<int32_t> ws{0, 1, 0};
  std::vector<int32_t> we{8, 4, 8};

  std::vector<int32_t> ref_ids(static_cast<size_t>(T * K), 0);
  std::vector<int32_t> ref_cnt(static_cast<size_t>(T), 0);

  Tensor tl;
  void* mem_l = backend.Alloc(lg.size() * sizeof(float));
  void* mem_ws = backend.Alloc(ws.size() * sizeof(int32_t));
  void* mem_we = backend.Alloc(we.size() * sizeof(int32_t));
  void* mem_i = backend.Alloc(ref_ids.size() * sizeof(int32_t));
  void* mem_c = backend.Alloc(ref_cnt.size() * sizeof(int32_t));
  backend.Copy(q, mem_ws, ws.data(), ws.size() * sizeof(int32_t));
  backend.Copy(q, mem_we, we.data(), we.size() * sizeof(int32_t));
  Tensor tws = DeviceTensor(mem_ws, DType::kI32, {T});
  Tensor twe = DeviceTensor(mem_we, DType::kI32, {T});
  Tensor ti = DeviceTensor(mem_i, DType::kI32, {T, K});
  Tensor tc = DeviceTensor(mem_c, DType::kI32, {T});

  // The logits the CPU reference selects from: the given ones on the host
  // path, and on the device path what the landed kDsaIndexerLogits arm
  // actually produced (read back from its f32 shadow). That is the production
  // chain -- indexer logits, then selection -- and it avoids the known
  // bf16-shadow readback defect (ISSUE-LOCAL-01M9GJ9HTN0WWRN8X7S07DAGJ2),
  // which a bf16-staged input would trip.
  std::vector<float> sel_logits = lg;
  if (device_path) {
    std::vector<float> qv(static_cast<size_t>(T * D), 0.0f);
    for (int64_t t = 0; t < T; ++t) qv[static_cast<size_t>(t * D + t)] = 1.0f;
    std::vector<float> kv(static_cast<size_t>(S * D), 0.0f);
    for (int64_t s = 0; s < S; ++s)
      for (int64_t t = 0; t < T; ++t)
        kv[static_cast<size_t>(s * D + t)] = lg[static_cast<size_t>(t * S + s)];
    std::vector<float> wv(static_cast<size_t>(T), 1.0f);
    void* mem_q = backend.Alloc(qv.size() * sizeof(float));
    void* mem_k = backend.Alloc(kv.size() * sizeof(float));
    void* mem_w = backend.Alloc(wv.size() * sizeof(float));
    backend.Copy(q, mem_q, qv.data(), qv.size() * sizeof(float));
    backend.Copy(q, mem_k, kv.data(), kv.size() * sizeof(float));
    backend.Copy(q, mem_w, wv.data(), wv.size() * sizeof(float));
    backend.Copy(q, mem_l, lg.data(), lg.size() * sizeof(float));
    Tensor tq = DeviceTensor(mem_q, DType::kF32, {T, 1, D});
    Tensor tk = DeviceTensor(mem_k, DType::kF32, {S, D});
    Tensor tw = DeviceTensor(mem_w, DType::kF32, {T, 1});
    Tensor to = DeviceTensor(mem_l, DType::kF32, {T, S});
    vt::DsaIndexerLogitsArgs largs;
    largs.softmax_scale = 1.0f;
    largs.n_head_scale = 1.0f;
    vt::DsaIndexerLogits(q, to, tq, tk, tw, tws, twe, largs);
    // The device wrote mem_l; read it back for the reference (a local vector,
    // never the host master).
    sel_logits = ReadBack(backend, q, mem_l, T * S, DType::kF32);
    backend.Free(mem_q);
    backend.Free(mem_k);
    backend.Free(mem_w);
  } else {
    backend.Copy(q, mem_l, lg.data(), lg.size() * sizeof(float));
  }
  {
    Tensor cl = HostTensor(sel_logits, DType::kF32, {T, S});
    Tensor cws = HostI32(ws, {T});
    Tensor cwe = HostI32(we, {T});
    Tensor ci = HostI32(ref_ids, {T, K});
    Tensor cc = HostI32(ref_cnt, {T});
    vt::DsaTopkSelect(qcpu, ci, cc, cl, cws, cwe);
  }
  tl = DeviceTensor(mem_l, DType::kF32, {T, S});
  vt::DsaTopkSelect(q, ti, tc, tl, tws, twe);
  const std::vector<int32_t> ids = ReadBackI32(backend, q, mem_i, T * K);
  const std::vector<int32_t> cnt = ReadBackI32(backend, q, mem_c, T);
  backend.Free(mem_l);
  backend.Free(mem_ws);
  backend.Free(mem_we);
  backend.Free(mem_i);
  backend.Free(mem_c);

  CHECK(ids == ref_ids);
  CHECK(cnt == ref_cnt);
  // The emission is ascending, which is what makes a full selection reduce in
  // the dense order.
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t j = 1; j < cnt[t]; ++j)
      CHECK(ids[static_cast<size_t>(t * K + j)] >
            ids[static_cast<size_t>(t * K + j - 1)]);
  }
}

}  // namespace

TEST_CASE("kTENSTORRENT kDsaTopkSelect matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kDsaTopkSelect, DeviceType::kTENSTORRENT));

  SUBCASE("host path") { RunTopk(false); }
  SUBCASE("device path") { RunTopk(true); }
}

