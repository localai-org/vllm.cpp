// Qwen4-EXP on Tenstorrent, W5 (BACKEND-TENSTORRENT-QWEN4-EXP): the QSA gather
// consumer, kQwen4ExpQsaGatherAttention (qwen4_exp_qsa_block.cpp:484).
//
// Every case calls the PUBLIC vt:: wrapper on both a Tenstorrent queue and a
// CPU queue, so the TT arm is compared with the REGISTERED CPU reference
// through the production dispatch, never with a copy of the reference written
// here.
//
// Three properties are pinned, and none of them is only the output:
//   - the output and the softmax denominator are BIT-exact (the fold runs in
//     the reference's ascending order and both arms accumulate in f32);
//   - the probe weights refold ASCENDING on the host to the denominator bit for
//     bit -- a descending fold or a tree reduction is red immediately;
//   - `keys_visited` is the reference's own number, `sum_t |sel(t)| * HQ * 2`,
//     counted at the read: a walk over the whole cache reports `kv_len * HQ * 2`
//     instead, so the sparse read is measured rather than asserted.
//
// Device-path cases prime K/V/Q with a device identity add and READ THE SHADOW
// BACK before the op under test (the engagement probe W1's review asked for).
// Inputs are bf16-grid values: at this pin a staged f32 operand's device shadow
// is bf16, so an off-grid value would make the comparison measure the staging
// rounding instead of the op. On the grid the gather is exact and the fold is
// bit-identical.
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

// A value bf16 represents exactly: the device staging is bf16.
float Bf16Grid(float v) { return vt::BF16ToF32(vt::F32ToBF16(v)); }

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  REQUIRE(a.size() == b.size());
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    // Two NaNs are the same value here: the unselected rows are poisoned with
    // NaN on purpose, and the shadow probe compares them before the op runs.
    const float d = (std::isnan(a[i]) && std::isnan(b[i]))
                        ? 0.0f
                        : std::fabs(a[i] - b[i]);
    m = std::max(m, d);
  }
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

// The device-arm engagement probe: after a priming device op, read the shadow
// at its own width and check it holds the input.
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
// device shadow without changing any value.
void PrimeIdentity(Queue& q, Tensor& t, Tensor& zero) {
  vt::Add(q, t, t, zero);
}

struct GatherGeo {
  int64_t T = 3, HQ = 4, HKV = 2, DH = 32, CR = 4, max_kv = 24, topk = 3;
  bool paged = false;
  int64_t page_size = 4, num_pages = 4;
};

// The selection sizes the geometry produces, from the same expansion rule the
// reference uses: `sum_t (selected blocks * CR + tail)`.
int64_t SelectedCount(const GatherGeo& g, const std::vector<int32_t>& ids,
                      const std::vector<int32_t>& lens) {
  int64_t n = 0;
  for (int64_t t = 0; t < g.T; ++t) {
    int64_t s = 0;
    int64_t prev = -1;
    for (int64_t j = 0; j < g.topk; ++j) {
      const int32_t b = ids[static_cast<size_t>(t * g.topk + j)];
      if (b < 0) break;
      REQUIRE(b > prev);
      prev = b;
      s += g.CR;
    }
    s += lens[static_cast<size_t>(t)] % g.CR;
    n += s;
  }
  return n;
}

void RunGather(bool device_path, const GatherGeo& g) {
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};
  vt::Qwen4ExpQsaAttnArgs args;
  args.scale = 1.0f / std::sqrt(static_cast<float>(g.DH));
  args.compress_ratio = g.CR;

  // Multi-query, multi-block and NON-CONTIGUOUS block ids in every row, with
  // one ragged tail (kv_len % CR != 0) so the always-attended block is
  // exercised too.
  std::vector<int32_t> lens{7, 13, 16};
  std::vector<int32_t> ids{0, -1, -1,
                          0, 2, -1,
                          1, 3, -1};

  std::vector<float> qv(static_cast<size_t>(g.T * g.HQ * g.DH));
  for (size_t i = 0; i < qv.size(); ++i)
    qv[i] = Bf16Grid(static_cast<float>(i % 17) * 0.0625f - 0.5f);
  const int64_t kv_elems = g.max_kv * g.HKV * g.DH;
  std::vector<float> kv(static_cast<size_t>(kv_elems));
  std::vector<float> vv(static_cast<size_t>(kv_elems));
  for (size_t i = 0; i < kv.size(); ++i) {
    kv[i] = Bf16Grid(static_cast<float>(i % 29) * 0.03125f - 0.4375f);
    vv[i] = Bf16Grid(static_cast<float>(i % 11) * 0.125f - 0.625f);
  }
  // POISON THE UNSELECTED ROWS. No query in this geometry reaches position 16
  // or above (max kv_len is 16), so a gather never addresses those rows. A
  // dense walk that masks them instead multiplies a zero weight by NaN and
  // returns NaN -- the one observable that separates a mask from a gather, and
  // the reason the cache is larger than the attended set.
  const int64_t poison_from = 16;
  for (int64_t p = poison_from; p < g.max_kv; ++p)
    for (int64_t e = 0; e < g.HKV * g.DH; ++e) {
      kv[static_cast<size_t>(p * g.HKV * g.DH + e)] =
          std::numeric_limits<float>::quiet_NaN();
      vv[static_cast<size_t>(p * g.HKV * g.DH + e)] =
          std::numeric_limits<float>::quiet_NaN();
    }

  const int64_t pairs = g.T * g.HQ;
  const int64_t stride = g.max_kv + g.CR;  // every selection fits
  std::vector<float> ref_out(static_cast<size_t>(g.T * g.HQ * g.DH), 0.0f);
  std::vector<float> ref_w(static_cast<size_t>(pairs * stride), 0.0f);
  std::vector<float> ref_denom(static_cast<size_t>(pairs), 0.0f);
  int64_t ref_visits = -1;
  {
    Tensor cq = HostTensor(qv, DType::kF32, {g.T, g.HQ, g.DH});
    Tensor ck = HostTensor(kv, DType::kF32, {g.max_kv, g.HKV, g.DH});
    Tensor cv = HostTensor(vv, DType::kF32, {g.max_kv, g.HKV, g.DH});
    Tensor cids = HostI32(ids, {g.T, g.topk});
    Tensor clen = HostI32(lens, {g.T});
    Tensor co = HostTensor(ref_out, DType::kF32, {g.T, g.HQ, g.DH});
    args.softmax_probe_weights = ref_w.data();
    args.softmax_probe_denom = ref_denom.data();
    args.softmax_probe_stride = stride;
    args.keys_visited = &ref_visits;
    vt::Qwen4ExpQsaGatherAttention(qcpu, co, cq, ck, cv, cids, clen, args);
  }

  void* mem_q = backend.Alloc(qv.size() * sizeof(float));
  void* mem_k = backend.Alloc(kv.size() * sizeof(float));
  void* mem_v = backend.Alloc(vv.size() * sizeof(float));
  void* mem_ids = backend.Alloc(ids.size() * sizeof(int32_t));
  void* mem_len = backend.Alloc(lens.size() * sizeof(int32_t));
  void* mem_o = backend.Alloc(ref_out.size() * sizeof(float));
  void* mem_z = backend.Alloc(qv.size() * sizeof(float));
  void* mem_zk = backend.Alloc(kv.size() * sizeof(float));
  backend.Copy(q, mem_q, qv.data(), qv.size() * sizeof(float));
  backend.Copy(q, mem_k, kv.data(), kv.size() * sizeof(float));
  backend.Copy(q, mem_v, vv.data(), vv.size() * sizeof(float));
  backend.Copy(q, mem_ids, ids.data(), ids.size() * sizeof(int32_t));
  backend.Copy(q, mem_len, lens.data(), lens.size() * sizeof(int32_t));
  std::vector<float> zeros(qv.size(), 0.0f);
  backend.Copy(q, mem_z, zeros.data(), zeros.size() * sizeof(float));
  std::vector<float> zeros_k(kv.size(), 0.0f);
  backend.Copy(q, mem_zk, zeros_k.data(), zeros_k.size() * sizeof(float));

  Tensor tq = DeviceTensor(mem_q, DType::kF32, {g.T, g.HQ, g.DH});
  Tensor tk = DeviceTensor(mem_k, DType::kF32, {g.max_kv, g.HKV, g.DH});
  Tensor tv = DeviceTensor(mem_v, DType::kF32, {g.max_kv, g.HKV, g.DH});
  Tensor tids = DeviceTensor(mem_ids, DType::kI32, {g.T, g.topk});
  Tensor tlen = DeviceTensor(mem_len, DType::kI32, {g.T});
  Tensor to = DeviceTensor(mem_o, DType::kF32, {g.T, g.HQ, g.DH});
  if (device_path) {
    // kAdd is rank-2 only: prime the flattened K/V views the gather reads. The
    // QUERY is deliberately not primed: it is consumed by the host fold, and a
    // primed f32 slot's host bytes hold the BF16 shadow words after the probe
    // below (EnsureHostBytes writes at the shadow's dtype width), which a
    // host-side f32 read cannot use. Query stays in its declared f32 form.
    Tensor tk2 = DeviceTensor(mem_k, DType::kF32, {g.max_kv * g.HKV, g.DH});
    Tensor tv2 = DeviceTensor(mem_v, DType::kF32, {g.max_kv * g.HKV, g.DH});
    Tensor tzk = DeviceTensor(mem_zk, DType::kF32, {g.max_kv * g.HKV, g.DH});
    PrimeIdentity(q, tk2, tzk);
    RequireDeviceShadow(backend, q, mem_k, kv, DType::kBF16);
    PrimeIdentity(q, tv2, tzk);
    RequireDeviceShadow(backend, q, mem_v, vv, DType::kBF16);
  }

  std::vector<float> got_w(static_cast<size_t>(pairs * stride), 0.0f);
  std::vector<float> got_denom(static_cast<size_t>(pairs), 0.0f);
  int64_t got_visits = -1;
  args.softmax_probe_weights = got_w.data();
  args.softmax_probe_denom = got_denom.data();
  args.softmax_probe_stride = stride;
  args.keys_visited = &got_visits;
  vt::Qwen4ExpQsaGatherAttention(q, to, tq, tk, tv, tids, tlen, args);
  const std::vector<float> got =
      ReadBack(backend, q, mem_o, g.T * g.HQ * g.DH, DType::kF32);
  backend.Free(mem_q);
  backend.Free(mem_k);
  backend.Free(mem_v);
  backend.Free(mem_ids);
  backend.Free(mem_len);
  backend.Free(mem_o);
  backend.Free(mem_z);
  backend.Free(mem_zk);

  // The gather is exact: on the bf16 grid the staged shadow is the host value,
  // and both arms fold in the same ascending order with f32 accumulation.
  CHECK(MaxAbsDiff(got, ref_out) == 0.0f);
  // The probe: the same weights, the same denominator, and the refold.
  CHECK(MaxAbsDiff(got_w, ref_w) == 0.0f);
  CHECK(MaxAbsDiff(got_denom, ref_denom) == 0.0f);
  for (int64_t p = 0; p < pairs; ++p) {
    float folded = 0.0f;
    for (int64_t s = 0; s < stride; ++s) folded += got_w[static_cast<size_t>(p * stride + s)];
    CHECK(folded == got_denom[static_cast<size_t>(p)]);
  }
  // keys_visited, at the read: selected rows * query heads * two passes.
  const int64_t want_visits = SelectedCount(g, ids, lens) * g.HQ * 2;
  CHECK(got_visits == want_visits);
  CHECK(got_visits == ref_visits);
}

// The paged address mode, host arm: the same selection over a rank-4 paged
// cache whose page table names the pages out of order.
void RunPaged() {
  Backend& backend = vt::GetBackend(DeviceType::kTENSTORRENT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};
  GatherGeo g;
  g.paged = true;
  g.page_size = 4;
  g.num_pages = 4;
  g.max_kv = g.page_size * g.num_pages;
  vt::Qwen4ExpQsaAttnArgs args;
  args.scale = 1.0f / std::sqrt(static_cast<float>(g.DH));
  args.compress_ratio = g.CR;

  std::vector<int32_t> lens{9, 13};
  std::vector<int32_t> ids{0, 1, -1, 0, 2, -1};
  g.T = 2;
  std::vector<float> qv(static_cast<size_t>(g.T * g.HQ * g.DH));
  for (size_t i = 0; i < qv.size(); ++i)
    qv[i] = Bf16Grid(static_cast<float>(i % 13) * 0.0625f - 0.25f);
  const int64_t elems = g.num_pages * g.page_size * g.HKV * g.DH;
  std::vector<float> kv(static_cast<size_t>(elems));
  std::vector<float> vv(static_cast<size_t>(elems));
  for (size_t i = 0; i < kv.size(); ++i) {
    kv[i] = Bf16Grid(static_cast<float>(i % 23) * 0.03125f - 0.3125f);
    vv[i] = Bf16Grid(static_cast<float>(i % 7) * 0.125f - 0.375f);
  }
  std::vector<int32_t> table{2, 0, 3, 1};  // pages named out of order
  std::vector<float> ref_out(static_cast<size_t>(g.T * g.HQ * g.DH), 0.0f);
  {
    Tensor cq = HostTensor(qv, DType::kF32, {g.T, g.HQ, g.DH});
    Tensor ck = HostTensor(kv, DType::kF32, {g.num_pages, g.page_size, g.HKV, g.DH});
    Tensor cv = HostTensor(vv, DType::kF32, {g.num_pages, g.page_size, g.HKV, g.DH});
    Tensor cids = HostI32(ids, {g.T, g.topk});
    Tensor clen = HostI32(lens, {g.T});
    Tensor ctab = HostI32(table, {1, g.num_pages});
    Tensor co = HostTensor(ref_out, DType::kF32, {g.T, g.HQ, g.DH});
    args.kv_block_table = &ctab;
    args.kv_block_size = g.page_size;
    vt::Qwen4ExpQsaGatherAttention(qcpu, co, cq, ck, cv, cids, clen, args);
  }
  void* mem_q = backend.Alloc(qv.size() * sizeof(float));
  void* mem_k = backend.Alloc(kv.size() * sizeof(float));
  void* mem_v = backend.Alloc(vv.size() * sizeof(float));
  void* mem_ids = backend.Alloc(ids.size() * sizeof(int32_t));
  void* mem_len = backend.Alloc(lens.size() * sizeof(int32_t));
  void* mem_tab = backend.Alloc(table.size() * sizeof(int32_t));
  void* mem_o = backend.Alloc(ref_out.size() * sizeof(float));
  backend.Copy(q, mem_q, qv.data(), qv.size() * sizeof(float));
  backend.Copy(q, mem_k, kv.data(), kv.size() * sizeof(float));
  backend.Copy(q, mem_v, vv.data(), vv.size() * sizeof(float));
  backend.Copy(q, mem_ids, ids.data(), ids.size() * sizeof(int32_t));
  backend.Copy(q, mem_len, lens.data(), lens.size() * sizeof(int32_t));
  backend.Copy(q, mem_tab, table.data(), table.size() * sizeof(int32_t));
  Tensor tq = DeviceTensor(mem_q, DType::kF32, {g.T, g.HQ, g.DH});
  Tensor tk = DeviceTensor(mem_k, DType::kF32, {g.num_pages, g.page_size, g.HKV, g.DH});
  Tensor tv = DeviceTensor(mem_v, DType::kF32, {g.num_pages, g.page_size, g.HKV, g.DH});
  Tensor tids = DeviceTensor(mem_ids, DType::kI32, {g.T, g.topk});
  Tensor tlen = DeviceTensor(mem_len, DType::kI32, {g.T});
  Tensor ttab = DeviceTensor(mem_tab, DType::kI32, {1, g.num_pages});
  Tensor to = DeviceTensor(mem_o, DType::kF32, {g.T, g.HQ, g.DH});
  args.kv_block_table = &ttab;
  args.kv_block_size = g.page_size;
  vt::Qwen4ExpQsaGatherAttention(q, to, tq, tk, tv, tids, tlen, args);
  const std::vector<float> got =
      ReadBack(backend, q, mem_o, g.T * g.HQ * g.DH, DType::kF32);
  backend.Free(mem_q);
  backend.Free(mem_k);
  backend.Free(mem_v);
  backend.Free(mem_ids);
  backend.Free(mem_len);
  backend.Free(mem_tab);
  backend.Free(mem_o);
  CHECK(MaxAbsDiff(got, ref_out) == 0.0f);
}

}  // namespace

TEST_CASE("kTENSTORRENT kQwen4ExpQsaGatherAttention matches the CPU reference") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kQwen4ExpQsaGatherAttention,
                         DeviceType::kTENSTORRENT));

  SUBCASE("host path") { RunGather(false, GatherGeo{}); }
  SUBCASE("device path, sparse address gather") { RunGather(true, GatherGeo{}); }
  SUBCASE("host path, paged cache") { RunPaged(); }
}
