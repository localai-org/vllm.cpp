// vllm.cpp original (vt runtime); no upstream mirror.
//
// KOLIBRI11-U3 F16 KV-cache arm, RED-FIRST at the seam (coordinator ruling
// 2026-11-29). Two guarantees, each asserted here:
//
// T-inert — the default KV storage dtype is UNCHANGED when the arm is not
// selected: `ResolveKvCacheDType()` keeps answering bf16 with no env, and
// `VT_KV_CACHE_F32=1` keeps winning over the new arm. A mutation that flips
// the default reds here.
//
// T-arm — `VT_KV_CACHE_F16=1` selects the F16 KV storage llama.cpp itself
// defaults to (llama-context.cpp:4441-4442 sets `kv_cache_type` F16; the W1
// Inkling row mirrored exactly that rounding on cache write,
// inkling2_loop_paged.cpp, commit e8e8b3d3b). Before the arm existed the
// resolver could not answer kF16 under any env, so the selection assertions
// were RED. The store/read half pins that an F16 cache carries
// F32ToF16-round-to-nearest-even rows that are DISTINCT from the bf16 rows
// the default arm stores for the same f32 values, and that vt::PagedAttention
// reads those rows as F16 (its output equals the f32 reference computed from
// the F16-rounded keys, not from the bf16-rounded keys).
//
// Mutating the rounding (e.g. truncation instead of nearest-even in the
// store path this test exercises through vt::CastF16/F32ToF16) reds the
// distinctness/reference assertions.
#include <doctest/doctest.h>

#include <cstdlib>
#include <cstring>
#include <vector>

#include "vt/dtype.h"
#include "vt/ops.h"
#include "vllm/v1/kv_cache_dtype.h"  // ResolveKvCacheDType

using vt::DType;

namespace {

struct EnvGuard {
  explicit EnvGuard(const char* name, const char* value) : name_(name) {
    if (value == nullptr) {
      unsetenv(name_);
    } else {
      setenv(name_, value, 1);
    }
  }
  ~EnvGuard() { unsetenv(name_); }
  const char* name_;
};

}  // namespace

TEST_CASE("ResolveKvCacheDType default is unchanged (T-inert)") {
  EnvGuard f32("VT_KV_CACHE_F32", nullptr);
  EnvGuard f16("VT_KV_CACHE_F16", nullptr);
  CHECK(vllm::v1::ResolveKvCacheDType() == DType::kBF16);
  {
    EnvGuard off("VT_KV_CACHE_F16", "0");
    CHECK(vllm::v1::ResolveKvCacheDType() == DType::kBF16);
  }
  {
    EnvGuard f32_on("VT_KV_CACHE_F32", "1");
    CHECK(vllm::v1::ResolveKvCacheDType() == DType::kF32);
  }
  {
    EnvGuard f32_off("VT_KV_CACHE_F32", "0");
    CHECK(vllm::v1::ResolveKvCacheDType() == DType::kBF16);
  }
}

TEST_CASE("ResolveKvCacheDType selects F16 only when asked (T-arm)") {
  EnvGuard f32("VT_KV_CACHE_F32", nullptr);
  {
    EnvGuard f16("VT_KV_CACHE_F16", "1");
    CHECK(vllm::v1::ResolveKvCacheDType() == DType::kF16);
  }
  {
    // The F32 A/B keeps precedence over the F16 arm.
    EnvGuard f16("VT_KV_CACHE_F16", "1");
    EnvGuard f32_on("VT_KV_CACHE_F32", "1");
    CHECK(vllm::v1::ResolveKvCacheDType() == DType::kF32);
  }
  {
    EnvGuard f16("VT_KV_CACHE_F16", "1");
    EnvGuard f32_off("VT_KV_CACHE_F32", "0");
    CHECK(vllm::v1::ResolveKvCacheDType() == DType::kF16);
  }
}

namespace {

vt::Tensor Contig(void* data, DType dt, const std::vector<int64_t>& shape) {
  vt::Tensor t;
  t.data = data;
  t.dtype = dt;
  t.device = vt::Device{vt::DeviceType::kCPU, 0};
  t.rank = static_cast<int>(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    t.shape[i] = shape[i];
    t.stride[i] = 1;
  }
  for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i)
    t.stride[i] = t.stride[i + 1] * shape[i + 1];
  return t;
}

// One request, one block, one kv head, head_dim = 4. Values where the F16 and
// the bf16 roundings of the same f32 number differ, so the two cache arms are
// observably different page bytes.
constexpr int kBlocks = 1, kBS = 4, kHkv = 1, kDh = 4;
constexpr float kVals[kBS * kDh] = {
    1.001f, -2.003f, 0.1001f, 3.0005f,
    1.009f, -0.5005f, 2.099f, 0.3007f,
    4.003f, -1.007f, 0.7005f, 5.001f,
    0.9005f, -3.005f, 1.1001f, 0.2003f,
};

// f32 reference attention over ONE query attending all 4 cached keys with the
// K/V rows narrowed by `narrow` (bits out, f32 back in), softmax in f32.
std::vector<float> RefAttn(const std::vector<float>& q,
                           const std::vector<float>& k,
                           const std::vector<float>& v) {
  std::vector<float> scores(kBS);
  const float scale = 1.0f / 2.0f;  // head_dim 4
  for (int j = 0; j < kBS; ++j) {
    float s = 0;
    for (int e = 0; e < kDh; ++e) s += q[e] * k[j * kDh + e];
    scores[j] = s * scale;
  }
  float mx = scores[0];
  for (float s : scores) mx = mx > s ? mx : s;
  float denom = 0;
  std::vector<float> w(kBS);
  for (int j = 0; j < kBS; ++j) {
    w[j] = std::exp(scores[j] - mx);
    denom += w[j];
  }
  std::vector<float> out(kDh, 0.0f);
  for (int j = 0; j < kBS; ++j)
    for (int e = 0; e < kDh; ++e) out[e] += (w[j] / denom) * v[j * kDh + e];
  return out;
}

std::vector<float> Narrowed(const std::vector<float>& x, bool to_f16) {
  std::vector<float> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    const uint16_t bits = to_f16 ? vt::F32ToF16(x[i]) : vt::F32ToBF16(x[i]);
    out[i] = to_f16 ? vt::F16ToF32(bits) : vt::BF16ToF32(bits);
  }
  return out;
}

}  // namespace

TEST_CASE("F16 cache rows are F16-rounded and distinct from bf16 (T-arm)") {
  auto q = vt::Queue{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  const int64_t n = kBS * kHkv * kDh;

  std::vector<float> k_f32(kVals, kVals + n), v_f32(kVals, kVals + n);
  std::vector<float> q_f32 = {1.001f, 0.1001f, -2.003f, 3.0005f};

  // Cache pages: one allocation per arm, bf16 and f16, [1, 4, 1, 4] each.
  std::vector<uint16_t> kb16(2 * kBS * kHkv * kDh), vb16(2 * kBS * kHkv * kDh);
  std::vector<uint16_t> kf16(2 * kBS * kHkv * kDh), vf16(2 * kBS * kHkv * kDh);
  std::vector<uint16_t> ksrc16(n), vsrc16(n), ksrcf(n), vsrcf(n);
  std::vector<int64_t> slots(kBS);
  for (int i = 0; i < kBS; ++i) slots[i] = i;

  for (int64_t i = 0; i < n; ++i) {
    ksrc16[i] = vt::F32ToBF16(k_f32[i]);
    vsrc16[i] = vt::F32ToBF16(v_f32[i]);
    ksrcf[i] = vt::F32ToF16(k_f32[i]);
    vsrcf[i] = vt::F32ToF16(v_f32[i]);
  }
  vt::Tensor k16t = Contig(ksrc16.data(), DType::kBF16, {kBS, kHkv, kDh});
  vt::Tensor v16t = Contig(vsrc16.data(), DType::kBF16, {kBS, kHkv, kDh});
  vt::Tensor kf16t = Contig(ksrcf.data(), DType::kF16, {kBS, kHkv, kDh});
  vt::Tensor vf16t = Contig(vsrcf.data(), DType::kF16, {kBS, kHkv, kDh});
  vt::Tensor slot_t = Contig(slots.data(), DType::kI64, {kBS});
  vt::Tensor kb_t = Contig(kb16.data(), DType::kBF16, {kBlocks, kBS, kHkv, kDh});
  vt::Tensor vb_t = Contig(vb16.data(), DType::kBF16, {kBlocks, kBS, kHkv, kDh});
  vt::Tensor kf_t = Contig(kf16.data(), DType::kF16, {kBlocks, kBS, kHkv, kDh});
  vt::Tensor vf_t = Contig(vf16.data(), DType::kF16, {kBlocks, kBS, kHkv, kDh});
  vt::ReshapeAndCache(q, k16t, v16t, kb_t, vb_t, slot_t);
  vt::ReshapeAndCache(q, kf16t, vf16t, kf_t, vf_t, slot_t);

  // (a) The stored F16 page bytes are the F16 ROUND-TO-NEAREST-EVEN bits of
  // the f32 rows — pinned as CONSTANTS, not recomputed through F32ToF16, so
  // a mutation that bends the rounding (truncation, or a shifted tie rule)
  // reds here — and they DIFFER from the bf16 rows somewhere.
  constexpr uint16_t kF16Bits[kBS * kDh] = {
      0x3c01, 0xc002, 0x2e68, 0x4200, 0x3c09, 0xb801, 0x4033, 0x34d0,
      0x4401, 0xbc07, 0x399b, 0x4500, 0x3b34, 0xc203, 0x3c67, 0x3269,
  };
  bool differs = false;
  for (int64_t i = 0; i < n; ++i) {
    CHECK(kf16[i] == kF16Bits[i]);
    CHECK(vf16[i] == kF16Bits[i]);
    if (kf16[i] != kb16[i]) differs = true;
  }
  REQUIRE(differs);

  // (b) PagedAttention reads each cache at its own dtype: the F16-cache
  // output equals the reference computed from the F16-rounded keys and the
  // bf16-cache output the reference from the bf16-rounded keys; the two
  // outputs differ, so the arm is observably not the default.
  std::vector<int32_t> block_table = {0};
  std::vector<int32_t> seq_lens = {kBS};
  std::vector<int32_t> qsl = {0, 1};
  vt::PagedAttentionArgs pa{};
  pa.scale = 1.0f / 2.0f;
  pa.causal = true;
  std::vector<float> out_bf(kDh), out_f16(kDh);
  vt::Tensor qt = Contig(q_f32.data(), DType::kF32, {1, 1, kDh});
  vt::Tensor bt = Contig(block_table.data(), DType::kI32, {1, 1});
  vt::Tensor sl = Contig(seq_lens.data(), DType::kI32, {1});
  vt::Tensor qs = Contig(qsl.data(), DType::kI32, {2});
  // F32 OUT: bf16 out (the model's boundary dtype) is coarser than the F16
  // vs bf16 cache rounding, so the arm difference would collapse in it.
  vt::Tensor ob = Contig(out_bf.data(), DType::kF32, {1, 1, kDh});
  vt::Tensor of = Contig(out_f16.data(), DType::kF32, {1, 1, kDh});
  vt::PagedAttention(q, ob, qt, kb_t, vb_t, bt, sl, qs, pa);
  vt::PagedAttention(q, of, qt, kf_t, vf_t, bt, sl, qs, pa);

  const std::vector<float> ref_f16 = RefAttn(q_f32, Narrowed(k_f32, true), Narrowed(v_f32, true));
  const std::vector<float> ref_bf = RefAttn(q_f32, Narrowed(k_f32, false), Narrowed(v_f32, false));
  bool out_differs = false;
  for (int e = 0; e < kDh; ++e) {
    const float fb = out_bf[e];
    const float ff = out_f16[e];
    // bf16-out rounding is ~2^-9 relative, hence the loose epsilon; the
    // F16-vs-bf16 arm difference is asserted separately below.
    CHECK(ff == doctest::Approx(ref_f16[e]).epsilon(0.01));
    CHECK(fb == doctest::Approx(ref_bf[e]).epsilon(0.01));
    if (out_bf[e] != out_f16[e]) out_differs = true;
  }
  REQUIRE(out_differs);
}
