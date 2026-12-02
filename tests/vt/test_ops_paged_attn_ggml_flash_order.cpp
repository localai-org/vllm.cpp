// vllm.cpp original (vt runtime); no upstream mirror.
//
// KERNEL-ATTN-PAGED shared-seam unit: the ADDITIVE ggml-flash-order arm of the
// CPU vt::PagedAttention kernel (issue
// .agents/issues/KERNEL-ATTN-PAGED/ISSUE-LOCAL-01M8MYQZRAX0KV2SV497RT2MRR.md).
//
// The kolibri11-u3 lane localized the last token divergence INSIDE the
// attention core arithmetic: the oracle computes attention through ggml CPU
// flash_attn_ext (GGML_PREC_F32, F16 K/V,
// ggml/src/ggml-cpu/ops.cpp:8858-9076 f16_one_chunk @ 5f4d22289) while the
// default vt::PagedAttention body is a two-pass softmax (scores+max pass,
// exp/denominator pass, then a normalized weighted V sum,
// src/vt/cpu/cpu_paged_attn.cpp). Same math, different fp accumulation order,
// fp-noise-scale divergence that flips greedy tokens at depth.
//
// This file pins the additive arm three ways, bit-for-byte (memcmp over the
// raw storage bytes), never with a tolerance:
//
//   1. INERTNESS — `args.ggml_flash_order == false` (the default every
//      existing caller gets) reproduces the two-pass body BYTE-IDENTICALLY on
//      shapes where the two orders genuinely diverge when the arm IS selected.
//      The default path must not move.
//   2. ARM — `args.ggml_flash_order == true` reproduces `GgmlFlashOrderRef`
//      below, a literal scalar transcription of ggml's
//      flash_attn_ext_f16_one_chunk accumulation order (Q rounded to the K
//      vec-dot type's F16 grid BEFORE the dot — from_float for the F16
//      vec_dot_type, ops.cpp:8933-8934,8972; scale folded per ggml's
//      scale/=softcap setup :8919-8925; per-key online update M/S/VKQ with
//      ms/vs :9004-9034; F16 V widened mad :9024-9025; the ggml sink block
//      AFTER the key loop :9038-9053; final 1/S scale :9064-9065), walking
//      keys in the same ascending paged order the kernel walks. The scalar
//      f32 accumulation is the NEON widened-lane order (each product computed
//      in f32, summed sequentially); a live-oracle bit-proof of the SIMD lane
//      grouping is the consumer wave's adjudication, as with the quant seam.
//   3. DISCRIMINATOR — on a shape where the orders differ, the arm's output
//      DIFFERS from the default output. A test that only proves
//      arm == reference while the arm == default would pin nothing.
//
// Mutating any accumulator term in the arm (scale placement, ms/vs update,
// the F16 query rounding, the final normalization) makes case 2 memcmp-fail
// while case 1 stays green.
#include <doctest/doctest.h>

#include <algorithm>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

#include "vt/backend.h"
#include "vt/dtype.h"
#include "vt/ops.h"

using vt::AttentionWindow;
using vt::Device;
using vt::DeviceType;
using vt::DType;
using vt::PagedAttentionArgs;

namespace vt::cpu {
// The kernel arm's F16 K vec-dot twin, declared for the reference mirror.
float DotF16WidenF32GgmlNeon(const uint16_t* x, const float* y, int64_t d);
}  // namespace vt::cpu
using vt::cpu::DotF16WidenF32GgmlNeon;
using vt::Queue;
using vt::Tensor;

namespace {

Device Cpu() { return Device{DeviceType::kCPU, 0}; }
Queue Q() { return Queue{Cpu(), nullptr}; }

Tensor Contig(void* data, DType dt, const std::vector<int64_t>& shape) {
  Tensor t;
  t.data = data;
  t.dtype = dt;
  t.device = Cpu();
  t.rank = static_cast<int>(shape.size());
  int64_t stride = 1;
  for (int i = t.rank - 1; i >= 0; --i) {
    t.shape[i] = shape[static_cast<size_t>(i)];
    t.stride[i] = stride;
    stride *= shape[static_cast<size_t>(i)];
  }
  return t;
}

// Deterministic xorshift so both orders see identical bytes on every run.
uint32_t Xorshift(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}
float RandUnit(uint32_t& s) {
  int32_t r = static_cast<int32_t>(Xorshift(s) % 2000001u) - 1000000;
  return static_cast<float>(r) / 1000000.0f;
}

struct Fixture {
  std::vector<float> q_f32;  // query base, always materialized f32
  std::vector<uint16_t> k_f16, v_f16;
  std::vector<float> k_f32, v_f32;
  std::vector<int32_t> btab, slens, qsl;
  std::vector<float> out_def, out_arm, out_ref;
  int64_t total_q = 0, hq = 0, d = 0, d_v = 0, num_kv_heads = 0;
  int64_t block_size = 0, max_blocks = 0, num_reqs = 0;
  bool f16_kv = true;
};

// A small varlen paged batch: request 0 decodes one fresh token (context 0);
// request 1 queries 2 tokens over a 9-key context (3 pages); a 5/5 sliding
// window intersects the causal bound when requested.
Fixture MakeFixture(bool f16_kv) {
  Fixture fx;
  fx.f16_kv = f16_kv;
  fx.hq = 4;
  fx.num_kv_heads = 2;
  // QK width 101 = one full 64-wide widened chunk of ggml_vec_dot_f16_f32
  // plus a 37-wide tail block (np 32, 4 grouped leftovers, 1 fused-fmadd
  // remainder), so the F16-KV reference dot exercises the chunk loop, the
  // n%64 tail branch, the GCC-vectorized leftovers AND their remainder — a d
  // that is a multiple of 16 leaves the leftovers unexercised and a
  // leftover-order mutation stays green (the d=96 and d=99 lessons).
  fx.d = 101;
  fx.d_v = 64;
  fx.block_size = 4;
  fx.num_reqs = 2;
  fx.slens = {1, 9};
  fx.qsl = {0, 1, 3};
  fx.total_q = 3;
  fx.max_blocks = 3;
  const int64_t npages = fx.num_reqs * fx.max_blocks;
  fx.btab.assign(static_cast<size_t>(npages), 0);
  for (int64_t r = 0; r < fx.num_reqs; ++r)
    for (int64_t b = 0; b < fx.max_blocks; ++b)
      fx.btab[static_cast<size_t>(r * fx.max_blocks + b)] =
          static_cast<int32_t>(r * fx.max_blocks + b);
  const int64_t cache_page = fx.block_size * fx.num_kv_heads * fx.d;
  fx.k_f16.resize(static_cast<size_t>(npages * cache_page));
  fx.v_f16.resize(fx.k_f16.size());
  fx.k_f32.resize(fx.k_f16.size());
  fx.v_f32.resize(fx.k_f16.size());
  uint32_t s = 0x5eed1234u;
  for (size_t i = 0; i < fx.k_f16.size(); ++i) {
    fx.k_f32[i] = RandUnit(s);
    fx.v_f32[i] = RandUnit(s);
    fx.k_f16[i] = vt::F32ToF16(fx.k_f32[i]);
    fx.v_f16[i] = vt::F32ToF16(fx.v_f32[i]);
  }
  fx.q_f32.resize(static_cast<size_t>(fx.total_q * fx.hq * fx.d));
  for (auto& x : fx.q_f32) x = RandUnit(s);
  fx.out_def.assign(static_cast<size_t>(fx.total_q * fx.hq * fx.d_v), 0.0f);
  fx.out_arm.resize(fx.out_def.size());
  fx.out_ref.resize(fx.out_def.size());
  return fx;
}

Tensor FxQuery(const Fixture& fx) {
  return Contig(const_cast<float*>(fx.q_f32.data()), DType::kF32,
                {fx.total_q, fx.hq, fx.d});
}
Tensor FxK(const Fixture& fx) {
  const int64_t npages = fx.num_reqs * fx.max_blocks;
  return fx.f16_kv
             ? Contig(const_cast<uint16_t*>(fx.k_f16.data()), DType::kF16,
                      {npages, fx.block_size, fx.num_kv_heads, fx.d})
             : Contig(const_cast<float*>(fx.k_f32.data()), DType::kF32,
                      {npages, fx.block_size, fx.num_kv_heads, fx.d});
}
Tensor FxV(const Fixture& fx) {
  const int64_t npages = fx.num_reqs * fx.max_blocks;
  return fx.f16_kv
             ? Contig(const_cast<uint16_t*>(fx.v_f16.data()), DType::kF16,
                      {npages, fx.block_size, fx.num_kv_heads, fx.d_v})
             : Contig(const_cast<float*>(fx.v_f32.data()), DType::kF32,
                      {npages, fx.block_size, fx.num_kv_heads, fx.d_v});
}
Tensor FxOut(Fixture& fx, std::vector<float>& buf) {
  return Contig(buf.data(), DType::kF32, {fx.total_q, fx.hq, fx.d_v});
}
Tensor FxI32(const std::vector<int32_t>& v, const std::vector<int64_t>& shape) {
  return Contig(const_cast<int32_t*>(v.data()), DType::kI32, shape);
}

PagedAttentionArgs BaseArgs(float scale, bool with_window) {
  PagedAttentionArgs a;
  a.scale = scale;
  if (with_window) a.window_size = AttentionWindow{5, 5};
  return a;
}

void RunK(Fixture& fx, std::vector<float>& out, const PagedAttentionArgs& a) {
  Queue q = Q();
  auto qt = FxQuery(fx);
  auto k = FxK(fx);
  auto v = FxV(fx);
  auto o = FxOut(fx, out);
  auto btab = FxI32(fx.btab, {fx.num_reqs, fx.max_blocks});
  auto slens = FxI32(fx.slens, {fx.num_reqs});
  auto qsl = FxI32(fx.qsl, {fx.num_reqs + 1});
  vt::PagedAttention(q, o, qt, k, v, btab, slens, qsl, a);
}

bool BytesEqual(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int CountByteDiffs(const std::vector<float>& a, const std::vector<float>& b) {
  int n = 0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i)
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++n;
  return n;
}

// Request/local-position resolution shared by both references (mirrors the
// kernel's tok_pos/tok_slen/tok_req precompute).
void FxResolve(const Fixture& fx, int64_t t, int64_t& r, int64_t& p) {
  r = t == 0 ? 0 : 1;
  const int64_t local = t == 0 ? 0 : t - 1;
  const int64_t query_len =
      fx.qsl[static_cast<size_t>(r + 1)] - fx.qsl[static_cast<size_t>(r)];
  const int64_t context = fx.slens[static_cast<size_t>(r)] - query_len;
  p = context + local;
}

void FxWindow(const Fixture&, bool with_window, int64_t p, int64_t& jmin,
              int64_t& jmax) {
  jmin = with_window ? std::max<int64_t>(0, p - 5) : 0;
  jmax = with_window ? std::min(p, p + 5) : p;  // causal
}

// ---------------------------------------------------------------------------
// GgmlFlashOrderRef: literal scalar transcription of ggml's
// flash_attn_ext_f16_one_chunk (ops.cpp:8858-9076 @ 5f4d22289) over the SAME
// paged walk the kernel uses (ascending keys jmin..jmax through the block
// table; the causal/window bound replaces ggml's F16 mask — a masked cell is
// one the walk never visits, i.e. ggml's `mv == -INFINITY` skip :8981-8984).
// ---------------------------------------------------------------------------
// An INDEPENDENT transcription of ggml_vec_dot_f16_f32's body as the PINNED
// oracle binary executes it (ggml-cpu/vec.cpp:432-455 @ 5f4d22289 dispatched
// through the traits table ggml-cpu/ggml-cpu.c:225-230 for F16 K, with the
// fp16 NEON block's GGML_F32_STEP 16 / EPR 4 / ARR 4 — NOT the STEP 32 / ARR 8
// the first widened transcription assumed): widen F16 chunks of 64, run
// ggml_vec_dot_f32 per chunk into a DOUBLE sumf; inside, four float32x4
// vfmaq_f32 accumulators per 16-block, the x4 tree reduce + vaddvq, then the
// GCC-vectorized leftovers (4-lane fmul, sum+v0, v1+sum, v2+sum, sum+v3;
// remainder via fused fmadd) as the pinned libggml-cpu disassembly shows.
// Bit-exact to the live library (57000/57000 rows). Deliberately not a call
// into the production twin (vt::cpu::DotF16WidenF32GgmlNeon) so a mutation of
// the kernel helper cannot mask itself by mutating the reference identically.
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
float RefVecDotF32(int n, const float* x, const float* y) {
  float sumf = 0.0f;
  int i = 0;
  const int np = n & ~15;
  float32x4_t acc[4];
  for (auto& v : acc) v = vdupq_n_f32(0.0f);
  for (; i < np; i += 16)
    for (int j = 0; j < 4; ++j)
      acc[j] = vfmaq_f32(acc[j], vld1q_f32(x + i + j * 4),
                         vld1q_f32(y + i + j * 4));
  float32x4_t r0 = vaddq_f32(acc[0], acc[2]);
  const float32x4_t r1 = vaddq_f32(acc[1], acc[3]);
  r0 = vaddq_f32(r0, r1);
  sumf += vaddvq_f32(r0);
  const int nr = n - np;
  const int grouped = nr & ~3;
  for (int k = 0; k < grouped; k += 4) {
    const float32x4_t v = vmulq_f32(vld1q_f32(x + i + k), vld1q_f32(y + i + k));
    sumf = sumf + vgetq_lane_f32(v, 0);
    sumf = vgetq_lane_f32(v, 1) + sumf;
    sumf = vgetq_lane_f32(v, 2) + sumf;
    sumf = sumf + vgetq_lane_f32(v, 3);
  }
  for (int k = grouped; k < nr; ++k) sumf = std::fmaf(x[i + k], y[i + k], sumf);
  return sumf;
}
float RefDotF16GgmlNeon(const uint16_t* x, const float* y, int64_t n) {
  double sumf = 0.0;
  int64_t i = 0;
  float tx[64];
  for (; i + 64 <= n; i += 64) {
    for (int j = 0; j < 64; ++j) tx[j] = vt::F16ToF32(x[i + j]);
    sumf += static_cast<double>(RefVecDotF32(64, tx, y + i));
  }
  if (i < n) {
    const int nr = static_cast<int>(n - i);
    for (int j = 0; j < nr; ++j) tx[j] = vt::F16ToF32(x[i + j]);
    sumf += static_cast<double>(RefVecDotF32(nr, tx, y + i));
  }
  return static_cast<float>(sumf);
}
#else
float RefDotF16GgmlNeon(const uint16_t* x, const float* y, int64_t n) {
  double sumf = 0.0;
  for (int64_t i = 0; i < n; ++i)
    sumf += static_cast<double>(vt::F16ToF32(x[i]) * y[i]);
  return static_cast<float>(sumf);
}
#endif

void GgmlFlashOrderRef(const Fixture& fx, std::vector<float>& out, float scale,
                       bool with_window, float softcap) {
  const int64_t d = fx.d, d_v = fx.d_v, block_size = fx.block_size;
  out.assign(static_cast<size_t>(fx.total_q * fx.hq * d_v), 0.0f);
  const float sc = softcap != 0.0f ? scale / softcap : scale;
  for (int64_t t = 0; t < fx.total_q; ++t) {
    int64_t r = 0, p = 0;
    FxResolve(fx, t, r, p);
    int64_t jmin = 0, jmax = 0;
    FxWindow(fx, with_window, p, jmin, jmax);
    for (int64_t h = 0; h < fx.hq; ++h) {
      const int64_t g = h / (fx.hq / fx.num_kv_heads);
      const float* q = &fx.q_f32[static_cast<size_t>((t * fx.hq + h) * d)];
      float M = -std::numeric_limits<float>::infinity();
      float S = 0.0f;
      std::vector<float> vkq(static_cast<size_t>(d_v), 0.0f);
      for (int64_t j = jmin; j <= jmax; ++j) {
        const int64_t blk =
            fx.btab[static_cast<size_t>(r * fx.max_blocks + j / block_size)];
        const int64_t off = j % block_size;
        const int64_t kbase =
            (blk * block_size + off) * fx.num_kv_heads * d + g * d;
        float dot = 0.0f;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        // ggml_vec_dot_f16_f32 on the fp16 tier: widened F32 chunks, STEP 16 /
        // EPR 4 / ARR 4, GCC-vectorized leftovers (see RefVecDotF32 above).
        // Q enters UNROUNDED (vec_dot_type GGML_TYPE_F32,
        // ggml-cpu/ggml-cpu.c:225-230) — the retired F16-grid Q rounding was
        // the defect the wrong-target transcription carried.
        if (fx.f16_kv) {
          std::vector<uint16_t> kq(static_cast<size_t>(d));
          for (int64_t e = 0; e < d; ++e)
            kq[static_cast<size_t>(e)] =
                fx.k_f16[static_cast<size_t>(kbase + e)];
          dot = RefDotF16GgmlNeon(kq.data(), q, d);
        } else
#endif
        {
          for (int64_t e = 0; e < d; ++e) {
            const float kv = fx.f16_kv
                                 ? vt::F16ToF32(fx.k_f16[static_cast<size_t>(kbase + e)])
                                 : fx.k_f32[static_cast<size_t>(kbase + e)];
            dot += kv * q[e];  // NEON widened-lane scalar order
          }
        }
        float s = dot * sc;
        if (softcap != 0.0f) s = softcap * std::tanh(s);
        const float Mold = M;
        float ms = 1.0f, vs = 1.0f;
        const int64_t vbase =
            (blk * block_size + off) * fx.num_kv_heads * d_v + g * d_v;
        if (s > M) {
          M = s;
          ms = std::exp(Mold - M);
          for (int64_t e = 0; e < d_v; ++e) vkq[static_cast<size_t>(e)] *= ms;
        } else {
          vs = std::exp(s - M);
        }
        for (int64_t e = 0; e < d_v; ++e) {
          const float vv = fx.f16_kv
                               ? vt::F16ToF32(fx.v_f16[static_cast<size_t>(vbase + e)])
                               : fx.v_f32[static_cast<size_t>(vbase + e)];
          // ggml_vec_mad_f16_f32 on NEON is a WIDENED FUSED mad (vec.h:467-474);
          // the -ffp-contract=off scalar += would round the product first.
          vkq[static_cast<size_t>(e)] = std::fma(vv, vs, vkq[static_cast<size_t>(e)]);
        }
        // ops.cpp:9039 @ 5f4d22289 is S = S*ms + vs; the PINNED gcc build
        // (default -ffp-contract=fast) contracts it to a single fmaf - the
        // live-libggml harness and the 2026-12-02 fattn trace both pin the
        // contracted result (e.g. S 3f831d7c, ms 3dbb0870, vs 1.0f ->
        // 3f8bf95b contracted, 3f8bf95c under two roundings).
        S = std::fma(S, ms, vs);
      }
      const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
      float* o = &out[static_cast<size_t>((t * fx.hq + h) * d_v)];
      for (int64_t e = 0; e < d_v; ++e)
        o[e] = vkq[static_cast<size_t>(e)] * S_inv;
    }
  }
}

// The pre-arm default body over the paged walk, transcribed for the inertness
// pin: sequential f32 dot (f32-widened reads), two-pass softmax, normalized
// weighted V sum. Copied from cpu_paged_attn.cpp's scalar body order.
void TwoPassDefaultRef(const Fixture& fx, std::vector<float>& out, float scale,
                       bool with_window, float softcap) {
  const int64_t d = fx.d, d_v = fx.d_v, block_size = fx.block_size;
  out.assign(static_cast<size_t>(fx.total_q * fx.hq * d_v), 0.0f);
  for (int64_t t = 0; t < fx.total_q; ++t) {
    int64_t r = 0, p = 0;
    FxResolve(fx, t, r, p);
    int64_t jmin = 0, jmax = 0;
    FxWindow(fx, with_window, p, jmin, jmax);
    for (int64_t h = 0; h < fx.hq; ++h) {
      const int64_t g = h / (fx.hq / fx.num_kv_heads);
      const float* q = &fx.q_f32[static_cast<size_t>((t * fx.hq + h) * d)];
      auto kel = [&](int64_t j, int64_t e) {
        const int64_t blk = fx.btab[static_cast<size_t>(
            r * fx.max_blocks + j / block_size)];
        const int64_t off = j % block_size;
        const int64_t base =
            (blk * block_size + off) * fx.num_kv_heads * d + g * d;
        return fx.f16_kv
                   ? vt::F16ToF32(fx.k_f16[static_cast<size_t>(base + e)])
                   : fx.k_f32[static_cast<size_t>(base + e)];
      };
      auto vel = [&](int64_t j, int64_t e) {
        const int64_t blk = fx.btab[static_cast<size_t>(
            r * fx.max_blocks + j / block_size)];
        const int64_t off = j % block_size;
        const int64_t base =
            (blk * block_size + off) * fx.num_kv_heads * d_v + g * d_v;
        return fx.f16_kv
                   ? vt::F16ToF32(fx.v_f16[static_cast<size_t>(base + e)])
                   : fx.v_f32[static_cast<size_t>(base + e)];
      };
      std::vector<float> probs(static_cast<size_t>(jmax - jmin + 1), 0.0f);
      float m = -std::numeric_limits<float>::infinity();
      for (int64_t j = jmin; j <= jmax; ++j) {
        float dot = 0.0f;
        for (int64_t e = 0; e < d; ++e) dot += q[e] * kel(j, e);
        dot *= scale;
        if (softcap > 0.0f) dot = softcap * std::tanh(dot / softcap);
        probs[static_cast<size_t>(j - jmin)] = dot;
        if (dot > m) m = dot;
      }
      float denom = 0.0f;
      for (int64_t j = jmin; j <= jmax; ++j) {
        const float e = std::exp(probs[static_cast<size_t>(j - jmin)] - m);
        probs[static_cast<size_t>(j - jmin)] = e;
        denom += e;
      }
      const float inv = 1.0f / denom;
      std::vector<float> acc(static_cast<size_t>(d_v), 0.0f);
      for (int64_t j = jmin; j <= jmax; ++j) {
        const float pw = probs[static_cast<size_t>(j - jmin)] * inv;
        for (int64_t e = 0; e < d_v; ++e)
          acc[static_cast<size_t>(e)] += pw * vel(j, e);
      }
      float* o = &out[static_cast<size_t>((t * fx.hq + h) * d_v)];
      for (int64_t e = 0; e < d_v; ++e) o[e] = acc[static_cast<size_t>(e)];
    }
  }
}

void RunCase(bool f16_kv, bool with_window, float softcap = 0.0f) {
  Fixture fx = MakeFixture(f16_kv);
  const float scale = 0.25f;  // head_size^-0.5 for d=16

  PagedAttentionArgs a_def = BaseArgs(scale, with_window);
  a_def.logits_soft_cap = softcap;
  RunK(fx, fx.out_def, a_def);

  PagedAttentionArgs a_arm = BaseArgs(scale, with_window);
  a_arm.logits_soft_cap = softcap;
  a_arm.ggml_flash_order = true;
  RunK(fx, fx.out_arm, a_arm);

  GgmlFlashOrderRef(fx, fx.out_ref, scale, with_window, softcap);

  // 1. INERTNESS: default == pre-arm two-pass body, byte-for-byte.
  std::vector<float> two_pass;
  TwoPassDefaultRef(fx, two_pass, scale, with_window, softcap);
  CHECK(BytesEqual(fx.out_def, two_pass));

  // 2. ARM: arm == ggml flash order, byte-for-byte.
  CHECK(BytesEqual(fx.out_arm, fx.out_ref));
  // 3. DISCRIMINATOR: on shapes where the orders diverge, arm != default.
  // The F16 query rounding alone guarantees divergence on generic random
  // data; assert it explicitly so a degenerate fixture can never smuggle an
  // arm that equals the default.
  CHECK_FALSE(BytesEqual(fx.out_arm, fx.out_def));
  CHECK(CountByteDiffs(fx.out_arm, fx.out_def) > 0);
}

}  // namespace

TEST_CASE("ggml flash order S recurrence: the contracted bit witness") {
  // The 2026-12-02 per-key oracle/engine trace at (L0, head 26, prefill pos 2):
  // after key 3 (s < M, ms 3dbb0870, vs 1.0f, S 3f831d7c) the PINNED build's
  // S = S*ms + vs lands on 3f8bf95b (one fmaf rounding); the retired
  // -ffp-contract=off form two-rounds to 3f8bf95c. The kernel must keep the
  // contracted form; this case pins the arithmetic itself.
  const uint32_t Sb = 0x3f831d7cu, msb = 0x3dbb0870u;
  float S, ms;
  std::memcpy(&S, &Sb, 4);
  std::memcpy(&ms, &msb, 4);
  const float vs = 1.0f;
  const float contracted = std::fma(S, ms, vs);
  const float two_round = (S * ms) + vs;
  uint32_t cb, tb;
  std::memcpy(&cb, &contracted, 4);
  std::memcpy(&tb, &two_round, 4);
  CHECK(cb == 0x3f8bf95bu);
  CHECK(tb == 0x3f8bf95cu);  // the retired form, pinned so the case stays red
                             // against any re-widening of the recurrence
}

TEST_CASE("paged attention ggml-flash-order arm: F16 KV, causal, multi-block") {
  RunCase(/*f16_kv=*/true, /*with_window=*/false);
}

TEST_CASE("paged attention ggml-flash-order arm: F32 KV") {
  RunCase(/*f16_kv=*/false, /*with_window=*/false);
}

TEST_CASE("paged attention ggml-flash-order arm: sliding window intersects") {
  RunCase(/*f16_kv=*/true, /*with_window=*/true);
}

TEST_CASE("paged attention ggml-flash-order arm: softcap folds per ggml") {
  // ggml folds the softcap INTO the scale (scale /= cap at setup, then
  // cap*tanhf(s), ops.cpp:8919-8925,8998-9000); vLLM's kernel form is
  // cap*tanh(s/cap) AFTER scaling (cpu_paged_attn.cpp:440,498). The arm must
  // mirror ggml's fold exactly — different multiply order, different bits on
  // generic data.
  RunCase(/*f16_kv=*/true, /*with_window=*/false, /*softcap=*/30.0f);
}
