// vllm.cpp ORIGINAL — host f32 ops for the inkling2_loop CPU arm, row
// NEW-CANDIDATE-PORTS W1. See inkling2_loop_ops.h for the oracle line anchors.
#include "vllm/model_executor/models/inkling2_loop_ops.h"
#include "vllm/model_executor/models/inkling2_ggml_dots.h"
#include "vllm/model_executor/models/inkling2_q5k_repack_gemv.h"
#include "vt/quant.h"
#include "vt/device.h"
#include "vt/tensor.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <functional>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <vector>

namespace vllm {
namespace {

// A bounded, persistent row pool. Workers block on a condition variable and a
// caller blocks only on its own completion counter, so concurrent callers
// cannot lose a dispatch. Intentionally leaked: tearing workers down at exit
// would race with in-flight tasks.
class RowPool {
 public:
  static RowPool& Get() {
    static RowPool* pool = new RowPool();
    return *pool;
  }
  void Run(int64_t rows, const std::function<void(int64_t, int64_t)>& body) {
    if (rows <= 0) return;
    if (workers_ <= 1 || rows < 32) {
      body(0, rows);
      return;
    }
    auto state = std::make_shared<State>();
    const int64_t chunk = (rows + workers_ - 1) / workers_;
    state->remaining.store(workers_ - 1, std::memory_order_relaxed);
    for (int w = 1; w < workers_; ++w) {
      const int64_t begin = w * chunk;
      const int64_t end = std::min(begin + chunk, rows);
      std::lock_guard<std::mutex> lk(mu_);
      queue_.push([body, state, begin, end] {
        if (begin < end) body(begin, end);
        Ack(state);
      });
    }
    body(0, std::min(chunk, rows));
    cv_.notify_all();
    std::unique_lock<std::mutex> lk(state->mu);
    state->cv.wait(lk, [&state] {
      return state->remaining.load(std::memory_order_acquire) == 0;
    });
  }

 private:
  struct State {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<int> remaining{0};
  };
  static void Ack(const std::shared_ptr<State>& s) {
    if (s->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      std::lock_guard<std::mutex> lk(s->mu);
      s->cv.notify_all();
    }
  }
  RowPool() {
    int n = 32;
    if (const char* e = std::getenv("VLLM_CPP_CPU_THREADS")) {
      const long v = std::atol(e);
      if (v > 0) n = static_cast<int>(v);
    }
    const long hw = static_cast<long>(std::thread::hardware_concurrency());
    if (hw > 0 && n > hw) n = static_cast<int>(hw);
    workers_ = std::max(1, n);
    for (int w = 1; w < workers_; ++w)
      std::thread([this] { Worker(); }).detach();
  }
  void Worker() {
    while (true) {
      std::function<void()> fn;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return !queue_.empty(); });
        fn = std::move(queue_.front());
        queue_.pop();
      }
      fn();
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::queue<std::function<void()>> queue_;
  int workers_ = 1;
};

// ggml's f32 dot accumulates in double (ggml-cpu/vec.h: typedef double
// ggml_float), so every reduction here does the same before the final cast.
float Dot(const float* w, const float* x, int64_t n) {
  double s = 0.0;
  for (int64_t i = 0; i < n; ++i) s += static_cast<double>(w[i]) * x[i];
  return static_cast<float>(s);
}

void MatVec(float* out, const Inkling2LoopTensor& w, const float* x) {
  Inkling2MatVec(out, w, x);
}

}  // namespace

// Measurement-only tap writer, defined in inkling2_loop_paged.cpp.
void Inkling2TapWrite(const char* name, int64_t layer,
                      const std::vector<float>& v);

void Inkling2MatVec(float* out, const Inkling2LoopTensor& w, const float* x) {
  const int64_t rows = w.shape[0];
  const int64_t cols = w.shape[1];
  if (w.ggml_type == 8 && !w.q8_raw.empty()) {
    // ggml converts the F32 activation row to Q8_0 (ggml-cpu.c:1380-1408)
    // before a mul_mat against a Q8_0 weight, then multiplies quant by
    // quant. Reproduce that path from the stored GGUF quants; a f32 dot
    // over dequantized weights differs by ~1% and cannot pass the gate.
    const int64_t row_bytes = cols / inkling2_dots::kQ8_0Group *
                              inkling2_dots::kQ8_0BlockBytes;
    std::vector<uint8_t> qx(static_cast<size_t>(row_bytes));
    inkling2_dots::QuantizeRowQ8_0(x, cols, qx.data());
    RowPool::Get().Run(rows, [out, &w, row_bytes, &qx, cols](int64_t a, int64_t b) {
      for (int64_t j = a; j < b; ++j)
        out[j] = inkling2_dots::DotQ8_0(
            w.q8_raw.data() + static_cast<size_t>(j * row_bytes), qx.data(), cols);
    });
    return;
  }
  if (!w.bf16_raw.empty()) {
    // ggml's BF16 vec_dot_type is BF16: the F32 activation is rounded to
    // BF16 before the dot. Skipping that step shifts the sink logits by
    // ~5e-4 relative even with bit-identical input and weights.
    std::vector<uint16_t> qx(static_cast<size_t>(cols));
    inkling2_dots::QuantizeRowBf16(x, cols, qx.data());
    RowPool::Get().Run(rows, [out, &w, cols, &qx](int64_t a, int64_t b) {
      for (int64_t j = a; j < b; ++j)
        out[j] = inkling2_dots::DotBf16(
            w.bf16_raw.data() + static_cast<size_t>(j * cols), qx.data(), cols);
    });
    return;
  }
  const float* p = w.Ptr();
  RowPool::Get().Run(rows, [out, p, cols, x](int64_t a, int64_t b) {
    for (int64_t j = a; j < b; ++j)
      out[j] = Inkling2DotF32Vec(p + j * cols, x, cols);
  });
}

void Inkling2MatVecMmla(float* out, const Inkling2LoopTensor& w, const float* x) {
  auto fn = vt::cpu::QuantMmlaVecDot(vt::DType::kQ8_0);
  if (fn == nullptr || w.ggml_type != 8 || w.q8_raw.empty()) {
    Inkling2MatVec(out, w, x);
    return;
  }
  const int64_t rows = w.shape[0];
  const int64_t cols = w.shape[1];
  const size_t row_bytes = static_cast<size_t>(cols / inkling2_dots::kQ8_0Group *
                                               inkling2_dots::kQ8_0BlockBytes);
  std::vector<uint8_t> qx(2 * row_bytes);
  inkling2_dots::QuantizeRowQ8_0(x, cols, qx.data());
  std::memcpy(qx.data() + row_bytes, qx.data(), row_bytes);
  std::vector<uint8_t> wpair(2 * row_bytes);
  float s[32] = {0.0F};
  for (int64_t j = 0; j < rows; ++j) {
    const uint8_t* src = w.q8_raw.data() + static_cast<size_t>(j) * row_bytes;
    std::memcpy(wpair.data(), src, row_bytes);
    std::memcpy(wpair.data() + row_bytes, src, row_bytes);
    fn(static_cast<int>(cols), s, 16, wpair.data(), row_bytes, qx.data(),
       row_bytes, 2);
    out[j] = s[0];
  }
}

void Inkling2BatchedProj(std::vector<float>& out, const Inkling2LoopTensor& w,
                         const Inkling2LoopWeights& owner, const float* act,
                         int64_t tokens) {
  const int64_t rows = w.shape[0];
  const int64_t cols = w.shape[1];
  out.assign(static_cast<size_t>(tokens) * static_cast<size_t>(rows), 0.0F);
  // The oracle's prefill gemm tier: weights in the repack buffer dispatch
  // ggml_gemm_q8_0_4x8_q8_0 (per-8-element partial scale). Eligibility mirrors
  // vt::cpu::QuantRepackEligible plus the runtime ISA gate; anything else
  // keeps the proven per-token arm, unchanged.
  if (w.ggml_type == 8 && !w.q8_raw.empty() && vt::cpu::QuantRepackActive() &&
      rows % 4 == 0 && cols % 32 == 0) {
    if (!owner.q8_repack) owner.q8_repack = std::make_unique<Inkling2LoopWeights::Q8RepackCache>();
    {
      std::lock_guard<std::mutex> lock(owner.q8_repack->mu);
      auto it = owner.q8_repack->entries.find(w.q8_raw.data());
      if (it == owner.q8_repack->entries.end()) {
        std::vector<uint8_t> repacked = w.q8_raw;  // keep the plain bytes intact
        vt::cpu::QuantRepackWeight(vt::DType::kQ8_0, repacked.data(), rows, cols);
        it = owner.q8_repack->entries.emplace(w.q8_raw.data(), std::move(repacked)).first;
      }
      vt::Queue q{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
      void* abytes = const_cast<float*>(act);  // read-only in QuantRepackMatmul
      vt::Tensor at = vt::Tensor::Contiguous(abytes, vt::DType::kF32, q.device,
                                             {tokens, cols});
      // The cache owns the bytes; QuantRepackMatmul only reads them.
      void* wbytes = const_cast<uint8_t*>(it->second.data());
      vt::Tensor bt = vt::Tensor::Contiguous(wbytes, vt::DType::kF32,
                                             q.device, {rows, cols});
      bt.dtype = vt::DType::kQ8_0;
      bt.repacked = true;
      vt::Tensor ot = vt::Tensor::Contiguous(out.data(), vt::DType::kF32,
                                             q.device, {tokens, rows});
      vt::cpu::QuantRepackMatmul(ot, at, bt);
    }
    return;
  }
  // Non-repackable weights (NVFP4, BF16, Q5_K, small rows): the proven
  // per-token arms, in the same shape-selection the token-major code used.
  for (int64_t t = 0; t < tokens; ++t) {
    float* dst = out.data() + static_cast<size_t>(t) * static_cast<size_t>(rows);
    if (w.ggml_type == 8 && !w.q8_raw.empty())
      Inkling2MatVecMmla(dst, w, act + static_cast<size_t>(t) * static_cast<size_t>(cols));
    else
      Inkling2MatVec(dst, w, act + static_cast<size_t>(t) * static_cast<size_t>(cols));
  }
}

void Inkling2RmsNorm(float* out, const float* x, const float* w, int64_t rows,
                     int64_t dim, float eps) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * dim;
    double sum = 0.0;
    for (int64_t i = 0; i < dim; ++i) {
      // ggml squares in f32 and widens the ROUNDED product (ops.cpp
      // rms_norm: sum += (ggml_float)(x[i00] * x[i00])); a double square
      // skips the f32 rounding and drifts the sum by one ULP.
      const float sq = xr[i] * xr[i];
      sum += static_cast<double>(sq);
    }
    const float rms = std::sqrt(static_cast<float>(sum / dim) + eps);
    // ggml_rms_norm multiplies by the reciprocal scale (ops.cpp rms_norm:
    // ggml_vec_scale_f32 with 1/sqrtf(ms+eps)); a division rounds differently.
    const float inv = 1.0F / rms;
    for (int64_t i = 0; i < dim; ++i) out[r * dim + i] = (xr[i] * inv) * w[i];
  }
}

static float GgmlVExpfLane(float x);

void Inkling2AttnRes(float* out, const std::vector<const float*>& sources,
                     const float* last, const float* queries, int64_t queries_n,
                     int64_t tokens, int64_t dim, int64_t tap_layer) {
  const int64_t n = static_cast<int64_t>(sources.size()) + 1;
  const float inv_scale = 1.0F / std::sqrt(static_cast<float>(dim));
  // One normalized source row per (source, token). ggml_rms_norm with eps 1e-6
  // and no weight: x / sqrt(mean(x^2) + 1e-6).
  std::vector<float> norm(static_cast<size_t>(n * tokens * dim));
  for (int64_t s = 0; s < n; ++s) {
    const float* row = s < static_cast<int64_t>(sources.size())
                           ? sources[static_cast<size_t>(s)]
                           : last;
    for (int64_t t = 0; t < tokens; ++t) {
      const float* x = row + t * dim;
      double sum = 0.0;
      for (int64_t d = 0; d < dim; ++d) {
        const float sq = x[d] * x[d];
        sum += static_cast<double>(sq);
      }
      const float rms = std::sqrt(static_cast<float>(sum / dim) + 1e-6F);
      float* y = norm.data() + (s * tokens + t) * dim;
      // ggml_rms_norm scales by the reciprocal (memcpy + ggml_vec_scale_f32
      // with 1/sqrtf(mean+eps)); a division rounds differently.
      const float inv = 1.0F / rms;
      for (int64_t d = 0; d < dim; ++d) y[d] = x[d] * inv;
    }
  }
  if (tap_layer >= 0 && std::getenv("VT_INKLING2_TAPS_OUT") != nullptr) {
    Inkling2TapWrite("mix_states", tap_layer, norm);
  }
  // out[q, t, d] = softmax_q,n(score) weighted sum of normalized sources.
  std::vector<float> logits(static_cast<size_t>(n));
  std::vector<float> probs(static_cast<size_t>(n));
  for (int64_t q = 0; q < queries_n; ++q) {
    const float* query = queries + q * dim;
    for (int64_t t = 0; t < tokens; ++t) {
      float maxv = -std::numeric_limits<float>::infinity();
      for (int64_t s = 0; s < n; ++s) {
        // The scores mul_mat dispatches ggml_vec_dot_f32; its NEON branch is
        // transcribed bit-exactly by Inkling2DotF32Vec (wave 7). The double
        // Dot here flipped the softmax probabilities by one ULP.
        logits[static_cast<size_t>(s)] =
            Inkling2DotF32Vec(norm.data() + (s * tokens + t) * dim, query,
                              dim) *
            inv_scale;
        maxv = std::max(maxv, logits[static_cast<size_t>(s)]);
      }
      // ggml_soft_max_ext (ops.cpp): wp = wp*scale, max, then
      // ggml_vec_soft_max_f32 — groups of four ggml_v_expf lanes summed
      // pairwise in double (vaddvq order (e0+e1)+(e2+e3)), scalar expf tail;
      // finally probs = exp * (1.0/sum) as one rounded reciprocal multiply,
      // NOT a per-element division.
      std::vector<float> ex(static_cast<size_t>(n));
      double z = 0.0;
      int64_t s4 = 0;
      for (; s4 + 4 <= n; s4 += 4) {
        float e[4];
        for (int l = 0; l < 4; ++l)
          e[l] = GgmlVExpfLane(
              logits[static_cast<size_t>(s4 + l)] - maxv);
        const float t0 = e[0] + e[1];
        const float t1 = e[2] + e[3];
        z += static_cast<double>(t0 + t1);
        for (int l = 0; l < 4; ++l)
          ex[static_cast<size_t>(s4 + l)] = e[l];
      }
      for (int64_t s = s4; s < n; ++s) {
        const float v = std::exp(logits[static_cast<size_t>(s)] - maxv);
        z += static_cast<double>(v);
        ex[static_cast<size_t>(s)] = v;
      }
      const float rsum = static_cast<float>(1.0 / z);
      for (int64_t s = 0; s < n; ++s)
        probs[static_cast<size_t>(s)] =
            ex[static_cast<size_t>(s)] * rsum;
      if (tap_layer >= 0 && std::getenv("VT_INKLING2_TAPS_OUT") != nullptr)
        Inkling2TapWrite("mix_probs", tap_layer, probs);
      // ggml's mul_mat result is [n_queries, n_embd, n_tokens] with the
      // QUERY axis fastest (ne[0]=n_queries). Store element (query q, dim d)
      // at q + d*queries_n, not q*dim + d. The final mul_mat is a vec_dot
      // over the n states whose executed kernel is ggml_vec_dot_f32 itself,
      // NOT a plain ascending fma chain: the executed binary contracts each
      // 4-element group as fmul then fadd (products rounded first) and runs
      // a <=3 remainder as explicit fma. At n<=2 both forms coincide — that
      // is why the n<=2 mixes validated bitwise — and at n=4 they diverge
      // (892/2304 ULP at il12). Inkling2DotF32Vec reproduces the executed
      // binary bit-exactly (probe: 80000/80000 cases at n=1..40 against the
      // live libggml-cpu.so).
      float* o = out + static_cast<size_t>(t * queries_n * dim);
      std::vector<float> col(static_cast<size_t>(n));
      for (int64_t d = 0; d < dim; ++d) {
        const int64_t oi = q + d * queries_n;
        for (int64_t s = 0; s < n; ++s) {
          const float* y = norm.data() + (s * tokens + t) * dim;
          col[static_cast<size_t>(s)] = y[static_cast<size_t>(d)];
        }
        o[static_cast<size_t>(oi)] =
            Inkling2DotF32Vec(col.data(), probs.data(), n);
      }
    }
  }
}

// One lane of ggml_v_expf's aarch64 NEON branch (ggml-cpu/vec.h:1184),
// reproduced with scalar fused ops; vfmaq(a,b,c) = a + b*c and
// vfmsq(a,b,c) = a - b*c round exactly as the scalar fma forms below.
static float GgmlVExpfLane(float x) {
  auto bits_of = [](float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
  };
  auto float_of = [](uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  };
  const float r = 0x1.8p23F;
  const float z = std::fma(x, 0x1.715476p+0F, r);
  const float nf = z - r;
  const float b = std::fma(-nf, 0x1.7f7d1cp-20F,
                           std::fma(-nf, 0x1.62e4p-1F, x));
  const uint32_t zbits = bits_of(z);
  const uint32_t ebits = zbits << 23;
  const float k = float_of(ebits + bits_of(1.0F));
  const float an = std::fabs(nf);
  const bool big = an > 126.0F;
  const float u = b * b;
  const float pa = std::fma(0x1.555e66p-3F, b, 0x1.fffdb6p-2F);
  const float pb = std::fma(0x1.0e4020p-7F, b, 0x1.573e2ep-5F);
  const float j = std::fma(std::fma(pb, u, pa), u, 0x1.ffffecp-1F * b);
  const float fast = std::fma(j, k, k);
  if (!big) return fast;
  const uint32_t d = nf <= 0.0F ? 0x82000000u : 0u;
  const float s1 = float_of(0x7f000000u + d);
  const float s2 = float_of(ebits - d);
  if (an > 192.0F) return s1 * s1;
  return big ? std::fma(s2, s2, j) * s1 : fast;
}

void Inkling2Control(float* out, const float* cur, const float* msg,
                     const Inkling2LoopTensor& down,
                     const Inkling2LoopTensor& gain,
                     const Inkling2LoopTensor& forget, int64_t tokens,
                     int64_t dim, int64_t rank) {
  std::vector<float> pair(static_cast<size_t>(2 * dim));
  std::vector<float> hidden(static_cast<size_t>(rank));
  std::vector<float> g(static_cast<size_t>(dim));
  std::vector<float> f(static_cast<size_t>(dim));
  for (int64_t t = 0; t < tokens; ++t) {
    const float* c = cur + t * dim;
    const float* m = msg + t * dim;
    // ggml_concat stacks cur and message along dim 1 -> (dim, 2, tokens);
    // ggml_rms_norm then normalizes over ne00 = dim, so each HALF carries its
    // own rms (ops.cpp:4269-4289) and only afterwards is the gate reshaped to
    // (2*dim, tokens). Normalizing the joint 2*dim row is a different op.
    // Scale form matches ggml: mean = float(sum/ne00) with a double sum of
    // f32-rounded squares, scale = 1/sqrtf(mean + eps), y = x*scale.
    auto rms_half = [dim](const float* x, float* y) {
      double sum = 0.0;
      for (int64_t i = 0; i < dim; ++i) {
        const float sq = x[i] * x[i];
        sum += static_cast<double>(sq);
      }
      const float mean = static_cast<float>(sum / dim);
      const float scale = 1.0F / std::sqrt(mean + 1e-6F);
      for (int64_t i = 0; i < dim; ++i) y[i] = x[i] * scale;
    };
    rms_half(c, pair.data());
    rms_half(m, pair.data() + dim);
    MatVec(hidden.data(), down, pair.data());
    MatVec(g.data(), gain, hidden.data());
    MatVec(f.data(), forget, hidden.data());
    float* o = out + t * dim;
    for (int64_t i = 0; i < dim; ++i) {
      o[i] = (c[i] - std::tanh(f[static_cast<size_t>(i)]) * c[i]) +
             std::tanh(g[static_cast<size_t>(i)]) * m[i];
    }
  }
}

void Inkling2Clip(float* out, const float* x, const float* scale,
                  int64_t rows, int64_t dim, float threshold) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * dim;
    const float* sr = scale != nullptr ? scale + r * dim : nullptr;
    double sum = 0.0;
    for (int64_t d = 0; d < dim; ++d) {
      const float v = sr != nullptr ? xr[d] * sr[d] : xr[d];
      // ggml's l2_norm squares in f32 and widens the ROUNDED product
      // (ops.cpp:4675); a double square skips the f32 rounding step.
      const float sq = v * v;
      sum += static_cast<double>(sq);
    }
    // ggml folds clip into ggml_scale(l2_norm(cur, t), t): the l2_norm op
    // multiplies by the reciprocal 1/fmaxf(sqrtf(sum), t) (ops.cpp:4680) and
    // the scale op multiplies by t as a second rounded step. Two rounded
    // multiplies, not one fused factor.
    const float inv =
        1.0F / std::fmax(std::sqrt(static_cast<float>(sum)), threshold);
    for (int64_t d = 0; d < dim; ++d) {
      const float v = sr != nullptr ? xr[d] * sr[d] : xr[d];
      out[r * dim + d] = (v * inv) * threshold;
    }
  }
}

void Inkling2ConvStep(float* hist, float* out, const float* cur,
                      const float* weight, const float* dynamic,
                      int64_t channels, int64_t n_heads, int64_t n_conv,
                      int64_t stride) {
  // Callers may pass the SAME buffer as cur and out (the post-conv steps do).
  // Snapshot the input before writing out: the state store must hold cur, not
  // the amplified (cur + conv) * scale result, or the recurrence diverges.
  const std::vector<float> cur_copy(cur, cur + channels);
  cur = cur_copy.data();

  // window[lag] = hist[lag] for lag < n_conv-1, else the current token.
  std::vector<float> window(static_cast<size_t>(n_conv * channels));
  for (int64_t lag = 0; lag < n_conv - 1; ++lag)
    std::memcpy(window.data() + lag * channels,
                hist + lag * stride, sizeof(float) * static_cast<size_t>(channels));
  std::memcpy(window.data() + (n_conv - 1) * channels, cur,
              sizeof(float) * static_cast<size_t>(channels));
  // ggml's executed chain (inkling2.cpp:281-324): ggml_ssm_conv accumulates
  // the STATIC taps in f32, one channel row at a time (ops.cpp
  // ggml_compute_forward_ssm_conv_f32: sumf is float, taps in window order);
  // the dynamic taps are then added as per-lag f32 tensor adds in lag order
  // (inkling2.cpp:309-322), then the residual add and the ggml_scale. Staged
  // f32, not a fused f64 sum.
  for (int64_t c = 0; c < channels; ++c) {
    float sum = 0.0F;
    for (int64_t lag = 0; lag < n_conv; ++lag)
      // GGUF dims [n_conv, channels] are stored reversed row-major
      // [channels, n_conv]: element (channel c, tap lag) is c*n_conv + lag.
      sum += window[static_cast<size_t>(lag * channels + c)] *
             weight[static_cast<size_t>(c * n_conv + lag)];
    out[c] = sum;
  }
  if (dynamic != nullptr) {
    const int64_t head_dim_c = channels / n_heads;
    for (int64_t c = 0; c < channels; ++c) {
      const int64_t head = c / head_dim_c;
      // lag runs over taps in tap order; window row (n_conv-1-lag) is the
      // input at time t-lag... matching llama.cpp's view at offset
      // (n_conv-1-lag) paired with dynamic tap lag (inkling2.cpp:311-313).
      for (int64_t lag = 0; lag < n_conv; ++lag) {
        out[c] += window[static_cast<size_t>((n_conv - 1 - lag) * channels + c)] *
                  dynamic[static_cast<size_t>(head * n_conv + lag)];
      }
    }
  }
  // ggml_scale(cur + out, 1/sqrt((dynamic ? 2 : 1)*n_conv + 1)).
  const float scale =
      1.0F / std::sqrt(static_cast<float>((dynamic != nullptr ? 2 : 1) * n_conv + 1));
  for (int64_t c = 0; c < channels; ++c) out[c] = (cur[c] + out[c]) * scale;
  // Roll the state: the last n_conv-1 inputs become the new history.
  for (int64_t lag = 0; lag < n_conv - 2; ++lag)
    std::memcpy(hist + lag * stride, hist + (lag + 1) * stride,
                sizeof(float) * static_cast<size_t>(channels));
  if (n_conv >= 2)
    std::memcpy(hist + (n_conv - 2) * stride, cur,
                sizeof(float) * static_cast<size_t>(channels));
}


// Transcription of ggml_vec_dot_f32's non-SVE NEON branch
// (ggml-cpu/vec.cpp:11, vec.cpp:105-152: GGML_F32_STEP=16, GGML_F32_EPR=4,
// four f32 accumulator vectors, GGML_F32x4_REDUCE pairwise tree, then the
// scalar leftovers). This is the kernel ggml's flash_attn_ext executes for
// the score dot when the K cache is F32 (ggml-cpu.c:219-224:
// vec_dot = ggml_vec_dot_f32, vec_dot_type = F32, so Q is not converted).
// The double-accumulating Dot above is the scalar (GGML_SIMD-off) fallback
// and differs from the executed NEON form by 1-ULP dust, which was the
// wave-7 att_raw defect. Validated bitwise 7680/7680 cases against the
// live libggml-cpu.so of the pinned tap build (abca69200), including the
// fmul+fadd groups-of-4 and explicit-fma tail of the executed binary.
float Inkling2DotF32Vec(const float* x, const float* y, int64_t n) {
  constexpr int64_t kStep = 16;  // GGML_F32_STEP
  constexpr int64_t kEpr = 4;    // GGML_F32_EPR
  constexpr int64_t kArr = kStep / kEpr;  // GGML_F32_ARR
  float sumf = 0.0F;
  const int64_t np = n & ~(kStep - 1);
  float sum[kArr][kEpr] = {};
  for (int64_t i = 0; i < np; i += kStep) {
    for (int64_t j = 0; j < kArr; ++j) {
      for (int64_t l = 0; l < kEpr; ++l) {
        sum[j][l] =
            std::fma(x[i + j * kEpr + l], y[i + j * kEpr + l], sum[j][l]);
      }
    }
  }
  // GGML_F32x4_REDUCE: vaddq pairs, then GGML_F32x4_REDUCE_ONE (vaddvq_f32).
  for (int64_t l = 0; l < kEpr; ++l) sum[0][l] += sum[2][l];
  for (int64_t l = 0; l < kEpr; ++l) sum[1][l] += sum[3][l];
  for (int64_t l = 0; l < kEpr; ++l) sum[0][l] += sum[1][l];
  sumf = (sum[0][0] + sum[0][1]) + (sum[0][2] + sum[0][3]);
  // Leftovers: the executed binary groups them by 4 as fmul then fadd
  // (no contraction) and runs the <=3 remainder as explicit fma.
  int64_t i = np;
  for (; i + kEpr <= n; i += kEpr) {
    const float p0 = x[i] * y[i];
    const float p1 = x[i + 1] * y[i + 1];
    const float p2 = x[i + 2] * y[i + 2];
    const float p3 = x[i + 3] * y[i + 3];
    sumf = sumf + p0;
    sumf = p1 + sumf;
    sumf = p2 + sumf;
    sumf = sumf + p3;
  }
  for (; i < n; ++i) sumf = std::fma(x[i], y[i], sumf);
  return sumf;
}

// ggml_vec_dot_f16_f32's GGML_SIMD branch (ggml-cpu/vec.cpp:425-449): the
// F16 key is widened to F32 and dotted with ggml_vec_dot_f32 in 64-element
// chunks, with the chunk results accumulated in ggml_float (double) and a
// final scalar ggml_float tail. The K argument holds F16-rounded values
// already (the emulated cache), so widening is the identity here.
float Inkling2DotF16F32(const float* x, const float* y, int64_t n) {
  double sumf = 0.0;
  int64_t i = 0;
  for (; i + 64 <= n; i += 64)
    sumf += static_cast<double>(Inkling2DotF32Vec(x + i, y + i, 64));
  if (i < n) {
    sumf += static_cast<double>(Inkling2DotF32Vec(x + i, y + i, n - i));
    i = n;
  }
  return static_cast<float>(sumf);
}

void Inkling2AttentionStep(float* out, const float* q,
                           const std::vector<const float*>& keys,
                           const std::vector<const float*>& vals,
                           const float* bias, int64_t heads, int64_t kv_heads,
                           int64_t head_dim, int64_t n_kv, float scale) {
  // Mirror ggml_compute_forward_flash_attn_ext_f16_one_chunk
  // (ggml/src/ggml-cpu/ops.cpp:8970): the oracle runs attention through
  // ggml_flash_attn_ext, not an explicit softmax. The mask is F16, the scale
  // is applied inside the kernel, and the sink is a single zero-logit cell
  // applied after the key loop. Online softmax keeps a running max and
  // denominator and rescales the accumulated V on a new maximum.
  using inkling2_dots::F16FromF32;
  using inkling2_dots::F32FromF16;
  const int64_t group = heads / kv_heads;  // GQA: contiguous q-head groups
  for (int64_t h = 0; h < heads; ++h) {
    const int64_t kh = h / group;
    const float* qh = q + h * head_dim;
    float acc[256] = {0.0F};
    float M = -std::numeric_limits<float>::infinity();
    float S = 0.0F;
    for (int64_t j = 0; j < n_kv; ++j) {
      const float mv = F32FromF16(F16FromF32(bias[j * heads + h]));
      if (mv == -std::numeric_limits<float>::infinity()) continue;
      // The flash K tensor is the F16 cache row, so the executed score dot
      // is ggml_vec_dot_f16_f32 (ggml-cpu.c:226-230), which widens the F16
      // key to F32 in 64-element chunks and sums the chunk results in
      // double (vec.cpp:425-449). Our cache rows already hold the
      // F16-rounded values.
      float s = Inkling2DotF16F32(keys[static_cast<size_t>(j)] + kh * head_dim,
                                  qh, head_dim) *
                scale;
      s += mv;
      const float Mold = M;
      float ms = 1.0F;
      float vs = 1.0F;
      if (s > M) {
        M = s;
        ms = std::exp(Mold - M);
        for (int64_t d = 0; d < head_dim; ++d) acc[d] *= ms;
      } else {
        vs = std::exp(s - M);
      }
      const float* v = vals[static_cast<size_t>(j)] + kh * head_dim;
      for (int64_t d = 0; d < head_dim; ++d)
        acc[static_cast<size_t>(d)] = std::fma(v[d], vs, acc[static_cast<size_t>(d)]);
      // The pinned oracle build compiles with the default
      // -ffp-contract=fast, so this recurrence executes as one fmaf; this
      // tree builds with -ffp-contract=off, hence the explicit fma.
      S = std::fma(S, ms, vs);
    }
    float ss = 0.0F;  // oracle passes a zero sink tensor to build_attn
    float ms = 1.0F;
    float vs = 1.0F;
    if (ss > M) {
      ms = std::exp(M - ss);
      M = ss;
      for (int64_t d = 0; d < head_dim; ++d) acc[d] *= ms;
    } else {
      vs = std::exp(ss - M);
    }
    // The oracle's SINK recurrence executes UNFUSED (mul-then-add), unlike
    // the key-loop recurrence above, which the same build contracts to fmaf
    // (bit-proven against the executed binary, wave 10): with
    // S_last=0x1.04c1bep+1 and ms=0x1.50a42cp-1 the two forms round
    // differently and the oracle takes the unfused value.
    // -ffp-contract=off keeps this site unfused.
    S = S * ms + vs;
    float* oh = out + h * head_dim;
    const float inv = S == 0.0F ? 0.0F : 1.0F / S;
    for (int64_t d = 0; d < head_dim; ++d) oh[d] = acc[d] * inv;
  }
}

// One repack-tier Q8_0 expert matmul (tokens == 1): mul_mat_id on a
// repack-buffer Q8_0 tensor executes the 4x8 gemm/gemv tier with the runtime
// nearest-even activation quantization (repack.cpp:5253 dispatch;
// forward_mul_mat_id from_float = quantize_row_q8_0), NOT the f32-master
// scalar dot and NOT the vec_dot_q8_0_q8_0_generic block tier.
// vt::cpu::QuantRepackMatmul is the bit-proven transcription of both executed
// tiers (PROCESS wave-4 bitproof: 4096/4096 gemm, 1024/1024 gemv, bitwise vs
// the live tap-build library). The scratch buffers are caller-owned so a
// decode loop never reallocates; the repacked experts live in the layer's\n// q8_expert_repack cache.
void Inkling2ExpertQ8Matmul(float* dst, const Inkling2LoopLayerWeights& layer,
                            const std::vector<uint8_t>& q8_raw,
                            int64_t expert, int64_t rows, int64_t cols,
                            const float* x, std::vector<uint8_t>& scratch,
                            std::vector<float>& rows_out) {
  const uint8_t* wbytes = nullptr;
  const size_t row_bytes = static_cast<size_t>(
      cols / inkling2_dots::kQ8_0Group * inkling2_dots::kQ8_0BlockBytes);
  if (!layer.q8_expert_repack) {
    layer.q8_expert_repack =
        std::make_unique<Inkling2LoopLayerWeights::Q8ExpertRepackCache>();
  }
  {
    std::lock_guard<std::mutex> lock(layer.q8_expert_repack->mu);
    auto key = std::make_pair(reinterpret_cast<const void*>(q8_raw.data()),
                              static_cast<int64_t>(expert));
    auto it = layer.q8_expert_repack->entries.find(key);
    if (it == layer.q8_expert_repack->entries.end()) {
      scratch.resize(static_cast<size_t>(rows) * row_bytes);
      std::memcpy(scratch.data(),
                  q8_raw.data() + static_cast<size_t>(expert) * rows * row_bytes,
                  static_cast<size_t>(rows) * row_bytes);
      vt::cpu::QuantRepackWeight(vt::DType::kQ8_0, scratch.data(), rows, cols);
      it = layer.q8_expert_repack->entries.emplace(key, scratch).first;
    }
    wbytes = it->second.data();
  }
  rows_out.assign(static_cast<size_t>(rows), 0.0F);
  vt::Queue q{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  vt::Tensor at = vt::Tensor::Contiguous(const_cast<float*>(x), vt::DType::kF32,
                                         q.device, {1, cols});
  // The cache owns the bytes; QuantRepackMatmul only reads them.
  vt::Tensor bt = vt::Tensor::Contiguous(
      const_cast<uint8_t*>(wbytes), vt::DType::kF32, q.device, {rows, cols});
  bt.dtype = vt::DType::kQ8_0;
  bt.repacked = true;
  vt::Tensor ot = vt::Tensor::Contiguous(rows_out.data(), vt::DType::kF32,
                                         q.device, {1, rows});
  vt::cpu::QuantRepackMatmul(ot, at, bt);
  std::memcpy(dst, rows_out.data(), static_cast<size_t>(rows) * sizeof(float));
}


// Wave 15: lazily repacked Q5_K gate/up expert bytes for the transcribed
// q5_Kx8 gemv tier. The oracle's mul_mat_id over these repack-buffer
// weights executes repack_q5_K_to_q5_K_8_bl(8) (ggml-cpu/repack.cpp:3730,
// make_block_q5_Kx8 :3349) plus ggml_gemv_q5_K_8x8_q8_K for the 1-row
// decode graphs (arch/arm/repack.cpp:1198, dispatch :4659); the reference
// vec_dot tier differs by 1-ULP dust that flipped near-ties (wave 14).
// Our MoE computes per-token (m=1), so the gemv tier is the executed regime
// for every graph we issue; the M>3 gemm tier is not reached.
// Keyed by expert index, owned by the layer weights (map nodes are stable),
// same discipline as the Q8_0 cache above.
const uint8_t* Inkling2Q5KRepackedGateUp(const Inkling2LoopLayerWeights& w,
                                         int64_t expert, int64_t rows,
                                         int64_t cols) {
  if (!w.q5k_expert_repack) {
    w.q5k_expert_repack =
        std::make_unique<Inkling2LoopLayerWeights::Q5KExpertRepackCache>();
  }
  std::lock_guard<std::mutex> lock(w.q5k_expert_repack->mu);
  auto it = w.q5k_expert_repack->entries.find(expert);
  if (it == w.q5k_expert_repack->entries.end()) {
    const int64_t nblocks = cols / inkling2_dots::kQK8K;
    const size_t row_bytes =
        static_cast<size_t>(nblocks) * inkling2_dots::kQ5KBlockBytes;
    std::vector<uint8_t> repacked(static_cast<size_t>(rows / 8) *
                                  static_cast<size_t>(nblocks) * 1408);
    inkling2_q5k::RepackQ5KExpert(
        w.gate_up_exps.q5k_raw.data() +
            static_cast<size_t>(expert) * rows * row_bytes,
        rows, cols, repacked.data());
    it = w.q5k_expert_repack->entries.emplace(expert, std::move(repacked)).first;
  }
  return it->second.data();
}

void Inkling2Moe(float* out, const float* x, const Inkling2LoopLayerWeights& w,
                 const Inkling2LoopParams& p, int64_t tap_layer) {
  const int64_t hidden = p.hidden;
  const int64_t ne = p.experts;
  const int64_t k = p.topk;
  const int64_t inter = p.expert_ff;
  std::vector<float> logits(static_cast<size_t>(ne));
  std::vector<float> probs(static_cast<size_t>(ne));
  std::vector<float> selection(static_cast<size_t>(ne));
  // expert_router_f32=true (inkling2.cpp:129): the router weight stays F32 in
  // the GGUF, so ggml's F32 traits run the NEON ggml_vec_dot_f32 branch
  // (ggml-cpu.c:219-224), not the double-accumulating scalar fallback the
  // generic Inkling2MatVec f32 arm implements.
  {
    const float* rw = w.ffn_gate_inp.Ptr();
    RowPool::Get().Run(ne, [out = logits.data(), rw, x, hidden](int64_t a,
                                                                 int64_t b) {
      for (int64_t e = a; e < b; ++e)
        out[e] = Inkling2DotF32Vec(rw + e * hidden, x, hidden);
    });
  }
  for (int64_t e = 0; e < ne; ++e) {
    probs[static_cast<size_t>(e)] =
        1.0F / (1.0F + std::exp(-logits[static_cast<size_t>(e)]));
    selection[static_cast<size_t>(e)] =
        probs[static_cast<size_t>(e)] + w.exp_probs_b.Ptr()[e];
  }
  std::vector<int64_t> idx(static_cast<size_t>(ne));
  for (int64_t e = 0; e < ne; ++e) idx[static_cast<size_t>(e)] = e;
  std::partial_sort(idx.begin(), idx.begin() + static_cast<size_t>(k), idx.end(),
                    [&](int64_t a, int64_t b) {
                      if (selection[static_cast<size_t>(a)] ==
                          selection[static_cast<size_t>(b)])
                        return a < b;
                      return selection[static_cast<size_t>(a)] >
                             selection[static_cast<size_t>(b)];
                    });
  std::vector<float> weights(static_cast<size_t>(k));
  double sum = 0.0;
  for (int64_t j = 0; j < k; ++j) {
    weights[static_cast<size_t>(j)] = probs[static_cast<size_t>(idx[static_cast<size_t>(j)])];
    sum += weights[static_cast<size_t>(j)];
  }
  // ggml executes ggml_sum_rows (double accumulate, f32 store) then
  // ggml_scale_bias(wsum, 1.0f, eps) then an f32 ggml_div — so the sum and
  // the eps add round to f32 first and each weight divides in f32, unlike a
  // single double-precision division (llama-graph.cpp:2492-2513).
  const float denom = static_cast<float>(sum) + 1e-20F;
  const bool scale_w = p.route_scale != 0.0F && p.route_scale != 1.0F;
  for (int64_t j = 0; j < k; ++j) {
    float nw = weights[static_cast<size_t>(j)] / denom;
    if (scale_w) nw *= p.route_scale;
    weights[static_cast<size_t>(j)] = nw;
  }

  std::fill(out, out + hidden, 0.0F);
  std::vector<float> gate(static_cast<size_t>(inter));
  std::vector<float> up(static_cast<size_t>(inter));
  std::vector<float> act(static_cast<size_t>(inter));
  std::vector<float> down(static_cast<size_t>(hidden));
  // NVFP4 experts: ggml quantizes the activation to Q8_0 and dots quant by
  // quant (ggml-cpu/quants.c:335). The per-expert sidecar scale is applied
  // after the dot; resident f32 masters cannot match this arithmetic.
  const bool nvfp4 = !w.gate_up_exps.nvfp4_raw.empty() &&
                     !w.down_exps.nvfp4_raw.empty();
  const bool q5k = !w.gate_up_exps.q5k_raw.empty();
  const bool down_q8 = !w.down_exps.q8_raw.empty();
  // Q8_0 expert weights (this artifact stores them on tail layers 20..23).
  // Eligibility mirrors Inkling2BatchedProj: the runtime ISA gate plus shape
  // divisibility; anything else keeps the proven arms, unchanged.
  const bool gu_q8 = w.gate_up_exps.ggml_type == 8 &&
                     !w.gate_up_exps.q8_raw.empty() &&
                     vt::cpu::QuantRepackActive() && (2 * inter) % 4 == 0 &&
                     hidden % inkling2_dots::kQ8_0Group == 0;
  const bool dn_q8_seam =
      w.down_exps.ggml_type == 8 && !w.down_exps.q8_raw.empty() &&
      vt::cpu::QuantRepackActive() && hidden % 4 == 0 &&
      inter % inkling2_dots::kQ8_0Group == 0;
  // Q5_K gate/up experts: the transcribed repack+gemv tier, gated on the
  // same DotProd HWCAP probe the kernel needs and on the repack layout
  // predicate (repack_q5_K_to_q5_K_8_bl refuses rows % 8 or cols % 8).
  const bool gu_q5k_seam = q5k && inkling2_q5k::GemvActive() &&
                           (2 * inter) % 8 == 0 && hidden % 256 == 0;
  std::vector<uint8_t> q8_scratch;
  std::vector<float> q8_rows;
  // Reused gate/up gemv output (decode loop never reallocates).
  std::vector<float> q5k_gu_out;
  const int64_t q5_row_bytes = hidden / inkling2_dots::kQK8K *
                               inkling2_dots::kQ5KBlockBytes;
  const int64_t q8_row_bytes = inter / inkling2_dots::kQ8_0Group *
                               inkling2_dots::kQ8_0BlockBytes;
  std::vector<uint8_t> qx_k(static_cast<size_t>(hidden / inkling2_dots::kQK8K *
                                                inkling2_dots::kQ8KBlockBytes));
  if (q5k) inkling2_dots::QuantizeRowQ8_K(x, hidden, qx_k.data());
  const int64_t gu_row_bytes = hidden / inkling2_dots::kNvfp4Group *
                               inkling2_dots::kNvfp4BlockBytes;
  const int64_t dw_row_bytes = inter / inkling2_dots::kNvfp4Group *
                               inkling2_dots::kNvfp4BlockBytes;
  std::vector<uint8_t> qx(static_cast<size_t>(hidden / inkling2_dots::kQ8_0Group *
                                              inkling2_dots::kQ8_0BlockBytes));
  if (nvfp4) inkling2_dots::QuantizeRowQ8_0(x, hidden, qx.data());
  const bool taps = std::getenv("VT_INKLING2_TAPS_OUT") != nullptr;
  std::vector<float> t_gu(static_cast<size_t>(taps ? k * 2 * inter : 0));
  std::vector<float> t_si(static_cast<size_t>(taps ? k * inter : 0));
  std::vector<float> t_dn(static_cast<size_t>(taps ? k * hidden : 0));
  std::vector<float> t_wt(static_cast<size_t>(taps ? k * hidden : 0));
  for (int64_t j = 0; j < k; ++j) {
    const int64_t e = idx[static_cast<size_t>(j)];
    const float* gu = w.gate_up_exps.Ptr() + (e * 2 * inter) * hidden;
    const float* dw = w.down_exps.Ptr() + (e * hidden) * inter;
    if (gu_q5k_seam) {
      // One transcribed gemv over all 2*inter gate/up rows of expert e.
      // The activation is the same nearest-even Q8_K quantizer the oracle
      // dispatches (quantize_row_q8_K; bitwise-proven ours-vs-lib 339012/339012).
      const uint8_t* repacked =
          Inkling2Q5KRepackedGateUp(w, e, 2 * inter, hidden);
      q5k_gu_out.resize(static_cast<size_t>(2 * inter));
      inkling2_q5k::GemvQ5K8x8Q8K(static_cast<int>(hidden),
                                  static_cast<int>(2 * inter),
                                  q5k_gu_out.data(), repacked, qx_k.data());
      std::memcpy(gate.data(), q5k_gu_out.data(),
                  static_cast<size_t>(inter) * sizeof(float));
      std::memcpy(up.data(), q5k_gu_out.data() + inter,
                  static_cast<size_t>(inter) * sizeof(float));
    } else if (gu_q8) {
      // Rows [0, inter) are gate, [inter, 2*inter) are up in one matmul.
      Inkling2ExpertQ8Matmul(gate.data(), w, w.gate_up_exps.q8_raw, e,
                             2 * inter, hidden, x, q8_scratch, q8_rows);
      std::memcpy(up.data(), gate.data() + inter,
                  static_cast<size_t>(inter) * sizeof(float));
    } else {
    RowPool::Get().Run(inter, [&](int64_t a, int64_t b) {
      for (int64_t i = a; i < b; ++i) {
        if (nvfp4) {
          const uint8_t* raw = w.gate_up_exps.nvfp4_raw.data() +
              static_cast<size_t>((e * 2 * inter + i) * gu_row_bytes);
          const uint8_t* raw_up = raw + static_cast<size_t>(inter * gu_row_bytes);
          const float sc = w.gate_up_exps.nvfp4_scale[static_cast<size_t>(e)];
          gate[static_cast<size_t>(i)] =
              inkling2_dots::DotNvfp4Q8_0(raw, qx.data(), hidden) * sc;
          up[static_cast<size_t>(i)] =
              inkling2_dots::DotNvfp4Q8_0(raw_up, qx.data(), hidden) * sc;
        } else if (q5k) {
          const uint8_t* raw = w.gate_up_exps.q5k_raw.data() +
              static_cast<size_t>((e * 2 * inter + i) * q5_row_bytes);
          const uint8_t* raw_up = raw + static_cast<size_t>(inter * q5_row_bytes);
          gate[static_cast<size_t>(i)] = inkling2_dots::DotQ5_KQ8_K(raw, qx_k.data(), hidden);
          up[static_cast<size_t>(i)] = inkling2_dots::DotQ5_KQ8_K(raw_up, qx_k.data(), hidden);
        } else {
          gate[static_cast<size_t>(i)] = Dot(gu + i * hidden, x, hidden);
          up[static_cast<size_t>(i)] = Dot(gu + (inter + i) * hidden, x, hidden);
        }
      }
    });
    }
    // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb).
    // ggml executes each beta scale as TWO rounded f32 multiplies via
    // ggml_scale(ggml_tanh(ggml_scale(v, 1/beta)), beta)
    // (llama-graph.cpp:2636-2643), i.e. tanh(v * fl(1/beta)) * beta — a
    // divide-by-beta rounds differently from multiply-by-reciprocal.
    const float invb = 1.0F / p.situ_beta;
    const float invl =
        p.situ_linear_beta > 0.0F ? 1.0F / p.situ_linear_beta : 0.0F;
    for (int64_t i = 0; i < inter; ++i) {
      const float g = gate[static_cast<size_t>(i)];
      const float u = up[static_cast<size_t>(i)];
      float a = std::tanh(g * invb) * p.situ_beta *
                (1.0F / (1.0F + std::exp(-g)));
      a *= p.situ_linear_beta > 0.0F
               ? std::tanh(u * invl) * p.situ_linear_beta
               : u;
      act[static_cast<size_t>(i)] = a;
    }
    if (taps) {
      std::memcpy(t_gu.data() + (static_cast<size_t>(j) * 2 * inter), gate.data(), static_cast<size_t>(inter) * sizeof(float));
      std::memcpy(t_gu.data() + (static_cast<size_t>(j) * 2 + 1) * inter, up.data(), static_cast<size_t>(inter) * sizeof(float));
      std::memcpy(t_si.data() + static_cast<size_t>(j) * inter, act.data(), static_cast<size_t>(inter) * sizeof(float));
    }
    if (dn_q8_seam) {
      Inkling2ExpertQ8Matmul(down.data(), w, w.down_exps.q8_raw, e, hidden,
                             inter, act.data(), q8_scratch, q8_rows);
    } else {
    std::vector<uint8_t> qact(static_cast<size_t>(inter / inkling2_dots::kQ8_0Group *
                                                  inkling2_dots::kQ8_0BlockBytes));
    if (nvfp4 || down_q8) inkling2_dots::QuantizeRowQ8_0(act.data(), inter, qact.data());
    RowPool::Get().Run(hidden, [&](int64_t a, int64_t b) {
      for (int64_t r = a; r < b; ++r) {
        if (nvfp4) {
          const uint8_t* raw = w.down_exps.nvfp4_raw.data() +
              static_cast<size_t>((e * hidden + r) * dw_row_bytes);
          const float sc = w.down_exps.nvfp4_scale[static_cast<size_t>(e)];
          down[static_cast<size_t>(r)] =
              inkling2_dots::DotNvfp4Q8_0(raw, qact.data(), inter) * sc;
        } else if (down_q8) {
          const uint8_t* raw = w.down_exps.q8_raw.data() +
              static_cast<size_t>((e * hidden + r) * q8_row_bytes);
          down[static_cast<size_t>(r)] = inkling2_dots::DotQ8_0(raw, qact.data(), inter);
        } else {
          down[static_cast<size_t>(r)] = Dot(dw + r * inter, act.data(), inter);
        }
      }
    });
    }
    const float wt = weights[static_cast<size_t>(j)];
    for (int64_t r = 0; r < hidden; ++r) {
      if (taps) {
        t_dn[static_cast<size_t>(j * hidden + r)] = down[static_cast<size_t>(r)];
        t_wt[static_cast<size_t>(j * hidden + r)] = wt * down[static_cast<size_t>(r)];
      }
      out[r] += wt * down[static_cast<size_t>(r)];
    }
  }
  if (taps) {
    Inkling2TapWrite("moe_logits", tap_layer, logits);
    Inkling2TapWrite("moe_probs", tap_layer, probs);
    Inkling2TapWrite("moe_sel", tap_layer, selection);
    Inkling2TapWrite("moe_weights", tap_layer, weights);
    Inkling2TapWrite("moe_gate_up", tap_layer, t_gu);
    Inkling2TapWrite("moe_situ", tap_layer, t_si);
    Inkling2TapWrite("moe_down", tap_layer, t_dn);
    Inkling2TapWrite("moe_weighted", tap_layer, t_wt);
  }
}

}  // namespace vllm
