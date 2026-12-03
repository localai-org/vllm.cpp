// vllm.cpp ORIGINAL — host f32 ops for the inkling2_loop CPU arm, row
// NEW-CANDIDATE-PORTS W1. See inkling2_loop_ops.h for the oracle line anchors.
#include "vllm/model_executor/models/inkling2_loop_ops.h"
#include "vllm/model_executor/models/inkling2_ggml_dots.h"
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
    for (int64_t j = a; j < b; ++j) out[j] = Dot(p + j * cols, x, cols);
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
    for (int64_t i = 0; i < dim; ++i)
      sum += static_cast<double>(xr[i]) * xr[i];
    const float rms = std::sqrt(static_cast<float>(sum / dim) + eps);
    // ggml_rms_norm multiplies by the reciprocal scale (ops.cpp rms_norm:
    // ggml_vec_scale_f32 with 1/sqrtf(ms+eps)); a division rounds differently.
    const float inv = 1.0F / rms;
    for (int64_t i = 0; i < dim; ++i) out[r * dim + i] = (xr[i] * inv) * w[i];
  }
}

void Inkling2AttnRes(float* out, const std::vector<const float*>& sources,
                     const float* last, const float* queries, int64_t queries_n,
                     int64_t tokens, int64_t dim) {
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
      for (int64_t d = 0; d < dim; ++d)
        sum += static_cast<double>(x[d]) * x[d];
      const float rms = std::sqrt(static_cast<float>(sum / dim) + 1e-6F);
      float* y = norm.data() + (s * tokens + t) * dim;
      for (int64_t d = 0; d < dim; ++d) y[d] = x[d] / rms;
    }
  }
  // out[q, t, d] = softmax_q,n(score) weighted sum of normalized sources.
  std::vector<float> logits(static_cast<size_t>(n));
  std::vector<float> probs(static_cast<size_t>(n));
  for (int64_t q = 0; q < queries_n; ++q) {
    const float* query = queries + q * dim;
    for (int64_t t = 0; t < tokens; ++t) {
      float maxv = -std::numeric_limits<float>::infinity();
      for (int64_t s = 0; s < n; ++s) {
        logits[static_cast<size_t>(s)] =
            Dot(norm.data() + (s * tokens + t) * dim, query, dim) * inv_scale;
        maxv = std::max(maxv, logits[static_cast<size_t>(s)]);
      }
      double z = 0.0;
      for (int64_t s = 0; s < n; ++s)
        z += std::exp(logits[static_cast<size_t>(s)] - maxv);
      for (int64_t s = 0; s < n; ++s)
        probs[static_cast<size_t>(s)] =
            static_cast<float>(std::exp(logits[static_cast<size_t>(s)] - maxv) / z);
      // ggml's mul_mat result is [n_queries, n_embd, n_tokens] with the
      // QUERY axis fastest (ne[0]=n_queries). Store element (query q, dim d)
      // at q + d*queries_n, not q*dim + d.
      float* o = out + static_cast<size_t>(t * queries_n * dim);
      for (int64_t d = 0; d < dim; ++d) o[static_cast<size_t>(q + d * queries_n)] = 0.0F;
      for (int64_t s = 0; s < n; ++s) {
        const float* y = norm.data() + (s * tokens + t) * dim;
        const float ps = probs[static_cast<size_t>(s)];
        for (int64_t d = 0; d < dim; ++d)
          o[static_cast<size_t>(q + d * queries_n)] += ps * y[d];
      }
    }
  }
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
    // ggml_concat along dim 1, then rms_norm over the 2*dim row (eps 1e-6).
    std::memcpy(pair.data(), c, sizeof(float) * static_cast<size_t>(dim));
    std::memcpy(pair.data() + dim, m, sizeof(float) * static_cast<size_t>(dim));
    double sum = 0.0;
    for (int64_t i = 0; i < 2 * dim; ++i)
      sum += static_cast<double>(pair[static_cast<size_t>(i)]) *
             pair[static_cast<size_t>(i)];
    const float rms = std::sqrt(static_cast<float>(sum / (2 * dim)) + 1e-6F);
    for (int64_t i = 0; i < 2 * dim; ++i) pair[static_cast<size_t>(i)] /= rms;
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
      sum += static_cast<double>(v) * v;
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
    S = std::fma(S, ms, vs);
    float* oh = out + h * head_dim;
    const float inv = S == 0.0F ? 0.0F : 1.0F / S;
    for (int64_t d = 0; d < head_dim; ++d) oh[d] = acc[d] * inv;
  }
}

void Inkling2Moe(float* out, const float* x, const Inkling2LoopLayerWeights& w,
                 const Inkling2LoopParams& p) {
  const int64_t hidden = p.hidden;
  const int64_t ne = p.experts;
  const int64_t k = p.topk;
  const int64_t inter = p.expert_ff;
  std::vector<float> logits(static_cast<size_t>(ne));
  std::vector<float> probs(static_cast<size_t>(ne));
  std::vector<float> selection(static_cast<size_t>(ne));
  MatVec(logits.data(), w.ffn_gate_inp, x);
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
  for (int64_t j = 0; j < k; ++j)
    weights[static_cast<size_t>(j)] =
        static_cast<float>(weights[static_cast<size_t>(j)] /
                           (sum + 1e-20)) *
        p.route_scale;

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
  for (int64_t j = 0; j < k; ++j) {
    const int64_t e = idx[static_cast<size_t>(j)];
    const float* gu = w.gate_up_exps.Ptr() + (e * 2 * inter) * hidden;
    const float* dw = w.down_exps.Ptr() + (e * hidden) * inter;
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
    // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb).
    for (int64_t i = 0; i < inter; ++i) {
      const float g = gate[static_cast<size_t>(i)];
      const float u = up[static_cast<size_t>(i)];
      float a = p.situ_beta * std::tanh(g / p.situ_beta) *
                (1.0F / (1.0F + std::exp(-g)));
      a *= p.situ_linear_beta > 0.0F
               ? p.situ_linear_beta * std::tanh(u / p.situ_linear_beta)
               : u;
      act[static_cast<size_t>(i)] = a;
    }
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
    const float wt = weights[static_cast<size_t>(j)];
    for (int64_t r = 0; r < hidden; ++r) out[r] += wt * down[static_cast<size_t>(r)];
  }
}

}  // namespace vllm
