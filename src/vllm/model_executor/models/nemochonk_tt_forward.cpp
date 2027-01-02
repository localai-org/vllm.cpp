// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) W4: the Tenstorrent forward
// arm. See nemochonk_tt_forward.h for the contract, the staging table and the
// dtype policy; this file mirrors NemoChonkForward
// (nemochonk_forward.cpp:534-638) stage for stage, and every device op is a
// landed W1-W3 registration reached through the public vt:: seam (no new OpId,
// no change to src/vt/).
//
// The arm stages host-vector in / device-op / host-vector out per stage - the
// W3 composition driver's recipe at model scale. It makes no residency or
// performance claim: the reachability gate is correctness (token-exact greedy
// decode vs the CPU arm), and the staged carriers (host o_norm, host
// decay/beta, host wide-residual scalars) are the recorded default, not a
// defect.
#include "vllm/model_executor/models/nemochonk_tt_forward.h"
#include "vllm/model_executor/models/nemochonk_mtp.h"
#include "vllm/model_executor/models/nemochonk_weights.h"  // the W6 deferred residency ops

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "vt/backend.h"
#include "vt/device.h"  // the DeviceType the FP8 staging helpers name
#include "vt/fp8_kv.h"  // the E4M3 codec + the UE8M0 group quant + the FP8 row formats
#include "vt/ops.h"
#include "vt/tensor.h"

namespace vllm {
namespace {

using vt::Device;
using vt::DType;
using vt::Queue;
using vt::Tensor;

// The CPU arm's rounding helper (nemochonk_forward.cpp:40). Static there, so
// mirrored here; NemoChonkBf16Round is the exported primitive.
void RoundVec(std::vector<float>* v, NemoChonkDType dtype) {
  if (dtype == NemoChonkDType::kF32) return;
  for (float& x : *v) x = NemoChonkBf16Round(x);
}

inline float Sigmoid(float x) { return 1.0F / (1.0F + std::exp(-x)); }
inline float Silu(float x) { return x * Sigmoid(x); }
// torch F.softplus(x, beta=1, threshold=20): linear above the threshold.
inline float Softplus(float x) {
  return x > 20.0F ? x : std::log1p(std::exp(x));
}

// ─── device staging ─────────────────────────────────────────────────────────

// One device buffer holding a copied host vector, f32 on the wire (the dtype
// policy is in the header: the model dtype's rounding points live on the host
// copies at the CPU store sites, not in the device wire dtype).
class DevBuffer {
 public:
  DevBuffer(vt::Backend& backend, Queue& q, const std::vector<float>& host,
            std::initializer_list<int64_t> shape)
      : backend_(backend), mem_(backend.Alloc(host.size() * sizeof(float))) {
    backend_.Copy(q, mem_, host.data(), host.size() * sizeof(float));
    tensor_ = Tensor::Contiguous(mem_, DType::kF32, q.device, shape);
  }
  // An integer (i32) variant for the conv/recurrence index tensors.
  DevBuffer(vt::Backend& backend, Queue& q, const std::vector<int32_t>& host,
            std::initializer_list<int64_t> shape)
      : backend_(backend), mem_(backend.Alloc(host.size() * sizeof(int32_t))) {
    backend_.Copy(q, mem_, host.data(), host.size() * sizeof(int32_t));
    tensor_ = Tensor::Contiguous(mem_, DType::kI32, q.device, shape);
  }
  // i64 for ReshapeAndCache's slot mapping (the op's recorded dtype).
  DevBuffer(vt::Backend& backend, Queue& q, const std::vector<int64_t>& host,
            std::initializer_list<int64_t> shape)
      : backend_(backend), mem_(backend.Alloc(host.size() * sizeof(int64_t))) {
    backend_.Copy(q, mem_, host.data(), host.size() * sizeof(int64_t));
    tensor_ = Tensor::Contiguous(mem_, DType::kI64, q.device, shape);
  }
  ~DevBuffer() { backend_.Free(mem_); }
  DevBuffer(const DevBuffer&) = delete;
  DevBuffer& operator=(const DevBuffer&) = delete;
  // Non-const: several ops mutate their INPUT tensors in place (the conv
  // state writeback), so every operand hands out Tensor&.
  Tensor& tensor() { return tensor_; }
  void Download(Queue& q, std::vector<float>* host) const {
    backend_.Copy(q, host->data(), mem_, host->size() * sizeof(float));
  }
  void Download(Queue& q, std::vector<int32_t>* host) const {
    backend_.Copy(q, host->data(), mem_, host->size() * sizeof(int32_t));
  }

 private:
  vt::Backend& backend_;
  void* mem_;
  Tensor tensor_;
};

// One device output buffer: allocated (contents undefined until the op writes
// it), downloaded once. Every helper synchronizes before its download, the
// W1 kSigmoidBiasTopK arm's pattern.
class DevOut {
 public:
  DevOut(vt::Backend& backend, Queue& q, size_t floats,
         std::initializer_list<int64_t> shape)
      : backend_(backend), mem_(backend.Alloc(floats * sizeof(float))),
        host_(floats, 0.0F) {
    tensor_ = Tensor::Contiguous(mem_, DType::kF32, q.device, shape);
  }
  ~DevOut() { backend_.Free(mem_); }
  DevOut(const DevOut&) = delete;
  DevOut& operator=(const DevOut&) = delete;
  Tensor& tensor() { return tensor_; }
  std::vector<float>& host() { return host_; }
  void SyncDownload(Queue& q) {
    backend_.Synchronize(q);
    backend_.Copy(q, host_.data(), mem_, host_.size() * sizeof(float));
  }

 private:
  vt::Backend& backend_;
  void* mem_;
  Tensor tensor_;
  std::vector<float> host_;
};

// The i32 twin of DevOut: the DSA selection's indices/counts come back as
// kI32 (the op's recorded dtype, ops.h:2838).
class DevOutI32 {
 public:
  DevOutI32(vt::Backend& backend, Queue& q, size_t n,
            std::initializer_list<int64_t> shape)
      : backend_(backend), mem_(backend.Alloc(n * sizeof(int32_t))), host_(n, 0) {
    tensor_ = Tensor::Contiguous(mem_, DType::kI32, q.device, shape);
  }
  ~DevOutI32() { backend_.Free(mem_); }
  DevOutI32(const DevOutI32&) = delete;
  DevOutI32& operator=(const DevOutI32&) = delete;
  Tensor& tensor() { return tensor_; }
  std::vector<int32_t>& host() { return host_; }
  void SyncDownload(Queue& q) {
    backend_.Synchronize(q);
    backend_.Copy(q, host_.data(), mem_, host_.size() * sizeof(int32_t));
  }

 private:
  vt::Backend& backend_;
  void* mem_;
  Tensor tensor_;
  std::vector<int32_t> host_;
};

// The byte twin of DevBuffer: the FP8 packed rows stage VERBATIM (one byte
// per element, row-major) — the staging rule the W9 byte path exists for, so
// no value conversion touches the cache bytes.
class DevBufferBytes {
 public:
  DevBufferBytes(vt::Backend& backend, Queue& q, const std::vector<uint8_t>& host,
                 std::initializer_list<int64_t> shape)
      : backend_(backend), mem_(backend.Alloc(host.size())) {
    backend_.Copy(q, mem_, host.data(), host.size());
    tensor_ = Tensor::Contiguous(mem_, DType::kI8, q.device, shape);
  }
  ~DevBufferBytes() { backend_.Free(mem_); }
  DevBufferBytes(const DevBufferBytes&) = delete;
  DevBufferBytes& operator=(const DevBufferBytes&) = delete;
  Tensor& tensor() { return tensor_; }

 private:
  vt::Backend& backend_;
  void* mem_;
  Tensor tensor_;
};

// The bf16 staging twin: host u16 bits verbatim (kBF16), the model dtype's
// rounding already applied at the host copy.
class DevBufferBf16 {
 public:
  DevBufferBf16(vt::Backend& backend, Queue& q, const std::vector<uint16_t>& host,
                std::initializer_list<int64_t> shape)
      : backend_(backend), mem_(backend.Alloc(host.size() * sizeof(uint16_t))) {
    backend_.Copy(q, mem_, host.data(), host.size() * sizeof(uint16_t));
    tensor_ = Tensor::Contiguous(mem_, DType::kBF16, q.device, shape);
  }
  ~DevBufferBf16() { backend_.Free(mem_); }
  DevBufferBf16(const DevBufferBf16&) = delete;
  DevBufferBf16& operator=(const DevBufferBf16&) = delete;
  Tensor& tensor() { return tensor_; }

 private:
  vt::Backend& backend_;
  void* mem_;
  Tensor tensor_;
};

// The bf16 twin of DevOut: the sdpa consumer's output comes back kBF16 (the
// pin op's declared output dtype, the composition's rounding point).
class DevOutBf16 {
 public:
  DevOutBf16(vt::Backend& backend, Queue& q, size_t n,
             std::initializer_list<int64_t> shape)
      : backend_(backend), mem_(backend.Alloc(n * sizeof(uint16_t))), host_(n, 0) {
    tensor_ = Tensor::Contiguous(mem_, DType::kBF16, q.device, shape);
  }
  ~DevOutBf16() { backend_.Free(mem_); }
  DevOutBf16(const DevOutBf16&) = delete;
  DevOutBf16& operator=(const DevOutBf16&) = delete;
  Tensor& tensor() { return tensor_; }
  std::vector<uint16_t>& host() { return host_; }
  void SyncDownload(Queue& q) {
    backend_.Synchronize(q);
    backend_.Copy(q, host_.data(), mem_, host_.size() * sizeof(uint16_t));
  }

 private:
  vt::Backend& backend_;
  void* mem_;
  Tensor tensor_;
  std::vector<uint16_t> host_;
};

// ─── device stages (one wrapper per landed registration) ────────────────────

// kEmbedding: out[t,:] = table[ids[t],:]. The stream replication that follows
// is a data movement with no registration - host-staged in the caller.
std::vector<float> EmbeddingTT(vt::Backend& be, Queue& q,
                               const std::vector<float>& table, int64_t vocab,
                               int64_t hidden,
                               const std::vector<int32_t>& ids) {
  DevBuffer t_table(be, q, table, {vocab, hidden});
  DevBuffer t_ids(be, q, ids, {static_cast<int64_t>(ids.size())});
  DevOut out(be, q, static_cast<size_t>(ids.size() * hidden), {static_cast<int64_t>(ids.size()), hidden});
  vt::Embedding(q, out.tensor(), t_table.tensor(), t_ids.tensor());
  out.SyncDownload(q);
  return std::move(out.host());
}

// kMatmulBT: out[M,N] = x[M,K] @ w[N,K]^T - the CPU NemoChonkLinear
// orientation. Rounds to the model dtype at the CPU Linear's rounding point
// (nemochonk_forward.cpp:101). `stage_dtype` is the DTYPE THE CPU STAGE ROUNDS
// TO: kF32 for the stages the CPU arm runs at kF32 (the decay/beta
// projections and the router logits), the model dtype elsewhere.
std::vector<float> LinearTT(vt::Backend& be, Queue& q, const std::vector<float>& x,
                            int64_t m, const std::vector<float>& w, int64_t k,
                            int64_t n, NemoChonkDType stage_dtype) {
  DevBuffer t_x(be, q, x, {m, k});
  DevBuffer t_w(be, q, w, {n, k});
  DevOut out(be, q, static_cast<size_t>(m * n), {m, n});
  vt::MatmulBT(q, out.tensor(), t_x.tensor(), t_w.tensor());
  out.SyncDownload(q);
  std::vector<float> result = std::move(out.host());
  RoundVec(&result, stage_dtype);
  return result;
}

// kCausalConv1dFwd over ONE sequence, fresh conv state, no bias - the mixer's
// conv has none (CausalConvSilu, nemochonk_forward.cpp:69), the W3 S2 shape.
// Rounded to the model dtype where the CPU rounds each silu store.
std::vector<float> ConvSiluTT(vt::Backend& be, Queue& q,
                              const std::vector<float>& x, int64_t tokens,
                              const std::vector<float>& w, int64_t channels,
                              int64_t kernel, NemoChonkDType dtype) {
  const std::vector<float> state(static_cast<size_t>(channels * (kernel - 1)), 0.0F);
  const std::vector<int32_t> qsl{0, static_cast<int32_t>(tokens)};
  const std::vector<int32_t> his{0};
  DevBuffer t_x(be, q, x, {tokens, channels});
  DevBuffer t_w(be, q, w, {channels, kernel});
  DevBuffer t_s(be, q, state, {1, channels, kernel - 1});
  DevBuffer t_q(be, q, qsl, {static_cast<int64_t>(qsl.size())});
  DevBuffer t_h(be, q, his, {1});
  DevOut out(be, q, static_cast<size_t>(tokens * channels), {tokens, channels});
  vt::CausalConv1dArgs args;
  args.silu_activation = true;
  vt::CausalConv1dFwd(q, out.tensor(), t_x.tensor(), t_w.tensor(), /*bias=*/nullptr,
                      t_s.tensor(), t_q.tensor(), t_h.tensor(), args);
  out.SyncDownload(q);
  std::vector<float> result = std::move(out.host());
  RoundVec(&result, dtype);
  return result;
}

// kGdpDeltaRule over ONE sequence, fed the conv outputs RAW - the op
// host-normalizes q/k (the recorded W2 pin adaptation, exactly what the
// fork's prefill does, gdp.py:190-201). Fresh f32 state; the state IS f32 on
// the CPU arm too, so this stage is a pure device mirror. g/beta are the f32
// op inputs the host derivation produced (ops.h:4189 convention).
std::vector<float> GdpDeltaRuleTT(vt::Backend& be, Queue& q,
                                  const std::vector<float>& q_conv,
                                  const std::vector<float>& k_conv,
                                  const std::vector<float>& v_conv,
                                  const std::vector<float>& g,
                                  const std::vector<float>& beta, int64_t tokens,
                                  int64_t heads, int64_t householder,
                                  int64_t qk_dim, int64_t v_dim,
                                  float scale) {
  const std::vector<float> state(static_cast<size_t>(heads * v_dim * qk_dim), 0.0F);
  const std::vector<int32_t> qsl{0, static_cast<int32_t>(tokens)};
  DevBuffer t_q(be, q, q_conv, {tokens, heads, qk_dim});
  DevBuffer t_k(be, q, k_conv, {tokens, heads, householder, qk_dim});
  DevBuffer t_v(be, q, v_conv, {tokens, heads, householder, v_dim});
  DevBuffer t_g(be, q, g, {tokens, heads});
  DevBuffer t_b(be, q, beta, {tokens, heads, householder});
  DevBuffer t_s(be, q, state, {1, heads, v_dim, qk_dim});
  DevBuffer t_x(be, q, qsl, {static_cast<int64_t>(qsl.size())});
  DevOut out(be, q, static_cast<size_t>(tokens * heads * v_dim),
             {tokens, heads, v_dim});
  vt::GdnArgs args;
  args.scale = scale;
  vt::GdpDeltaRule(q, out.tensor(), t_q.tensor(), t_k.tensor(), t_v.tensor(),
                   t_g.tensor(), t_b.tensor(), t_s.tensor(), t_x.tensor(), args);
  out.SyncDownload(q);
  return std::move(out.host());
}

// kClampSquareRelu over a [rows, cols] activation: out =
// relu(clamp*tanh(x/clamp))^2 in f32, rounded on store. The op's single
// store-rounding carries both of the CPU arm's round_clamped arms at kF32
// (where they are the identity); the experts' pre-square bf16 rounding is the
// header's recorded adaptation.
std::vector<float> ClampSquareReluTT(vt::Backend& be, Queue& q,
                                     const std::vector<float>& x, int64_t rows,
                                     int64_t cols, float clamp,
                                     NemoChonkDType dtype) {
  DevBuffer t_x(be, q, x, {rows, cols});
  DevOut out(be, q, static_cast<size_t>(rows * cols), {rows, cols});
  vt::ClampSquareRelu(q, out.tensor(), t_x.tensor(), clamp);
  out.SyncDownload(q);
  std::vector<float> result = std::move(out.host());
  RoundVec(&result, dtype);
  return result;
}

// kRmsNorm, the whole-row form - serves the trunk norms, the final norm and
// the MoE latent norm (it does NOT serve the mixer's 64-wide o_norm groups;
// that stays host, see O_normHost below).
std::vector<float> RmsNormTT(vt::Backend& be, Queue& q, const std::vector<float>& x,
                             int64_t rows, const std::vector<float>& weight,
                             double eps, NemoChonkDType dtype) {
  const int64_t cols = static_cast<int64_t>(weight.size());
  DevBuffer t_x(be, q, x, {rows, cols});
  DevBuffer t_w(be, q, weight, {cols});
  DevOut out(be, q, static_cast<size_t>(rows * cols), {rows, cols});
  vt::RmsNormArgs args;
  args.eps = static_cast<float>(eps);
  args.gemma = false;
  vt::RmsNorm(q, out.tensor(), t_x.tensor(), t_w.tensor(), args);
  out.SyncDownload(q);
  std::vector<float> result = std::move(out.host());
  RoundVec(&result, dtype);
  return result;
}

// kLayerNorm, the biased mean-subtracting form - the two indexer norms run it
// (indexer.py:608 q_input_norm(3072), :624 k_norm(128); a LayerNorm, NOT the
// trunk RMSNorm). Rounded to the model dtype at the CPU arm's store point
// (nemochonk_forward.cpp:468).
std::vector<float> LayerNormTT(vt::Backend& be, Queue& q,
                               const std::vector<float>& x, int64_t rows,
                               const std::vector<float>& weight,
                               const std::vector<float>& bias, double eps,
                               NemoChonkDType dtype) {
  const int64_t cols = static_cast<int64_t>(weight.size());
  DevBuffer t_x(be, q, x, {rows, cols});
  DevBuffer t_w(be, q, weight, {cols});
  DevBuffer t_b(be, q, bias, {cols});
  DevOut out(be, q, static_cast<size_t>(rows * cols), {rows, cols});
  vt::LayerNormArgs args;
  args.eps = static_cast<float>(eps);
  vt::LayerNorm(q, out.tensor(), t_x.tensor(), &t_w.tensor(), &t_b.tensor(), args);
  out.SyncDownload(q);
  std::vector<float> result = std::move(out.host());
  RoundVec(&result, dtype);
  return result;
}

// kAdd: the routed + shared expert combine (the CPU arm's update loop,
// nemochonk_forward.cpp:623-624). No rounding after - the wide write rounds.
std::vector<float> AddTT(vt::Backend& be, Queue& q, const std::vector<float>& a,
                         const std::vector<float>& b, int64_t rows,
                         int64_t cols) {
  DevBuffer t_a(be, q, a, {rows, cols});
  DevBuffer t_b(be, q, b, {rows, cols});
  DevOut out(be, q, static_cast<size_t>(rows * cols), {rows, cols});
  vt::Add(q, out.tensor(), t_a.tensor(), t_b.tensor());
  out.SyncDownload(q);
  return std::move(out.host());
}

// kMulScalar: the routed_scale 3.16 multiply on the renormalized router
// weights (the W1 arm's routed-scale carrier). A f32 multiply either way, so
// the result is bit-identical to the CPU arm's (weight / sum) * scale.
std::vector<float> MulScalarTT(vt::Backend& be, Queue& q,
                               const std::vector<float>& x, int64_t rows,
                               int64_t cols, double scalar) {
  DevBuffer t_x(be, q, x, {rows, cols});
  DevOut out(be, q, static_cast<size_t>(rows * cols), {rows, cols});
  vt::MulScalar(q, out.tensor(), t_x.tensor(), scalar);
  out.SyncDownload(q);
  return std::move(out.host());
}

// kSigmoidBiasTopK: the SELECTION. The op adds `bias` to its "logits" input
// and top-k's the sum (weights returned from the unbiased input are discarded
// here - the host post-processing recomputes them from the ids). Feeding the
// op the SIGMOID SCORES as its logit input makes the selected key
// scores+identity-bias exactly NemoChonkRouter's score-space key; a config in
// logit space feeds the raw logits; a config with no bias feeds scores with a
// zero bias (the op requires an [E] bias tensor). The selection rounds the
// keys to bf16 on the substrate (the recorded W1 constraint); an exact-tie
// swap is that arm's recorded envelope, not a new one.
std::vector<int32_t> RouterSelectTT(vt::Backend& be, Queue& q,
                                    const std::vector<float>& keys,
                                    const std::vector<float>& bias, int64_t tokens,
                                    int64_t experts, int64_t top_k) {
  DevBuffer t_keys(be, q, keys, {tokens, experts});
  DevBuffer t_bias(be, q, bias, {experts});
  DevOut weights(be, q, static_cast<size_t>(tokens * top_k), {tokens, top_k});
  std::vector<int32_t> ids(static_cast<size_t>(tokens * top_k), 0);
  DevBuffer t_ids(be, q, ids, {tokens, top_k});
  vt::SigmoidBiasTopK(q, weights.tensor(), t_ids.tensor(), t_keys.tensor(),
                      t_bias.tensor(), static_cast<int>(top_k));
  be.Synchronize(q);
  t_ids.Download(q, &ids);
  return ids;
}

// ─── host stages (each names why no registration serves it) ─────────────────

// The o_norm group RMS (the CPU arm's RmsNormGroups, nemochonk_forward.cpp
// :47-64, at group_size = v_head_dim): norm_before_gate = false =>
// norm(core * silu(gate)) (layernorm.py:374-389). HOST because
// kRmsNormGatedGroup has no TT registration and kRmsNorm reduces the whole
// row - the W3 Owed carrier. The o_norm weight is PER HEAD ([heads*v_dim]);
// the group's head index is r % heads, the indexing the W3 stage table
// isolated at T > 1.
void O_normHost(const std::vector<float>& core, const std::vector<float>& gate,
                const std::vector<float>& weight, int64_t tokens, int64_t heads,
                int64_t v_dim, double eps, NemoChonkDType dtype,
                std::vector<float>* out) {
  const int64_t rows = tokens * heads;
  out->assign(static_cast<size_t>(rows * v_dim), 0.0F);
  for (int64_t r = 0; r < rows; ++r) {
    float ss = 0.0F;
    for (int64_t d = 0; d < v_dim; ++d) {
      const float value = core[static_cast<size_t>(r * v_dim + d)] *
                          Silu(gate[static_cast<size_t>(r * v_dim + d)]);
      ss += value * value;
      (*out)[static_cast<size_t>(r * v_dim + d)] = value;
    }
    const float rstd =
        1.0F / std::sqrt(ss / static_cast<float>(v_dim) + static_cast<float>(eps));
    const size_t wbase = static_cast<size_t>((r % heads) * v_dim);
    for (int64_t d = 0; d < v_dim; ++d) {
      float& cell = (*out)[static_cast<size_t>(r * v_dim + d)];
      cell = dtype == NemoChonkDType::kF32
                 ? cell * rstd * weight[wbase + static_cast<size_t>(d)]
                 : NemoChonkBf16Round(cell * rstd * weight[wbase + static_cast<size_t>(d)]);
    }
  }
}

}  // namespace

// ─── the mixer (nemochonk_forward.cpp:187-247, the W3 recipe) ───────────────

namespace {

std::vector<float> GdpTT(vt::Backend& be, Queue& q, const NemoChonkConfig& c,
                         const NemoChonkGdpWeights& w,
                         const std::vector<float>& x, int64_t tokens,
                         NemoChonkDType dtype) {
  const int64_t hidden = c.dim;
  const int64_t heads = c.gdp.n_v_heads;
  const int64_t qk_dim = c.gdp.qk_head_dim;
  const int64_t v_dim = c.gdp.v_head_dim;
  const int64_t householder = c.gdp.num_householder;
  const int64_t kernel = c.gdp.conv_kernel_size;
  const int64_t q_width = c.gdp.n_qk_heads * qk_dim;
  const int64_t k_width = c.gdp.n_qk_heads * householder * qk_dim;
  const int64_t v_width = heads * householder * v_dim;
  const int64_t gate_width = heads * v_dim;

  // S1: the projections (kMatmulBT), rounded at the CPU Linear's point.
  const std::vector<float> q_raw = LinearTT(be, q, x, tokens, w.wq, hidden, q_width, dtype);
  const std::vector<float> k_raw = LinearTT(be, q, x, tokens, w.wk, hidden, k_width, dtype);
  const std::vector<float> v_raw = LinearTT(be, q, x, tokens, w.wv, hidden, v_width, dtype);
  const std::vector<float> gate = LinearTT(be, q, x, tokens, w.wo_gate, hidden, gate_width, dtype);

  // S2: the causal conv + SiLU drives (kCausalConv1dFwd, fresh state).
  const std::vector<float> q_conv = ConvSiluTT(be, q, q_raw, tokens, w.q_conv, q_width, kernel, dtype);
  const std::vector<float> k_conv = ConvSiluTT(be, q, k_raw, tokens, w.k_conv, k_width, kernel, dtype);
  const std::vector<float> v_conv = ConvSiluTT(be, q, v_raw, tokens, w.v_conv, v_width, kernel, dtype);

  // S3: decay/beta HOST (f32, the GDN op-input convention, ops.h:4189). The
  // two projections run on device (kMatmulBT) at kF32 - f32 because the CPU
  // Linear for them runs at NemoChonkDType::kF32
  // (nemochonk_forward.cpp:214-217), NOT the model dtype.
  const std::vector<float> decay_raw = LinearTT(be, q, x, tokens, w.w_decay, hidden, heads, NemoChonkDType::kF32);
  const std::vector<float> beta_raw = LinearTT(be, q, x, tokens, w.w_beta, hidden, heads * householder, NemoChonkDType::kF32);
  std::vector<float> g(static_cast<size_t>(tokens * heads));
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t h = 0; h < heads; ++h) {
      const float decay = decay_raw[static_cast<size_t>(t * heads + h)];
      float log_decay = -std::exp(w.a_log[static_cast<size_t>(h)]) *
                        Softplus(decay + w.dt_bias[static_cast<size_t>(h)]);  // gdp.py:678
      // gdp.py:679-680: clamp_min(lower_bound) when the config sets one (null
      // on the pinned file).
      if (c.gdp.decay_lower_bound) {
        log_decay = std::max(log_decay, static_cast<float>(*c.gdp.decay_lower_bound));
      }
      g[static_cast<size_t>(t * heads + h)] = log_decay;
    }
  }
  std::vector<float> beta(static_cast<size_t>(tokens * heads * householder));
  for (size_t i = 0; i < beta.size(); ++i) beta[i] = Sigmoid(beta_raw[i]);

  // S4: the recurrence on device, fed the conv outputs RAW.
  const float scale = 1.0F / std::sqrt(static_cast<float>(qk_dim));  // fused_recurrent.py:646
  const std::vector<float> core = GdpDeltaRuleTT(be, q, q_conv, k_conv, v_conv, g, beta,
                                                 tokens, heads, householder, qk_dim,
                                                 v_dim, scale);

  // S5: the o_norm, HOST (the staging table's named carrier).
  std::vector<float> normed;
  O_normHost(core, gate, w.o_norm, tokens, heads, v_dim, c.norm_eps, dtype, &normed);

  // S6: wo (kMatmulBT).
  return LinearTT(be, q, normed, tokens, w.wo, gate_width, hidden, dtype);
}

}  // namespace

// ─── the DSA mixer (nemochonk_forward.cpp:452-587, stage for stage) ─────────

namespace {

// One DSA sublayer (sparse_mqa.py:718-815; model.py:526-529 dispatch): the
// qkv projection reads the PRE-norm stream (`x`), the indexer reads the NORMED
// one (`x_normed`) - the same two streams `NemoChonkDsaForward` takes.
std::vector<float> DsaTT(vt::Backend& be, Queue& q, const NemoChonkConfig& c,
                         const NemoChonkDsaWeights& w,
                         const std::vector<float>& x,
                         const std::vector<float>& x_normed, int64_t tokens,
                         int64_t decode_query_count, NemoChonkDType dtype) {
  const int64_t hidden = c.dim;
  const int64_t heads = c.n_heads;
  const int64_t hd = c.head_dim;
  const int64_t ih = c.dsa.n_heads;
  const int64_t id = c.dsa.head_dim;
  const int64_t topk = c.dsa.topk;
  VT_CHECK(topk > 0, "NemoChonk DSA mixer: dsa.topk must be positive");
  VT_CHECK(static_cast<int64_t>(x.size()) == tokens * hidden &&
               static_cast<int64_t>(x_normed.size()) == tokens * hidden,
           "NemoChonk DSA mixer: stream size does not match the token count");

  // S1: the indexer (nemochonk_forward.cpp:473-504, stage for stage).
  // indexer.py:657-660: q_input_norm -> wq_b -> view(-1, n_heads, head_dim).
  const std::vector<float> q_in =
      LayerNormTT(be, q, x_normed, tokens, w.q_input_norm, w.q_input_norm_bias,
                  c.dsa.norm_eps, dtype);
  const std::vector<float> q_proj =
      LinearTT(be, q, q_in, tokens, w.wq_b, hidden, ih * id, dtype);
  // indexer.py:661-662: the merged wk_weights_proj split into index-k
  // [head_dim] and per-head weights [n_heads]; :685 the k LayerNorm.
  const std::vector<float> kw =
      LinearTT(be, q, x_normed, tokens, w.index_wk, hidden, id, dtype);
  const std::vector<float> k = LayerNormTT(be, q, kw, tokens, w.k_norm,
                                           w.k_norm_bias, c.dsa.norm_eps, dtype);
  const std::vector<float> wproj =
      LinearTT(be, q, x_normed, tokens, w.weights_proj, hidden, ih, dtype);

  // The causal prefill window [0, t+1); the op scores ONLY in-window keys, so
  // the selection needs no second mask (the CPU arm's windows,
  // nemochonk_forward.cpp:497-501).
  std::vector<int32_t> win_start(static_cast<size_t>(tokens), 0);
  std::vector<int32_t> win_end(static_cast<size_t>(tokens));
  for (int64_t t = 0; t < tokens; ++t) {
    win_end[static_cast<size_t>(t)] = static_cast<int32_t>(t + 1);
  }

  // S2: the score, kDsaIndexerLogits. THE FOLD IS THE OP'S, not a separate
  // stage: the CPU arm folds weights_proj by head_dim**-0.5 * n_heads**-0.5
  // (deepseek_v4::DsaIndexerWeightFold) before its host logits reference, and
  // this op folds the same two scalars into the weights internally
  // (`weight * softmax_scale * n_head_scale`, ops.h:2232-2255) - same product,
  // same association, one fewer round trip. The op's ReLU is NemoChonk's score
  // form (the amendment: paged_mqa_logits.cpp:121-123), so the op is used
  // AS-IS, no extension.

  // The FP8 INDEXER arm (fp8_indexer=true, indexer.py:695-704 + :459-464):
  // the quant + score chain stays HOST-STAGED (the W7 rule at pin 9cca; device
  // FP8 compute is Owed, spec ## Owed), so the op receives the DECODED f32
  // values on the E4M3 grid — the decode is exact, so this is the
  // decoded-equivalent contract the op records beside LoadKeyFloat — plus the
  // per-(t,h) q_scale and the per-token k_scale. The 132-byte rows are still
  // BUILT and READ in the fork's format (the same helpers the CPU arm drives),
  // so the byte-level cache format is exercised on this arm too; only the
  // device matmul sees floats.
  std::vector<float> q_staged = q_proj;
  std::vector<float> k_staged = k;
  std::vector<float> q_scale;
  std::vector<float> k_scale;
  if (c.dsa.fp8_indexer) {
    VT_CHECK(id == 128, "NemoChonk DSA indexer (TT): the FP8 indexer rows pin "
                            "index head_dim 128 — the fork's kernel reads ONE F32 "
                            "scale per cached token (indexer.py:459-464; "
                            "paged_mqa_logits.cpp:108-110)");
    const float q_floor = static_cast<float>(c.dsa.fp8_indexer_q_amax_floor);
    const float k_floor = static_cast<float>(c.dsa.fp8_indexer_k_amax_floor);
    constexpr int64_t kRowBytes = 132;  // head_dim 128 + one F32 scale
    q_scale.assign(static_cast<size_t>(tokens * ih), 1.0F);
    k_scale.assign(static_cast<size_t>(tokens), 1.0F);
    std::vector<uint8_t> k_rows(kRowBytes * static_cast<size_t>(tokens), 0u);
    std::vector<uint8_t> scratch(static_cast<size_t>(id));
    for (int64_t t = 0; t < tokens; ++t) {
      for (int64_t h = 0; h < ih; ++h) {
        const size_t base = static_cast<size_t>((t * ih + h) * id);
        // The group IS the head (quant_block_size 128 on a 128-wide head —
        // indexer.py:573,:695-700), one UE8M0 scale per (t, h).
        vt::QuantE4m3Ue8m0Groups(q_proj.data() + base, id, id, q_floor, scratch.data(),
                                 &q_scale[static_cast<size_t>(t * ih + h)]);
        for (int64_t d = 0; d < id; ++d) {
          q_staged[base + static_cast<size_t>(d)] =
              vt::F8E4M3ToF32(scratch[static_cast<size_t>(d)]);
        }
      }
      vt::WriteIndexerKRow(k.data() + t * id, id, k_floor,
                           &k_rows[kRowBytes * static_cast<size_t>(t)]);
      k_scale[static_cast<size_t>(t)] =
          vt::ReadIndexerKRowScale(&k_rows[kRowBytes * static_cast<size_t>(t)], id);
      for (int64_t d = 0; d < id; ++d) {
        // The row's E4M3 bytes decode EXACTLY to the values the device matmul
        // scores; the CPU arm feeds the op the BYTES and the op decodes, so
        // both arms score the same operands.
        k_staged[static_cast<size_t>(t * id + d)] = vt::F8E4M3ToF32(
            k_rows[kRowBytes * static_cast<size_t>(t) + static_cast<size_t>(d)]);
      }
    }
  }
  DevBuffer t_q(be, q, q_staged, {tokens, ih, id});
  DevBuffer t_k(be, q, k_staged, {tokens, id});
  DevBuffer t_wproj(be, q, wproj, {tokens, ih});
  DevBuffer t_ws(be, q, win_start, {tokens});
  DevBuffer t_we(be, q, win_end, {tokens});
  DevOut t_logits(be, q, static_cast<size_t>(tokens * tokens), {tokens, tokens});
  vt::DsaIndexerLogitsArgs iargs;
  iargs.softmax_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(id)));
  iargs.n_head_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(ih)));
  // q_scale/k_scale stay null on the UNQUANTIZED arm (upstream's scales == 1,
  // the W7 shape byte-identical); the FP8 arm stages them here. The buffers
  // must outlive the op call, hence the optionals.
  std::optional<DevBuffer> t_qs, t_ks;
  if (!q_scale.empty()) {
    t_qs.emplace(be, q, q_scale, std::initializer_list<int64_t>{tokens, ih});
    iargs.q_scale = &t_qs->tensor();
  }
  if (!k_scale.empty()) {
    t_ks.emplace(be, q, k_scale, std::initializer_list<int64_t>{tokens});
    iargs.k_scale = &t_ks->tensor();
  }
  vt::DsaIndexerLogits(q, t_logits.tensor(), t_q.tensor(), t_k.tensor(),
                       t_wproj.tensor(), t_ws.tensor(), t_we.tensor(), iargs);
  t_logits.SyncDownload(q);

  // S3: the selection, kDsaTopkSelect. The TT arm IS the host selection (the
  // recorded pattern, tenstorrent_ops.cpp:4020-4049 - the only device top-k at
  // this pin is bf16 and tie-unspecified): the logits are read back and the
  // registered CPU reference decides, so the ties-to-lower-index / ascending /
  // -1-padded contract is the CPU arm's own. A device selection is owed.
  DevOutI32 t_sel(be, q, static_cast<size_t>(tokens * topk), {tokens, topk});
  DevOutI32 t_cnt(be, q, static_cast<size_t>(tokens), {tokens});
  vt::DsaTopkSelect(q, t_sel.tensor(), t_cnt.tensor(), t_logits.tensor(),
                    t_ws.tensor(), t_we.tensor());
  t_sel.SyncDownload(q);

  // S4: the sparse MQA projections (sparse_mqa.py:740-749): qkv on the
  // PRE-NORM stream - heads x hd query heads, ONE shared KV head (MQA). NoPE
  // at rope_head_dim 0: no rope on either arm.
  const std::vector<float> qkv =
      LinearTT(be, q, x, tokens, w.wq, hidden, heads * hd, dtype);
  std::vector<float> key = LinearTT(be, q, x, tokens, w.wk, hidden, hd, dtype);
  std::vector<float> value = LinearTT(be, q, x, tokens, w.wv, hidden, hd, dtype);

  // The FP8 KV arm (fp8_kv_cache=true, sparse_mqa_fp8_cache.py:1-13,31-57) —
  // the W9 stage-2 BYTE PATH: the rows are written in the fork's 528-byte
  // format at the same cache-write call site the CPU arm drives (the two
  // pin-window obligations recorded beside it: the scale floor lifts to
  // 2^-23 — the fork's default 0.0 flushes to silent zeros through the pin
  // kernel — and block max |x| <= 57344, refused by name), then COMPOSED into
  // the pin's packed SCALED_FP8 row the stage-1 probe proved (1040 B at the
  // mapped head_dim 256: v_dim 512 / K_DIM 768) and consumed AS BYTES through
  // kDsaSparseSdpa — the op the probe EXECUTED (PCC 1.000000 DSA-native, the
  // q0 discriminator exact) — instead of the W8 staging-dequant. The bf16 q
  // staging and the op's bf16 output store are the composition's rounding
  // points, both fork-native (the fork's model dtype is bf16 throughout).
  if (c.dsa.fp8_kv_cache) {
    VT_CHECK(hd % 128 == 0,
             "NemoChonk DSA mixer (TT): the fp8_ds_mla rows quantize whole "
             "128-wide groups (sparse_mqa_fp8_cache.py:12-13)");
    VT_CHECK(hd == 256,
             "NemoChonk DSA mixer (TT): head_dim " + std::to_string(hd) +
                 " has no proven packed-row mapping — the stage-1 probe proves "
                 "v_dim 512 / K_DIM 768 = 1040 B at head_dim 256 (v_dim must be "
                 "a multiple of 512, sparse_sdpa_device_operation.cpp:134-142 "
                 "@ 9cca6a3e893, and the fork row maps V into the latent half "
                 "and K into the bf16 tail); the config is refused by name");
    const float kv_scale_floor = static_cast<float>(vt::Fp8DsMlaEffectiveScaleFloor(
        c.dsa.fp8_kv_cache_scale_floor));
    const int64_t kv_row_bytes = vt::Fp8DsMlaForkRowBytes(hd);
    const int64_t pin_row_bytes = vt::Fp8DsMlaPinRowBytes(hd);
    std::vector<uint8_t> kv_rows(kv_row_bytes * static_cast<size_t>(tokens));
    std::vector<uint8_t> pin_rows(pin_row_bytes * static_cast<size_t>(tokens));
    for (int64_t t = 0; t < tokens; ++t) {
      const float* k_row = &key[static_cast<size_t>(t * hd)];
      const float* v_row = &value[static_cast<size_t>(t * hd)];
      for (int64_t d = 0; d < hd; ++d) {
        VT_CHECK(std::fabs(k_row[d]) <= vt::kFp8DsMlaPinBlockMax &&
                     std::fabs(v_row[d]) <= vt::kFp8DsMlaPinBlockMax,
                 "NemoChonk DSA mixer (TT, FP8 KV cache): token " +
                     std::to_string(t) + " carries |x| > 57344 = 448·2^7 — the "
                     "pin's SCALED_FP8 scale window tops at 2^7 and the pin "
                     "kernel saturates a larger scale to garbage "
                     "(sparse_sdpa.hpp:57-62 @ 9cca6a3e893); the row is refused "
                     "by name because the fork's ±448 byte clamp does not bound "
                     "the scale");
      }
      uint8_t* fork_row = &kv_rows[kv_row_bytes * static_cast<size_t>(t)];
      vt::WriteFp8DsMlaRow(k_row, v_row, hd, kv_scale_floor, fork_row);
      vt::ComposePackedScaledFp8Row(fork_row, hd,
                                    &pin_rows[pin_row_bytes * static_cast<size_t>(t)]);
      VT_CHECK(vt::Fp8DsMlaForkRowScalesInWindow(fork_row, hd),
               "NemoChonk DSA mixer (TT, FP8 KV cache): token " +
                   std::to_string(t) + " quantized to a scale outside the pin "
                   "window {0} ∪ [2^-23, 2^7] — the cache-write floor did not "
                   "lift (the pin kernel would flush it to a silent zero)");
    }

    // The query framing the probe's fork-mapped phase B used: [heads, tokens,
    // K_DIM 768] bf16, the latent half ZERO so the op's score sees only
    // q_k . K (the op scores over the whole K_DIM-wide row), q_k carried in
    // the tail half's columns. One bf16 staging rounding — the fork's own
    // model dtype.
    const int64_t sdpa_k_dim = 3 * hd;  // latent 2*hd + tail hd
    std::vector<uint16_t> q_sdpa(static_cast<size_t>(heads * tokens * sdpa_k_dim), 0);
    for (int64_t t = 0; t < tokens; ++t) {
      for (int64_t h = 0; h < heads; ++h) {
        uint16_t* dst = &q_sdpa[static_cast<size_t>(
            (h * tokens + t) * sdpa_k_dim + 2 * hd)];
        const float* src = &qkv[static_cast<size_t>((t * heads + h) * hd)];
        for (int64_t d = 0; d < hd; ++d) dst[d] = vt::F32ToBF16(src[d]);
      }
    }
    // The selection as the op's indices: the -1 tail IS the pin's 0xFFFFFFFF
    // sentinel, and the topk-select's ascending emission keeps it contiguous.
    std::vector<int32_t> sel_idx = t_sel.host();
    vt::DsaSparseSdpaArgs sargs;
    sargs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));  // sparse_mqa.py:737
    sargs.v_dim = 2 * hd;

    // THE DECODE SPLIT (stage 3, spec nemochonk-nano-tt-w9-device-fp8): the
    // fork's consumer split (sparse_mqa.py:14-16, :585-592) mirrors here.
    // The step's DECODE queries — the last `decode_query_count` tokens, the
    // tokens the registry's num_computed classification marks as new — are
    // served by the fork's decode arm: kDsaSparseSdpaDecode at the decode
    // shape, S = D queries against the FULL staged row set (S <= T, the shape
    // triton_sparse_mqa_fp8_fwd serves). The prefill queries keep the stage-2
    // batched consumer. BOTH calls read THE SAME composed row buffer — the
    // decode read inherits the written bytes, no requant — and the scale
    // window the cache write enforced stays armed at the decode wrapper. The
    // rows are the fork's own exact dequant either way, so the split is the
    // fork's own consumer design, not a numerics change.
    VT_CHECK(decode_query_count >= 0 && decode_query_count <= tokens,
             "NemoChonk DSA mixer (TT, FP8 KV cache): decode query count " +
                 std::to_string(decode_query_count) + " out of range for " +
                 std::to_string(tokens) + " tokens");
    const int64_t decode_queries = decode_query_count;
    const int64_t prefill_queries = tokens - decode_queries;
    std::vector<float> attn(static_cast<size_t>(tokens * heads * hd));
    {
      // kv: ONE buffer for both calls — the packed SCALED_FP8 rows the cache
      // write composed, consumed as bytes by whichever arm reads them.
      DevBufferBytes t_pinrows(be, q, pin_rows, {tokens, pin_row_bytes});
      // A consumer call's q/indices slices: rows [begin, end) per head,
      // contiguous [heads, end-begin, ...] staging (a fresh copy of the same
      // staged values — no re-rounding).
      auto stage_call = [&](bool decode, int64_t begin, int64_t end) {
        const int64_t n = end - begin;
        std::vector<uint16_t> q_rows(static_cast<size_t>(heads * n * sdpa_k_dim), 0);
        std::vector<int32_t> sel(static_cast<size_t>(n * topk));
        for (int64_t h = 0; h < heads; ++h) {
          std::memcpy(&q_rows[static_cast<size_t>(h * n * sdpa_k_dim)],
                      &q_sdpa[static_cast<size_t>((h * tokens + begin) * sdpa_k_dim)],
                      static_cast<size_t>(n * sdpa_k_dim) * sizeof(uint16_t));
        }
        std::memcpy(sel.data(), &sel_idx[static_cast<size_t>(begin * topk)],
                    static_cast<size_t>(n * topk) * sizeof(int32_t));
        DevBufferBf16 t_q(be, q, q_rows, {heads, n, sdpa_k_dim});
        DevBuffer t_si(be, q, sel, {n, topk});
        DevOutBf16 t_out(be, q, static_cast<size_t>(heads * n * 2 * hd),
                         {heads, n, 2 * hd});
        if (decode) {
          vt::DsaSparseSdpaDecode(q, t_out.tensor(), t_q.tensor(),
                                  t_pinrows.tensor(), t_si.tensor(), sargs);
        } else {
          vt::DsaSparseSdpa(q, t_out.tensor(), t_q.tensor(), t_pinrows.tensor(),
                            t_si.tensor(), sargs);
        }
        t_out.SyncDownload(q);
        return t_out.host();
      };
      if (prefill_queries > 0) {
        const std::vector<uint16_t> out = stage_call(false, 0, prefill_queries);
        for (int64_t h = 0; h < heads; ++h) {
          for (int64_t t = 0; t < prefill_queries; ++t) {
            const uint16_t* src =
                &out[static_cast<size_t>((h * prefill_queries + t) * 2 * hd)];
            float* dst = &attn[static_cast<size_t>((t * heads + h) * hd)];
            for (int64_t d = 0; d < hd; ++d) dst[d] = vt::BF16ToF32(src[d]);
          }
        }
      }
      if (decode_queries > 0) {
        const std::vector<uint16_t> out =
            stage_call(true, prefill_queries, tokens);
        for (int64_t h = 0; h < heads; ++h) {
          for (int64_t t = 0; t < decode_queries; ++t) {
            const uint16_t* src =
                &out[static_cast<size_t>((h * decode_queries + t) * 2 * hd)];
            float* dst =
                &attn[static_cast<size_t>(
                    ((prefill_queries + t) * heads + h) * hd)];
            for (int64_t d = 0; d < hd; ++d) dst[d] = vt::BF16ToF32(src[d]);
          }
        }
      }
    }
    // The attn_output store the CPU arm makes before wo
    // (nemochonk_forward.cpp:585): the op accumulates f32 and leaves the store
    // rounding to the caller, so this is the one rounding, not a second.
    RoundVec(&attn, dtype);
    // S7: wo (kMatmulBT).
    return LinearTT(be, q, attn, tokens, w.wo, heads * hd, hidden, dtype);
  }

  // S5 (non-FP8 arm): the KV rows land in the PAGED cache layout the engine allocates -
  // [num_pages, block_size, num_kv_heads, head_dim], the flash-cache pages
  // kReshapeAndCache writes and kPagedAttention reads. No new layout: this is
  // the tree's KV path (dense_attn::KvSlice), which is also what the engine
  // serve wave will hand this mixer. The identity page table names them all -
  // this prefill step owns the whole cache it just wrote (the forward refuses
  // cache-driven calls, nemochonk_registry.cpp:91). The decode classification
  // is ignored here BY DESIGN (stage 3): the fork's bf16 cache has no
  // consumer split — one bf16 kernel serves every step kind — so only the FP8
  // branch splits its consumer.
  const int64_t kv_block_size = 16;  // the engine's smallest page
  const int64_t num_pages = (tokens + kv_block_size - 1) / kv_block_size;
  const std::vector<float> zero_pages(
      static_cast<size_t>(num_pages * kv_block_size * hd), 0.0F);
  DevBuffer t_key3(be, q, key, {tokens, 1, hd});
  DevBuffer t_value3(be, q, value, {tokens, 1, hd});
  DevBuffer t_kcache(be, q, zero_pages, {num_pages, kv_block_size, 1, hd});
  DevBuffer t_vcache(be, q, zero_pages, {num_pages, kv_block_size, 1, hd});
  std::vector<int64_t> slots(static_cast<size_t>(tokens));
  for (int64_t t = 0; t < tokens; ++t) slots[static_cast<size_t>(t)] = t;
  DevBuffer t_slots(be, q, slots, {tokens});
  vt::ReshapeAndCache(q, t_key3.tensor(), t_value3.tensor(), t_kcache.tensor(),
                      t_vcache.tensor(), t_slots.tensor());

  // S6 (non-FP8 arm): the consumer through the gather-attention restricted-read pattern.
  // kQwen4ExpQsaGatherAttention's PAGED address mode resolves one row exactly
  // as vt::PagedAttention does (page = table[p / block_size], row =
  // [page, p % block_size, kvh, :]) and gathers ONLY the selected rows - D2H
  // traffic proportional to the attended set, never kv_len (the pattern's
  // lever; llama.cpp #27739 for why a sparse MASK over a dense cache is not
  // that). At compress_ratio 1 the selected "block" IS the selected token, so
  // the indexer's position selection is the consumer's address selection with
  // no rebasing; the always-attended ragged tail is empty at kv_len t+1
  // (every block is complete), which is exactly the CPU arm's attend-set.
  std::vector<int32_t> page_table(static_cast<size_t>(num_pages));
  for (int64_t p = 0; p < num_pages; ++p) {
    page_table[static_cast<size_t>(p)] = static_cast<int32_t>(p);
  }
  DevBuffer t_pt(be, q, page_table, {1, num_pages});
  std::vector<int32_t> kv_lens(static_cast<size_t>(tokens));
  for (int64_t t = 0; t < tokens; ++t) {
    kv_lens[static_cast<size_t>(t)] = static_cast<int32_t>(t + 1);
  }
  DevBuffer t_lens(be, q, kv_lens, {tokens});
  DevBuffer t_q3(be, q, qkv, {tokens, heads, hd});
  DevOut t_attn(be, q, static_cast<size_t>(tokens * heads * hd),
                {tokens, heads, hd});
  vt::Qwen4ExpQsaAttnArgs aargs;
  aargs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));  // sparse_mqa.py:737,:757
  aargs.compress_ratio = 1;
  aargs.kv_block_table = &t_pt.tensor();
  aargs.kv_block_size = kv_block_size;
  vt::Qwen4ExpQsaGatherAttention(q, t_attn.tensor(), t_q3.tensor(),
                                 t_kcache.tensor(), t_vcache.tensor(),
                                 t_sel.tensor(), t_lens.tensor(), aargs);
  t_attn.SyncDownload(q);
  std::vector<float> attn = std::move(t_attn.host());
  // The attn_output store the CPU arm makes before wo
  // (nemochonk_forward.cpp:585): the op accumulates f32 and leaves the store
  // rounding to the caller, so this is the one rounding, not a second.
  RoundVec(&attn, dtype);

  // S7: wo (kMatmulBT).
  return LinearTT(be, q, attn, tokens, w.wo, heads * hd, hidden, dtype);
}

// ─── the latent MoE, shared by the trunk block and the draft layer ──────────
// Extracted verbatim from ForwardNemoChonkTT's inline block (the W8 draft
// layer composes it too; the trunk call site is behavior-preserving - the
// same stages in the same order over the same operands). The routed loop is
// host-orchestrated at this scale (per-expert kMatmulBT pairs; the pinned
// 512-expert scale needs a grouped carrier no NemoChonk arm claims - the
// spec's Owed). `materialize` is the W6 residency interleave: non-null means
// the experts are DEFERRED and this call materializes them before the expert
// GEMMs and frees after (the trunk passes load_layer_experts bound to its
// block; the draft passes load_mtp_experts).
std::vector<float> MoeTT(vt::Backend& be, Queue& q, const NemoChonkConfig& config,
                         NemoChonkMoEWeights& moe, const std::vector<float>& routed_in,
                         const std::vector<float>& ffn_input, int64_t tokens,
                         NemoChonkDType dtype,
                         const std::function<void(NemoChonkMoEWeights&)>& materialize) {
  const int64_t hidden = config.dim;
  const int64_t experts = config.moe.num_experts;
  const int64_t top_k = config.moe.num_experts_per_tok;
  const int64_t latent = config.moe.expert_latent_dim;
  const int64_t inter = config.moe.expert_hidden_dim;

  // Router logits at kF32 (the CPU stage runs at NemoChonkDType::kF32,
  // nemochonk_forward.cpp:142) - no model-dtype rounding.
  const std::vector<float> logits =
      LinearTT(be, q, routed_in, tokens, moe.gate, hidden, experts, NemoChonkDType::kF32);
  // The selection keys: sigmoid scores in score space (the pinned and
  // tiny configs), raw logits in logit space, scores with a zero bias
  // when the config carries no bias (moe.py:314-318's None).
  std::vector<float> scores(static_cast<size_t>(tokens * experts));
  for (size_t i = 0; i < scores.size(); ++i) scores[i] = Sigmoid(logits[i]);
  const bool score_space =
      moe.router_bias.empty() || config.moe.router_bias_space == "score";
  const std::vector<float>& keys = score_space ? scores : logits;
  const std::vector<float> zero_bias(static_cast<size_t>(experts), 0.0F);
  const std::vector<float>& bias = moe.router_bias.empty() ? zero_bias : moe.router_bias;
  const std::vector<int32_t> ids = RouterSelectTT(be, q, keys, bias, tokens, experts, top_k);

  // The weight post-processing, host then device: sigmoid of the
  // UNBIASED logit at each id, renormalize, and the routed_scale
  // multiply on device (kMulScalar). Bit-identical to the CPU arm's
  // (weight / sum) * routed_scale at f32.
  std::vector<float> weights_out(static_cast<size_t>(tokens * top_k));
  for (int64_t t = 0; t < tokens; ++t) {
    float sum = 0.0F;
    for (int64_t j = 0; j < top_k; ++j) {
      const int64_t e = ids[static_cast<size_t>(t * top_k + j)];
      const float s = scores[static_cast<size_t>(t * experts + e)];
      weights_out[static_cast<size_t>(t * top_k + j)] = s;
      sum += s;
    }
    VT_CHECK(sum > 0.0F, "NemoChonk router: the selected scores sum to zero");
    for (int64_t j = 0; j < top_k; ++j) {
      weights_out[static_cast<size_t>(t * top_k + j)] /= sum;
    }
  }
  weights_out = MulScalarTT(be, q, weights_out, tokens, top_k, config.moe.routed_scale);

  // Routed down projection, then the per-expert clamped squared-ReLU MLPs.
  const std::vector<float> routed_x = LinearTT(be, q, routed_in, tokens, moe.down, hidden,
                                               latent, dtype);
  // The W6 deferred residency interleave (the Qwen3.5 per-layer shape,
  // qwen3_5.cpp:9506-9518): materialize this block's routed experts to f32
  // from the packed shard mmap immediately before its expert GEMMs, free
  // after, so at most one block's ~13 GB coexists on the host. The dequant is
  // the eager branch's own - the same packed bytes through Mxfp4ToF32 - so
  // the device residents are byte-identical to the eager load.
  const bool streaming = materialize != nullptr;
  if (streaming) {
    materialize(moe);
  }
  std::vector<float> routed(static_cast<size_t>(tokens * latent), 0.0F);
  std::vector<float> row, h, expert_out;
  for (int64_t t = 0; t < tokens; ++t) {
    row.assign(routed_x.begin() + t * latent, routed_x.begin() + (t + 1) * latent);
    for (int64_t j = 0; j < top_k; ++j) {
      const int64_t e = ids[static_cast<size_t>(t * top_k + j)];
      const float weight = weights_out[static_cast<size_t>(t * top_k + j)];
      const NemoChonkExpertWeights& ew = moe.experts[static_cast<size_t>(e)];
      h = LinearTT(be, q, row, 1, ew.w1, latent, inter, dtype);
      h = ClampSquareReluTT(be, q, h, 1, inter,
                            static_cast<float>(config.squared_relu_tanh_clamp_scale), dtype);
      expert_out = LinearTT(be, q, h, 1, ew.w2, inter, latent, dtype);
      for (int64_t d = 0; d < latent; ++d) {
        routed[static_cast<size_t>(t * latent + d)] +=
            weight * expert_out[static_cast<size_t>(d)];
      }
    }
  }
  // The after-GEMM half of the interleave: the expert copies are dead the
  // moment the routed loop ends.
  if (streaming) {
    NemoChonkFreeLayerExperts(&moe);
  }
  // The latent RMSNorm (whole-row: kRmsNorm's job) and the up projection;
  // no rounding after the norm - the next Linear rounds, exactly the CPU
  // arm (nemochonk_forward.cpp:180-182).
  const std::vector<float> normed =
      RmsNormTT(be, q, routed, tokens, moe.norm, config.norm_eps, NemoChonkDType::kF32);
  std::vector<float> routed_up = LinearTT(be, q, normed, tokens, moe.up, latent, hidden, dtype);

  // The shared expert (moe.py:431-452's shared term): w1 ->
  // kClampSquareRelu -> w2.
  const int64_t shared_hidden = config.moe.expert_hidden_dim * config.moe.num_shared_experts;
  const std::vector<float> shared_h =
      LinearTT(be, q, ffn_input, tokens, moe.shared_w1, hidden, shared_hidden, dtype);
  const std::vector<float> shared_act =
      ClampSquareReluTT(be, q, shared_h, tokens, shared_hidden,
                        static_cast<float>(config.squared_relu_tanh_clamp_scale), dtype);
  const std::vector<float> shared =
      LinearTT(be, q, shared_act, tokens, moe.shared_w2, shared_hidden, hidden, dtype);

  // routed + shared on device (kAdd); no rounding after - the caller rounds
  // at its own store point.
  return AddTT(be, q, routed_up, shared, tokens, hidden);
}

}  // namespace

// ─── the decoder (nemochonk_forward.cpp:534-638, stage for stage) ───────────

std::vector<float> ForwardNemoChonkTT(const NemoChonkConfig& config,
                                      const NemoChonkHostWeights& weights,
                                      const std::vector<int32_t>& token_ids,
                                      vt::Queue& queue,
                                      int64_t decode_query_count) {
  VT_CHECK(weights.materialized,
           "NemoChonkForCausalLM forward: the weights are not materialized "
           "(the loader never ran). Refused by name rather than computing on "
           "zeros - row NEW-CANDIDATE-PORTS.");
  // The decode classification (W9 stage 3): `decode_query_count` names the
  // step's decode queries — the LAST tokens of this forward, the ones the
  // registry's num_computed classification marks as new. The FP8 KV branch
  // serves them through the fork's decode arm (sparse_mqa.py:14-16); every
  // other consumer is unchanged. 0 (the default) is the pure prefill.
  VT_CHECK(decode_query_count >= 0, "NemoChonk TT forward: negative decode "
                                    "query count");
  NemoChonkValidateWeights(config, weights);
  vt::Backend* backend = vt::TryGetBackend(queue.device);
  VT_CHECK(backend != nullptr, "NemoChonk TT forward: the queue's device has "
                               "no registered backend");
  vt::Backend& be = *backend;

  const int64_t tokens = static_cast<int64_t>(token_ids.size());
  VT_CHECK(tokens > 0, "NemoChonk forward: empty token batch");
  const int64_t hidden = config.dim;
  const int64_t streams = config.residual.num_residuals;
  const int64_t vocab = config.vocab_size;
  const NemoChonkDType dtype = weights.dtype;
  const double max_forget = config.residual.max_forget;

  // Embedding (kEmbedding gather), repeated into all streams host-side
  // (model.py:798; the replication is a data movement with no registration).
  std::vector<float> embedded = EmbeddingTT(be, queue, weights.embed, vocab, hidden, token_ids);
  std::vector<float> residual(static_cast<size_t>(tokens * streams * hidden));
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t s = 0; s < streams; ++s) {
      std::memcpy(residual.data() + (t * streams + s) * hidden,
                  embedded.data() + t * hidden, sizeof(float) * static_cast<size_t>(hidden));
    }
  }
  RoundVec(&residual, dtype);  // nemochonk_forward.cpp:561

  for (int64_t b = 0; b < config.schedule.num_blocks; ++b) {
    const NemoChonkBlockWeights& bw = weights.blocks[static_cast<size_t>(b)];
    const bool gdp = config.schedule.mixer_types[static_cast<size_t>(b)] == "linear_attention";
    const std::string& ffn = config.schedule.ffn_types[static_cast<size_t>(b)];

    // THE REFUSAL LIFT (IN item 4): the W7 narrowed refusal — a DSA sublayer
    // under either FP8 flag — is GONE. Both arms serve the FP8 DSA sublayers:
    // the host-staged quant/score chain and the FP8 row formats above (and in
    // nemochonk_forward.cpp), with the device FP8 compute arm Owed. What each
    // arm still refuses BY NAME is an FP8-flagged sublayer whose head dims
    // have no FP8 row format (the DsaTT / CPU-arm VT_CHECKs: indexer head_dim
    // 128, MQA head_dim a multiple of 128). MTP keeps refusing (kMtp); the
    // draft's own indexer tensors stay kMtp-skipped exactly as W7 left them.

    std::vector<float> mixer_input;
    NemoChonkWideRead(residual, tokens, hidden, bw.attn_conn.read_logit, &mixer_input);
    const std::vector<float> mixer_norm =
        RmsNormTT(be, queue, mixer_input, tokens, bw.attn_norm, config.norm_eps, dtype);

    // model.py:526-529, the CPU arm's dispatch (nemochonk_forward.cpp:761):
    // the GDP mixer takes the normed stream; the DSA mixer takes BOTH - qkv
    // reads the pre-norm stream, the indexer the normed one.
    std::vector<float> shortcut;
    if (ffn == "moe") {
      NemoChonkWideRead(residual, tokens, hidden, bw.shortcut_reader.read_logit, &shortcut);
      shortcut = RmsNormTT(be, queue, shortcut, tokens, bw.shortcut_norm,
                           config.norm_eps, dtype);  // nemochonk_forward.cpp:583
    }

    std::vector<float> mixer_out;
    if (gdp) {
      mixer_out = GdpTT(be, queue, config, bw.gdp, mixer_norm, tokens, dtype);
    } else {
      mixer_out = DsaTT(be, queue, config, bw.dsa, mixer_input, mixer_norm,
                        tokens, decode_query_count, dtype);
    }

    std::vector<float> written;
    NemoChonkWideWrite(residual, mixer_out, tokens, hidden, bw.attn_conn, max_forget, dtype,
                       &written);
    residual = std::move(written);

    if (ffn == "none") continue;

    std::vector<float> ffn_input;
    NemoChonkWideRead(residual, tokens, hidden, bw.ffn_conn.read_logit, &ffn_input);
    const std::vector<float> ffn_norm =
        RmsNormTT(be, queue, ffn_input, tokens, bw.ffn_norm, config.norm_eps, dtype);

    std::vector<float> update;
    if (ffn == "dense") {
      // The dense FFN (mlp.py:103-109): w1 -> kClampSquareRelu -> w2 - one of
      // the op's FIRST production callers (the W1 Owed wiring).
      const std::vector<float> h = LinearTT(be, queue, ffn_norm, tokens, bw.dense_w1, hidden,
                                            config.hidden_dim, dtype);
      const std::vector<float> act =
          ClampSquareReluTT(be, queue, h, tokens, config.hidden_dim,
                            static_cast<float>(config.squared_relu_tanh_clamp_scale), dtype);
      update = LinearTT(be, queue, act, tokens, bw.dense_w2, config.hidden_dim, hidden, dtype);
    } else {
      // The latent MoE - the extracted MoeTT helper above (the same stages in
      // the same order the inline block ran; the trunk call site is
      // behavior-preserving). The materializer is THIS block's residency
      // interleave, bound to `b`.
      const bool streaming = weights.load_layer_experts != nullptr;
      std::function<void(NemoChonkMoEWeights&)> materialize;
      if (streaming) {
        materialize = [&weights, b](NemoChonkMoEWeights& moe) {
          weights.load_layer_experts(b, moe);
        };
      }
      update = MoeTT(be, queue, config, const_cast<NemoChonkMoEWeights&>(bw.moe), shortcut,
                     ffn_norm, tokens, dtype, materialize);
    }
    NemoChonkWideWrite(residual, update, tokens, hidden, bw.ffn_conn, max_forget, dtype, &written);
    residual = std::move(written);
  }

  // Final readout + norm + untied lm_head (model.py:750-768, :831).
  std::vector<float> final_hidden;
  NemoChonkWideReadout(residual, tokens, hidden, weights.readout.read_logit, &final_hidden);
  const std::vector<float> normed =
      RmsNormTT(be, queue, final_hidden, tokens, weights.final_norm, config.norm_eps, dtype);
  // The lm_head at kF32 - f32 because the CPU arm's final Linear runs at
  // NemoChonkDType::kF32 and does not round (nemochonk_forward.cpp:637).
  return LinearTT(be, queue, normed, tokens, weights.output, hidden, vocab, NemoChonkDType::kF32);
}

// ─── the TT arm's MTP draft forward (nemochonk_mtp.cpp, stage for stage) ───

std::vector<float> ForwardNemoChonkMtpTT(const NemoChonkConfig& config,
                                         const NemoChonkHostWeights& target,
                                         const NemoChonkMtpWeights& mtp,
                                         const std::vector<int32_t>& input_ids,
                                         const std::vector<float>& eagle_hidden,
                                         vt::Queue& queue) {
  VT_CHECK(target.materialized && mtp.materialized,
           "NemoChonk MTP TT forward: the target and draft weights must be "
           "materialized (the loader never ran)");
  VT_CHECK(!config.mtp.dsa.fp8_kv_cache,
           "NemoChonk MTP (TT): fp8_kv_cache is refused by name on the draft "
           "layer - the pinned draft carries false and the draft FP8-KV arm is "
           "the W7 Owed item");
  vt::Backend* backend = vt::TryGetBackend(queue.device);
  VT_CHECK(backend != nullptr, "NemoChonk MTP TT forward: the queue's device has "
                               "no registered backend");
  vt::Backend& be = *backend;

  const int64_t tokens = static_cast<int64_t>(input_ids.size());
  VT_CHECK(tokens > 0, "NemoChonk MTP TT forward: empty token batch");
  VT_CHECK(static_cast<int64_t>(eagle_hidden.size()) == tokens * config.dim,
           "NemoChonk MTP TT forward: the Eagle hidden input must carry one "
           "row per token");
  const int64_t hidden = config.dim;
  const int64_t vocab = config.vocab_size;
  const NemoChonkDType dtype = target.dtype;

  // mtp.py:276-283: the target's embedding table (kEmbedding), the megatron
  // norm_e/norm_h (kRmsNorm); eagle polarity: no norms. Positions deleted.
  std::vector<float> embedded = EmbeddingTT(be, queue, target.embed, vocab, hidden, input_ids);
  std::vector<float> normed_e = embedded;
  std::vector<float> normed_h = eagle_hidden;
  if (config.mtp.norm_strategy == "megatron") {
    normed_e = RmsNormTT(be, queue, embedded, tokens, mtp.norm_e, config.norm_eps, dtype);
    normed_h = RmsNormTT(be, queue, eagle_hidden, tokens, mtp.norm_h, config.norm_eps, dtype);
  }

  // mtp.py:104-117 + :235-243: concat + one [H, 2H] -> H matmul (kMatmulBT;
  // the fork's TP half-sharding is single-device not-implemented, recorded on
  // the CPU arm too).
  // The per-ROW concat: row t is [normed_e[t] | normed_h[t]] (a flat block
  // memcpy would lay the two halves out as two token blocks, scrambling the
  // rows the projection reads).
  std::vector<float> concat(static_cast<size_t>(tokens * 2 * hidden));
  for (int64_t t = 0; t < tokens; ++t) {
    std::memcpy(concat.data() + static_cast<size_t>(t * 2 * hidden),
                normed_e.data() + static_cast<size_t>(t * hidden),
                sizeof(float) * static_cast<size_t>(hidden));
    std::memcpy(concat.data() + static_cast<size_t>(t * 2 * hidden + hidden),
                normed_h.data() + static_cast<size_t>(t * hidden),
                sizeof(float) * static_cast<size_t>(hidden));
  }
  const std::vector<float> x = LinearTT(be, queue, concat, tokens, mtp.eagle_linear,
                                        2 * hidden, hidden, dtype);

  // mtp.py:167-192, the ONE decoder layer: input_layernorm (kRmsNorm) on the
  // fresh residual, the DSA stage over the SAME normed stream (the one-stream
  // polarity - qkv and indexer read it; the W7 composition with the DRAFT's
  // own indexer + MQA weights through the draft's dsa config view), then the
  // fused-add residual and post_attention_layernorm.
  const std::vector<float> normed_attn =
      RmsNormTT(be, queue, x, tokens, mtp.layer_attn_norm, config.norm_eps, dtype);
  NemoChonkConfig draft_cfg = config;
  draft_cfg.dsa = config.mtp.dsa;  // the draft's own indexer + topk plan
  const std::vector<float> attn_out =
      DsaTT(be, queue, draft_cfg, mtp.layer_dsa, normed_attn, normed_attn, tokens,
            /*decode_query_count=*/0, dtype);  // the draft is a dense prefill
  std::vector<float> r2 = AddTT(be, queue, attn_out, x, tokens, hidden);
  RoundVec(&r2, dtype);  // the residual store the fused-add norm makes
  const std::vector<float> normed_ffn =
      RmsNormTT(be, queue, r2, tokens, mtp.layer_ffn_norm, config.norm_eps, dtype);

  // mtp.py:183-190 with latent_moe_shortcut: the router + routed-latent read
  // shortcut_moe_pre_norm(pre-attention residual); the shared experts read
  // the FFN-normed stream. The extracted MoeTT, materializing the draft's
  // routed experts through load_mtp_experts when the load deferred them.
  const std::vector<float> routed_in =
      RmsNormTT(be, queue, x, tokens, mtp.layer_shortcut_norm, config.norm_eps, dtype);
  std::function<void(NemoChonkMoEWeights&)> materialize;
  if (mtp.load_mtp_experts != nullptr) {
    materialize = [&mtp](NemoChonkMoEWeights& moe) { mtp.load_mtp_experts(moe); };
  }
  std::vector<float> ffn_out =
      MoeTT(be, queue, config, const_cast<NemoChonkMoEWeights&>(mtp.layer_moe), routed_in,
            normed_ffn, tokens, dtype, materialize);
  RoundVec(&ffn_out, dtype);  // the FFN-out store the CPU arm makes before the fuse

  // mtp.py:291-294: the final norm fuses x + residual (one layer ran); the
  // residual store rounds, then the norm output rounds - the CPU arm's two
  // rounding points (NemoChonkMtpForwardStep's MtpRoundVec sites).
  std::vector<float> fused = AddTT(be, queue, ffn_out, r2, tokens, hidden);
  RoundVec(&fused, dtype);
  return RmsNormTT(be, queue, fused, tokens, mtp.norm, config.norm_eps, dtype);
}

}  // namespace vllm
