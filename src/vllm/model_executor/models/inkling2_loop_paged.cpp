// vllm.cpp ORIGINAL — the `inkling2_loop` one-sequence CPU paged forward, row
// NEW-CANDIDATE-PORTS W1. Production path: ModelRegistry::Forward →
// ForwardInkling2LoopForConditionalGeneration → this file. The per-layer graph
// is llama.cpp abca69200 inkling2.cpp:290-470; the loop visit order is
// inkling2-loop.cpp:76-123. All arithmetic is host f32, the oracle's compute
// type; the runner-owned caches hold f32 K/V and short-conv state so a
// quantized cache cannot introduce a near-tie drift.
#include "vllm/model_executor/models/inkling2_loop_paged.h"

#include <algorithm>
#include <limits>
#include <cstdio>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "vllm/model_executor/models/inkling2_loop_ops.h"
#include "vllm/model_executor/models/inkling2_ggml_dots.h"
#include "vllm/model_executor/models/qwen3_5_common.h"  // HostLogits
#include "vllm/v1/attention/backend.h"
#include "vllm/v1/attention/backends/gdn_attn.h"
#include "vt/dtype.h"


namespace vllm {
namespace {

// Measurement-only tap writer (env-gated), matching the oracle tap binary
// format from /tmp/llamacpp-inkling-tap: int32 layer, int32 name length,
// name bytes, int64 count, f32 values.
// The AttnRes result is [n_queries, hidden] with the query axis fastest.
std::vector<float> GatherQuery(const std::vector<float>& mixed, int64_t q,
                               int64_t queries, int64_t hidden) {
  std::vector<float> out(static_cast<size_t>(hidden));
  for (int64_t d = 0; d < hidden; ++d)
    out[static_cast<size_t>(d)] =
        mixed[static_cast<size_t>(q + d * queries)];
  return out;
}

void TapWrite(const char* name, int64_t layer, const std::vector<float>& v) {
  if (std::strcmp(name, "loop_msg") == 0 && v.size() > 9217) {
    const int64_t e = 2304, nq = 4;
    const int64_t idx[8] = {0, 1, e-1, e, e+1, e*nq-1, e*nq, e*nq+1};
    std::fprintf(stderr, "VLLMLAYOUT ne=%lld,%lld,1,1 values:", (long long)e,
                 (long long)nq);
    for (int k = 0; k < 8; ++k)
      std::fprintf(stderr, " [%lld]=%.8g", (long long)idx[k],
                   v[static_cast<size_t>(idx[k])]);
    std::fprintf(stderr, "\n");
  }
  static FILE* f = [] {
    const char* path = std::getenv("VT_INKLING2_TAPS_OUT");
    return path != nullptr ? std::fopen(path, "wb") : nullptr;
  }();
  if (f == nullptr) return;
  const int32_t il = static_cast<int32_t>(layer);
  const int32_t len = static_cast<int32_t>(std::strlen(name));
  const int64_t n = static_cast<int64_t>(v.size());
  std::fwrite("INK2TAP1", 1, 8, f);
  std::fwrite(&il, 4, 1, f);
  std::fwrite(&len, 4, 1, f);
  std::fwrite(name, 1, static_cast<size_t>(len), f);
  std::fwrite(&n, 8, 1, f);
  std::fwrite(v.data(), sizeof(float), v.size(), f);
}

void SlotLayout(const Inkling2LoopParams& p, int64_t slot, int64_t* phys,
                int64_t* pass, int64_t* packed) {
  *phys = p.layer_phys(slot);
  *pass = slot < p.layers
              ? 0
              : 1 + (slot - p.layers) / (p.core_end - p.core_start);
  *packed = *phys * p.passes + *pass;
}

// A f32 paged K/V plane: [blocks, 2, block_size, heads, head_size]. The page
// carries `passes` head planes per physical layer; pass p reads heads
// [p*kv_heads, (p+1)*kv_heads).
const float* KvRow(const PagedKvCache& kv, int which,
                   const std::vector<int32_t>& bt, int64_t pos,
                   int64_t head_offset) {
  const int64_t bs = kv.block_size, h = kv.num_kv_heads, d = kv.head_size;
  const int64_t block = bt[static_cast<size_t>(pos / bs)];
  const int64_t off = pos % bs;
  return reinterpret_cast<const float*>(kv.data) +
         static_cast<size_t>(which * bs * h * d + block * 2 * bs * h * d +
                             off * h * d + head_offset * d);
}

float* KvRowMut(PagedKvCache& kv, int which, const std::vector<int32_t>& bt,
                int64_t pos, int64_t head_offset) {
  return const_cast<float*>(KvRow(kv, which, bt, pos, head_offset));
}

// One request's short-conv state row. `offset` is in channel units and
// already includes the pass*channels base.
float* ConvRow(GdnStateCache& g, int64_t slot, int64_t packed, int64_t block_off,
               int64_t conv, int64_t channels) {
  // State layout [request slot, packed (layer,pass), tap, channel], so a slot's
  // [tap, channel] block is contiguous with `channels` stride, which is what
  // Inkling2ConvStep reads.
  const vt::Tensor& t = g.states[0];
  int64_t row = 1;
  for (int i = 1; i < t.rank; ++i) row *= t.shape[i];
  // block_off is a CHANNEL offset inside the packed slot's [tap, channels]
  // block, not a tap stride. Adding it once puts hist[lag*channels + c] on
  // element (tap lag, channel block_off + c).
  return static_cast<float*>(t.data) + static_cast<size_t>(slot * row) +
         static_cast<size_t>(packed * (conv - 1) * channels) +
         static_cast<size_t>(block_off);
}

void Sigmoid(float* out, const float* x, int64_t n) {
  for (int64_t i = 0; i < n; ++i)
    out[i] = 1.0F / (1.0F + std::exp(-x[i]));
}

}  // namespace

// Wave-11 diagnosis only: the layer of the AttnRes mix currently running, set
// around each stage so the bank states and probabilities land in the tap
// stream when VT_INKLING2_MIX_TAPS is set.
static thread_local int64_t g_inkling2_mix_tap_layer = -1;

void Inkling2TapWrite(const char* name, int64_t layer,
                      const std::vector<float>& v) {
  TapWrite(name, layer, v);
}

void Inkling2LoopServeLogits(float* out, const float* scores, int64_t vocab,
                             int64_t vocab_padded, float softcap) {
  for (int64_t i = 0; i < vocab_padded; ++i)
    out[i] = -std::numeric_limits<float>::infinity();
  for (int64_t i = 0; i < vocab; ++i)
    out[i] = softcap != 0.0F ? softcap * std::tanh(scores[i] / softcap) : scores[i];
}

void Inkling2LoopSlotLayout(const Inkling2LoopParams& p, int64_t slot,
                            int64_t* phys, int64_t* pass, int64_t* packed) {
  SlotLayout(p, slot, phys, pass, packed);
}

ForwardLogits Inkling2LoopPagedForward(const Inkling2LoopWeights& w,
                                       const Inkling2LoopParams& p,
                                       const ModelForwardInput& input) {
  const int64_t H = p.hidden;
  const int64_t T = static_cast<int64_t>(input.token_ids.size());
  VT_CHECK(T > 0, "inkling2_loop paged forward: empty token sequence");
  VT_CHECK(input.num_reqs <= 1,
           "inkling2_loop paged forward: BATCHED decode is not ported — a "
           "multi-request step would be decoded as one causal sequence; "
           "refusing by name");
  VT_CHECK(static_cast<int64_t>(input.positions.size()) == T,
           "inkling2_loop paged forward: incomplete attention metadata");
  VT_CHECK(input.attn_kv.size() == 1 && input.gdn_state.size() == 1,
           "inkling2_loop paged forward: the runner supplied a cache set that "
           "does not match the single packed KV / short-conv group");

  const int64_t conv = p.shortconv;
  const int64_t kvheads = p.kv_heads[0];
  const int64_t kv_dim = kvheads * p.head_dim;
  const int64_t channels = 2 * kv_dim + 2 * H;

  const MultiKvCacheIndex* mk = input.multi_kv;
  VT_CHECK(mk != nullptr && mk->group_ids != nullptr &&
               mk->layer_names != nullptr,
           "inkling2_loop paged forward: no by-name cache channel — this model "
           "publishes two groups and cannot address its pages without it");
  int kv_group = -1, conv_group = -1;
  for (size_t i = 0; i < mk->layer_names->size(); ++i) {
    const std::string name((*mk->layer_names)[i]);
    if (kv_group < 0 && name == Inkling2LoopKvName(0))
      kv_group = (*mk->group_ids)[i];
    if (conv_group < 0 && name == Inkling2LoopConvName(1))
      conv_group = (*mk->group_ids)[i];
  }
  if (kv_group < 0 || conv_group < 0) {
    std::string seen;
    for (size_t i = 0; i < mk->layer_names->size() && i < 8; ++i)
      seen += "[" + (*mk->layer_names)[i] + "->" +
              std::to_string((*mk->group_ids)[i]) + "] ";
    VT_CHECK(false,
             "inkling2_loop paged forward: could not resolve the published KV "
             "and short-conv groups by name; saw " + seen);
  }
  VT_CHECK(kv_group != conv_group,
           "inkling2_loop paged forward: the KV and short-conv groups collapsed "
           "to the same group id");
  int kv_cols = 0, conv_cols = 0;
  const std::vector<int32_t>* kv_bt = mk->BlockTableForGroup(kv_group, &kv_cols);
  const std::vector<int32_t>* conv_bt =
      mk->BlockTableForGroup(conv_group, &conv_cols);
  VT_CHECK(kv_bt != nullptr && kv_cols > 0 && conv_bt != nullptr && conv_cols > 0,
           "inkling2_loop paged forward: the engine gathered no block table for "
           "a published group");
  // Both groups publish the same physical layer names, so their block tables
  // are identical; the KV table is the one the attention gather uses.
  for (const PagedKvCache& kv : input.attn_kv) {
    VT_CHECK(kv.data != nullptr && kv.block_size > 0 &&
                 kv.dtype == vt::DType::kF32 &&
                 kv.num_kv_heads == p.layers * p.passes * kvheads &&
                 kv.head_size == p.head_dim,
             "inkling2_loop paged forward: a paged KV cache has the wrong "
             "geometry or is not f32");
  }

  int64_t state_slot = -1;
  if (input.gdn_meta.non_spec_state_indices_tensor.has_value() &&
      !input.gdn_meta.non_spec_state_indices_tensor->empty())
    state_slot = (*input.gdn_meta.non_spec_state_indices_tensor)[0];
  VT_CHECK(state_slot >= 0,
           "inkling2_loop paged forward: no recurrent state index in the GDN "
           "metadata — the runner did not wire the short-conv group");

  bool fresh = false;
  int64_t max_pos = 0;
  for (const int32_t pos : input.positions) {
    if (pos == 0) fresh = true;
    max_pos = std::max(max_pos, static_cast<int64_t>(pos));
  }
  VT_CHECK(max_pos < p.n_swa,
           "inkling2_loop paged forward: sequence length past the sliding "
           "window is not ported (the window-slide page recycle is owed)");

  for (const GdnStateCache& g : input.gdn_state) {
    VT_CHECK(g.states.size() >= 1 && g.states[0].data != nullptr &&
                 g.states[0].dtype == vt::DType::kF32 &&
                 g.states[0].device.type == vt::DeviceType::kCPU,
             "inkling2_loop paged forward: the short-conv state must be a "
             "single f32 row on a host-addressable device");
    const vt::Tensor& t = g.states[0];
    int64_t row = 1;
    for (int i = 1; i < t.rank; ++i) row *= t.shape[i];
    VT_CHECK(row >= p.layers * p.passes * channels * (conv - 1),
             "inkling2_loop paged forward: short-conv state row is too narrow "
             "for all loop passes of K, V, attention output and FFN output");
    VT_CHECK(state_slot < t.shape[0],
             "inkling2_loop paged forward: state slot out of range");
    if (fresh)
      std::memset(ConvRow(const_cast<GdnStateCache&>(g), state_slot, 0, 0, conv,
                          channels), 0,
                  static_cast<size_t>(row) * sizeof(float));
  }

  std::vector<int32_t> gather = input.logits_indices;
  if (gather.empty()) {
    gather.resize(static_cast<size_t>(T));
    for (int64_t t = 0; t < T; ++t) gather[static_cast<size_t>(t)] = static_cast<int32_t>(t);
  }
  std::vector<float> hiddens(static_cast<size_t>(T) * static_cast<size_t>(H));

  const auto mix = [&](const std::vector<std::vector<float>>& blocks,
                       const std::vector<float>& cur,
                       const Inkling2LoopTensor& query, int64_t nq,
                       std::vector<float>& out) {

    std::vector<const float*> sources;
    for (auto it = blocks.rbegin(); it != blocks.rend(); ++it)
      sources.push_back(it->data());
    out.resize(static_cast<size_t>(nq * H));
    Inkling2AttnRes(out.data(), sources, cur.data(), query.Ptr(), nq, 1, H,
                    g_inkling2_mix_tap_layer);
  };

  const auto conv_step = [&](GdnStateCache& g, int64_t packed, int64_t block_off,
                             const std::vector<float>& cur,
                             const Inkling2LoopTensor& weight,
                             const float* dynamic, int64_t nchan,
                             int64_t n_heads, std::vector<float>& out) {
    float* hist = ConvRow(g, state_slot, packed, block_off, conv, channels);
    const vt::Tensor& ht = g.states[0];
    int64_t hrow = 1;
    for (int i = 1; i < ht.rank; ++i) hrow *= ht.shape[i];
    float* hbase = static_cast<float*>(ht.data);
    VT_CHECK(hist >= hbase &&
                 hist + (conv - 1) * channels <=
                     hbase + static_cast<size_t>(ht.shape[0]) * hrow,
             "inkling2_loop paged forward: short-conv state window out of "
             "bounds (packed=" + std::to_string(packed) +
                 ", block_off=" + std::to_string(block_off) + ")");
    out.resize(static_cast<size_t>(nchan));
    if (std::getenv("VT_INKLING2_TAPS_OUT") != nullptr && packed == 0 &&
        block_off == 2 * kv_dim)
      TapWrite("hist_post", 0, std::vector<float>(hist, hist + 3 * nchan));
    Inkling2ConvStep(hist, out.data(), cur.data(), weight.Ptr(), dynamic,
                     nchan, n_heads, conv, channels);
  };


  // ── Layer-major prefill (row NEW-CANDIDATE-PORTS wave 4). The oracle's
  // prefill is LAYER-major: one nrc=T mul_mat per projection per layer, whose
  // weights sit in the CPU repack buffer and dispatch to
  // ggml_gemm_q8_0_4x8_q8_0 (per-8-element partial scale, d_w[l]*d_x[l]). A
  // per-token m=1 call can never reach that gemm tier, and its vec_dot order
  // (four 8-wide partials summed before one scale) is ULP dust against it —
  // the seeded divergence behind the raw j=5 flip. So for T>=2 the
  // repack-eligible Q8_0 projections (q/k/v/r/dyn/sinks; NVFP4, BF16 and
  // Q5_K keep their proven arms) are issued ONCE per layer over the whole
  // ubatch through vt::cpu::QuantRepackMatmul, bit-proven against the
  // oracle's captured kproj rows (4096/4096 gemm tier, 1024/1024 gemv tier).
  // Decode (T==1) keeps the existing per-token arm byte-identical.
  std::vector<float> taus(static_cast<size_t>(T));
  std::vector<std::vector<float>> xs(static_cast<size_t>(T));
  std::vector<std::vector<std::vector<float>>> blocks_l(static_cast<size_t>(T));
  std::vector<std::vector<float>> prelude_out_l(static_cast<size_t>(T));
  std::vector<std::vector<std::vector<float>>> prelude_blocks_l(static_cast<size_t>(T));
  for (int64_t tt = 0; tt < T; ++tt) {
    const int64_t pos = static_cast<int64_t>(input.positions[static_cast<size_t>(tt)]);
    const int32_t token = input.token_ids[static_cast<size_t>(tt)];
    VT_CHECK(token >= 0 && token < p.vocab_padded,
             "inkling2_loop paged forward: prompt token id out of range");
    std::vector<float>& x = xs[static_cast<size_t>(tt)];
    x.resize(static_cast<size_t>(H));
    // token_embd.weight is row-major [padded vocab, hidden]: the row stride is
    // the hidden width, not the vocabulary count.
    const float* emb = w.embed.Ptr() + static_cast<size_t>(token) * static_cast<size_t>(H);
    std::memcpy(x.data(), emb, static_cast<size_t>(H) * sizeof(float));
    Inkling2RmsNorm(x.data(), x.data(), w.tok_norm.Ptr(), 1, H, p.eps);
    taus[static_cast<size_t>(tt)] =
        1.0F + p.log_alpha *
                   std::log(std::max(1.0F, static_cast<float>(pos + 1) /
                                                   static_cast<float>(p.log_floor)));
  }

    // Stage A (per token, pure): the AttnRes bank mix, the gated cross-pass
    // controller and the input norms. No cache or weight state is touched, so
    // it can run for every token of the ubatch before the projections.
    const auto layer_stageA = [&](int64_t ip, int64_t slot, int64_t tt,
                                  std::vector<float>& cur,
                                  std::vector<std::vector<float>>& bank_blocks,
                                  const std::vector<float>* messages,
                                  std::vector<float>& in0,
                                  std::vector<float>& in1,
                                  std::vector<float>& in2,
                                  std::vector<float>& inp_sa) {
    // inp_sa is the PRE-norm residual: the block-boundary push and the
    // residual adds both use it (the original code saved it before the norms).
    inp_sa = cur;

      int64_t phys = 0, pass = 0, packed = 0;
      Inkling2LoopSlotLayout(p, slot, &phys, &pass, &packed);
      const Inkling2LoopLayerWeights& b = w.layers[static_cast<size_t>(phys)];
      const int64_t head_off = packed * kvheads;
      if (std::getenv("VT_INKLING2_SLOT_PROBE") != nullptr && ip == p.core_start)
        std::fprintf(stderr,
                     "W1SLOT visit_ip=%lld slot=%lld phys=%lld pass=%lld packed=%lld "
                     "bank=%zu kv_head_off=%lld conv_chan_off=%lld\n",
                     static_cast<long long>(ip), static_cast<long long>(slot),
                     static_cast<long long>(phys), static_cast<long long>(pass),
                     static_cast<long long>(packed), bank_blocks.size(),
                     static_cast<long long>(head_off),
                     static_cast<long long>(packed * channels));
      const bool swa = p.swa(ip);
      const bool dump =
          tt == T - 1 && std::getenv("VT_INKLING2_TAPS_OUT") != nullptr;
      g_inkling2_mix_tap_layer =
          std::getenv("VT_INKLING2_MIX_TAPS") != nullptr ? ip : -1;
      // The per-token projection arm moved to Inkling2BatchedProj: for T>=2
      // the repack-eligible Q8_0 weights must reach the gemm tier, which a
      // per-token m=1 call can never do.

      // ── AttnRes mix + optional gated cross-pass controller (inkling2.cpp:313-340)
      in0 = cur;
      in1 = cur;
      in2 = cur;
      std::vector<float> mixed;
      if (ip > 0) {
        // Sliding-window layers store ONE query as a rank-1 [hidden] tensor;
        // full layers store three as [hidden, 3].
        const int64_t nq = b.attn_res_query.shape.size() == 1
                               ? 1
                               : b.attn_res_query.Dim(1);
        mix(bank_blocks, cur, b.attn_res_query, nq, mixed);
        in0 = GatherQuery(mixed, 0, nq, H);
        if (!swa) {
          in1 = GatherQuery(mixed, 1, nq, H);
          in2 = GatherQuery(mixed, 2, nq, H);
        } else in1 = in2 = in0;
      }
      if (messages != nullptr) {
        for (int64_t j = 0; j < 3; ++j) {
          std::vector<float> out(H);
          const std::vector<float> msgv = GatherQuery(*messages, j, 4, H);
          const float* msg = msgv.data();
          Inkling2Control(out.data(), (j == 0 ? in0 : j == 1 ? in1 : in2).data(),
                          msg, b.ctrl_down[j], b.ctrl_gain[j], b.ctrl_forget[j],
                          1, H, p.gate_rank);
          if (j == 0) in0 = out;
          else if (j == 1) in1 = out;
          else in2 = out;
        }
      }
      if (swa && messages != nullptr) {
        Inkling2RmsNorm(in0.data(), in0.data(), b.attn_norm.Ptr(), 1, H, p.eps);
        Inkling2RmsNorm(in1.data(), in1.data(), b.attn_norm.Ptr(), 1, H, p.eps);
        Inkling2RmsNorm(in2.data(), in2.data(), b.attn_norm.Ptr(), 1, H, p.eps);
      } else if (swa) {
        Inkling2RmsNorm(in0.data(), in0.data(), b.attn_norm.Ptr(), 1, H, p.eps);
        in1 = in0;
        in2 = in0;
      } else {
        Inkling2RmsNorm(in0.data(), in0.data(), b.q_inp_norm.Ptr(), 1, H, p.eps);
        Inkling2RmsNorm(in1.data(), in1.data(), b.k_inp_norm.Ptr(), 1, H, p.eps);
        Inkling2RmsNorm(in2.data(), in2.data(), b.v_inp_norm.Ptr(), 1, H, p.eps);
      }
      if (dump) TapWrite("attn_in", ip, in0);
      if (std::getenv("VT_INKLING2_TAPS_OUT") != nullptr) {
        TapWrite("in1", ip, in1);
        TapWrite("in2", ip, in2);
      }
    };

    // Stage C (sequential in position): the short conv, clipping, the paged
    // K/V store, attention, gate/wo and MoE. Projection rows arrive from the
    // layer-major batch; the conv state and cache writes stay per position.
    const auto layer_stageC = [&](int64_t ip, int64_t slot, int64_t tt, float tau,
                                  std::vector<float>& cur,
                                  std::vector<std::vector<float>>& bank_blocks,
                                  const std::vector<float>& in0,
                                  const std::vector<float>& inp_sa,
                                  const float* q_in, const float* k_in,
                                  const float* v_in, const float* r_in,
                                  const float* dyn_k, const float* dyn_v_in,
                                  const float* sinks_in,
                                  const std::vector<float>* messages) {
    int64_t phys = 0, cpass = 0, packed = 0;
    Inkling2LoopSlotLayout(p, slot, &phys, &cpass, &packed);
    const Inkling2LoopLayerWeights& b = w.layers[static_cast<size_t>(phys)];
    PagedKvCache& kv = input.attn_kv[0];
    GdnStateCache& gst = input.gdn_state[0];
    const int64_t head_off = packed * kvheads;
    const bool swa = p.swa(ip);
    const int64_t heads = p.heads[static_cast<size_t>(ip)];
    const int64_t dh = p.head_dim;
    const int64_t pos =
        static_cast<int64_t>(input.positions[static_cast<size_t>(tt)]);
    const bool dump =
        tt == T - 1 && std::getenv("VT_INKLING2_TAPS_OUT") != nullptr;
    g_inkling2_mix_tap_layer =
        std::getenv("VT_INKLING2_MIX_TAPS") != nullptr ? ip : -1;
      // ── short conv, clipping (inkling2.cpp:342-364). The projections were
      // issued once for the whole ubatch above; this row's K/V are mutated in
      // place by the conv exactly as the token-major code did.
      std::vector<float> q(q_in, q_in + heads * dh);
      std::vector<float> k(k_in, k_in + kvheads * dh);
      std::vector<float> v(v_in, v_in + kvheads * dh);
      std::vector<float> r(r_in, r_in + p.n_rel * heads);
      const bool tapconv =
          std::getenv("VT_INKLING2_TAPS_OUT") != nullptr && true;
      if (tapconv) {
        TapWrite("kproj", ip, k);
        TapWrite("kpreconv", ip, k);
        TapWrite("wvproj", ip, v);
        TapWrite("relproj", ip, r);
        TapWrite("vpreconv", ip, v);
        float* hk = ConvRow(gst, state_slot, packed, 0, conv, channels);
        TapWrite("hist_k_pre", ip,
                 std::vector<float>(hk, hk + (conv - 1) * (kvheads * dh)));
      }
      if (!swa) {
        if (dump && ip == 5) TapWrite("k_proj", ip, k);
        if (tapconv)
          TapWrite("kproj_in", ip,
                   std::vector<float>(k_in, k_in + kvheads * dh));
        std::vector<float> dyn(dyn_k, dyn_k + conv * kvheads);
        if (tapconv) TapWrite("dyn_k", ip, dyn);
        conv_step(gst, packed,0, k, b.k_conv, dyn.data(), kvheads * dh, kvheads, k);
        std::vector<float> dyn_v(dyn_v_in, dyn_v_in + conv * kvheads);
        if (tapconv) TapWrite("vconvproj", ip, dyn_v);
        conv_step(gst, packed,kv_dim, v, b.v_conv, dyn_v.data(), kvheads * dh, kvheads, v);
      } else {
        conv_step(gst, packed,0, k, b.k_conv, nullptr, kvheads * dh, kvheads, k);
        conv_step(gst, packed,kv_dim, v, b.v_conv, nullptr, kvheads * dh, kvheads, v);
      }
      if (tapconv) {
        TapWrite("kpostconv", ip, k);
        TapWrite("vpostconv", ip, v);
        TapWrite("qpreclip", ip, q);
        TapWrite("rpreclip", ip, r);
      }
      Inkling2Clip(q.data(), q.data(), b.q_clip.Ptr(), heads, dh, p.qk_clip);
      Inkling2Clip(k.data(), k.data(), nullptr, kvheads, dh, p.qk_clip);
      const std::vector<float> ones(static_cast<size_t>(dh), 1.0F);
      for (int64_t h = 0; h < kvheads; ++h)
        Inkling2RmsNorm(v.data() + h * dh, v.data() + h * dh, ones.data(), 1,
                        dh, p.eps);
      Inkling2Clip(r.data(), r.data(), b.rel_clip.Ptr(), heads, p.n_rel,
                   p.rel_clip);
      if (tapconv) {
        TapWrite("kclip", ip, k);
        TapWrite("vclip", ip, v);
        TapWrite("rclip", ip, r);
      }
      if (!swa) {
        for (float& f : q) f *= tau;
        for (float& f : r) f *= tau;
      }
      if (tapconv) TapWrite("qtau", ip, q);

      // ── paged K/V store and causal gather (inkling2.cpp:366-394)
      VT_CHECK(pos / kv.block_size < kv_cols &&
                   (*kv_bt)[static_cast<size_t>(pos / kv.block_size)] <
                       kv.num_blocks,
               "inkling2_loop paged forward: KV block table has no page for "
               "position " + std::to_string(pos));
      const float* kbase = reinterpret_cast<const float*>(kv.data);
      const int64_t kspan = kv.num_blocks * 2 * kv.block_size *
                            kv.num_kv_heads * kv.head_size;
      for (int64_t h = 0; h < kvheads; ++h) {
        float* kp = KvRowMut(kv, 0, *kv_bt, pos, head_off + h);
        float* vp = KvRowMut(kv, 1, *kv_bt, pos, head_off + h);
        VT_CHECK(kp >= kbase && vp + dh <= kbase + kspan,
                 "inkling2_loop paged forward: KV page write out of bounds");
        // The oracle's KV cache is F16 (llama-context.cpp:4441-4442) and the
        // flash kernel reads the F16-rounded rows, not the F32 projections.
        for (int64_t d = 0; d < dh; ++d) {
          kp[d] = inkling2_dots::F32FromF16(
              inkling2_dots::F16FromF32(k[static_cast<size_t>(h * dh + d)]));
          vp[d] = inkling2_dots::F32FromF16(
              inkling2_dots::F16FromF32(v[static_cast<size_t>(h * dh + d)]));
        }
      }
      // Per-head sink logits are a projection of the (mixed, controlled,
      // normalized) attention input, not a stored weight (inkling2.cpp:371).
      std::vector<float> sinks(sinks_in, sinks_in + heads);
      const int64_t extent = swa ? p.n_swa : p.n_extent;
      std::vector<const float*> keys, vals;
      for (int64_t j = 0; j <= pos; ++j) {
        if (pos - j >= extent) continue;
        keys.push_back(KvRow(kv, 0, *kv_bt, j, head_off));
        vals.push_back(KvRow(kv, 1, *kv_bt, j, head_off));
      }
      // Gathered relative bias, minus the sink logit, in the compacted key
      // order. llama.cpp gathers R @ attn_rel_bias^T by distance then folds
      // the sink in before the softmax scale (inkling2.cpp:373-394).
      std::vector<float> flat(static_cast<size_t>(keys.size() * heads));
      for (int64_t j = 0, c = 0; j <= pos; ++j) {
        if (pos - j >= extent) continue;
        for (int64_t h = 0; h < heads; ++h) {
          // The oracle builds this table with ggml_mul_mat on F32 weights
          // (inkling2.cpp:374-380), so the executed dot is ggml_vec_dot_f32's
          // NEON branch with f32 lane accumulators — not a double sum. The
          // router-logits fix (wave 9) is the same class.
          flat[static_cast<size_t>(c * heads + h)] =
              Inkling2DotF32Vec(
                  b.rel_bias.Ptr() + (pos - j) * p.n_rel,
                  r.data() + h * p.n_rel, p.n_rel) -
              sinks[static_cast<size_t>(h)];
        }
        ++c;
      }
      std::vector<float> att(static_cast<size_t>(heads * dh));
      if (dump) {
        TapWrite("q", ip, q);
        TapWrite("k", ip, k);
        TapWrite("v", ip, v);
        TapWrite("r", ip, r);
        TapWrite("sinks", ip, sinks);
        TapWrite("bias", ip, flat);
        {
          std::vector<float> kvk, kvv;
          for (int64_t h = 0; h < kvheads; ++h) {
            const float* kp = KvRow(kv, 0, *kv_bt, pos, head_off + h);
            const float* vp = KvRow(kv, 1, *kv_bt, pos, head_off + h);
            kvk.insert(kvk.end(), kp, kp + dh);
            kvv.insert(kvv.end(), vp, vp + dh);
          }
          TapWrite("kv_k", ip, kvk);
          TapWrite("kv_v", ip, kvv);
          std::vector<float> allk, allv;
          for (const float* key_ptr : keys)
            allk.insert(allk.end(), key_ptr, key_ptr + kvheads * dh);
          for (const float* val_ptr : vals)
            allv.insert(allv.end(), val_ptr, val_ptr + kvheads * dh);
          TapWrite("all_k", ip, allk);
          TapWrite("all_v", ip, allv);
        }
      }
      Inkling2AttentionStep(att.data(), q.data(), keys, vals, flat.data(), heads,
                            kvheads, dh, static_cast<int64_t>(keys.size()),
                            1.0F / std::sqrt(static_cast<float>(dh)));
      if (dump) TapWrite("att_raw", ip, att);
      std::vector<float> gateval(static_cast<size_t>(heads * dh));
      {
        // The oracle executes this as the same repack-gemm/mmla Q8_0 tier as
        // q/k/v/r (build_lora_mm on the whole graph), not the plain
        // Inkling2MatVec dot; route it through the identical arm.
        std::vector<float> gate_rows;
        Inkling2BatchedProj(gate_rows, b.wqkv_gate, w, in0.data(), 1);
        gateval = std::move(gate_rows);
      }
      if (tapconv) TapWrite("gate_raw", ip, gateval);
      Sigmoid(gateval.data(), gateval.data(), heads * dh);
      for (size_t i = 0; i < att.size(); ++i) att[i] *= gateval[i];
      if (tapconv) TapWrite("wo_in", ip, att);
      std::vector<float> wo(static_cast<size_t>(H));
      {
        std::vector<float> wo_rows;
        Inkling2BatchedProj(wo_rows, b.wo, w, att.data(), 1);
        wo = std::move(wo_rows);
      }
      if (dump) TapWrite("wo_raw", ip, wo);
      conv_step(gst, packed,2 * kv_dim, wo, b.post_conv, nullptr, H, 1, wo);
      if (dump) TapWrite("attn_out", ip, wo);

      // llama.cpp: at a block boundary the ATTENTION OUTPUT becomes the new
      // residual stream (the input is pushed to the bank); elsewhere the
      // attention output is added to the input. Never keep the input itself.
      if (ip % p.block_size == 0) {
        if (tt == T - 1 && std::getenv("VT_INKLING2_TAPS_OUT") != nullptr)
          TapWrite("block_push", ip, inp_sa);
        bank_blocks.push_back(inp_sa);
        cur = wo;
      } else {
        for (int64_t i = 0; i < H; ++i)
          cur[static_cast<size_t>(i)] = inp_sa[static_cast<size_t>(i)] +
                                        wo[static_cast<size_t>(i)];
      }

      // ── MoE with its residual (inkling2.cpp:408-437)
      const std::vector<float> ffn_inp = cur;
      std::vector<float> ffn_mix;
      mix(bank_blocks, cur, b.ffn_res_query, 1, ffn_mix);
      if (messages != nullptr) {
        std::vector<float> blended(H);
        const std::vector<float> msgv = GatherQuery(*messages, 3, 4, H);
        Inkling2Control(blended.data(), ffn_mix.data(), msgv.data(),
                        b.ctrl_down[3],
                        b.ctrl_gain[3], b.ctrl_forget[3], 1, H, p.gate_rank);
        ffn_mix = blended;
      }
      if (dump) {
        TapWrite("ffn_mix", ip, ffn_mix);
        TapWrite("l0_in", ip, inp_sa);
        TapWrite("ffn_inp", ip, ffn_inp);
      }
      Inkling2RmsNorm(ffn_mix.data(), ffn_mix.data(), b.ffn_norm.Ptr(), 1, H, p.eps);
      if (dump) TapWrite("ffn_norm", ip, ffn_mix);
      std::vector<float> moe(static_cast<size_t>(H));
      Inkling2Moe(moe.data(), ffn_mix.data(), b, p, ip);
      if (dump) TapWrite("moe", ip, moe);
      conv_step(gst, packed,2 * kv_dim + H, moe, b.ffn_post_conv, nullptr, H, 1, moe);
      for (int64_t i = 0; i < H; ++i) cur[static_cast<size_t>(i)] = ffn_inp[static_cast<size_t>(i)] + moe[static_cast<size_t>(i)];
      if (dump) TapWrite("l_out", ip, cur);
    };

  // Per-token bank snapshot for a loop pass (the bank must OWN its contents;
  // llama.cpp's bank copies ggml tensor pointers, which stay valid).
  struct BankState {
    std::vector<std::vector<float>> storage;
    std::vector<const float*> bank;
    std::vector<float> bank_out;
  };
  std::vector<BankState> banks(static_cast<size_t>(T));

  // One layer across the WHOLE ubatch: stage A per token, then the batched
  // projections (the oracle's gemm order), then stage C per token through the
  // conv state and the paged cache.
  const auto layer_ub = [&](int64_t ip, int64_t slot, int64_t pass,
                            const std::vector<BankState>* banks) {
    int64_t phys = 0, ppass = 0, packed = 0;
    Inkling2LoopSlotLayout(p, slot, &phys, &ppass, &packed);
    const Inkling2LoopLayerWeights& b = w.layers[static_cast<size_t>(phys)];
    const bool swa = p.swa(ip);
    const int64_t heads = p.heads[static_cast<size_t>(ip)];

    std::vector<std::vector<float>> a0(static_cast<size_t>(T)), a1(static_cast<size_t>(T)),
        a2(static_cast<size_t>(T)), sa(static_cast<size_t>(T));
    std::vector<std::vector<float>> msgs(static_cast<size_t>(T));
    for (int64_t tt = 0; tt < T; ++tt) {
      const std::vector<float>* msg = nullptr;
      if (pass > 0) {
        // Per-(pass, ip) cross-pass messages, exactly as the token-major code
        // recomputed them: the bank snapshot is fixed within a pass, the
        // message query is per layer.
        std::vector<float>& m = msgs[static_cast<size_t>(tt)];
        m.resize(static_cast<size_t>(4 * H));
        Inkling2AttnRes(m.data(), (*banks)[static_cast<size_t>(tt)].bank,
                        (*banks)[static_cast<size_t>(tt)].bank_out.data(),
                        b.msg_query.Ptr(), 4, 1, H);
        if (tt == T - 1 && std::getenv("VT_INKLING2_TAPS_OUT") != nullptr) {
          TapWrite("loop_msg", ip, m);
          for (const float* bp : (*banks)[static_cast<size_t>(tt)].bank)
            TapWrite("bank", ip, std::vector<float>(bp, bp + H));
          TapWrite("bank_out", ip, (*banks)[static_cast<size_t>(tt)].bank_out);
        }
        msg = &m;
      }
      layer_stageA(ip, slot, tt, xs[static_cast<size_t>(tt)],
                   blocks_l[static_cast<size_t>(tt)], msg, a0[static_cast<size_t>(tt)],
                   a1[static_cast<size_t>(tt)], a2[static_cast<size_t>(tt)],
                   sa[static_cast<size_t>(tt)]);
    }

    // Stack the normalized attention inputs into row-major [T, H] matrices.
    std::vector<float> act0(static_cast<size_t>(T) * static_cast<size_t>(H)),
        act1(act0.size()), act2(act0.size());
    for (int64_t tt = 0; tt < T; ++tt) {
      std::memcpy(act0.data() + tt * H, a0[static_cast<size_t>(tt)].data(),
                  static_cast<size_t>(H) * sizeof(float));
      std::memcpy(act1.data() + tt * H, a1[static_cast<size_t>(tt)].data(),
                  static_cast<size_t>(H) * sizeof(float));
      std::memcpy(act2.data() + tt * H, a2[static_cast<size_t>(tt)].data(),
                  static_cast<size_t>(H) * sizeof(float));
    }
    std::vector<float> q_all, k_all, v_all, r_all, dynk_all, dynv_all, sinks_all;
    Inkling2BatchedProj(q_all, b.wq, w, act0.data(), T);
    Inkling2BatchedProj(k_all, b.wk, w, act1.data(), T);
    Inkling2BatchedProj(v_all, b.wv, w, act2.data(), T);
    Inkling2BatchedProj(r_all, b.rel, w, act0.data(), T);
    if (!swa) {
      Inkling2BatchedProj(dynk_all, b.k_conv_proj, w, act1.data(), T);
      Inkling2BatchedProj(dynv_all, b.v_conv_proj, w, act2.data(), T);
    }
    Inkling2BatchedProj(sinks_all, b.sink_proj, w, act0.data(), T);
    const int64_t q_rows = b.wq.shape[0], k_rows = b.wk.shape[0],
                  v_rows = b.wv.shape[0], r_rows = b.rel.shape[0],
                  // SWA layers carry no dynamic-conv projections: the tensors
                  // exist but their shape is empty, so guard the row count.
                  dk_rows = b.k_conv_proj.shape.empty()
                                ? 0
                                : b.k_conv_proj.shape[0],
                  sinks_rows = heads;
    for (int64_t tt = 0; tt < T; ++tt) {
      layer_stageC(ip, slot, tt, taus[static_cast<size_t>(tt)],
                   xs[static_cast<size_t>(tt)], blocks_l[static_cast<size_t>(tt)],
                   a0[static_cast<size_t>(tt)], sa[static_cast<size_t>(tt)],
                   q_all.data() + tt * q_rows, k_all.data() + tt * k_rows,
                   v_all.data() + tt * v_rows, r_all.data() + tt * r_rows,
                   swa ? nullptr : dynk_all.data() + tt * dk_rows,
                   swa ? nullptr : dynv_all.data() + tt * dk_rows,
                   sinks_all.data() + tt * sinks_rows,
                   pass > 0 ? &msgs[static_cast<size_t>(tt)] : nullptr);
    }
  };

  for (int64_t ip = 0; ip < p.core_start; ++ip) {
    layer_ub(ip, ip, 0, nullptr);
    if (ip == p.core_start - 1) {
      for (int64_t tt = 0; tt < T; ++tt) {
        prelude_out_l[static_cast<size_t>(tt)] = xs[static_cast<size_t>(tt)];
        prelude_blocks_l[static_cast<size_t>(tt)] = blocks_l[static_cast<size_t>(tt)];
      }
    }
  }
  for (int64_t pass = 0; pass < p.passes; ++pass) {
    if (pass > 0) {
      for (int64_t tt = 0; tt < T; ++tt) {
        BankState& bs = banks[static_cast<size_t>(tt)];
        bs.storage.clear();
        bs.bank.clear();
        for (size_t i = prelude_blocks_l[static_cast<size_t>(tt)].size() + 1;
             i < blocks_l[static_cast<size_t>(tt)].size(); ++i)
          bs.storage.push_back(blocks_l[static_cast<size_t>(tt)][i]);
        std::reverse(bs.storage.begin(), bs.storage.end());
        for (const auto& sb : bs.storage) bs.bank.push_back(sb.data());
        bs.bank_out = xs[static_cast<size_t>(tt)];
        xs[static_cast<size_t>(tt)] = prelude_out_l[static_cast<size_t>(tt)];
        blocks_l[static_cast<size_t>(tt)] = prelude_blocks_l[static_cast<size_t>(tt)];
      }
    }
    for (int64_t ip = p.core_start; ip < p.core_end; ++ip) {
      const int64_t slot = pass == 0
                               ? ip
                               : p.layers + (pass - 1) * (p.core_end - p.core_start) +
                                     (ip - p.core_start);
      layer_ub(ip, slot, pass, pass > 0 ? &banks : nullptr);
    }
  }
  for (int64_t ip = p.core_end; ip < p.layers; ++ip) layer_ub(ip, ip, 0, nullptr);

  for (int64_t tt = 0; tt < T; ++tt) {
    std::vector<float> out_mix;
    mix(blocks_l[static_cast<size_t>(tt)], xs[static_cast<size_t>(tt)],
        w.output_res_query, 1, out_mix);
    std::vector<float> normed(static_cast<size_t>(H));
    Inkling2RmsNorm(normed.data(), out_mix.data(), w.output_norm.Ptr(), 1, H, p.eps);
    std::memcpy(hiddens.data() + static_cast<size_t>(tt * H), normed.data(),
                static_cast<size_t>(H) * sizeof(float));
  }


  // The runner samples over config_.vocab_size, which the W0 builder pins to
  // the GGUF's PADDED vocabulary (201024), while the oracle only scores the
  // unpadded 200058 ids. Serve the full padded width and make the padding
  // impossible to sample (-inf): dropping the tail here would leave the
  // sampler reading past each row into padding garbage, which is how a
  // temperature-0 step could return an id above the unpadded vocabulary.
  std::vector<float> logits(
      static_cast<size_t>(gather.size()) * static_cast<size_t>(p.vocab_padded),
      -std::numeric_limits<float>::infinity());
  for (size_t r = 0; r < gather.size(); ++r) {
    VT_CHECK(gather[r] >= 0 && gather[r] < T,
             "inkling2_loop paged forward: a logits index is out of range");
    float* row = logits.data() + r * static_cast<size_t>(p.vocab_padded);
    std::vector<float> scores(static_cast<size_t>(p.vocab_padded));
    Inkling2MatVec(scores.data(), w.head,
                   hiddens.data() + static_cast<size_t>(gather[r]) * static_cast<size_t>(H));
    Inkling2LoopServeLogits(row, scores.data(), p.vocab, p.vocab_padded,
                            p.softcap);
  }
  if (std::getenv("VT_INKLING2_DUMP_LOGITS") != nullptr && !logits.empty()) {
    int best = 0;
    for (int i = 1; i < static_cast<int>(logits.size()); ++i)
      if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)]) best = i;
    std::fprintf(stderr, "W1LOG argmax=%d v=%g l161721=%g l220=%g l151663=%g\n",
                 best, logits[static_cast<size_t>(best)],
                 logits.size() > 161721 ? logits[161721] : 0.0F,
                 logits.size() > 220 ? logits[220] : 0.0F,
                 logits.size() > 151663 ? logits[151663] : 0.0F);
  }
  return HostLogits(std::move(logits), p.vocab_padded);
}

}  // namespace vllm
