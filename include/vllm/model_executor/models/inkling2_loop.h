// vllm.cpp ORIGINAL — the `inkling2_loop` CPU-forward W1 model surface, row
// NEW-CANDIDATE-PORTS. No upstream mirror: the pinned vLLM registers no runnable
// path for this architecture. Reference graph: llama.cpp abca69200
// src/models/inkling2.cpp:290-470 and inkling2-loop.cpp:76-123.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/model_executor/models/model_registry.h"

namespace vllm {

// A dequantized f32 weight. All arithmetic in this arm is host f32, matching
// the llama.cpp graph; the on-disk quantization is resolved once at load.
struct Inkling2LoopTensor {
  std::vector<int64_t> shape;
  std::vector<float> data;
  // ggml type id from the GGUF header. Q8_0 tensors keep their packed bytes
  // as well: ggml converts the F32 activation to Q8_0 before a mul_mat, so
  // matching it needs the original quants, not the dequantized f32 copy.
  uint32_t ggml_type = 0;
  std::vector<uint8_t> q8_raw;
  // BF16 projections: ggml converts the F32 activation to BF16 before the
  // dot (BF16 vec_dot_type is BF16), so the packed weights are kept too.
  std::vector<uint16_t> bf16_raw;
  // Q5_K experts: ggml dots their packed weights against Q8_K activations.
  std::vector<uint8_t> q5k_raw;
  // NVFP4 experts keep their packed blocks and per-expert sidecar scales for
  // the same reason: ggml dots quant-by-quant against a Q8_0 activation.
  std::vector<uint8_t> nvfp4_raw;
  std::vector<float> nvfp4_scale;

  int64_t Numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
  int64_t Dim(size_t i) const { return shape[i]; }
  const float* Ptr() const { return data.data(); }
  float* Mut() { return data.data(); }
};

// Everything the forward consumes, all read from the released checkpoint.
struct Inkling2LoopParams {
  int64_t hidden = 0;
  int64_t layers = 0;          // physical layers (24)
  int64_t vocab = 0;           // unpadded (200058): the sampled logit width
  int64_t vocab_padded = 0;    // padded (201024): embedding/output row count
  std::vector<int64_t> heads;  // per physical layer
  std::vector<int64_t> kv_heads;
  int64_t head_dim = 0;
  int64_t n_swa = 0;
  std::vector<bool> is_swa;
  int64_t block_size = 0;
  int64_t shortconv = 0;
  int64_t n_rel = 0;
  int64_t n_extent = 0;
  int64_t log_floor = 0;
  float log_alpha = 0.0F;
  float qk_clip = 0.0F;
  float rel_clip = 0.0F;
  float eps = 1e-6F;
  float situ_beta = 0.0F;
  float situ_linear_beta = 0.0F;
  float route_scale = 1.0F;
  float softcap = 0.0F;
  int64_t experts = 0;
  int64_t topk = 0;
  int64_t expert_ff = 0;
  int64_t core_start = 0;
  int64_t core_end = 0;
  int64_t passes = 0;
  int64_t gate_rank = 0;
  int64_t n_slots = 0;  // layers + (passes-1)*(core_end-core_start)

  int64_t layer_phys(int64_t slot) const {
    return slot < layers ? slot
                         : core_start + (slot - layers) % (core_end - core_start);
  }
  bool swa(int64_t physical_layer) const {
    return is_swa[static_cast<size_t>(physical_layer)];
  }
};

Inkling2LoopParams ParseInkling2LoopParams(const HfConfig& config);

// One cache entry per slot (physical layers plus one KV/conv state per extra
// loop pass). The publisher and the forward derive the names from this helper,
// so a cache can never be published under one name and read under another.
// Names carry a physical layer index (0..layers-1): the runner resolves that
// segment to allocate one page per physical layer. The extra loop-pass states
// live as extra head planes / channel blocks inside each physical layer's page.
std::string Inkling2LoopKvName(int64_t layer);
std::string Inkling2LoopConvName(int64_t layer);

struct Inkling2LoopLayerWeights {
  Inkling2LoopTensor wq, wk, wv, wo, wqkv_gate;
  Inkling2LoopTensor q_clip, rel, rel_bias, rel_clip, sink_proj;
  Inkling2LoopTensor k_conv, v_conv, post_conv, ffn_post_conv;
  Inkling2LoopTensor attn_norm;                // SWA layers
  Inkling2LoopTensor q_inp_norm, k_inp_norm, v_inp_norm;  // full layers
  Inkling2LoopTensor k_conv_proj, v_conv_proj;            // full layers
  Inkling2LoopTensor attn_res_query;           // layers > 0
  Inkling2LoopTensor ffn_res_query, ffn_norm, ffn_gate_inp;
  Inkling2LoopTensor exp_probs_b;
  Inkling2LoopTensor gate_up_exps, down_exps;  // [experts, rows, cols] f32
  bool has_loop = false;
  Inkling2LoopTensor msg_query;                 // [hidden, 4]
  Inkling2LoopTensor ctrl_down[4], ctrl_gain[4], ctrl_forget[4];

  // Wave-14: lazily repacked Q8_0 expert weights for the shared-seam MoE arm,
  // keyed by (q8_raw data pointer, expert index). Mutable: the MoE receives
  // the layer weights as const. Lifetime is the layer weights', so a reload
  // can never alias a stale repack.
  struct Q8ExpertRepackCache {
    std::mutex mu;
    std::map<std::pair<const void*, int64_t>, std::vector<uint8_t>> entries;
  };
  mutable std::unique_ptr<Q8ExpertRepackCache> q8_expert_repack;

  // Wave 15: lazily repacked Q5_K gate/up expert weights for the transcribed
  // q5_Kx8 gemv tier (inkling2_q5k_repack_gemv.h), keyed by expert index for
  // this layer. Same ownership discipline as the Q8_0 cache above.
  struct Q5KExpertRepackCache {
    std::mutex mu;
    std::map<int64_t, std::vector<uint8_t>> entries;
  };
  mutable std::unique_ptr<Q5KExpertRepackCache> q5k_expert_repack;
};

struct Inkling2LoopWeights {
  Inkling2LoopTensor embed, head, tok_norm, output_norm, output_res_query;
  std::vector<Inkling2LoopLayerWeights> layers;  // physical layers

  // Layer-major prefill (row NEW-CANDIDATE-PORTS wave 4): lazily built
  // repacked Q8_0 copies of the projection weights, keyed by the tensor's
  // q8_raw data pointer, so the gemm tier (ggml_gemm_q8_0_4x8_q8_0 order) is
  // reachable without touching the proven plain/mmla decode arms. Mutable:
  // Forward receives the weights as const. Lifetime is the weights object's,
  // so a reload can never alias a stale cache.
  struct Q8RepackCache {
    std::mutex mu;
    std::map<const void*, std::vector<uint8_t>> entries;
  };
  mutable std::unique_ptr<Q8RepackCache> q8_repack;  // lazily created
};

// Census and validation refuse by tensor name before any weight byte is read.
// The two shipped arms carry F32, Q8_0, Q5_K, BF16 and NVFP4 (with a per-expert
// F32 <stem>.scale sidecar); an unknown name or encoding is named in the throw.
struct Inkling2LoopCensusEntry {
  std::string name;
  int64_t layer = -1;
  uint32_t ggml_type = 0;
};

struct Inkling2LoopCensus {
  std::vector<Inkling2LoopCensusEntry> entries;
  std::vector<std::string> unmapped;
  int64_t num_layers = 0;
};

Inkling2LoopCensus CensusInkling2LoopGguf(const GgufFile& gguf);
void ValidateInkling2LoopGguf(const GgufFile& gguf, const HfConfig& config);
Inkling2LoopWeights LoadInkling2LoopGgufWeights(const GgufFile& gguf,
                                                const HfConfig& config);

}  // namespace vllm
