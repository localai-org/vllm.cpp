// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) W1 weight name map and loader
// (the W5 census-accounting lift: the owed classes SKIP and COUNT instead of
// refusing whole).
// Owning row NEW-CANDIDATE-PORTS, issues ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1
// (W1) and ISSUE-LOCAL-01MAMMCQYSKN9T6MZR1QKP1B09 (W5 accounting).
// Spec: .agents/specs/nemochonk-nano-w1-cpu-text-forward.md.
//
// The consolidated Mistral safetensors names are the ones the W0 census
// classified (tools/nemochonk-index-census.py). `layers.<N>` is the SUBLAYER
// index; the W0 schedule maps it to a mixer block, exactly as the fork's
// map_ml5_weight_name does (model.py:276-303). The E MoE tensors live under the
// preceding mixer's index and the '-' dense FFN under its own; both resolve to
// the same block.
#include "vllm/model_executor/models/nemochonk_mtp.h"
#include "vllm/model_executor/models/nemochonk_weights.h"

#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "vllm/model_executor/model_loader/mxfp4_dequant.h"
#include "vllm/model_executor/model_loader/nvfp4_dequant.h"
#include "vllm/model_executor/model_loader/safetensors_reader.h"
#include "vt/dtype.h"

namespace vllm {
namespace {

bool StartsWith(const std::string& s, const std::string& p) {
  return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}
bool EndsWith(const std::string& s, const std::string& p) {
  return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

[[noreturn]] void Refuse(const std::string& name, const std::string& why) {
  throw std::runtime_error("NemoChonk weights: tensor '" + name + "' " + why +
                           " - owed to row NEW-CANDIDATE-PORTS (issue "
                           "ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1)");
}

int64_t Numel(const StTensor& t) {
  int64_t n = 1;
  for (int64_t d : t.shape) n *= d;
  return n;
}

// A dense tensor (F32/BF16) as f32 values.
std::vector<float> DenseToF32(const std::string& name, const StTensor& t) {
  const int64_t n = Numel(t);
  std::vector<float> out(static_cast<size_t>(n));
  if (t.dtype == "F32") {
    std::memcpy(out.data(), t.data, sizeof(float) * static_cast<size_t>(n));
  } else if (t.dtype == "BF16") {
    // safetensors packs tensors back-to-back, so a bf16 tensor that follows
    // an odd-sized (U8) block can start at an odd byte offset: read the pair
    // by value, never through a pointer (UBSan: misaligned load — first hit
    // by the W6 real-checkpoint path, CI sanitize-cpu 2026-12-27).
    for (int64_t i = 0; i < n; ++i) {
      uint16_t bits;
      std::memcpy(&bits, t.data + 2 * static_cast<size_t>(i), sizeof(bits));
      out[static_cast<size_t>(i)] = vt::BF16ToF32(bits);
    }
  } else {
    Refuse(name,
           "has dtype '" + t.dtype + "', which the W1 CPU loader does not read (F32/BF16 only)");
  }
  return out;
}

// A 2-D weight as f32, dequantized when an MXFP8 `qscale_weight` sidecar exists.
// Two published arms exist (the W6 real-checkpoint load is the first reader of
// the second):
//  - F8_E4M3 packed + E8M0 `qscale_weight` at [out, in/32]: the fp8 block
//    decode (the W1 spec's MXFP8 arm).
//  - BF16 + F32 `qscale_weight` at [out, in/32]: the REAL consolidated
//    checkpoint's dense/shared/GDP linears publish bf16 weights beside F32
//    (ue8m0-valued) scales. The fork's `prepare_ml5_weights`
//    (mistral_large5/nvidia/model.py:915) quantizes such pairs to MXFP8 on
//    the fly for its GPU-serving arm; the host reference reads the bf16
//    values AS THEY STAND and consumes the sidecar (shape-verified, never
//    applied). Quantizing here to mirror the fork's served numerics is the
//    mxfp8-requant Owed item (ISSUE-LOCAL-01MASV05W0Y4ZMSQPRD3NG4ZNZ wave
//    records), not this reader's behavior.
std::vector<float> LinearToF32(const std::string& name, const StTensor& w, const StTensor* qscale) {
  VT_CHECK(w.shape.size() == 2, "NemoChonk weights: '" + name + "' is not a 2-D linear weight");
  const int64_t n = w.shape[0];
  const int64_t k = w.shape[1];
  if (qscale == nullptr) return DenseToF32(name, w);
  VT_CHECK(qscale->shape.size() == 2 && qscale->shape[0] == n && qscale->shape[1] == (k + 31) / 32,
           "NemoChonk weights: '" + name + "' qscale_weight is not [out, in/32]");
  if (w.dtype == "BF16") return DenseToF32(name, w);
  VT_CHECK(w.dtype == "F8_E4M3",
           "NemoChonk weights: '" + name + "' carries a qscale_weight but is neither the "
           "published BF16 nor the F8_E4M3 arm");
  std::vector<float> out(static_cast<size_t>(n * k));
  // The checkpoint's quantization block is 1 out x 32 in with ue8m0 scales
  // (params.json). Reuses the tree's block-fp8 decoder.
  DequantFp8BlockToF32(w.data, qscale->data, n, k, 1, 32, out.data());
  return out;
}

// A packed MXFP4 tensor plus its E8M0 scale as f32 values.
std::vector<float> Mxfp4ToF32(const std::string& name, const StTensor& packed,
                              const StTensor& scale) {
  VT_CHECK(packed.shape.size() == 2 && scale.shape.size() == 2,
           "NemoChonk weights: MXFP4 '" + name + "' is not 2-D");
  const int64_t n = packed.shape[0];
  const int64_t k = packed.shape[1] * 2;
  VT_CHECK(scale.shape[0] == n && scale.shape[1] == k / 32,
           "NemoChonk weights: MXFP4 '" + name + "' scale is not [out, in/32]");
  std::vector<float> out(static_cast<size_t>(n * k));
  DequantMxfp4ToF32(packed.data, scale.data, n, k, out.data());
  return out;
}

void AssignConnection(NemoChonkWideResidual* connection, const std::string& name,
                      const std::string& rest, const StTensor& t) {
  std::vector<float> values = DenseToF32(name, t);
  if (EndsWith(rest, "reader.read_logit")) {
    connection->read_logit = std::move(values);
  } else if (EndsWith(rest, "writer.write_logit")) {
    connection->write_logit = std::move(values);
  } else if (EndsWith(rest, "writer.discount.retention_logit")) {
    connection->retention_logit = std::move(values);
  } else {
    Refuse(name, "is an unknown wide-residual member");
  }
}

// ─── the W8 MTP un-skip: the draft head's name map ──────────────────────────
// The 33 kMtpOther tensors load through the existing dense arms - BF16
// decode-by-own-dtype for the weights, the F32 qscale sidecars through the
// same carrier the W7 DSA un-skip uses - and the 2,048 kMtpExpert tensors
// join the deferred FP8 bucket the W6 mechanism already carries (the same U8
// packed shapes a trunk MoE block stores, the same eager/deferred split on
// `shards_owner`). The draft layer's own indexer and MQA tensors are the
// shapes the W7 trunk loader already reads, under `mtp_layers.0.`.
void LoadMtpTensor(const NemoChonkConfig& config, const std::string& name, const StTensor& tensor,
                   const std::function<const StTensor*(const std::string&)>& find,
                   const std::function<const StTensor*(const std::string&)>& qscale_of,
                   bool defer_experts, NemoChonkLoadCensus* accounting, NemoChonkMtpWeights* mtp) {
  // A qscale sidecar is its `<module>.weight` companion's carrier - the same
  // rule the trunk's layer names follow (one check, no value of its own).
  if (EndsWith(name, ".qscale_weight")) {
    VT_CHECK(find(name.substr(0, name.size() - 14) + ".weight") != nullptr,
             "NemoChonk weights: '" + name +
                 "' is a qscale sidecar with no matching .weight tensor");
    return;
  }
  if (name == "mtp_linear.weight") {
    mtp->eagle_linear = LinearToF32(name, tensor, qscale_of(name));
    return;
  }
  if (name == "mtp_norm.weight") {
    mtp->norm = DenseToF32(name, tensor);
    return;
  }
  if (name == "mtp_norm_e.weight") {
    mtp->norm_e = DenseToF32(name, tensor);
    return;
  }
  if (name == "mtp_norm_h.weight") {
    mtp->norm_h = DenseToF32(name, tensor);
    return;
  }
  if (!StartsWith(name, "mtp_layers.")) {
    Refuse(name, "is an MTP tensor the draft head does not read");
  }
  // `mtp_layers.<N>.<rest>` - the fork keys the draft layers
  // `str(layer_offset + i)` with one shared module; the checkpoint carries
  // `mtp_layers.0.*` alone, and a second layer's tensor is refused by name.
  const size_t first = name.find('.');
  const size_t second = name.find('.', first + 1);
  const int64_t layer = std::stoll(name.substr(first + 1, second - first - 1));
  VT_CHECK(layer >= 0 && layer < config.mtp.n_layers,
           "NemoChonk weights: '" + name + "' names an MTP layer out of range (" +
               std::to_string(config.mtp.n_layers) + " configured)");
  const std::string rest = name.substr(second + 1);
  NemoChonkDsaWeights& d = mtp->layer_dsa;
  if (rest == "attention_norm.weight") {
    mtp->layer_attn_norm = DenseToF32(name, tensor);
  } else if (rest == "ffn_norm.weight") {
    mtp->layer_ffn_norm = DenseToF32(name, tensor);
  } else if (rest == "shortcut_moe_pre_norm.weight") {
    mtp->layer_shortcut_norm = DenseToF32(name, tensor);
  } else if (rest == "attention.wq.weight") {
    d.wq = LinearToF32(name, tensor, qscale_of(name));
  } else if (rest == "attention.wk.weight") {
    d.wk = LinearToF32(name, tensor, qscale_of(name));
  } else if (rest == "attention.wv.weight") {
    d.wv = LinearToF32(name, tensor, qscale_of(name));
  } else if (rest == "attention.wo.weight") {
    d.wo = LinearToF32(name, tensor, qscale_of(name));
  } else if (rest == "attention.indexer.q_input_norm.weight") {
    d.q_input_norm = DenseToF32(name, tensor);
  } else if (rest == "attention.indexer.q_input_norm.bias") {
    d.q_input_norm_bias = DenseToF32(name, tensor);
  } else if (rest == "attention.indexer.k_norm.weight") {
    d.k_norm = DenseToF32(name, tensor);
  } else if (rest == "attention.indexer.k_norm.bias") {
    d.k_norm_bias = DenseToF32(name, tensor);
  } else if (rest == "attention.indexer.wq_b.weight") {
    d.wq_b = LinearToF32(name, tensor, qscale_of(name));
  } else if (rest == "attention.indexer.wk.weight") {
    d.index_wk = LinearToF32(name, tensor, qscale_of(name));
  } else if (rest == "attention.indexer.weights_proj.weight") {
    d.weights_proj = LinearToF32(name, tensor, qscale_of(name));
  } else if (rest == "gate.weight") {
    mtp->layer_moe.gate = DenseToF32(name, tensor);
  } else if (rest == "router_biases") {
    mtp->layer_moe.router_bias = DenseToF32(name, tensor);
  } else if (rest == "routed_expert_down_proj.weight") {
    mtp->layer_moe.down = LinearToF32(name, tensor, qscale_of(name));
  } else if (rest == "routed_expert_norm.weight") {
    mtp->layer_moe.norm = DenseToF32(name, tensor);
  } else if (rest == "routed_expert_up_proj.weight") {
    mtp->layer_moe.up = LinearToF32(name, tensor, qscale_of(name));
  } else if (rest == "shared_experts.w1.weight") {
    mtp->layer_moe.shared_w1 = LinearToF32(name, tensor, qscale_of(name));
  } else if (rest == "shared_experts.w2.weight") {
    mtp->layer_moe.shared_w2 = LinearToF32(name, tensor, qscale_of(name));
  } else if (StartsWith(rest, "experts.")) {
    // `experts.<E>.<leaf>` - the routed experts, the same U8 packed shapes a
    // trunk MoE block stores. The eager/deferred split is the W6 mechanism's:
    // with the shard keepalive the packed bytes are NOT materialized here -
    // the ledger counts them deferred, the sidecar is verified present so a
    // broken checkpoint refuses at LOAD, and `load_mtp_experts` materializes
    // the draft's routed experts per call. Without the keepalive the branch
    // materializes eagerly, the CPU arm's policy.
    if (EndsWith(rest, ".weight_scale")) return;  // consumed by the packed branch
    VT_CHECK(EndsWith(rest, ".w1.weight") || EndsWith(rest, ".w2.weight"),
             "NemoChonk weights: '" + name +
                 "' is an expert tensor the routed experts do not read");
    const StTensor* scale = find(name + "_scale");
    VT_CHECK(scale != nullptr,
             "NemoChonk weights: MXFP4 '" + name + "' has no weight_scale sidecar");
    if (defer_experts) {
      ++accounting->deferred[vllm::ClassifyNemoChonkTensor(name)];
      return;
    }
    const size_t e0 = rest.find('.', 8);
    const int64_t expert = std::stoll(rest.substr(8, e0 - 8));
    VT_CHECK(expert >= 0 && expert < config.moe.num_experts,
             "NemoChonk weights: '" + name + "' names an expert out of range");
    if (mtp->layer_moe.experts.size() != static_cast<size_t>(config.moe.num_experts)) {
      mtp->layer_moe.experts.resize(static_cast<size_t>(config.moe.num_experts));
    }
    NemoChonkExpertWeights& ew = mtp->layer_moe.experts[static_cast<size_t>(expert)];
    if (EndsWith(rest, ".w1.weight")) {
      ew.w1 = Mxfp4ToF32(name, tensor, *scale);
    } else {
      ew.w2 = Mxfp4ToF32(name, tensor, *scale);
    }
  } else {
    Refuse(name, "is an MTP tensor the draft head does not read");
  }
}

}  // namespace

// The deferred closure's body: one block's routed experts, from the packed
// shard mmap bytes to f32. Defined with the other residency ops below; it
// shares the reader's helpers, so it stays in this file.
void NemoChonkLoadLayerExperts(const NemoChonkConfig& config,
                               const std::vector<SafetensorsFile>& shards,
                               int64_t block, NemoChonkMoEWeights* moe);

NemoChonkNameKind ClassifyNemoChonkTensorName(const std::string& name) {
  if (name == "tok_embeddings.weight" || name == "output.weight" || name == "norm.weight" ||
      name == "wide_residual_readout.read_logit") {
    return NemoChonkNameKind::kGlobal;
  }
  if (StartsWith(name, "mtp_")) return NemoChonkNameKind::kMtp;
  if (StartsWith(name, "vision_encoder.") || StartsWith(name, "vision_language_adapter.") ||
      StartsWith(name, "patch_merger.") || StartsWith(name, "pre_mm_projector_norm.")) {
    return NemoChonkNameKind::kVision;
  }
  if (!StartsWith(name, "layers.")) return NemoChonkNameKind::kUnknown;
  const size_t dot = name.find('.', 7);
  if (dot == std::string::npos) return NemoChonkNameKind::kUnknown;
  const std::string rest = name.substr(dot + 1);
  if (rest == "attention_norm.weight") return NemoChonkNameKind::kAttentionNorm;
  if (StartsWith(rest, "attention_connection.")) {
    return NemoChonkNameKind::kAttentionConnection;
  }
  if (StartsWith(rest, "attention.indexer.")) return NemoChonkNameKind::kDsaIndexer;
  if (StartsWith(rest, "attention.")) return NemoChonkNameKind::kAttentionMixer;
  if (rest == "ffn_norm.weight") return NemoChonkNameKind::kFfnNorm;
  if (StartsWith(rest, "ffn_connection.")) return NemoChonkNameKind::kFfnConnection;
  if (StartsWith(rest, "ffn.ffn.")) return NemoChonkNameKind::kDenseFfn;
  if (rest == "gate.weight" || rest == "router_biases" || StartsWith(rest, "routed_expert_") ||
      StartsWith(rest, "shared_experts.") || StartsWith(rest, "experts.") ||
      StartsWith(rest, "shortcut_moe")) {
    return NemoChonkNameKind::kMoe;
  }
  return NemoChonkNameKind::kUnknown;
}

NemoChonkHostWeights LoadNemoChonkSafetensors(
    const NemoChonkConfig& config, const std::vector<SafetensorsFile>& shards,
    const std::shared_ptr<const std::vector<SafetensorsFile>>& shards_owner,
    NemoChonkMtpWeights* mtp) {
  std::map<std::string, const StTensor*> tensors;
  for (const SafetensorsFile& shard : shards) {
    for (const std::string& name : shard.Names()) {
      tensors.emplace(name, &shard.Get(name));
    }
  }
  auto find = [&](const std::string& name) -> const StTensor* {
    const auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : it->second;
  };
  // The MXFP8 scale sidecar of a linear: `<module>.qscale_weight` beside
  // `<module>.weight`.
  auto qscale_of = [&](const std::string& weight_name) -> const StTensor* {
    if (!EndsWith(weight_name, ".weight")) return nullptr;
    return find(weight_name.substr(0, weight_name.size() - 7) + ".qscale_weight");
  };
  // The W5 census accounting: a skipped tensor is COUNTED per its W0 census
  // class and its value is never read. The classifier cannot answer kUnknown
  // here - the reader refused every unknown name above - so a skip is always
  // one of the owed classes, and `loaded + skipped == the tensor count` below
  // is the zero-unaccounted invariant the real-index gate asserts.
  NemoChonkHostWeights weights;
  weights.dtype = NemoChonkDType::kBF16;
  weights.blocks.resize(static_cast<size_t>(config.schedule.num_blocks));
  auto skip = [&](const std::string& name) {
    ++weights.accounting.skipped[vllm::ClassifyNemoChonkTensor(name)];
  };

  int64_t consumed = 0;
  for (const auto& [name, tensor] : tensors) {
    const NemoChonkNameKind kind = ClassifyNemoChonkTensorName(name);
    if (kind == NemoChonkNameKind::kGlobal) {
      if (name == "tok_embeddings.weight") {
        weights.embed = DenseToF32(name, *tensor);
      } else if (name == "output.weight") {
        weights.output = DenseToF32(name, *tensor);
      } else if (name == "norm.weight") {
        weights.final_norm = DenseToF32(name, *tensor);
      } else {
        weights.readout.read_logit = DenseToF32(name, *tensor);
      }
      ++consumed;
      continue;
    }
    if (kind == NemoChonkNameKind::kMtp) {
      if (mtp != nullptr) {
        // The W8 un-skip: the MTP head is READ, not skipped - the 33
        // kMtpOther tensors through the dense arms, the 2,048 kMtpExpert
        // tensors eagerly or into the W6 deferred ledger on `shards_owner`.
        // The skip buckets move by exactly the un-skipped names; with no
        // MTP store the names stay skipped-and-counted, unchanged from W5.
        LoadMtpTensor(config, name, *tensor, find, qscale_of, shards_owner != nullptr,
                      &weights.accounting, mtp);
        ++consumed;
        continue;
      }
      // The MTP head is owed, not read: skipped and COUNTED (the W5 census
      // accounting) instead of refusing the load. The class refusals stay at
      // the boundaries that own them: the forward refuses a DSA sublayer by
      // name, the serve boundary refuses the engine step.
      skip(name);
      continue;
    }
    if (kind == NemoChonkNameKind::kVision) {
      // The vision tower is owed, not read: skipped and COUNTED.
      skip(name);
      continue;
    }
    if (kind == NemoChonkNameKind::kUnknown) Refuse(name, "is not a known tensor");

    // layers.<N>.<rest>
    const size_t first = name.find('.');
    const size_t second = name.find('.', first + 1);
    const int64_t sublayer = std::stoll(name.substr(first + 1, second - first - 1));
    VT_CHECK(
        sublayer >= 0 && sublayer < static_cast<int64_t>(config.schedule.block_of_sublayer.size()),
        "NemoChonk weights: '" + name + "' has a sublayer index out of range");
    const int64_t block = config.schedule.block_of_sublayer[static_cast<size_t>(sublayer)];
    NemoChonkBlockWeights& bw = weights.blocks[static_cast<size_t>(block)];
    const std::string rest = name.substr(second + 1);
    // The W7 un-skip (issue ISSUE-LOCAL-01MAV792681SC19NE742PQRC1T): a DSA
    // block is no longer owed whole - its 16 attention tensors (8 indexer + 4
    // MQA weights + 4 qscale sidecars) load through the dense arm below and
    // its MoE inventory rides the same branches any MoE block's does, so the
    // census's `skipped` bucket moves by exactly the un-skipped names and the
    // Since the W8 FP8 arms BOTH arms serve the block, including the FP8-flagged
    // pinned checkpoint's DSA sublayers (nemochonk_forward.cpp and
    // nemochonk_tt_forward.cpp); an FP8-flagged sublayer whose head dims have
    // no FP8 row format is refused BY NAME at the arm's own VT_CHECK.

    // An MXFP8 `qscale_weight` is the sidecar its `<module>.weight` companion
    // consumes (qscale_of above); it carries no value of its own. The census
    // records one for every quantized linear, so without this every real load
    // refused on `ffn.ffn.w1.qscale_weight` / `shared_experts.w1.qscale_weight`.
    // Mirrors the experts' `weight_scale` leaf below.
    if (EndsWith(rest, ".qscale_weight")) {
      VT_CHECK(find(name.substr(0, name.size() - 14) + ".weight") != nullptr,
               "NemoChonk weights: '" + name +
                   "' is a qscale sidecar with no matching .weight tensor");
      ++consumed;
      continue;
    }

    if (kind == NemoChonkNameKind::kAttentionNorm) {
      bw.attn_norm = DenseToF32(name, *tensor);
    } else if (kind == NemoChonkNameKind::kAttentionConnection) {
      AssignConnection(&bw.attn_conn, name, rest, *tensor);
    } else if (kind == NemoChonkNameKind::kDsaIndexer) {
      // The DSA indexer (indexer.py:608-625): two biased LayerNorms, the q
      // projection, and the merged wk_weights_proj the checkpoint consolidates
      // as `wk.weight` [128, 3072] + `weights_proj.weight` [4, 3072]. Only
      // wq_b carries an MXFP8 qscale sidecar at the pin (the census's 8 x 1).
      if (rest == "attention.indexer.q_input_norm.weight") {
        bw.dsa.q_input_norm = DenseToF32(name, *tensor);
      } else if (rest == "attention.indexer.q_input_norm.bias") {
        bw.dsa.q_input_norm_bias = DenseToF32(name, *tensor);
      } else if (rest == "attention.indexer.k_norm.weight") {
        bw.dsa.k_norm = DenseToF32(name, *tensor);
      } else if (rest == "attention.indexer.k_norm.bias") {
        bw.dsa.k_norm_bias = DenseToF32(name, *tensor);
      } else if (rest == "attention.indexer.wq_b.weight") {
        bw.dsa.wq_b = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "attention.indexer.wk.weight") {
        bw.dsa.index_wk = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "attention.indexer.weights_proj.weight") {
        bw.dsa.weights_proj = LinearToF32(name, *tensor, qscale_of(name));
      } else {
        Refuse(name, "is a DSA indexer tensor the forward does not read");
      }
    } else if (kind == NemoChonkNameKind::kAttentionMixer) {
      if (config.schedule.mixer_types[static_cast<size_t>(block)] != "linear_attention") {
        // The DSA sparse MQA shares the GDP mixer's tensor names (wq/wk/wv/wo
        // with qscale sidecars) but not its shapes: 16 x 256 q, ONE shared 256
        // K and V (sparse_mqa.py:718-767), so they load into the DSA store.
        if (rest == "attention.wq.weight") {
          bw.dsa.wq = LinearToF32(name, *tensor, qscale_of(name));
        } else if (rest == "attention.wk.weight") {
          bw.dsa.wk = LinearToF32(name, *tensor, qscale_of(name));
        } else if (rest == "attention.wv.weight") {
          bw.dsa.wv = LinearToF32(name, *tensor, qscale_of(name));
        } else if (rest == "attention.wo.weight") {
          bw.dsa.wo = LinearToF32(name, *tensor, qscale_of(name));
        } else {
          Refuse(name, "is an attention tensor the DSA mixer does not read");
        }
      } else if (rest == "attention.wq.weight") {
        bw.gdp.wq = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "attention.wk.weight") {
        bw.gdp.wk = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "attention.wv.weight") {
        bw.gdp.wv = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "attention.wo.weight") {
        bw.gdp.wo = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "attention.wo_gate.weight") {
        bw.gdp.wo_gate = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "attention.q_conv1d.weight") {
        bw.gdp.q_conv = DenseToF32(name, *tensor);
      } else if (rest == "attention.k_conv1d.weight") {
        bw.gdp.k_conv = DenseToF32(name, *tensor);
      } else if (rest == "attention.v_conv1d.weight") {
        bw.gdp.v_conv = DenseToF32(name, *tensor);
      } else if (rest == "attention.w_decay.weight") {
        bw.gdp.w_decay = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "attention.w_beta.weight") {
        bw.gdp.w_beta = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "attention.decay.A_log") {
        bw.gdp.a_log = DenseToF32(name, *tensor);
      } else if (rest == "attention.decay.dt_bias") {
        bw.gdp.dt_bias = DenseToF32(name, *tensor);
      } else if (rest == "attention.o_norm.weight") {
        bw.gdp.o_norm = DenseToF32(name, *tensor);
      } else {
        Refuse(name, "is an attention tensor the GDP mixer does not read");
      }
    } else if (kind == NemoChonkNameKind::kFfnNorm) {
      bw.ffn_norm = DenseToF32(name, *tensor);
    } else if (kind == NemoChonkNameKind::kFfnConnection) {
      AssignConnection(&bw.ffn_conn, name, rest, *tensor);
    } else if (kind == NemoChonkNameKind::kDenseFfn) {
      if (rest == "ffn.ffn.w1.weight") {
        bw.dense_w1 = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "ffn.ffn.w2.weight") {
        bw.dense_w2 = LinearToF32(name, *tensor, qscale_of(name));
      } else {
        Refuse(name, "is a dense-FFN tensor the forward does not read");
      }
    } else {
      // MoE and its shortcut read.
      if (rest == "shortcut_moe_reader.read_logit") {
        bw.shortcut_reader.read_logit = DenseToF32(name, *tensor);
      } else if (rest == "shortcut_moe_pre_norm.weight") {
        bw.shortcut_norm = DenseToF32(name, *tensor);
      } else if (rest == "gate.weight") {
        bw.moe.gate = DenseToF32(name, *tensor);
      } else if (rest == "router_biases") {
        bw.moe.router_bias = DenseToF32(name, *tensor);
      } else if (rest == "routed_expert_down_proj.weight") {
        bw.moe.down = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "routed_expert_norm.weight") {
        bw.moe.norm = DenseToF32(name, *tensor);
      } else if (rest == "routed_expert_up_proj.weight") {
        bw.moe.up = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "shared_experts.w1.weight") {
        bw.moe.shared_w1 = LinearToF32(name, *tensor, qscale_of(name));
      } else if (rest == "shared_experts.w2.weight") {
        bw.moe.shared_w2 = LinearToF32(name, *tensor, qscale_of(name));
      } else if (StartsWith(rest, "experts.")) {
        // rest is `experts.<E>.<leaf>`, e.g. `experts.0.w1.weight`.
        const size_t e0 = rest.find('.', 8);
        const int64_t expert = std::stoll(rest.substr(8, e0 - 8));
        const std::string leaf = rest.substr(e0 + 1);
        VT_CHECK(expert >= 0 && expert < config.moe.num_experts,
                 "NemoChonk weights: '" + name + "' names an expert out of range");
        // The W6 deferred branch: with the shard keepalive the packed expert
        // bytes are NOT materialized here - the ledger counts them `deferred`
        // (a W0 census class like any other) and the packed bytes stay in the
        // shard mmap; `load_layer_experts` materializes one block's experts to
        // f32 per call (NemoChonkLoadLayerExperts below), the same packed
        // bytes through the same Mxfp4ToF32, so the produced bytes are
        // byte-identical to this branch's. The scale sidecar is verified
        // present here so a broken checkpoint refuses at LOAD, not at the
        // first forward. Without the keepalive (the CPU arm's policy) this
        // branch materializes eagerly, unchanged from W5.
        if (shards_owner != nullptr) {
          // Only the PACKED weights defer; a `_scale` sidecar falls through to
          // the consumed-by-the-packed-branch leaf below, as in the eager path.
          if (leaf == "w1.weight" || leaf == "w2.weight") {
            VT_CHECK(find(name + "_scale") != nullptr,
                     "NemoChonk weights: MXFP4 '" + name + "' has no weight_scale sidecar");
            ++weights.accounting.deferred[ClassifyNemoChonkTensor(name)];
            continue;
          }
        }
        // The eager materialization's store. A deferred load creates NO store
        // here - it belongs to `load_layer_experts` (a `_scale` sidecar of a
        // deferred load falls through to the consumed leaf below without
        // resizing anything).
        if (shards_owner == nullptr &&
            bw.moe.experts.size() != static_cast<size_t>(config.moe.num_experts)) {
          bw.moe.experts.resize(static_cast<size_t>(config.moe.num_experts));
        }
        if (leaf == "w1.weight") {
          // The slot exists only on the eager path (the resize above); a
          // deferred load never reaches these arms.
          NemoChonkExpertWeights& ew = bw.moe.experts[static_cast<size_t>(expert)];
          const StTensor* scale = find(name + "_scale");
          VT_CHECK(scale != nullptr,
                   "NemoChonk weights: MXFP4 '" + name + "' has no weight_scale sidecar");
          ew.w1 = Mxfp4ToF32(name, *tensor, *scale);
        } else if (leaf == "w2.weight") {
          NemoChonkExpertWeights& ew = bw.moe.experts[static_cast<size_t>(expert)];
          const StTensor* scale = find(name + "_scale");
          VT_CHECK(scale != nullptr,
                   "NemoChonk weights: MXFP4 '" + name + "' has no weight_scale sidecar");
          ew.w2 = Mxfp4ToF32(name, *tensor, *scale);
        } else if (leaf == "w1.weight_scale" || leaf == "w2.weight_scale") {
          // Consumed by the packed weight's branch above.
        } else {
          Refuse(name, "is an expert tensor the routed experts do not read");
        }
      } else {
        Refuse(name, "is a MoE tensor the forward does not read");
      }
    }
    ++consumed;
  }

  // The ledger's LOADED bucket: the tensors this call read into the host
  // weights. The W6 deferred gate is the first reader of this field - it
  // existed without a writer (the W5 opt-in leg that asserts it had never
  // run on a host that could hold the eager load).
  weights.accounting.loaded = consumed;

  VT_CHECK(consumed + weights.accounting.Deferred() + weights.accounting.Skipped() ==
               static_cast<int64_t>(tensors.size()),
           "NemoChonk weights: not every checkpoint tensor was accounted for "
           "(loaded " + std::to_string(consumed) + " + deferred " +
           std::to_string(weights.accounting.Deferred()) + " + skipped " +
           std::to_string(weights.accounting.Skipped()) + " != " +
           std::to_string(tensors.size()) + ")");
  // The deferred closure: the keepalive IS the request (the Qwen3.5
  // `shards_owner` contract). It captures its own config copy and holds the
  // shard shared_ptr as its keepalive, so the mmap'd packed bytes outlive
  // this call exactly as long as the weights do.
  if (shards_owner != nullptr) {
    auto deferred_config = std::make_shared<NemoChonkConfig>(config);
    weights.load_layer_experts = [deferred_config, shards_owner](
                                     int64_t block, NemoChonkMoEWeights& moe) {
      NemoChonkLoadLayerExperts(*deferred_config, *shards_owner, block, &moe);
    };
    if (mtp != nullptr) {
      // The draft layer's routed experts join the same residency split: the
      // deferred load carries the closure (the shard keepalive) and the draft
      // forward materializes the experts before its expert GEMMs, frees after.
      auto deferred_mtp_config = std::make_shared<NemoChonkConfig>(config);
      mtp->load_mtp_experts = [deferred_mtp_config, shards_owner](NemoChonkMoEWeights& moe) {
        NemoChonkLoadMtpExperts(*deferred_mtp_config, *shards_owner, &moe);
      };
    }
  }
  if (mtp != nullptr) mtp->materialized = true;
  weights.materialized = true;
  return weights;
}

int64_t NemoChonkLoadCensus::Skipped() const {
  int64_t total = 0;
  for (const auto& entry : skipped) total += entry.second;
  return total;
}

int64_t NemoChonkLoadCensus::Deferred() const {
  int64_t total = 0;
  for (const auto& entry : deferred) total += entry.second;
  return total;
}

void NemoChonkFreeLayerExperts(NemoChonkMoEWeights* moe) {
  if (moe == nullptr) return;
  // Destroying the vector destroys every expert's w1/w2 f32 buffers - the
  // block's ~13 GB on the real checkpoint - and leaves the store empty for
  // the next materialization (which refills it from the shard mmap).
  moe->experts.clear();
  moe->experts.shrink_to_fit();
}

void NemoChonkLoadLayerExperts(const NemoChonkConfig& config,
                               const std::vector<SafetensorsFile>& shards,
                               int64_t block, NemoChonkMoEWeights* moe) {
  VT_CHECK(moe != nullptr,
           "NemoChonk weights: materializing a block's experts needs a MoE store");
  VT_CHECK(block >= 0 && block < static_cast<int64_t>(config.schedule.num_blocks),
           "NemoChonk weights: expert block index out of range");
  // A block whose FFN is not MoE has no routed experts to stream (dense and
  // GDP-only blocks loaded eagerly; the forward never calls for them).
  if (config.schedule.ffn_types[static_cast<size_t>(block)] != "moe") return;
  // The block's expert names live under its own sublayers
  // (`layers.<s>.experts.<E>.<leaf>`, one FFN sublayer per block).
  std::vector<std::string> prefixes;
  for (size_t s = 0; s < config.schedule.block_of_sublayer.size(); ++s) {
    if (config.schedule.block_of_sublayer[s] == block) {
      prefixes.push_back("layers." + std::to_string(s) + ".experts.");
    }
  }
  if (moe->experts.size() != static_cast<size_t>(config.moe.num_experts)) {
    moe->experts.resize(static_cast<size_t>(config.moe.num_experts));
  }
  // The dequant is the eager branch's own: the same packed mmap bytes through
  // the same Mxfp4ToF32 (with its packed/scale shape checks), so a
  // materialized block is byte-identical to the same block of an eager load,
  // and a REPEATED materialization of the same block reproduces the same
  // bytes (the dequant is a pure function of the bytes). Assignment replaces
  // any previous fill, so a call without an intervening free cannot
  // accumulate.
  int64_t materialized = 0;
  for (const SafetensorsFile& shard : shards) {
    for (const std::string& name : shard.Names()) {
      bool in_block = false;
      size_t prefix_len = 0;
      for (const std::string& prefix : prefixes) {
        if (StartsWith(name, prefix)) {
          in_block = true;
          prefix_len = prefix.size();
          break;
        }
      }
      if (!in_block) continue;
      // `layers.<s>.experts.<E>.<leaf>`: the leaf is what the eager branch
      // reads, the expert index is its store slot.
      const size_t e0 = name.find('.', prefix_len);
      const int64_t expert = std::stoll(name.substr(prefix_len, e0 - prefix_len));
      const std::string leaf = name.substr(e0 + 1);
      VT_CHECK(expert >= 0 && expert < config.moe.num_experts,
               "NemoChonk weights: '" + name + "' names an expert out of range");
      NemoChonkExpertWeights& ew = moe->experts[static_cast<size_t>(expert)];
      const StTensor& tensor = shard.Get(name);
      if (leaf == "w1.weight" || leaf == "w2.weight") {
        const StTensor& scale = shard.Get(name + "_scale");
        std::vector<float> filled = Mxfp4ToF32(name, tensor, scale);
        if (leaf == "w1.weight") {
          ew.w1 = std::move(filled);
        } else {
          ew.w2 = std::move(filled);
        }
        ++materialized;
      } else if (leaf == "w1.weight_scale" || leaf == "w2.weight_scale") {
        // Consumed by the packed weight's branch above.
      } else {
        Refuse(name, "is an expert tensor the routed experts do not read");
      }
    }
  }
  VT_CHECK(materialized == config.moe.num_experts * 2,
           "NemoChonk weights: block " + std::to_string(block) + " materialized " +
               std::to_string(materialized) + " packed expert tensors, expected " +
               std::to_string(config.moe.num_experts * 2));
}

// The standalone MTP load: the same name map the reader's kMtp branch drives,
// over the ^mtp names only, with its own zero-unaccounted ledger over that
// name set. The registry/test caller that wants the draft store without the
// target's uses this; the full load passes the out-param instead.
NemoChonkMtpWeights LoadNemoChonkMtpSafetensors(
    const NemoChonkConfig& config, const std::vector<SafetensorsFile>& shards,
    const std::shared_ptr<const std::vector<SafetensorsFile>>& shards_owner) {
  std::map<std::string, const StTensor*> tensors;
  for (const SafetensorsFile& shard : shards) {
    for (const std::string& name : shard.Names()) {
      if (!StartsWith(name, "mtp_")) continue;
      tensors.emplace(name, &shard.Get(name));
    }
  }
  VT_CHECK(!tensors.empty(),
           "NemoChonk weights: the shards carry no MTP tensors - the MTP Owed "
           "item is wrong for this checkpoint");
  NemoChonkMtpWeights mtp;
  NemoChonkLoadCensus accounting;
  int64_t consumed = 0;
  auto find = [&](const std::string& n) -> const StTensor* {
    const auto it = tensors.find(n);
    return it == tensors.end() ? nullptr : it->second;
  };
  auto qscale_of = [&](const std::string& weight_name) -> const StTensor* {
    if (!EndsWith(weight_name, ".weight")) return nullptr;
    return find(weight_name.substr(0, weight_name.size() - 7) + ".qscale_weight");
  };
  for (const auto& [name, tensor] : tensors) {
    LoadMtpTensor(config, name, *tensor, find, qscale_of, shards_owner != nullptr, &accounting,
                  &mtp);
    ++consumed;
  }
  accounting.loaded = consumed;
  VT_CHECK(consumed + accounting.Deferred() == static_cast<int64_t>(tensors.size()),
           "NemoChonk MTP weights: not every MTP tensor was accounted for");
  if (shards_owner != nullptr) {
    auto deferred_mtp_config = std::make_shared<NemoChonkConfig>(config);
    mtp.load_mtp_experts = [deferred_mtp_config, shards_owner](NemoChonkMoEWeights& moe) {
      NemoChonkLoadMtpExperts(*deferred_mtp_config, *shards_owner, &moe);
    };
  }
  mtp.materialized = true;
  return mtp;
}

void NemoChonkLoadMtpExperts(const NemoChonkConfig& config,
                             const std::vector<SafetensorsFile>& shards,
                             NemoChonkMoEWeights* moe) {
  VT_CHECK(moe != nullptr,
           "NemoChonk weights: materializing the draft's experts needs a MoE store");
  // The draft layer's expert names live under `mtp_layers.<N>.experts.`, one
  // FFN sublayer per draft layer.
  std::vector<std::string> prefixes;
  for (int64_t l = 0; l < config.mtp.n_layers; ++l) {
    prefixes.push_back("mtp_layers." + std::to_string(l) + ".experts.");
  }
  if (moe->experts.size() != static_cast<size_t>(config.moe.num_experts)) {
    moe->experts.resize(static_cast<size_t>(config.moe.num_experts));
  }
  // The dequant is the eager branch's own - the same packed mmap bytes through
  // the same Mxfp4ToF32, so a materialized draft store is byte-identical to
  // the eager load's, and a REPEATED materialization reproduces the same bytes.
  int64_t materialized = 0;
  for (const SafetensorsFile& shard : shards) {
    for (const std::string& name : shard.Names()) {
      bool in_draft = false;
      size_t prefix_len = 0;
      for (const std::string& prefix : prefixes) {
        if (StartsWith(name, prefix)) {
          in_draft = true;
          prefix_len = prefix.size();
          break;
        }
      }
      if (!in_draft) continue;
      const size_t e0 = name.find('.', prefix_len);
      const int64_t expert = std::stoll(name.substr(prefix_len, e0 - prefix_len));
      const std::string leaf = name.substr(e0 + 1);
      VT_CHECK(expert >= 0 && expert < config.moe.num_experts,
               "NemoChonk weights: '" + name + "' names an expert out of range");
      NemoChonkExpertWeights& ew = moe->experts[static_cast<size_t>(expert)];
      const StTensor& tensor = shard.Get(name);
      if (leaf == "w1.weight" || leaf == "w2.weight") {
        const StTensor& scale = shard.Get(name + "_scale");
        std::vector<float> filled = Mxfp4ToF32(name, tensor, scale);
        if (leaf == "w1.weight") {
          ew.w1 = std::move(filled);
        } else {
          ew.w2 = std::move(filled);
        }
        ++materialized;
      } else if (leaf == "w1.weight_scale" || leaf == "w2.weight_scale") {
        // Consumed by the packed weight's branch above.
      } else {
        Refuse(name, "is an expert tensor the routed experts do not read");
      }
    }
  }
  VT_CHECK(materialized == config.moe.num_experts * 2,
           "NemoChonk weights: the draft layer materialized " + std::to_string(materialized) +
               " packed expert tensors, expected " + std::to_string(config.moe.num_experts * 2));
}

}  // namespace vllm
