// vllm.cpp ORIGINAL - the NemoChonk published-index tensor census.
//
// The checker against reality is tests/vllm/models/test_nemochonk.cpp: it
// expands tests/fixtures/nemochonk/nemochonk-index-census.json (generated from
// the real 60,861-tensor index by tools/nemochonk-index-census.py) into the
// full name multiset and runs this classifier over it, so a missing suffix or a
// wrong count in the fixture is RED. No weight byte is read.
#include <algorithm>
#include <cctype>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "vllm/model_executor/models/nemochonk.h"

namespace vllm {
namespace {

const std::set<std::string>& GdpSuffixes() {
  static const std::set<std::string> kSuffixes = {
      "attention.decay.A_log",   "attention.decay.dt_bias",
      "attention.k_conv1d.weight", "attention.o_norm.weight",
      "attention.q_conv1d.weight", "attention.v_conv1d.weight",
      "attention.w_beta.weight",  "attention.w_decay.weight",
      "attention.wo_gate.weight",
  };
  return kSuffixes;
}

const std::set<std::string>& AttentionWeightSuffixes() {
  static const std::set<std::string> kSuffixes = {
      "attention.wq.weight",
      "attention.wk.weight",
      "attention.wv.weight",
      "attention.wo.weight",
  };
  return kSuffixes;
}

const std::set<std::string>& AttentionScaleSuffixes() {
  static const std::set<std::string> kSuffixes = {
      "attention.wq.qscale_weight",
      "attention.wk.qscale_weight",
      "attention.wv.qscale_weight",
      "attention.wo.qscale_weight",
  };
  return kSuffixes;
}

bool StartsWith(const std::string& text, const char* prefix) {
  return text.rfind(prefix, 0) == 0;
}

// Split "layers.<N>.<rest>". False when the name is not in that family.
bool SplitLayer(const std::string& name, int64_t* index, std::string* rest) {
  if (!StartsWith(name, "layers.")) return false;
  size_t pos = 7;
  size_t digits = 0;
  int64_t value = 0;
  while (pos < name.size() && std::isdigit(static_cast<unsigned char>(name[pos]))) {
    value = value * 10 + (name[pos] - '0');
    ++pos;
    ++digits;
  }
  if (digits == 0 || pos >= name.size() || name[pos] != '.') return false;
  *index = value;
  *rest = name.substr(pos + 1);
  return true;
}

void PushUnique(std::vector<int64_t>* values, int64_t value) {
  if (std::find(values->begin(), values->end(), value) == values->end()) {
    values->push_back(value);
  }
}

}  // namespace

const char* NemoChonkTensorClassName(NemoChonkTensorClass tensor_class) {
  switch (tensor_class) {
    case NemoChonkTensorClass::kEmbedding: return "embedding";
    case NemoChonkTensorClass::kOutput: return "output";
    case NemoChonkTensorClass::kFinalNorm: return "final_norm";
    case NemoChonkTensorClass::kWideResidualReadout: return "wide_residual_readout";
    case NemoChonkTensorClass::kAttentionWeight: return "attention_weight";
    case NemoChonkTensorClass::kAttentionScale: return "attention_scale";
    case NemoChonkTensorClass::kDsaIndexer: return "dsa_indexer";
    case NemoChonkTensorClass::kGdpMixer: return "gdp_mixer";
    case NemoChonkTensorClass::kAttentionNorm: return "attention_norm";
    case NemoChonkTensorClass::kAttentionConnection: return "attention_connection";
    case NemoChonkTensorClass::kFfnNorm: return "ffn_norm";
    case NemoChonkTensorClass::kFfnConnection: return "ffn_connection";
    case NemoChonkTensorClass::kDenseFfn: return "dense_ffn";
    case NemoChonkTensorClass::kMoeExperts: return "moe_experts";
    case NemoChonkTensorClass::kMoeRouter: return "moe_router";
    case NemoChonkTensorClass::kMoeSharedExpert: return "moe_shared_expert";
    case NemoChonkTensorClass::kMoeRoutedLatent: return "moe_routed_latent";
    case NemoChonkTensorClass::kMoeShortcut: return "moe_shortcut";
    case NemoChonkTensorClass::kMtpExpert: return "mtp_expert";
    case NemoChonkTensorClass::kMtpOther: return "mtp_other";
    case NemoChonkTensorClass::kVisionEncoder: return "vision_encoder";
    case NemoChonkTensorClass::kVisionProjector: return "vision_projector";
    case NemoChonkTensorClass::kUnknown: return "unknown";
  }
  return "unknown";
}

NemoChonkTensorClass ClassifyNemoChonkTensor(const std::string& name) {
  if (name == "tok_embeddings.weight") return NemoChonkTensorClass::kEmbedding;
  if (name == "output.weight") return NemoChonkTensorClass::kOutput;
  if (name == "norm.weight") return NemoChonkTensorClass::kFinalNorm;
  if (name == "wide_residual_readout.read_logit") {
    return NemoChonkTensorClass::kWideResidualReadout;
  }
  int64_t index = 0;
  std::string rest;
  if (SplitLayer(name, &index, &rest)) {
    if (StartsWith(rest, "experts.")) return NemoChonkTensorClass::kMoeExperts;
    if (StartsWith(rest, "attention.indexer.")) {
      return NemoChonkTensorClass::kDsaIndexer;
    }
    if (GdpSuffixes().count(rest) != 0) return NemoChonkTensorClass::kGdpMixer;
    if (AttentionWeightSuffixes().count(rest) != 0) {
      return NemoChonkTensorClass::kAttentionWeight;
    }
    if (AttentionScaleSuffixes().count(rest) != 0) {
      return NemoChonkTensorClass::kAttentionScale;
    }
    if (rest == "attention_norm.weight") return NemoChonkTensorClass::kAttentionNorm;
    if (StartsWith(rest, "attention_connection.")) {
      return NemoChonkTensorClass::kAttentionConnection;
    }
    if (rest == "ffn_norm.weight") return NemoChonkTensorClass::kFfnNorm;
    if (StartsWith(rest, "ffn_connection.")) {
      return NemoChonkTensorClass::kFfnConnection;
    }
    if (StartsWith(rest, "ffn.ffn.")) return NemoChonkTensorClass::kDenseFfn;
    if (rest == "gate.weight" || rest == "router_biases") {
      return NemoChonkTensorClass::kMoeRouter;
    }
    if (StartsWith(rest, "shared_experts.")) {
      return NemoChonkTensorClass::kMoeSharedExpert;
    }
    if (StartsWith(rest, "routed_expert_")) {
      return NemoChonkTensorClass::kMoeRoutedLatent;
    }
    if (StartsWith(rest, "shortcut_moe")) return NemoChonkTensorClass::kMoeShortcut;
    return NemoChonkTensorClass::kUnknown;
  }
  if (StartsWith(name, "mtp_layers.")) {
    return name.find(".experts.") == std::string::npos
               ? NemoChonkTensorClass::kMtpOther
               : NemoChonkTensorClass::kMtpExpert;
  }
  if (StartsWith(name, "mtp_")) return NemoChonkTensorClass::kMtpOther;
  if (StartsWith(name, "vision_encoder.")) {
    return NemoChonkTensorClass::kVisionEncoder;
  }
  if (StartsWith(name, "vision_language_adapter.") ||
      StartsWith(name, "patch_merger.") ||
      StartsWith(name, "pre_mm_projector_norm.")) {
    return NemoChonkTensorClass::kVisionProjector;
  }
  return NemoChonkTensorClass::kUnknown;
}

int64_t NemoChonkCensus::Total() const {
  int64_t total = 0;
  for (const auto& entry : counts) total += entry.second;
  return total;
}

int64_t NemoChonkCensus::Count(NemoChonkTensorClass tensor_class) const {
  const auto it = counts.find(tensor_class);
  return it == counts.end() ? 0 : it->second;
}

NemoChonkCensus CensusNemoChonk(const std::vector<std::string>& tensor_names) {
  NemoChonkCensus census;
  for (const std::string& name : tensor_names) {
    const NemoChonkTensorClass tensor_class = ClassifyNemoChonkTensor(name);
    ++census.counts[tensor_class];
    if (tensor_class == NemoChonkTensorClass::kUnknown) {
      census.unknown.push_back(name);
    }
    int64_t index = 0;
    std::string rest;
    if (!SplitLayer(name, &index, &rest)) continue;
    PushUnique(&census.populated_layer_indices, index);
    switch (tensor_class) {
      case NemoChonkTensorClass::kGdpMixer:
        PushUnique(&census.gdp_layers, index);
        break;
      case NemoChonkTensorClass::kDsaIndexer:
        PushUnique(&census.dsa_indexer_layers, index);
        break;
      case NemoChonkTensorClass::kMoeExperts:
        PushUnique(&census.moe_layers, index);
        break;
      case NemoChonkTensorClass::kDenseFfn:
        PushUnique(&census.dense_ffn_layers, index);
        break;
      default:
        break;
    }
  }
  std::sort(census.populated_layer_indices.begin(),
            census.populated_layer_indices.end());
  std::sort(census.gdp_layers.begin(), census.gdp_layers.end());
  std::sort(census.dsa_indexer_layers.begin(), census.dsa_indexer_layers.end());
  std::sort(census.moe_layers.begin(), census.moe_layers.end());
  std::sort(census.dense_ffn_layers.begin(), census.dense_ffn_layers.end());
  return census;
}

void ValidateNemoChonkCensus(const NemoChonkConfig& config,
                             const NemoChonkCensus& census) {
  std::vector<std::string> errors;
  auto expect = [&errors](const char* what, int64_t got, int64_t want) {
    if (got != want) {
      errors.push_back(std::string(what) + ": got " + std::to_string(got) +
                       ", expected " + std::to_string(want));
    }
  };
  expect("unknown tensors", static_cast<int64_t>(census.unknown.size()), 0);
  const NemoChonkSchedule& schedule = config.schedule;
  expect("GDP tensor layers", static_cast<int64_t>(census.gdp_layers.size()),
         schedule.gdp_sublayers);
  expect("DSA indexer tensor layers",
         static_cast<int64_t>(census.dsa_indexer_layers.size()),
         schedule.dsa_sublayers);
  expect("MoE tensor layers", static_cast<int64_t>(census.moe_layers.size()),
         schedule.moe_sublayers);
  expect("dense FFN tensor layers",
         static_cast<int64_t>(census.dense_ffn_layers.size()),
         schedule.dense_ffn_sublayers);
  expect("populated layer indices",
         static_cast<int64_t>(census.populated_layer_indices.size()),
         schedule.num_blocks + schedule.dense_ffn_sublayers);
  // The sharing string is the indexer plan; the census is what exists on disk.
  std::vector<int64_t> full_positions;
  for (size_t i = 0; i < config.dsa.sharing.size(); ++i) {
    if (config.dsa.sharing[i] == "full") {
      full_positions.push_back(static_cast<int64_t>(i));
    }
  }
  if (full_positions != census.dsa_indexer_layers) {
    errors.push_back(
        "dsa.sharing 'full' positions disagree with the indexer tensors");
  }
  if (config.mtp.is_moe) {
    expect("MTP expert tensors", census.Count(NemoChonkTensorClass::kMtpExpert),
           config.moe.num_experts * 4);
    // The W8 census: the draft head's non-expert inventory at the pinned
    // sidecar plan - the top-level Eagle projection, its qscale sidecar and
    // the three norms (5), and per draft layer the 16 attention tensors (4
    // MQA weights + 4 qscale sidecars + the 8 indexer), the 2 residual norms
    // and the 10 MoE non-expert tensors (gate, router_biases, the 3
    // routed-latent, the 4 shared-expert incl. its 2 qscale sidecars,
    // shortcut_moe_pre_norm). The dense draft arm is refused at parse, so
    // every parsed config is is_moe.
    expect("MTP other tensors", census.Count(NemoChonkTensorClass::kMtpOther),
           5 + config.mtp.n_layers * 28);
  }
  const int64_t experts = static_cast<int64_t>(census.moe_layers.size());
  expect("routed expert tensors", census.Count(NemoChonkTensorClass::kMoeExperts),
         experts * config.moe.num_experts * 4);
  expect("attention weight tensors",
         census.Count(NemoChonkTensorClass::kAttentionWeight),
         schedule.num_blocks * 4);
  expect("attention qscale tensors",
         census.Count(NemoChonkTensorClass::kAttentionScale),
         schedule.dsa_sublayers * 4);
  expect("GDP mixer tensors", census.Count(NemoChonkTensorClass::kGdpMixer),
         schedule.gdp_sublayers * 9);
  expect("DSA indexer tensors", census.Count(NemoChonkTensorClass::kDsaIndexer),
         schedule.dsa_sublayers * 8);
  expect("attention norm tensors",
         census.Count(NemoChonkTensorClass::kAttentionNorm), schedule.num_blocks);
  expect("attention connection tensors",
         census.Count(NemoChonkTensorClass::kAttentionConnection),
         schedule.num_blocks * 3);
  const int64_t ffn_layers = schedule.moe_sublayers + schedule.dense_ffn_sublayers;
  expect("FFN norm tensors", census.Count(NemoChonkTensorClass::kFfnNorm),
         ffn_layers);
  expect("FFN connection tensors",
         census.Count(NemoChonkTensorClass::kFfnConnection), ffn_layers * 3);
  expect("dense FFN tensors", census.Count(NemoChonkTensorClass::kDenseFfn),
         schedule.dense_ffn_sublayers * 4);
  expect("MoE router tensors", census.Count(NemoChonkTensorClass::kMoeRouter),
         experts * 2);
  expect("MoE shared-expert tensors",
         census.Count(NemoChonkTensorClass::kMoeSharedExpert), experts * 4);
  expect("MoE routed-latent tensors",
         census.Count(NemoChonkTensorClass::kMoeRoutedLatent), experts * 3);
  expect("MoE shortcut tensors", census.Count(NemoChonkTensorClass::kMoeShortcut),
         experts * 2);
  // Each vision transformer layer carries wq/wk/wv/wo, attention_norm,
  // feed_forward w1/w2/w3 and ffn_norm (9); the tower also has ln_pre and the
  // patch convolution (2).
  expect("vision encoder tensors",
         census.Count(NemoChonkTensorClass::kVisionEncoder),
         config.vision_encoder.num_hidden_layers * 9 + 2);
  expect("embedding tensors", census.Count(NemoChonkTensorClass::kEmbedding), 1);
  expect("output tensors", census.Count(NemoChonkTensorClass::kOutput), 1);
  expect("final norm tensors", census.Count(NemoChonkTensorClass::kFinalNorm), 1);
  expect("wide-residual readout tensors",
         census.Count(NemoChonkTensorClass::kWideResidualReadout), 1);
  if (!errors.empty()) {
    std::string message = "NemoChonk census disagrees with the parsed config:";
    for (const std::string& error : errors) message += "\n  - " + error;
    throw std::runtime_error(message);
  }
}

}  // namespace vllm
