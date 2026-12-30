// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) W1 weight name map and loader.
// Owning row NEW-CANDIDATE-PORTS, issue ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1.
// Spec: .agents/specs/nemochonk-nano-w1-cpu-text-forward.md.
//
// The checkpoint is Mistral-native consolidated safetensors. `layers.<N>` uses
// the SUBLAYER index of the 72-character pattern; the W0 schedule maps it to a
// mixer BLOCK (fork model.py::map_ml5_weight_name:276-303), so a block's mixer
// and its attached FFN/MoE tensors all land on one NemoChonkBlockWeights.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_forward.h"

namespace vllm {

class SafetensorsFile;

// What a checkpoint tensor name is, before the config decides whether the arm
// can run. kMtp / kVision / the tensors of a DSA block are SKIPPED and counted
// (the W5 census accounting); an unknown tensor is refused by name.
enum class NemoChonkNameKind : uint8_t {
  kGlobal,
  kAttentionNorm,
  kAttentionConnection,
  kAttentionMixer,
  kDsaIndexer,
  kFfnNorm,
  kFfnConnection,
  kDenseFfn,
  kMoe,
  kMtp,
  kVision,
  kUnknown,
};

// Classify one consolidated tensor name by NAME alone (no config).
NemoChonkNameKind ClassifyNemoChonkTensorName(const std::string& name);

// Load the consolidated shards into host weights for the W1 CPU forward.
// Refuses BY NAME for an unknown tensor and an unconfirmed dtype/quant arm;
// SKIPS AND COUNTS the owed classes (the DSA-block tensors, MTP, the vision
// tower) against the W0 census - `loaded + skipped == the tensor count` is the
// reader's zero-unaccounted invariant. MXFP4 experts use DequantMxfp4ToF32;
// FP8 weights with a `qscale_weight` sidecar use DequantFp8BlockToF32 at the
// checkpoint's 1x32 MXFP8 block.
//
// `shards_owner` (optional): when non-null it SHARES ownership of `shards`
// and the reader DEFERS the routed experts - the returned weights count them
// in `accounting.deferred` and carry a `load_layer_experts` closure (holding
// `shards_owner` as its keepalive) that materializes one block's experts per
// call, the W6 streaming shape (the Qwen3.5 `LoadQwen3_5Moe` `shards_owner`
// contract). When null the experts materialize EAGERLY as before - the CPU
// arm's policy, and every caller that drops the shards after the load.
NemoChonkHostWeights LoadNemoChonkSafetensors(
    const NemoChonkConfig& config, const std::vector<SafetensorsFile>& shards,
    const std::shared_ptr<const std::vector<SafetensorsFile>>& shards_owner =
        nullptr,
    struct NemoChonkMtpWeights* mtp = nullptr);

// Free one block's DEFERRED routed experts (the W6 forward's after-GEMM half:
// materialize before the expert GEMMs, free after, at most one block resident).
// A no-op on eagerly loaded weights is the caller's bug, not this function's:
// only the deferred path calls it.
void NemoChonkFreeLayerExperts(NemoChonkMoEWeights* moe);

}  // namespace vllm
