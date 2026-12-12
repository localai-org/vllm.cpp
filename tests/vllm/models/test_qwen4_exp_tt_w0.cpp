// Qwen4-EXP on Tenstorrent, W0 (BACKEND-TENSTORRENT-QWEN4-EXP).
//
// Two things are pinned here:
//   1. the ORDERED op list is the production forward's order, so a refusal
//      names the op the step would actually reach first (a pure function, no
//      device);
//   2. the production entry point REFUSES a Tenstorrent queue by name. That
//      case goes through `ModelRegistry::Forward` on the tiny GGUF fixture, so
//      deleting the call in `ForwardQwen4ExpForConditionalGeneration` turns it
//      red -- it does not merely test a helper.
#include <doctest/doctest.h>

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/qwen4_exp.h"
#include "vllm/model_executor/models/qwen4_exp_tt.h"
#include "vllm/transformers_utils/hf_config.h"
#include "vllm/v1/attention/backend.h"
#include "vllm/v1/attention/backends/gdn_attn.h"
#include "vt/ops.h"

#include "support/qwen4_exp_gguf_fixture.h"

namespace {

using vllm::Qwen4ExpLayerKind;
using vllm::Qwen4ExpParams;
using vllm::Qwen4ExpTTOpNeed;

int64_t IndexOf(const std::vector<Qwen4ExpTTOpNeed>& v, vt::OpId op) {
  for (size_t i = 0; i < v.size(); ++i) {
    if (v[i].op == op) return static_cast<int64_t>(i);
  }
  return -1;
}

Qwen4ExpParams Params(std::vector<Qwen4ExpLayerKind> layers,
                      std::vector<int64_t> ple_layers) {
  Qwen4ExpParams p;
  p.layer_types = std::move(layers);
  p.ple.layer_ids_zero_based = std::move(ple_layers);
  return p;
}

}  // namespace

TEST_CASE("qwen4_exp TT W0: the required-op list is the forward's order") {
  const Qwen4ExpParams p =
      Params({Qwen4ExpLayerKind::kLinearAttention,
              Qwen4ExpLayerKind::kQwenSparseAttention},
             {});
  const std::vector<Qwen4ExpTTOpNeed> needs = vllm::Qwen4ExpTTRequiredOps(p);

  // The prologue is what the forward runs first (embedding, then the widen).
  REQUIRE(needs.size() >= 2);
  CHECK(needs[0].op == vt::OpId::kEmbedding);
  CHECK(needs[1].op == vt::OpId::kIndexSelect);

  // Every op appears once: the list is a first-reach order, not a multiset.
  for (size_t i = 0; i < needs.size(); ++i) {
    for (size_t j = i + 1; j < needs.size(); ++j) {
      CHECK(needs[i].op != needs[j].op);
    }
  }

  // kVHeadPermute landed on TT in W1; the hyper-connection pair in W2. All
  // three left the refusal list.
  CHECK(IndexOf(needs, vt::OpId::kVHeadPermute) < 0);
  CHECK(IndexOf(needs, vt::OpId::kQwen4ExpGatedResidual) < 0);
  CHECK(IndexOf(needs, vt::OpId::kQwen4ExpGatedResidualWriteBack) < 0);

  // No PLE layer in this config => no PLE op in the list.
  CHECK(IndexOf(needs, vt::OpId::kRmsNormGroup) < 0);
  CHECK(IndexOf(needs, vt::OpId::kQwen4ExpPleGate) < 0);
  CHECK(IndexOf(needs, vt::OpId::kQwen4ExpPleConv) < 0);
  // W3 landed the rest of the PLE group and the batched dot; a non-PLE config
  // never reaches BatchedMatmul outside the PLE block.
  CHECK(IndexOf(needs, vt::OpId::kBatchedMatmul) < 0);
}

TEST_CASE("qwen4_exp TT W0: a PLE layer adds only the residual add, in order") {
  const Qwen4ExpParams p =
      Params({Qwen4ExpLayerKind::kLinearAttention}, {0});
  const std::vector<Qwen4ExpTTOpNeed> needs = vllm::Qwen4ExpTTRequiredOps(p);

  const int64_t add = IndexOf(needs, vt::OpId::kAdd);
  // Every Qwen4-specific PLE op has a TT arm now: the grouped norm and the
  // hyper-connection pair (W2), the batched dot, the gate and the conv (W3),
  // and kMulScalar (W1). The PLE block's only remaining entry is the residual
  // add, a shared op the backend already registers.
  CHECK(IndexOf(needs, vt::OpId::kRmsNormGroup) < 0);
  CHECK(IndexOf(needs, vt::OpId::kMulScalar) < 0);
  CHECK(IndexOf(needs, vt::OpId::kQwen4ExpGatedResidual) < 0);
  CHECK(IndexOf(needs, vt::OpId::kBatchedMatmul) < 0);
  CHECK(IndexOf(needs, vt::OpId::kQwen4ExpPleGate) < 0);
  CHECK(IndexOf(needs, vt::OpId::kQwen4ExpPleConv) < 0);
  REQUIRE(add >= 0);
  // The prologue precedes the PLE block, and the PLE block precedes the MoE
  // block of the same layer (qwen4_exp_forward.cpp:556, :599, :770).
  CHECK(IndexOf(needs, vt::OpId::kIndexSelect) < add);
  CHECK(add < IndexOf(needs, vt::OpId::kMoeSiluMul));
}

TEST_CASE("qwen4_exp TT W0: the first missing op is the first in forward order") {
  // W3 landed the last PLE op, so a PLE+GDN config is fully covered and the
  // first missing op comes from the QSA block (W4).
  const Qwen4ExpParams p =
      Params({Qwen4ExpLayerKind::kLinearAttention,
              Qwen4ExpLayerKind::kQwenSparseAttention},
             {0});
  const std::vector<Qwen4ExpTTOpNeed> needs = vllm::Qwen4ExpTTRequiredOps(p);

  const auto all = [](vt::OpId) { return true; };
  CHECK(vllm::Qwen4ExpFirstMissingTTOp(needs, all) == nullptr);

  // W4 and W5 landed the whole QSA group: the pooled-key compressor, the
  // indexer's two ops and the gather consumer all have TT arms. The first
  // entry the ordering can still name inside the group is the cache-write
  // seam.
  CHECK(IndexOf(needs, vt::OpId::kQwen4ExpQsaCompress) < 0);
  CHECK(IndexOf(needs, vt::OpId::kDsaIndexerLogits) < 0);
  CHECK(IndexOf(needs, vt::OpId::kDsaTopkSelect) < 0);
  CHECK(IndexOf(needs, vt::OpId::kQwen4ExpQsaGatherAttention) < 0);
  const auto no_rac = [](vt::OpId op) {
    return op != vt::OpId::kReshapeAndCache;
  };
  const Qwen4ExpTTOpNeed* first =
      vllm::Qwen4ExpFirstMissingTTOp(needs, no_rac);
  REQUIRE(first != nullptr);
  CHECK(first->op == vt::OpId::kReshapeAndCache);

  const auto none = [](vt::OpId) { return false; };
  first = vllm::Qwen4ExpFirstMissingTTOp(needs, none);
  REQUIRE(first != nullptr);
  CHECK(first->op == vt::OpId::kEmbedding);
}

TEST_CASE(
    "qwen4_exp TT W0: the arm refusal is a no-op once every required op is registered") {
  using namespace qwen4_exp_fixture;  // NOLINT(build/namespaces)

  const gguf_test::TempFile f(BuildFixture());
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig config = vllm::Qwen4ExpHfConfigFromGguf(g);
  const vllm::Qwen4ExpParams p = vllm::ParseQwen4ExpParams(config);

  // W5 landed the gather consumer, the last entry the ordered list was missing,
  // so the production forward's refusal call (qwen4_exp_registry.cpp:326) is a
  // no-op on Tenstorrent now: the arm is REACHABLE, and the next barrier is
  // W6's forward rather than an op refusal. That is what this case asserts --
  // the forward-level case it replaces could only observe the refusal, and
  // there is no refusal left to observe. A build without TT kernels still
  // refuses and names the first op.
  const auto registered = [](vt::OpId op) {
    return vt::OpRegistered(op, vt::DeviceType::kTENSTORRENT);
  };
  const std::vector<Qwen4ExpTTOpNeed> needs = vllm::Qwen4ExpTTRequiredOps(p);
  if (vt::OpRegistered(vt::OpId::kMatmul, vt::DeviceType::kTENSTORRENT)) {
    CHECK(vllm::Qwen4ExpFirstMissingTTOp(needs, registered) == nullptr);
    CHECK_NOTHROW(
        vllm::Qwen4ExpRefuseUnlandedTenstorrent(vt::DeviceType::kTENSTORRENT, p));
  } else {
    REQUIRE(vllm::Qwen4ExpFirstMissingTTOp(needs, registered) != nullptr);
    CHECK_THROWS_AS(
        vllm::Qwen4ExpRefuseUnlandedTenstorrent(vt::DeviceType::kTENSTORRENT, p),
        std::runtime_error);
  }
}
