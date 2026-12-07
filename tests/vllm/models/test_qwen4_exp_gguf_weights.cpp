// MODEL-MM-QWEN4-EXP W5a — the `qwen4exp` GGUF WEIGHT LOADER, entered through
// the production `load_weights` hook.
//
// Issue #2031, campaign issue #1978, spec `.agents/specs/qwen4-exp-flash-next.md`.
//
// WHAT THIS GATES, AND WHAT IT DOES NOT. Nothing here runs a forward and nothing
// here is a token or a speed claim: `Qwen4ExpForConditionalGeneration`'s forward
// and KV-cache spec still refuse by name after this wave, and the spec's
// `## Owed` says so. What this file gates is the load: which file tensor becomes
// which model weight, at which shape, under which residency, and with which
// convert-time transform inverted.
//
// TWO INSTRUMENTS, DELIBERATELY DIFFERENT.
//
//   * The COMMITTED MANIFEST of the real 67.56 GiB artifact
//     (`qwen4_exp_gguf_manifest.inc`, `unsloth/Qwen3.8-Flash-Next-GGUF UD-IQ1_S`
//     @ 8bdc666649440e9bdc97e16f3f75782c98478ff5) gates the NAME MAP and the
//     SHAPE RULES at the released config, with no asset in CI. It is the only
//     instrument that can catch a name or a shape our synthetic fixture would
//     agree with by construction, because we write the fixture and we did not
//     write the checkpoint.
//   * A SYNTHETIC tiny GGUF, built byte-by-byte here, gates the VALUES — the
//     `+1` norm fold and its one exception, the V-head reorder, `log(-ssm_a)`,
//     and keep-quant residency — by carrying bytes we chose and reading back
//     what the loader made of them.
//
// Neither is sufficient alone. The manifest has no bytes; the fixture has no
// authority over names.
//
// ORACLE. vLLM implements `qwen4_exp` at no revision, so the algorithm oracle is
// transformers **5.16.0** (this row's accepted lane pin) and the CONTAINER
// oracle for the convert-time transforms is llama.cpp pull request
// [#27742](https://github.com/ggml-org/llama.cpp/pull/27742) at head
// `035e22731a7fd70b9854b3a2d64ec68e9b1a45d3`, read at source rather than
// relayed. Every transform this file asserts cites the line that produces it.
#include "vllm/model_executor/models/qwen4_exp_weights.h"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "../gguf_builder.h"
#include "vllm/model_executor/model_loader/gguf_keep_quant.h"
#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/qwen3_5.h"  // ForwardLogits complete type
#include "vllm/model_executor/models/qwen4_exp.h"
#include "vllm/model_executor/models/qwen4_exp_gguf_weights.h"
#include "vllm/model_executor/models/qwen4_exp_ple.h"
#include "vllm/model_executor/models/qwen4_exp_ple_block.h"
#include "vllm/transformers_utils/hf_config.h"
#include "vt/op_provider.h"  // vt::OpRegistered — the gather capability is a registry fact
#include "vt/ops.h"
#include "vt/dtype.h"
#include "vt/quant.h"

#include "support/qwen4_exp_gguf_fixture.h"  // the ONE synthetic `qwen4exp` file

#include "qwen4_exp_gguf_manifest.inc"
#include "vllm/platforms/interface.h"
#include "vllm/entrypoints/model_loader.h"
#include "vllm/config/device.h"

namespace {

using gguf_test::F32Kv;
using gguf_test::GgufModelBuilder;
using gguf_test::I32ArrayKv;
using gguf_test::StrKv;
using gguf_test::TempFile;
using gguf_test::U32Kv;

// The synthetic file, its geometry and `LoadThroughRegistry` live in
// `tests/support/qwen4_exp_gguf_fixture.h` — ONE builder, shared with the W5b
// forward suite. See that header for why every dimension is the value it is.
using namespace qwen4_exp_fixture;  // NOLINT(build/namespaces) — the fixture IS this suite's vocabulary


// The production entry point, reached the way a user reaches it: the GGUF
// architecture dispatch builds the config, the registry resolves the
// architecture, and the registration's own `load_weights` hook runs. Nothing
// here constructs a `Qwen4ExpWeights` by hand.
// The released `Qwen/Qwen3.8-Flash-Next` config, resolved through the same
// parser production uses. The fixture is that checkpoint's config.json verbatim
// (W1 committed it), so every number below comes from the model's author.
vllm::Qwen4ExpParams ReleasedParams() {
  const std::string path = std::string(QWEN4_EXP_CKPT_FIXTURE_DIR) + "/config.json";
  return vllm::ParseQwen4ExpParams(vllm::LoadHfConfig(path));
}

// One manifest row by name, in TORCH order (the manifest stores GGUF `ne`,
// which is reversed).
std::vector<int64_t> ManifestShape(const std::string& name) {
  for (const auto& t : vllm_test::kQwen4ExpGgufTensors) {
    if (name != t.name) continue;
    std::vector<int64_t> ne(t.dims, t.dims + t.n_dims);
    return std::vector<int64_t>(ne.rbegin(), ne.rend());
  }
  FAIL("manifest has no tensor named " << name);
  return {};
}

// The fixture's ramp runs past 256, where bf16 stops representing consecutive
// integers exactly (the step is 2 by 256 and 16 by 2048). An expectation has to
// be rounded the same way the loader's store rounds it, or the comparison is
// testing bf16 and not the loader. Every reorder subcase below ALSO asserts that
// the rounded value it wants differs from the one a no-reorder loader would
// produce, so a comparison bf16 has collapsed cannot pass for a measurement.
float Rounded(float f) { return vt::BF16ToF32(vt::F32ToBF16(f)); }

float Bf16At(const vllm::OwnedTensor& t, int64_t i) {
  REQUIRE(t.dtype == vt::DType::kBF16);
  const auto* p = reinterpret_cast<const uint16_t*>(t.bytes.data());
  return vt::BF16ToF32(p[i]);
}

float F32At(const vllm::OwnedTensor& t, int64_t i) {
  REQUIRE(t.dtype == vt::DType::kF32);
  const auto* p = reinterpret_cast<const float*>(t.bytes.data());
  return p[i];
}

std::vector<int64_t> ShapeOf(const vllm::OwnedTensor& t) {
  return std::vector<int64_t>(t.shape, t.shape + t.rank);
}

// The whole file's tensor names, as the reader sees them.
std::set<std::string> FileNames(const vllm::GgufFile& g) {
  std::set<std::string> out;
  for (const auto& t : g.Tensors()) out.insert(t.name);
  return out;
}


}  // namespace

// --- the load runs at all ---------------------------------------------------

TEST_CASE("qwen4_exp GGUF: the production load_weights hook LOADS the file") {
  TempFile f(BuildFixture());
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  std::unique_ptr<vllm::LoadedModel> model;
  REQUIRE_NOTHROW(model = LoadThroughRegistry(g));
  REQUIRE(model != nullptr);

  // AND THE HANDLE IS OPENED AND READ. `REQUIRE_NOTHROW` plus `!= nullptr` is
  // where this case stopped, and both of those hold for a `load_weights` that
  // returns a default-constructed `Qwen4ExpWeights{}` — so deleting the
  // `LoadQwen4ExpFromGguf` call site (mutation M1) left this case green and
  // only the refusal subcases below reddened. A case named for a LOAD has to
  // observe what the load produced.
  //
  // `ModelAs`, never a `static_cast`: the checked form establishes the dynamic
  // type first (#775, #730).
  const vllm::Qwen4ExpLoadedModel& typed =
      vllm::ModelAs<vllm::Qwen4ExpLoadedModel>(
          *model, "Qwen4ExpForConditionalGeneration");
  const vllm::Qwen4ExpWeights& w = typed.weights();

  // STRUCTURE, then BYTES. The counts a stub reports as zero.
  CHECK(w.enumerated_tensors == static_cast<int64_t>(FileNames(g).size()));
  CHECK(w.accounted_tensors == w.enumerated_tensors);
  REQUIRE(w.layers.size() == static_cast<size_t>(kLayers));

  // The bytes. `token_embd.weight` is a plain ramp from 1.0 in the file's own
  // order, so element `i` is `1 + i` rounded through bf16 — a value no empty
  // tensor and no zero-filled one carries.
  REQUIRE(ShapeOf(w.embed_tokens) == std::vector<int64_t>{kVocab, kH});
  for (int64_t i : {int64_t{0}, int64_t{1}, int64_t{37}}) {
    CAPTURE(i);
    CHECK(Bf16At(w.embed_tokens, i) ==
          doctest::Approx(Rounded(1.0F + static_cast<float>(i))));
  }
  // And one weight from the far end of the per-layer loop, so a hook that
  // loaded only the prologue is visible too: layer 3 is the sparse one and its
  // `attn_q.weight` is written from `base = 3 * 1000 + 1`.
  const auto& qsa = w.layers[3].qsa;
  REQUIRE(ShapeOf(qsa.q_proj) ==
          std::vector<int64_t>{kQHeads * kHeadDim * 2, kH});
  CHECK(Bf16At(qsa.q_proj, 0) == doctest::Approx(Rounded(3001.0F)));
}

// --- (1) the name map, against the REAL 1224-tensor table -------------------

TEST_CASE("qwen4_exp GGUF: the name map accounts the shipped file BOTH WAYS") {
  // The strongest instrument this wave has, and the only one with authority
  // over names: we wrote the fixture, we did not write the checkpoint. A name
  // the loader invents is invisible to the fixture — the fixture would simply
  // carry it — and fatal here.
  const std::vector<std::string> enumerated =
      vllm::EnumerateQwen4ExpGgufTensors(ReleasedParams());
  const std::set<std::string> ours(enumerated.begin(), enumerated.end());
  CHECK(ours.size() == enumerated.size());  // no name enumerated twice

  std::set<std::string> shipped;
  for (const auto& t : vllm_test::kQwen4ExpGgufTensors) shipped.insert(t.name);
  REQUIRE(shipped.size() ==
          static_cast<size_t>(vllm_test::kQwen4ExpGgufTensorCount));

  // Direction 1: nothing the loader asks for is missing from the file.
  for (const std::string& n : ours) {
    CAPTURE(n);
    CHECK(shipped.count(n) == 1);
  }
  // Direction 2: nothing in the file is left unaccounted. An unaccounted tensor
  // is a weight the model would run WITHOUT, which is the failure a one-way
  // check cannot see.
  for (const std::string& n : shipped) {
    CAPTURE(n);
    CHECK(ours.count(n) == 1);
  }
  CHECK(static_cast<int64_t>(ours.size()) ==
        vllm_test::kQwen4ExpGgufTensorCount);
}

// --- (2) the SHAPE rules, against the same table ----------------------------

TEST_CASE("qwen4_exp GGUF: every shape rule agrees with the shipped file") {
  // Each assertion joins a number DERIVED from the released config.json to a
  // number READ from the released checkpoint. Neither side can be adjusted to
  // suit the other, which is what makes this different from a table that
  // restates itself.
  const vllm::Qwen4ExpParams p = ReleasedParams();
  const int64_t h = p.hidden_size;
  const int64_t stream = p.stream_width();
  REQUIRE(h == 2560);
  REQUIRE(stream == 10240);

  SUBCASE("the hyper-connection tower") {
    CHECK(ManifestShape("blk.0.hc_attn_norm.weight") ==
          std::vector<int64_t>{stream});
    CHECK(ManifestShape("blk.0.hc_attn_down.weight") ==
          std::vector<int64_t>{p.hc_lowrank, stream});
    CHECK(ManifestShape("blk.0.hc_attn_up.weight") ==
          std::vector<int64_t>{stream, p.hc_lowrank});
    CHECK(ManifestShape("blk.0.hc_attn_inject.weight") ==
          std::vector<int64_t>{p.hc_count, stream});
    // The MIXER carries no `inject`, which is `use_combine=false`, and the
    // absence is asserted rather than assumed: an enumerated-but-absent tensor
    // would have failed the both-ways case above, but a present-and-ignored one
    // would not.
    CHECK(ManifestShape("output_hc_norm.weight") ==
          std::vector<int64_t>{stream});
    bool mixer_inject = false;
    for (const auto& t : vllm_test::kQwen4ExpGgufTensors)
      if (std::string(t.name) == "output_hc_inject.weight") mixer_inject = true;
    CHECK_FALSE(mixer_inject);
    // And there is NO final RMSNorm. The mixer's own `hc_norm` is the last
    // normalization before `lm_head`; a port that copies our DeepSeek-V4 tail
    // inserts one that does not exist.
    bool final_norm = false;
    for (const auto& t : vllm_test::kQwen4ExpGgufTensors)
      if (std::string(t.name) == "output_norm.weight") final_norm = true;
    CHECK_FALSE(final_norm);
  }

  SUBCASE("Gated DeltaNet") {
    // 16 key heads and 48 value heads at 128 dims: key_dim 2048, value_dim
    // 6144, conv_dim 2*2048 + 6144 = 10240 — which is the same number as the
    // residual stream width and is NOT the same quantity. The manifest is what
    // separates them.
    CHECK(p.linear_key_dim() == 2048);
    CHECK(p.linear_value_dim() == 6144);
    CHECK(ManifestShape("blk.0.attn_qkv.weight") ==
          std::vector<int64_t>{p.linear_conv_dim(), h});
    CHECK(ManifestShape("blk.0.attn_gate.weight") ==
          std::vector<int64_t>{p.linear_value_dim(), h});
    CHECK(ManifestShape("blk.0.ssm_alpha.weight") ==
          std::vector<int64_t>{p.linear_num_value_heads, h});
    CHECK(ManifestShape("blk.0.ssm_beta.weight") ==
          std::vector<int64_t>{p.linear_num_value_heads, h});
    CHECK(ManifestShape("blk.0.ssm_a") ==
          std::vector<int64_t>{p.linear_num_value_heads});
    CHECK(ManifestShape("blk.0.ssm_dt.bias") ==
          std::vector<int64_t>{p.linear_num_value_heads});
    CHECK(ManifestShape("blk.0.ssm_conv1d.weight") ==
          std::vector<int64_t>{p.linear_conv_dim(), p.linear_conv_kernel_dim});
    // `RMSNormGated` over ONE value head, not over the value stream.
    CHECK(ManifestShape("blk.0.ssm_norm.weight") ==
          std::vector<int64_t>{p.linear_value_head_dim});
    CHECK(ManifestShape("blk.0.ssm_out.weight") ==
          std::vector<int64_t>{h, p.linear_value_dim()});
    // The V-head reorder is ACTIVE on this checkpoint, which is what makes the
    // whole un-reorder path load-bearing rather than dead.
    CHECK(p.linear_num_key_heads != p.linear_num_value_heads);
    CHECK(p.linear_num_value_heads % p.linear_num_key_heads == 0);
  }

  SUBCASE("Qwen Sparse Attention") {
    // `* 2`: query and output gate share one projection. Read straight, 12288
    // looks like 48 heads of 256 and is 24 heads of 256 twice over.
    CHECK(ManifestShape("blk.3.attn_q.weight") ==
          std::vector<int64_t>{p.num_attention_heads * p.head_dim * 2, h});
    CHECK(ManifestShape("blk.3.attn_k.weight") ==
          std::vector<int64_t>{p.num_key_value_heads * p.head_dim, h});
    CHECK(ManifestShape("blk.3.attn_v.weight") ==
          std::vector<int64_t>{p.num_key_value_heads * p.head_dim, h});
    CHECK(ManifestShape("blk.3.attn_output.weight") ==
          std::vector<int64_t>{h, p.num_attention_heads * p.head_dim});
    CHECK(ManifestShape("blk.3.attn_q_norm.weight") ==
          std::vector<int64_t>{p.head_dim});
    CHECK(ManifestShape("blk.3.attn_k_norm.weight") ==
          std::vector<int64_t>{p.head_dim});
    // The indexer's single `index_qk_proj` arrives SPLIT, at exactly the point
    // `indexer_n_heads * indexer_head_dim`.
    CHECK(ManifestShape("blk.3.indexer.q_proj.weight") ==
          std::vector<int64_t>{p.qsa.n_heads * p.qsa.head_dim, h});
    CHECK(ManifestShape("blk.3.indexer.k_proj.weight") ==
          std::vector<int64_t>{p.qsa.kv_heads * p.qsa.head_dim, h});
    CHECK(ManifestShape("blk.3.indexer.q_norm.weight") ==
          std::vector<int64_t>{p.qsa.head_dim});
    CHECK(p.qsa.kv_heads == 1);
  }

  SUBCASE("the MoE block") {
    CHECK(ManifestShape("blk.0.ffn_gate_inp.weight") ==
          std::vector<int64_t>{p.num_experts, h});
    // ONE-DIMENSIONAL. `Linear(H, 1)` squeezed; a loader expecting [1, H]
    // refuses a correct file.
    CHECK(ManifestShape("blk.0.ffn_gate_inp_shexp.weight") ==
          std::vector<int64_t>{h});
    CHECK(ManifestShape("blk.0.ffn_gate_exps.weight") ==
          std::vector<int64_t>{p.num_experts, p.moe_intermediate_size, h});
    CHECK(ManifestShape("blk.0.ffn_up_exps.weight") ==
          std::vector<int64_t>{p.num_experts, p.moe_intermediate_size, h});
    CHECK(ManifestShape("blk.0.ffn_down_exps.weight") ==
          std::vector<int64_t>{p.num_experts, h, p.moe_intermediate_size});
    CHECK(ManifestShape("blk.0.ffn_down_shexp.weight") ==
          std::vector<int64_t>{h, p.shared_expert_intermediate_size});
  }

  SUBCASE("the PLE layer, and the n-gram table's derived row count") {
    // ONE PLE layer, 0-based 1, and the checkpoint agrees: no other layer
    // carries a `ple_*` tensor.
    REQUIRE(p.ple.layer_ids_zero_based == std::vector<int64_t>{1});
    int64_t ple_tensors = 0;
    for (const auto& t : vllm_test::kQwen4ExpGgufTensors) {
      const std::string n = t.name;
      if (n.find(".ple_") != std::string::npos) {
        ++ple_tensors;
        CHECK(n.rfind("blk.1.", 0) == 0);
      }
    }
    CHECK(ple_tensors == 6);
    CHECK(ManifestShape("blk.1.ple_key.weight") ==
          std::vector<int64_t>{stream, p.ple.embed_dim});
    CHECK(ManifestShape("blk.1.ple_value.weight") ==
          std::vector<int64_t>{h, p.ple.embed_dim});
    CHECK(ManifestShape("blk.1.ple_norm_conv.weight") ==
          std::vector<int64_t>{stream});
    CHECK(ManifestShape("blk.1.ple_conv1d.weight") ==
          std::vector<int64_t>{stream, p.ple.conv_kernel_size});

    // THE ONE THAT MAKES W2 LOAD-BEARING. The released config states no head
    // sizes, so the row count comes from the prime chain: 16 successive primes
    // after 19999999, summed and padded to a multiple of 128. If that chain is
    // off by a single prime the number moves and this reds — against a
    // dimension read from the checkpoint, not written by us.
    CHECK(p.ple.head_vocab_sizes.empty());
    vllm::qwen4_exp::PleGeometry geom;
    geom.hidden_size = p.hidden_size;
    geom.hc_count = p.hc_count;
    geom.ple_embed_dim = p.ple.embed_dim;
    geom.ngram_size = p.ple.ngram_size;
    geom.heads_per_ngram = p.ple.heads_per_ngram;
    geom.ngram_vocab_size_base = p.ple.ngram_vocab_size_base;
    geom.make_ngram_vocab_size_divisible_by =
        p.ple.make_ngram_vocab_size_divisible_by;
    geom.vocab_size = p.vocab_size;
    geom.eos_token_id = p.eos_token_id;
    geom.seed = p.ple.seed;
    const vllm::qwen4_exp::NGramTableLayout layout =
        vllm::qwen4_exp::BuildNGramTableLayout(geom, /*ple_layer_index=*/0);
    CHECK(layout.padded_vocab_size == 320001536);
    CHECK(p.ple.head_dim_per_ngram() == 160);
    CHECK(ManifestShape("per_layer_token_embd.weight") ==
          std::vector<int64_t>{layout.padded_vocab_size,
                               p.ple.head_dim_per_ngram()});
  }

  SUBCASE("the token table and the head") {
    CHECK(ManifestShape("token_embd.weight") ==
          std::vector<int64_t>{p.vocab_size, h});
    CHECK(ManifestShape("output.weight") ==
          std::vector<int64_t>{p.vocab_size, h});
  }
}

// --- (3) the VALUES, on bytes we wrote --------------------------------------
//
// These call `LoadQwen4ExpFromGguf` directly, which is the house shape
// (`test_muse_glimmer_gguf.cpp`, `test_deepseek_v4_gguf_load.cpp`): the
// concrete `LoadedModel` lives in the registry's anonymous namespace and there
// is nothing to downcast to. The REACHABILITY of this function is proven
// separately, by the hook case above and by the deletion mutation the review
// runs on its call site — a green suite with that call site removed would mean
// this file measures a function and not a load.

TEST_CASE("qwen4_exp GGUF: the `+1` norm fold is inverted everywhere but ssm_norm") {
  TempFile f(BuildFixture());
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);
  const vllm::Qwen4ExpWeights w =
      vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kCPU);

  // The fixture wrote `1 + k/128` into every gamma. A FOLDED read gives
  // `k/128`, an UNFOLDED one gives `1 + k/128`, and both are exact in bf16 — so
  // each assertion below has a wrong answer available and can land on it.
  auto Folded = [](int64_t i, int64_t tag) { return NormValue(i, tag) - 1.0F; };

  SUBCASE("folded: the hyper-connection, PLE, q/k and indexer gammas") {
    for (int64_t l = 0; l < kLayers; ++l) {
      CAPTURE(l);
      const auto& lw = w.layers[static_cast<size_t>(l)];
      for (int64_t i : {int64_t{0}, int64_t{5}, kStream - 1}) {
        CHECK(Bf16At(lw.attn_hc.hc_norm, i) ==
              doctest::Approx(Folded(i, HcNormTag(l, "attn"))));
        CHECK(Bf16At(lw.mlp_hc.hc_norm, i) ==
              doctest::Approx(Folded(i, HcNormTag(l, "ffn"))));
      }
    }
    CHECK(Bf16At(w.mixer.hc_norm, 2) == doctest::Approx(Folded(2, kMixerNormTag)));

    // The three PLE gammas the INHERITED rule would have missed: they are
    // spelled `norm_key` / `norm_query` / `norm_conv`, so
    // `endswith("norm.weight")` never reaches them and #27742's own
    // early-returning branch is what folds them. Each carries its own sequence,
    // so a loader that read one into another is visible here as well.
    const auto& ple = w.layers[static_cast<size_t>(kPleLayer)].ple;
    for (int64_t i : {int64_t{0}, int64_t{4}, kStream - 1}) {
      CHECK(Bf16At(ple.norm_key, i) == doctest::Approx(Folded(i, kPleNormKeyTag)));
      CHECK(Bf16At(ple.norm_query, i) ==
            doctest::Approx(Folded(i, kPleNormQueryTag)));
      CHECK(Bf16At(ple.norm_conv, i) ==
            doctest::Approx(Folded(i, kPleNormConvTag)));
    }

    // Layer 3 is the sparse one: the per-head q/k gammas and both indexer ones.
    const auto& qsa = w.layers[3].qsa;
    for (int64_t i = 0; i < kHeadDim; ++i) {
      CAPTURE(i);
      CHECK(Bf16At(qsa.q_norm, i) == doctest::Approx(Folded(i, kQNormTag)));
      CHECK(Bf16At(qsa.k_norm, i) == doctest::Approx(Folded(i, kKNormTag)));
    }
    for (int64_t i = 0; i < kIdxHeadDim; ++i) {
      CAPTURE(i);
      CHECK(Bf16At(qsa.idx_q_norm, i) ==
            doctest::Approx(Folded(i, kIdxQNormTag)));
      CHECK(Bf16At(qsa.idx_k_norm, i) ==
            doctest::Approx(Folded(i, kIdxKNormTag)));
    }
  }

  SUBCASE("UNFOLDED: ssm_norm, the one exception") {
    // `linear_attn.norm.weight` is excluded BY NAME from the inherited rule and
    // is not in #27742's explicit list either, so it reaches us raw. Subtracting
    // one here would be a ~2x error on the Gated DeltaNet output gate that no
    // shape check could see, and the published artifacts corroborate the
    // polarity: `ssm_norm` sits in [0.875, 1.023] while every sibling gamma is
    // centred on 1.0.
    for (int64_t l = 0; l < kLayers; ++l) {
      if (!IsLinear(l)) continue;
      CAPTURE(l);
      const auto& gdn = w.layers[static_cast<size_t>(l)].gdn;
      for (int64_t i = 0; i < kLinHeadDim; ++i) {
        CHECK(Bf16At(gdn.norm_weight, i) ==
              doctest::Approx(NormValue(i, SsmNormTag(l))));
      }
    }
  }
}

TEST_CASE("qwen4_exp GGUF: ssm_a is recovered as log(-x), and a bad sign refuses") {
  TempFile f(BuildFixture());
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);
  const vllm::Qwen4ExpWeights w =
      vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kCPU);

  // The fixture wrote `-(head + 1)` in GGUF TILED order; the loader recovers
  // `log(head + 1)` and then un-reorders. Grouped head g = k*R + r reads tiled
  // head t = r*K + k, with K = 2 and R = 3: g -> t is 0->0, 1->2, 2->4, 3->1,
  // 4->3, 5->5. That map is NOT its own inverse, which is what makes a
  // wrong-direction un-reorder visible.
  const int64_t tiled_for_grouped[6] = {0, 2, 4, 1, 3, 5};
  REQUIRE(w.layers[0].gdn.a_log.dtype == vt::DType::kF32);
  for (int64_t gidx = 0; gidx < kNumVHeads; ++gidx) {
    CAPTURE(gidx);
    const float want =
        std::log(static_cast<float>(tiled_for_grouped[gidx] + 1));
    CHECK(F32At(w.layers[0].gdn.a_log, gidx) == doctest::Approx(want));
  }
  // Not the identity: a loader that skipped the un-reorder would read
  // log(gidx + 1) and disagree on heads 1 and 2.
  CHECK(F32At(w.layers[0].gdn.a_log, 1) !=
        doctest::Approx(std::log(2.0F)).epsilon(1e-6));
  // And not the INVERSE permutation either: `t = k*R + r`, `g = r*K + k` sends
  // grouped head 1 to tiled head 3, where the correct map sends it to 2.
  CHECK(F32At(w.layers[0].gdn.a_log, 1) !=
        doctest::Approx(std::log(4.0F)).epsilon(1e-6));
}

TEST_CASE("qwen4_exp GGUF: the five GDN projections load VERBATIM and DEFER their V-head order") {
  TempFile f(BuildFixture());
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);
  const vllm::Qwen4ExpWeights w =
      vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kCPU);
  const vllm::Qwen4ExpGdnWeights& gdn = w.layers[0].gdn;
  const float base = 1.0F;
  // Grouped head `g = k*R + r` reads tiled head `t = r*K + k`, with K = 2 key
  // heads and R = 3 value heads each: 0->0, 1->2, 2->4, 3->1, 4->3, 5->5. Four
  // of the six MOVE, and the map differs from its own inverse (which would send
  // 1 to 3). At K = 1 the map is the identity and at K == R it is an
  // involution; this fixture is neither, so "did not move" is a real claim.
  const int64_t tiled_for_grouped[6] = {0, 2, 4, 1, 3, 5};

  // THE CONTRACT CHANGED, AND THIS IS WHERE IT IS WRITTEN DOWN
  // (ISSUE-LOCAL-01M2ENTH6YA5FWEDY6CFHF4NAM). These five tensors used to be
  // un-reordered AT LOAD, which made every one of them `kTransformedWeight` and
  // expanded 4.152 GB of k-quant to bf16 on the released artifact. They now
  // load VERBATIM and the permutation happens on the projection VECTORS
  // (`vt::VHeadPermute`, gated by `v_head_perm_key_heads`). So each subcase
  // below asserts the value the FILE holds at that index and, separately, that
  // the value the OLD loader would have put there is a different rounded number
  // -- otherwise "unchanged" would be unfalsifiable.
  CHECK(gdn.v_head_perm_key_heads == kNumKHeads);

  auto CheckVerbatim = [&](const vllm::OwnedTensor& t, int64_t index,
                           int64_t old_loader_index) {
    CAPTURE(index);
    CAPTURE(old_loader_index);
    const float want = Rounded(base + static_cast<float>(index));
    if (index != old_loader_index) {
      REQUIRE(want != Rounded(base + static_cast<float>(old_loader_index)));
    }
    CHECK(Bf16At(t, index) == doctest::Approx(want));
  };

  SUBCASE("in_proj_z: no row moves") {
    REQUIRE(ShapeOf(gdn.in_proj_z) == std::vector<int64_t>{kValueDim, kH});
    for (int64_t gidx = 0; gidx < kNumVHeads; ++gidx) {
      for (int64_t r = 0; r < kLinHeadDim; r += 3) {
        CAPTURE(gidx);
        const int64_t at = (gidx * kLinHeadDim + r) * kH + 7;
        const int64_t old = (tiled_for_grouped[gidx] * kLinHeadDim + r) * kH + 7;
        CheckVerbatim(gdn.in_proj_z, at, old);
      }
    }
  }

  SUBCASE("in_proj_qkv: neither the q|k rows nor the V rows move") {
    REQUIRE(ShapeOf(gdn.in_proj_qkv) == std::vector<int64_t>{kConvDim, kH});
    for (int64_t row : {int64_t{0}, int64_t{5}, 2 * kKeyDim - 1}) {
      CAPTURE(row);
      const int64_t idx = row * kH + 1;
      CHECK(Bf16At(gdn.in_proj_qkv, idx) ==
            doctest::Approx(Rounded(base + static_cast<float>(idx))));
    }
    for (int64_t gidx = 0; gidx < kNumVHeads; ++gidx) {
      CAPTURE(gidx);
      const int64_t at = (2 * kKeyDim + gidx * kLinHeadDim) * kH + 2;
      const int64_t old =
          (2 * kKeyDim + tiled_for_grouped[gidx] * kLinHeadDim) * kH + 2;
      CheckVerbatim(gdn.in_proj_qkv, at, old);
    }
  }

  SUBCASE("in_proj_a / in_proj_b: one row per head, and it stays put") {
    // `ssm_beta` is `in_proj_b` and `ssm_alpha` is `in_proj_a` — the names
    // cross, and this subcase deliberately does NOT claim to see a swap: the
    // fixture writes the same ramp into both, so no assertion here could tell
    // them apart. The crossing is gated by the name map against the shipped
    // file, not here.
    REQUIRE(ShapeOf(gdn.in_proj_a) == std::vector<int64_t>{kNumVHeads, kH});
    REQUIRE(ShapeOf(gdn.in_proj_b) == std::vector<int64_t>{kNumVHeads, kH});
    for (int64_t gidx = 0; gidx < kNumVHeads; ++gidx) {
      CAPTURE(gidx);
      const int64_t at = gidx * kH + 3;
      const int64_t old = tiled_for_grouped[gidx] * kH + 3;
      CheckVerbatim(gdn.in_proj_a, at, old);
      CheckVerbatim(gdn.in_proj_b, at, old);
    }
  }

  SUBCASE("conv1d: STILL un-reordered at load — only the V CHANNELS move") {
    // The conv filter is f32 in the file and never a GEMM operand, so keeping
    // it quantized saves nothing and deferring it would buy only a second
    // permutation site. Leaving it GROUPED is what lets `mixed`'s V channels be
    // permuted once, right after the projection, and have the conv agree.
    REQUIRE(ShapeOf(gdn.conv1d) == std::vector<int64_t>{kConvDim, kConvKernel});
    for (int64_t ch : {int64_t{0}, 2 * kKeyDim - 1}) {
      CAPTURE(ch);
      const int64_t idx = ch * kConvKernel;
      CHECK(Bf16At(gdn.conv1d, idx) ==
            doctest::Approx(Rounded(base + static_cast<float>(idx))));
    }
    for (int64_t gidx = 0; gidx < kNumVHeads; ++gidx) {
      CAPTURE(gidx);
      const int64_t dst = (2 * kKeyDim + gidx * kLinHeadDim) * kConvKernel + 1;
      const int64_t src =
          (2 * kKeyDim + tiled_for_grouped[gidx] * kLinHeadDim) * kConvKernel + 1;
      const float want = Rounded(base + static_cast<float>(src));
      // FOUR of the six heads move; 0 and 5 are fixed points of this map, and
      // for those there is no wrong answer to separate from, so demanding one
      // would be asserting a property of the permutation's fixed points rather
      // than of the loader. The four that move carry the discrimination.
      if (src != dst) {
        REQUIRE(want != Rounded(base + static_cast<float>(dst)));
      }
      CHECK(Bf16At(gdn.conv1d, dst) == doctest::Approx(want));
    }
  }

  SUBCASE("out_proj: the COLUMN reorder is gone from the load too") {
    // This is the one a kept-quant block stream could never carry: a COLUMN
    // permutation cuts across a superblock where a ROW permutation never does.
    // Deferring it to the out-projection's INPUT vector is what makes this
    // tensor keep its blocks at all.
    REQUIRE(ShapeOf(gdn.out_proj) == std::vector<int64_t>{kH, kValueDim});
    for (int64_t row : {int64_t{0}, int64_t{9}}) {
      for (int64_t gidx = 0; gidx < kNumVHeads; ++gidx) {
        CAPTURE(row);
        CAPTURE(gidx);
        const int64_t at = row * kValueDim + gidx * kLinHeadDim + 2;
        const int64_t old =
            row * kValueDim + tiled_for_grouped[gidx] * kLinHeadDim + 2;
        CheckVerbatim(gdn.out_proj, at, old);
      }
    }
  }
}

// --- (4) residency and accounting -------------------------------------------

TEST_CASE("qwen4_exp GGUF: the n-gram gather table KEEPS its blocks on CPU") {
  TempFile f(BuildFixture());
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);

  SUBCASE("under the production policy") {
    // W6a (#1989) made `kEmbeddingTable` keep-quant eligible and taught
    // `vt::Embedding` to decode a row per gathered token; without it a 51.2 G-
    // parameter Q4_K table expands from 28.8 GB to 102.4 GB at load and the arm
    // dies before the first forward. `FromEnv()` is what a production load gets,
    // and on a CPU build it turns keep-quant on.
    vllm::GgufLoadPolicy pol = vllm::GgufLoadPolicy::FromEnv(vllm::platforms::CurrentPlatform().device_type());
    pol.keep_quant = true;
    const vllm::Qwen4ExpWeights w =
        vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kCPU, &pol);
    CHECK(w.ngram_table.dtype == vt::DType::kQ8_0);
    CHECK(ShapeOf(w.ngram_table) == std::vector<int64_t>{kNgramRows, kPleRow});
    // A GATHER, never a MatmulBT operand: `nk` is what tells a consumer which
    // it is, and a table marked `nk` would be handed to a GEMM.
    CHECK_FALSE(w.ngram_table.nk);
    // The plain token table is a gather too and expands, which is what every
    // other token table in this tree does.
    CHECK(w.embed_tokens.dtype == vt::DType::kBF16);
    CHECK_FALSE(w.embed_tokens.nk);
  }

  SUBCASE("with keep-quant OFF the same table expands, and the load still works") {
    vllm::GgufLoadPolicy pol;  // the default-constructed all-expand policy
    const vllm::Qwen4ExpWeights w =
        vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kCPU, &pol);
    CHECK(w.ngram_table.dtype == vt::DType::kBF16);
    CHECK(ShapeOf(w.ngram_table) == std::vector<int64_t>{kNgramRows, kPleRow});
  }
}

TEST_CASE("qwen4_exp GGUF: the load accounts every tensor in the file") {
  TempFile f(BuildFixture());
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);
  const vllm::Qwen4ExpWeights w =
      vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kCPU);

  const std::set<std::string> in_file = FileNames(g);
  const std::vector<std::string> enumerated =
      vllm::EnumerateQwen4ExpGgufTensors(w.params);
  const std::set<std::string> ours(enumerated.begin(), enumerated.end());
  CHECK(ours == in_file);
  CHECK(w.enumerated_tensors == static_cast<int64_t>(in_file.size()));
  CHECK(w.accounted_tensors == w.enumerated_tensors);

  // The structure the config implied is the structure that was built.
  REQUIRE(w.layers.size() == static_cast<size_t>(kLayers));
  for (int64_t l = 0; l < kLayers; ++l) {
    CAPTURE(l);
    CHECK(w.layers[static_cast<size_t>(l)].is_linear_attention == IsLinear(l));
    CHECK(w.layers[static_cast<size_t>(l)].has_ple == (l == kPleLayer));
    CHECK(w.layers[static_cast<size_t>(l)].attn_hc.has_inject);
    CHECK(w.layers[static_cast<size_t>(l)].mlp_hc.has_inject);
  }
  // `use_combine = false` on the mixer alone.
  CHECK_FALSE(w.mixer.has_inject);
  CHECK(w.mixer.inject.bytes.empty());
  // The file carries `output.weight`, so the head is untied.
  CHECK_FALSE(w.tied_word_embeddings);
  CHECK(ShapeOf(w.lm_head) == std::vector<int64_t>{kVocab, kH});
  // The PLE resolution the GGUF path owes: `qwen4exp.ple.layers` is ZERO-based
  // (`ple_layers = [i - 1 for i in hp["ple_layer_ids"]]`, #27742), so a file
  // saying [1] must produce a PLE on 0-based layer 1 — and not on none at all,
  // which is what an unmapped key produced.
  CHECK(w.params.ple.layer_ids_zero_based == std::vector<int64_t>{kPleLayer});
  CHECK(w.params.number_of_conv_states() == 3);
  CHECK(w.params.eos_token_id == kEosTokenId);

  // The OTHER half of #2064, and the half that had no instrument at all until
  // this fixture stopped defining `kPleRow` as `kH / kNgramHeads`. The GGUF
  // states the per-head row width; HF states the total; the builder must
  // reconstruct the total, because `ParseQwen4ExpParams` otherwise falls back
  // to `hidden_size`. On the released checkpoint the two agree by coincidence,
  // so the fallback is right there and wrong everywhere else.
  //
  // Three assertions, not one. The first states the value; the other two state
  // that the value is NEITHER wrong answer available to land on — the bare
  // `hidden_size` fallback, and a builder that multiplied `hidden_size` by the
  // head count instead of the per-head row width. At the old `kPleRow` of 64
  // the second wrong answer was numerically equal to the right one, so it was
  // unobservable (mutation MUT-D); at 96 the three values are 192, 64 and 128.
  CHECK(w.params.ple.embed_dim == kPleEmbedDim);
  CHECK(w.params.ple.embed_dim != w.params.hidden_size);
  CHECK(w.params.ple.embed_dim !=
        w.params.hidden_size * w.params.ple.ngram_heads());
  CHECK(w.params.ple.head_dim_per_ngram() == kPleRow);
  // And the shapes that width decides, read off the loaded weights rather than
  // off the config that produced them.
  const auto& ple = w.layers[static_cast<size_t>(kPleLayer)].ple;
  CHECK(ShapeOf(ple.key_proj) == std::vector<int64_t>{kStream, kPleEmbedDim});
  CHECK(ShapeOf(ple.value_proj) == std::vector<int64_t>{kH, kPleEmbedDim});
}

// --- (5) the refusals, through the PRODUCTION hook ---------------------------

TEST_CASE("qwen4_exp GGUF: a device with no block gather refuses BEFORE the load") {
  // #2083. The n-gram table is the ONE gather this model keeps quantized, and
  // `DeviceQuantGatherSupported` is true for `kCPU` and `kCUDA`
  // (`gguf_keep_quant.cpp`) — the two `Embedding` kernels that decode blocks,
  // CUDA since KGATHER. On METAL, VULKAN, ROCM and TENSTORRENT, whose gather
  // kernels each assert a float table by name, `RouteGgufTensor` sends
  // `per_layer_token_embd.weight` to `kExpandBf16`, and on the shipped
  // artifact that tensor is [320001536, 160]: 320001536 * 160 * 2 =
  // 102,400,491,520 bytes = 95.368 GiB of ANONYMOUS host memory, against
  // 26.822 GiB on disk.
  //
  // The #1123 device-fit guard cannot see it. That guard sums the file's
  // ON-DISK bytes — 67.554 GiB for this artifact, comfortably under a GB10's
  // ~119.6 GiB — so it admits the load and the expansion happens anyway. What
  // the user got was `model_loader.cpp`'s own worst case, quoted there:
  // "Loading for 26 minutes and dying mid-stream is the worst of the available
  // behaviours."
  //
  // So the arm is REFUSED BY NAME on the device that cannot serve it, before
  // any tensor I/O, naming the missing part the way AGENTS.md requires of an
  // unimplemented arm. The device is a parameter rather than a read of
  // `CurrentPlatform()` precisely so this case can enter the production
  // refusal on a CPU-only host instead of asserting the predicate beside it.
  TempFile f(BuildFixture());
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);

  SUBCASE("metal refuses, and the message names the tensor and the missing arm") {
    // METAL stands where CUDA stood: `metal_ops.mm`'s `kEmbedding` takes a
    // float table only. The subcase moved device rather than being deleted,
    // because what it gates is the REFUSAL'S CONTENT — that it names the
    // tensor, the device and the missing part — and that obligation outlives
    // whichever device happens to lack the arm.
    std::string msg;
    try {
      (void)vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kMETAL);
    } catch (const std::exception& e) {
      msg = e.what();
    }
    CAPTURE(msg);
    // CHECK, not REQUIRE: a fatal assertion here aborts the whole test case and
    // the subcases below never report at all.
    CHECK_FALSE(msg.empty());
    CHECK(msg.find("per_layer_token_embd.weight") != std::string::npos);
    CHECK(msg.find("metal") != std::string::npos);
    // The refusal has to say what is MISSING, not only that something is.
    CHECK(msg.find("gather") != std::string::npos);
  }

  SUBCASE("every device with no block-decoding gather in ANY build still refuses") {
    // kCUDA is deliberately NOT in this list any more: it is build-dependent and
    // the subcase above asks the registry about it. These three have no gather
    // arm in any build.
    for (vt::DeviceType d :
         {vt::DeviceType::kMETAL, vt::DeviceType::kVULKAN,
          vt::DeviceType::kROCM}) {
      // `std::string`, because doctest stringifies a bare `const char*` as a
      // BOOL — the capture read `1` for every device and named none of them.
      CAPTURE(std::string(vt::DeviceTypeName(d)));
      CHECK_THROWS_AS(
          (void)vllm::LoadQwen4ExpFromGguf(g, cfg, d),
          std::exception);
    }
  }

  SUBCASE("cuda follows the OP TABLE, not a hardcoded verdict") {
    // KGATHER made the gather a registered capability
    // (`OpId::kEmbeddingQuant`), so whether this device loads is decided by
    // whether THIS BUILD linked the CUDA registrar -- not by a constant here.
    // Asserting a fixed verdict would make this case a second, competing
    // source of truth about the same fact, and the two would drift the first
    // time a backend gained or lost the arm.
    const bool gathers =
        vt::OpRegistered(vt::OpId::kEmbeddingQuant, vt::DeviceType::kCUDA);
    CAPTURE(gathers);
    if (gathers) {
      CHECK_NOTHROW((void)vllm::LoadQwen4ExpFromGguf(g, cfg,
                                                     vt::DeviceType::kCUDA));
    } else {
      CHECK_THROWS_AS((void)vllm::LoadQwen4ExpFromGguf(g, cfg,
                                                       vt::DeviceType::kCUDA),
                      std::exception);
    }
  }

  SUBCASE("CPU loads, and so does an explicit kCPU") {
    CHECK_NOTHROW((void)vllm::LoadQwen4ExpFromGguf(g, cfg,
                                                   vt::DeviceType::kCPU));
    // And the refusal is keyed on the DEVICE, not on the residency the policy
    // happens to resolve: with keep-quant off the CPU table expands too, and
    // that is a small, correct, supported load rather than a 95 GiB one.
    vllm::GgufLoadPolicy pol;  // default-constructed: all-expand
    CHECK_NOTHROW((void)vllm::LoadQwen4ExpFromGguf(g, cfg,
                                                   vt::DeviceType::kCPU, &pol));
  }
}


TEST_CASE("qwen4_exp GGUF: a malformed file refuses BY NAME at load_weights") {
  auto Message = [](const FixtureOpts& o) {
    TempFile f(BuildFixture(o));
    const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
    try {
      (void)LoadThroughRegistry(g);
    } catch (const std::exception& e) {
      return std::string(e.what());
    }
    return std::string();
  };

  SUBCASE("a missing tensor") {
    FixtureOpts o;
    o.drop = "blk.2.ssm_a";
    const std::string msg = Message(o);
    CHECK(msg.find("blk.2.ssm_a") != std::string::npos);
    CHECK_FALSE(msg.empty());
  }

  SUBCASE("a mis-shaped tensor names the tensor AND both shapes") {
    FixtureOpts o;
    o.bad_shape = "blk.0.hc_attn_down.weight";
    const std::string msg = Message(o);
    CHECK(msg.find("blk.0.hc_attn_down.weight") != std::string::npos);
    CHECK(msg.find("shape mismatch") != std::string::npos);
    // Both the shape found and the shape wanted, or the reader cannot tell
    // which end is wrong.
    CHECK(msg.find("got [") != std::string::npos);
    CHECK(msg.find("expected [") != std::string::npos);
  }

  SUBCASE("a compress_ratios schedule that is not uniform") {
    // W5c (#2031). The refusal ALREADY existed — the reader takes the first
    // non-zero ratio and requires the rest to agree — and NOTHING gated it:
    // deleting its `VT_CHECK` left this whole suite green. It matters to the
    // KV-cache spec, which publishes ONE `MLAAttentionSpec` for every QSA
    // layer at ONE `compress_ratio`, mirroring upstream's own
    // `MLAAttentionSpec.merge` assert that a group carries a single ratio
    // (`vllm/v1/kv_cache_interface.py:424-435` at the pin `5559679229`). A
    // first-wins read would size the side cache for one ratio while another
    // layer compressed at a different one, which is a short cache and wrong
    // tokens rather than a crash.
    FixtureOpts o;
    o.mixed_compress_ratios = true;
    TempFile f(BuildFixture(o));
    const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
    std::string msg;
    try {
      (void)vllm::Qwen4ExpHfConfigFromGguf(g);
    } catch (const std::exception& e) {
      msg = e.what();
    }
    CHECK(msg.find("compress_ratios") != std::string::npos);
    CHECK(msg.find("not uniform") != std::string::npos);
    // The unmodified fixture does NOT throw, so the refusal is scoped to the
    // defect rather than to the key.
    TempFile good(BuildFixture());
    const vllm::GgufFile g2 = vllm::GgufFile::Open(good.path());
    CHECK_NOTHROW((void)vllm::Qwen4ExpHfConfigFromGguf(g2));
  }

  SUBCASE("a GGUF source with no file") {
    // Reached by a caller that set the KIND without the FILE. It must refuse,
    // not segfault, and it must not degrade into the safetensors message.
    const nlohmann::json doc = nlohmann::json::object();
    TempFile f(BuildFixture());
    const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
    const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);
    const vllm::ModelRegistration& reg = vllm::ModelRegistry::Resolve(cfg);
    vllm::ModelSource src{};
    src.kind = vllm::ModelSource::Kind::kGguf;
    std::string msg;
    try {
      (void)reg.factory->load_weights(reg, cfg, src);
    } catch (const std::exception& e) {
      msg = e.what();
    }
    CHECK(msg.find("Qwen4ExpForConditionalGeneration") != std::string::npos);
    CHECK(msg.find("carries no file") != std::string::npos);
    CHECK(msg.find("safetensors") == std::string::npos);
    (void)doc;
  }
}

TEST_CASE("qwen4_exp GGUF: a non-negative ssm_a refuses rather than making a NaN") {
  // The converter writes `-exp(A_log)`, so every value is strictly negative.
  // `log(-x)` of a non-negative value is NaN, and a NaN A_log poisons the whole
  // recurrence with nothing upstream of the first garbage token to explain it.
  GgufModelBuilder b;
  const std::string good = BuildFixture();
  TempFile f(good);
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);
  (void)b;

  // Rebuild with a POSITIVE ssm_a on layer 0 by rewriting those four floats in
  // place: the tensor is f32 and the builder wrote them contiguously, so the
  // pattern is unique enough to find and the rest of the file is untouched.
  std::string bad = good;
  const std::vector<float> neg = {-1.0F, -2.0F, -3.0F, -4.0F};
  std::string needle(neg.size() * 4, '\0');
  std::memcpy(needle.data(), neg.data(), needle.size());
  const size_t at = bad.find(needle);
  REQUIRE(at != std::string::npos);
  const std::vector<float> pos = {1.0F, 2.0F, 3.0F, 4.0F};
  std::memcpy(bad.data() + at, pos.data(), needle.size());

  TempFile bf(bad);
  const vllm::GgufFile bg = vllm::GgufFile::Open(bf.path());
  std::string msg;
  try {
    (void)vllm::LoadQwen4ExpFromGguf(bg, cfg, vt::DeviceType::kCPU);
  } catch (const std::exception& e) {
    msg = e.what();
  }
  CHECK(msg.find("ssm_a") != std::string::npos);
  CHECK(msg.find("must be negative") != std::string::npos);
}

// ─────────────────────────────────────────────────────────────────────────────
// W5p (#2031) — the MIX weights keep their blocks, and the op has to take them.
//
// The released `unsloth/Qwen3.8-Flash-Next-GGUF` stores all 194 hyper-connection
// mix weights as Q8_0. This case is the LOADER half of that: under the
// production policy, `blk.N.hc_*_down` and `blk.N.hc_*_inject` arrive at
// `vt::Qwen4ExpGatedResidual` as block-typed `[N, K]` GEMM operands, not as
// expanded bf16. It is what makes the op-level Q8_0 gate in
// `test_qwen4_exp_hc_device.cpp` a statement about this model rather than about
// an isolated op, and it is the assertion that a "dequantize the mix weights at
// load" workaround would fail.
//
// `hc_*_up` is F32 in the fixture BY NECESSITY, not by choice: its fastest dim
// is the low-rank, 8 here, and ggml forbids a quantized tensor whose fastest dim
// is not a whole 32-element block. The released config's low-rank is 320 and has
// no such problem. `hc_*_norm` is F32 BY POLICY — it is an elementwise
// multiplicand (llama.cpp `src/llama-arch.cpp:758,762` declares it
// `GGML_OP_MUL`, against `GGML_OP_MUL_MAT` for all six projections at
// `:759,760,761,763,764,765`), and the op refuses a block-typed one by name.
TEST_CASE("qwen4_exp GGUF: the hyper-connection MIX weights keep their blocks") {
  FixtureOpts o;
  o.hc_mix_q8_0 = true;
  TempFile f(BuildFixture(o));
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);

  // THE FILE FIRST. A fixture option that silently wrote F32 anyway would make
  // every assertion below a statement about the default arm.
  CHECK(g.Get("blk.0.hc_attn_down.weight").ggml_type == 8);
  CHECK(g.Get("blk.0.hc_attn_inject.weight").ggml_type == 8);
  CHECK(g.Get("output_hc_down.weight").ggml_type == 8);
  CHECK(g.Get("blk.0.hc_attn_up.weight").ggml_type == 0);
  CHECK(g.Get("blk.0.hc_attn_norm.weight").ggml_type == 0);

  vllm::GgufLoadPolicy pol = vllm::GgufLoadPolicy::FromEnv(vllm::platforms::CurrentPlatform().device_type());
  pol.keep_quant = true;
  const vllm::Qwen4ExpWeights w =
      vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kCPU, &pol);

  for (int64_t l = 0; l < kLayers; ++l) {
    CAPTURE(l);
    const auto& lw = w.layers[static_cast<size_t>(l)];
    for (const auto* hc : {&lw.attn_hc, &lw.mlp_hc}) {
      CHECK(hc->down.dtype == vt::DType::kQ8_0);
      CHECK(ShapeOf(hc->down) == std::vector<int64_t>{kHcLowrank, kStream});
      // `nk` is what routes an operand to `vt::MatmulBT`, which is where the
      // block dtype is dispatched to the keep-quant GEMM.
      CHECK(hc->down.nk);
      REQUIRE(hc->has_inject);
      CHECK(hc->inject.dtype == vt::DType::kQ8_0);
      CHECK(ShapeOf(hc->inject) == std::vector<int64_t>{kHcCount, kStream});
      CHECK(hc->inject.nk);
      // The two operands that are NOT matmul operands, or cannot be encoded.
      CHECK_FALSE(vt::IsBlockQuant(hc->up.dtype));
      CHECK_FALSE(vt::IsBlockQuant(hc->hc_norm.dtype));
    }
  }
  CHECK(w.mixer.down.dtype == vt::DType::kQ8_0);
  CHECK_FALSE(w.mixer.has_inject);  // the `use_combine=False` model-level mixer
  CHECK_FALSE(vt::IsBlockQuant(w.mixer.up.dtype));
  CHECK_FALSE(vt::IsBlockQuant(w.mixer.hc_norm.dtype));
}

// --- (6) the RESOLVED device reaches the production hook ----------------------
//
// ENG-GGUF-RESIDENCY-RESOLVED-DEVICE. The case above proves the loader honours
// the device it is HANDED. This one proves the registry hands it the right one.
//
// The two are different claims, and the tree carried the second one broken.
// `qwen4_exp_registry.cpp` filled that argument from
// `vllm::platforms::CurrentPlatform().device_type()` — the accelerator PROBE,
// which answers `kCUDA` on any process where `cuda.cpp`'s `Registrar` saw a
// usable GPU. The ENGINE resolves the device separately:
// `LoadedEngine::ResolveExplicitDeviceType` returns `kCPU` for an explicit
// `--device cpu` "even on a CUDA-capable build/process". So on a CUDA box
// `--device cpu` selected the CPU queue and got the CUDA residency policy, and
// on THIS architecture that means the refusal a few hundred lines above — whose
// remedy text reads "Load this model with `--device cpu`", the thing the user
// just did.
//
// It was invisible because every run that exercised this path was a CPU-only
// build, where the probe also answers `kCPU`. It becomes live the moment CUDA
// is enabled in the same build.
//
// Reached through `ModelRegistry::Load`, which is the production hook: the
// engine's own sequence is `ModelSource::FromGguf(gguf,
// ResolveModelDeviceType(...))` -> `ModelRegistry::Load(config, gguf_source)`.
// The device now travels ON the source, so a CPU-only host can drive both arms.
TEST_CASE("qwen4_exp GGUF: the registry hook routes on the ENGINE's resolved "
          "device, not the platform probe") {
  TempFile f(BuildFixture());
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());

  SUBCASE("a NON-GATHERING resolved device refuses THROUGH THE HOOK") {
    // Fails on the pre-fix tree: the hook discarded the resolved device and
    // asked the probe, which on this CPU-only build answers `kCPU`, so the
    // load succeeded and nothing refused.
    //
    // METAL, not CUDA. This subcase named `kCUDA` until #2396 landed
    // `OpId::kEmbeddingQuant` and gave CUDA a real gather arm, at which point
    // "CUDA refuses" became a build-dependent fact and this assertion became
    // wrong on exactly the build the flip enables — and invisible here, because
    // a CPU-only CI leaves `OpRegistered(kEmbeddingQuant, kCUDA)` false. Metal
    // registers no gather in any build, so it states what this case actually
    // owns: the RESOLVED DEVICE reaches the loader. The CUDA leg is asked of
    // the op table below instead.
    std::string msg;
    try {
      (void)LoadThroughRegistry(g, vt::DeviceType::kMETAL);
    } catch (const std::exception& e) {
      msg = e.what();
    }
    CAPTURE(msg);
    CHECK_FALSE(msg.empty());
    CHECK(msg.find("per_layer_token_embd.weight") != std::string::npos);
    CHECK(msg.find("metal") != std::string::npos);
    CHECK(msg.find("gather") != std::string::npos);
  }

  SUBCASE("the CUDA leg follows the OP TABLE, through the hook") {
    // The same contract `LoadQwen4ExpFromGguf`'s own suite states one level
    // down, asserted where the ENGINE enters: whether a CUDA-resolved load
    // refuses is decided by whether this build linked the CUDA registrar.
    const bool gathers =
        vt::OpRegistered(vt::OpId::kEmbeddingQuant, vt::DeviceType::kCUDA);
    CAPTURE(gathers);
    if (gathers) {
      CHECK_NOTHROW((void)LoadThroughRegistry(g, vt::DeviceType::kCUDA));
    } else {
      CHECK_THROWS_AS((void)LoadThroughRegistry(g, vt::DeviceType::kCUDA),
                      std::exception);
    }
  }

  SUBCASE("a CPU-resolved load LOADS — this is `--device cpu` on a CUDA box") {
    // The case the bug made unreachable. On a CUDA-capable process the probe
    // answered `kCUDA` here and the user's explicit `--device cpu` was refused
    // by a message telling them to pass `--device cpu`.
    std::unique_ptr<vllm::LoadedModel> m;
    CHECK_NOTHROW(m = LoadThroughRegistry(g, vt::DeviceType::kCPU));
    CHECK(m != nullptr);
  }

  SUBCASE("every device with no gather arm in ANY build refuses via the hook") {
    // `kCUDA` is deliberately absent: #2396 made it build-dependent, and the
    // subcase above asks the op table about it.
    for (vt::DeviceType d : {vt::DeviceType::kMETAL, vt::DeviceType::kVULKAN,
                             vt::DeviceType::kROCM}) {
      CAPTURE(std::string(vt::DeviceTypeName(d)));
      CHECK_THROWS_AS((void)LoadThroughRegistry(g, d), std::exception);
    }
  }
}

// --- (7) the PRODUCTION ENTRY POINT carries the resolved device --------------
//
// ENG-GGUF-RESIDENCY-RESOLVED-DEVICE F1. Case (6) enters through
// `ModelRegistry::Load`, which IS a production hook, but it builds the
// `ModelSource` itself. Nothing therefore exercised
// `LoadedEngine::FromModelDir`'s OWN `ModelSource::FromGguf(gguf,
// gguf_device)`, and the fresh review measured the hole: replacing that second
// argument with a wrong constant left 26,509 assertions across eight suites
// green, this row's declared gate included.
//
// So this case enters where a user enters. `FromModelDir` on an explicit
// `--device cpu` must reach the loader with `kCPU`, and on this architecture
// that is observable WITHOUT a GPU: any non-CPU device trips the PLE gather
// refusal before a single tensor is read, so a wrong constant at the call site
// turns a load that must succeed into a refusal that names `gather`.
TEST_CASE("qwen4_exp GGUF: FromModelDir carries the RESOLVED device to the load") {
  // WITH the tokenizer. Without it `FromModelDir` dies at
  // `tokenizer: GGUF missing kv "tokenizer.ggml.model"` — which is BEFORE
  // `ModelRegistry::Load` — and every assertion below passes for a load that
  // never reached the code under test. The first draft of this case did
  // exactly that and survived the mutation it exists to catch.
  FixtureOpts opts;
  opts.with_tokenizer = true;
  TempFile f(BuildFixture(opts));
  vllm::entrypoints::EngineParams params;
  params.device = vllm::Device::kCPU;

  std::string msg;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(f.path(), params);
  } catch (const std::exception& e) {
    msg = e.what();
  }
  CAPTURE(msg);

  // The assertion is NARROW on purpose. This fixture is a weights fixture, not
  // a serving fixture, so `FromModelDir` may still refuse it further down for
  // reasons that have nothing to do with this row (a KV/engine field this
  // synthetic file does not carry). What must NEVER appear on an explicit
  // `--device cpu` is the device-gated PLE refusal, because reaching that means
  // the entry point handed the loader a device the engine did not resolve.
  //
  // Asserting "no throw at all" would couple this row to every unrelated
  // serving precondition and would go red for reasons it does not own. Both
  // halves of the refusal are checked, so a message that merely mentions the
  // tensor cannot pass for the device gate.
  const bool refused_by_device_gate =
      msg.find("per_layer_token_embd.weight") != std::string::npos &&
      msg.find("gather") != std::string::npos;
  CHECK_FALSE(refused_by_device_gate);

  // And the refusal is REACHABLE from this same entry point, so the check above
  // is a real discrimination rather than an assertion about an error that can
  // never occur here. `kNamedPlatform` is "cuda", and what that request does is
  // BUILD-DEPENDENT in two independent ways, so this asks about each rather
  // than fixing a verdict:
  //
  //   * no CUDA platform registered (a CPU-only build) -> `--device cuda` is
  //     refused BY NAME by `ResolveExplicitDeviceType`, which is the message
  //     that proves the explicit-device path is live at all;
  //   * CUDA registered and `kEmbeddingQuant` NOT registered -> the PLE gather
  //     refusal, naming the tensor;
  //   * CUDA registered WITH the gather (#2396) -> no gather refusal is
  //     legitimate, and this case must not demand one. It said the request
  //     "must FAIL" until #2396 landed; that was a hardcoded verdict about
  //     someone else's capability and it would have red on a CUDA lane alone.
  vllm::entrypoints::EngineParams cuda_params;
  cuda_params.device = vllm::Device::kNamedPlatform;
  std::string cuda_msg;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(f.path(), cuda_params);
  } catch (const std::exception& e) {
    cuda_msg = e.what();
  }
  CAPTURE(cuda_msg);
  const bool cuda_registered =
      vllm::platforms::FindPlatformByName("cuda") != nullptr;
  const bool cuda_gathers =
      vt::OpRegistered(vt::OpId::kEmbeddingQuant, vt::DeviceType::kCUDA);
  CAPTURE(cuda_registered);
  CAPTURE(cuda_gathers);
  const bool cuda_gather_refusal =
      cuda_msg.find("per_layer_token_embd.weight") != std::string::npos &&
      cuda_msg.find("gather") != std::string::npos;
  if (!cuda_registered) {
    // The only arm this CPU-only build can reach, and it must be REACHED —
    // otherwise the `kCPU` assertion above is compared against nothing.
    CHECK(cuda_msg.find("no CUDA platform is available") != std::string::npos);
    CHECK(cuda_msg != msg);
  } else if (cuda_gathers) {
    // A device that gathers must never be refused FOR NOT GATHERING.
    CHECK_FALSE(cuda_gather_refusal);
  } else {
    CHECK(cuda_gather_refusal);
  }
}

// --- (5) the MTP tail and the converter's fused projections ------------------

TEST_CASE(
    "qwen4_exp GGUF: the MTP block is read by its declared kind, not the "
    "interval") {
  // The APEX container's shape in miniature: `block_count` counts the MTP
  // block, `nextn_predict_layers` says how long the tail is, and the tail is
  // FULL attention at a block where `(il + 1) % full_attention_interval != 0`.
  // The interval rule alone refuses it on `attention.compress_ratios`, which
  // is the verbatim refusal this case reproduces.
  FixtureOpts o;
  o.mtp_layers = 1;
  TempFile f(BuildFixture(o));
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());

  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);
  // The MTP block is NOT an ordinary layer.
  CHECK(cfg.num_hidden_layers == kLayers);
  REQUIRE(cfg.layer_types.size() == static_cast<size_t>(kLayers));
  for (int64_t l = 0; l < kLayers; ++l) {
    CAPTURE(l);
    CHECK((cfg.layer_types[static_cast<size_t>(l)] == "full_attention") ==
          !IsLinear(l));
  }
  const vllm::Qwen4ExpParams p = vllm::ParseQwen4ExpParams(cfg);
  CHECK(p.num_hidden_layers == kLayers);
  CHECK(p.mtp_num_hidden_layers == 1);
  REQUIRE(p.layer_types.size() == static_cast<size_t>(kLayers));
  CHECK(p.layer_types.back() == vllm::Qwen4ExpLayerKind::kQwenSparseAttention);
}

TEST_CASE(
    "qwen4_exp GGUF: the MTP block is counted from the file and not built") {
  FixtureOpts o;
  o.mtp_layers = 1;
  TempFile f(BuildFixture(o));
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);
  const vllm::Qwen4ExpWeights w =
      vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kCPU);

  REQUIRE(w.layers.size() == static_cast<size_t>(kLayers));
  // Counted from the FILE, not trusted from the subtraction: the fixture writes
  // six `nextn.*` tensors on the MTP block, and a loader that merely looped
  // `kLayers` times would report the same `layers.size()` without ever
  // noticing them.
  CHECK(w.mtp_block_tensors_dropped == 6);
  CHECK(w.enumerated_tensors + w.mtp_block_tensors_dropped ==
        static_cast<int64_t>(FileNames(g).size()));
}

TEST_CASE(
    "qwen4_exp GGUF: FUSED attn_qkv_gate and ssm_beta_alpha split by row") {
  FixtureOpts o;
  o.fused_gdn = true;
  TempFile f(BuildFixture(o));
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);

  SUBCASE("expanded: each projection gets its own half of the fused rows") {
    vllm::GgufLoadPolicy pol;  // all-expand
    const vllm::Qwen4ExpWeights w =
        vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kCPU, &pol);
    const auto& gdn = w.layers[0].gdn;
    CHECK(ShapeOf(gdn.in_proj_qkv) == std::vector<int64_t>{kConvDim, kH});
    CHECK(ShapeOf(gdn.in_proj_z) == std::vector<int64_t>{kValueDim, kH});
    CHECK(ShapeOf(gdn.in_proj_b) == std::vector<int64_t>{kNumVHeads, kH});
    CHECK(ShapeOf(gdn.in_proj_a) == std::vector<int64_t>{kNumVHeads, kH});
    // A shape check cannot tell [qkv; gate] from [gate; qkv], nor beta from
    // alpha. The first row of each split names the half it came from.
    CHECK(Bf16At(gdn.in_proj_qkv, 0) ==
          doctest::Approx(Rounded(Q8_0Value(kH, 0, 0))));
    CHECK(Bf16At(gdn.in_proj_z, 0) ==
          doctest::Approx(Rounded(Q8_0Value(kH, kConvDim, 0))));
    CHECK(Bf16At(gdn.in_proj_b, 0) ==
          doctest::Approx(Rounded(Q8_0Value(kH, 0, 0))));
    CHECK(Bf16At(gdn.in_proj_a, 0) ==
          doctest::Approx(Rounded(Q8_0Value(kH, kNumVHeads, 0))));
  }

  SUBCASE("keep-quant: the split is a byte range, not a re-encoding") {
    vllm::GgufLoadPolicy pol = vllm::GgufLoadPolicy::FromEnv(
        vllm::platforms::CurrentPlatform().device_type());
    pol.keep_quant = true;
    pol.quant_repack = false;
    const vllm::Qwen4ExpWeights w =
        vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kCPU, &pol);
    const auto& gdn = w.layers[0].gdn;
    CHECK(gdn.in_proj_qkv.dtype == vt::DType::kQ8_0);
    CHECK(gdn.in_proj_z.dtype == vt::DType::kQ8_0);
    CHECK(gdn.in_proj_b.dtype == vt::DType::kQ8_0);
    CHECK(gdn.in_proj_a.dtype == vt::DType::kQ8_0);
    const size_t row_bytes = static_cast<size_t>(kH / 32) * 34;  // Q8_0
    const auto& qkvz = g.Get("blk.0.attn_qkv_gate.weight");
    CHECK(std::memcmp(gdn.in_proj_qkv.bytes.data(), qkvz.data,
                      static_cast<size_t>(kConvDim) * row_bytes) == 0);
    CHECK(std::memcmp(gdn.in_proj_z.bytes.data(),
                      qkvz.data + static_cast<size_t>(kConvDim) * row_bytes,
                      static_cast<size_t>(kValueDim) * row_bytes) == 0);
    const auto& ba = g.Get("blk.0.ssm_beta_alpha.weight");
    CHECK(std::memcmp(gdn.in_proj_b.bytes.data(), ba.data,
                      static_cast<size_t>(kNumVHeads) * row_bytes) == 0);
    CHECK(std::memcmp(gdn.in_proj_a.bytes.data(),
                      ba.data + static_cast<size_t>(kNumVHeads) * row_bytes,
                      static_cast<size_t>(kNumVHeads) * row_bytes) == 0);
  }
}

TEST_CASE("qwen4_exp GGUF: FUSED hc_*_down_inject splits into down and inject") {
  FixtureOpts o;
  o.fused_hc = true;
  TempFile f(BuildFixture(o));
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);

  vllm::GgufLoadPolicy pol = vllm::GgufLoadPolicy::FromEnv(
      vllm::platforms::CurrentPlatform().device_type());
  pol.keep_quant = true;
  pol.quant_repack = false;
  const vllm::Qwen4ExpWeights w =
      vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kCPU, &pol);

  const size_t row_bytes = static_cast<size_t>(kStream / 32) * 34;  // Q8_0
  for (int64_t l = 0; l < kLayers; ++l) {
    CAPTURE(l);
    for (const char* side : {"attn", "ffn"}) {
      const std::string nm =
          "blk." + std::to_string(l) + ".hc_" + side + "_down_inject.weight";
      const auto& src = g.Get(nm);
      const auto& hc = std::string(side) == "attn" ? w.layers[l].attn_hc
                                                  : w.layers[l].mlp_hc;
      CHECK(hc.down.dtype == vt::DType::kQ8_0);
      CHECK(hc.inject.dtype == vt::DType::kQ8_0);
      CHECK(std::memcmp(hc.down.bytes.data(), src.data,
                        static_cast<size_t>(kHcLowrank) * row_bytes) == 0);
      CHECK(std::memcmp(hc.inject.bytes.data(),
                        src.data + static_cast<size_t>(kHcLowrank) * row_bytes,
                        static_cast<size_t>(kHcCount) * row_bytes) == 0);
    }
  }
}

TEST_CASE("qwen4_exp GGUF: the n-gram table's own height is the layout height") {
  FixtureOpts o;
  o.extra_table_rows = 128;
  TempFile f(BuildFixture(o));
  const vllm::GgufFile g = vllm::GgufFile::Open(f.path());
  const vllm::HfConfig cfg = vllm::Qwen4ExpHfConfigFromGguf(g);
  const vllm::Qwen4ExpWeights w =
      vllm::LoadQwen4ExpFromGguf(g, cfg, vt::DeviceType::kCPU);

  // The file's leading dimension wins over the rounded head total: the GGUF
  // carries no `make_ngram_vocab_size_divisible_by`, so re-deriving it from
  // HF's default would land short of the shipped tensor.
  CHECK(w.params.ple.padded_vocab_size_stated == kNgramRows + 128);
  CHECK(ShapeOf(w.ngram_table) ==
        std::vector<int64_t>{kNgramRows + 128, kPleRow});
  // And the layout the forward builds must agree with the table it gathers
  // from; a mismatch is exactly the refusal the APEX container hit.
  const vllm::qwen4_exp::NGramTableLayout layout =
      vllm::Qwen4ExpPleLayout(w.params, 0);
  CHECK(layout.padded_vocab_size == kNgramRows + 128);
}
