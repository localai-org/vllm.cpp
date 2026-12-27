// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) W4: the production-reachability
// gate for the Tenstorrent forward arm.
//
// Owning row NEW-CANDIDATE-PORTS, issue ISSUE-LOCAL-01MAK08TZ29YB9WWFA6PJFCCQP.
// Spec: .agents/specs/nemochonk-nano-tt-w4-forward.md.
//
// WHAT THIS GATES. W1-W3 landed the TT pieces behind
// tests/vt/test_tenstorrent_backend.cpp; this wave is the entry. The gate drives
// a tiny SYNTHETIC NemoChonk checkpoint through ModelRegistry::Load,
// ModelRegistry::Prepare and ModelRegistry::Forward on a TENSTORRENT queue and
// greedy-decodes it against the SAME path on a CPU queue - the registered
// factory on both arms, not a hand-constructed op test. The oracle is the tree's
// CPU forward (nemochonk_forward.cpp:534), which is a stronger statement than
// any copied unit test (upstream defines no TT NemoChonk and no unit test that
// reaches the fork's own forward math - the W2 finding).
//
// THE SYNTHETIC CHECKPOINT. Written as a real safetensors file and read through
// the production loader (LoadNemoChonkSafetensors), so the registry path - parse,
// load, prepare, forward - is the thing under test. The tiny dims deviate from
// test_nemochonk_forward.cpp's TinyConfig where a TT op refuses smaller shapes
// by name, and each deviation is named at the field:
//   * gdp.qk_head_dim / v_head_dim 32 (kGdpDeltaRule refuses non-32-multiple
//     head dims; the W2 unit gate runs the same tile multiples).
//   * moe.num_experts 16 / num_experts_per_tok 2 (the kSigmoidBiasTopK device
//     selection selects a round_up(k, 16) bucket, so E >= 16; top-2 makes the
//     renormalize-x-routed_scale post-processing non-trivial).
//   * moe.expert_hidden_dim 64 / expert_latent_dim 32 (the MXFP4 loader path
//     needs in_dim % 32 == 0; the published checkpoint's expert dims are
//     multiples of 32, so this is the pinned shape class, not a new one).
// Everything else mirrors TinyConfig, and the mirrored constants are checked
// against the pinned fixture (tests/fixtures/nemochonk/params.json) so fixture
// drift fails this gate.
//
// A case SKIPS (not fails) when the box has no Tenstorrent card - the same
// contract as test_tenstorrent_backend.cpp and the test_qwen4_exp_tt_w* gates.
#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <unistd.h>

#include <nlohmann/json.hpp>

#include "nemochonk_tiny_ckpt.h"  // the shared tiny synthetic builder
#include "vllm/model_executor/model_loader/safetensors_reader.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/model_executor/models/nemochonk_tt_forward.h"  // the TT arm (case 3)
#include "vllm/model_executor/models/nemochonk_weights.h"
#include "vllm/model_executor/models/qwen3_5.h"  // ForwardLogits (the step carrier)
#include "vllm/transformers_utils/hf_config.h"
#include "vt/backend.h"
#include "vt/device.h"
#include "vt/dtype.h"  // F32ToBF16 (the BF16 byte emitters)

namespace nemochonk_tt_w4 {

using namespace nemochonk_test;  // the tiny synthetic builder
using vt::Device;
using vt::DeviceType;
using vt::Queue;

constexpr DeviceType kTT = DeviceType::kTENSTORRENT;

bool TenstorrentPresent() { return vt::TryGetBackend(kTT) != nullptr; }

// The constants the tiny config mirrors from the pinned file. A fixture edit
// that moves one of them must fail here, not silently desynchronize the two
// configs (the pinned values: clamp scale params.json:103, routed_scale and the
// router flags in the moe block, norm_eps params.json:9, the GDP decay
// activation and its null lower_bound params.json:113-114).
void CheckMirrorsPinned(const nlohmann::json& pinned) {
  CHECK(pinned["squared_relu_tanh_clamp_scale"] == 16.0);
  CHECK(pinned["norm_eps"] == 1e-5);
  CHECK(pinned["moe"]["routed_scale"] == 3.16);
  CHECK(pinned["moe"]["use_load_balancing_bias"] == true);
  CHECK(pinned["moe"]["renorm_strategy"] == "NORMALIZED_SIGMOID");
  CHECK(pinned["moe"]["router_bias_space"] == "score");
  CHECK(pinned["gdp"]["decay"]["activation"] == "softplus");
  CHECK(pinned["gdp"]["decay"]["lower_bound"] == nullptr);
  const vllm::NemoChonkConfig tiny = TinyConfig("MEM-");  // M + E, then M + -
  CHECK(tiny.squared_relu_tanh_clamp_scale ==
        pinned["squared_relu_tanh_clamp_scale"].get<double>());
  CHECK(tiny.norm_eps == pinned["norm_eps"].get<double>());
  CHECK(tiny.moe.routed_scale == pinned["moe"]["routed_scale"].get<double>());
  CHECK(tiny.moe.router_bias_space ==
        pinned["moe"]["router_bias_space"].get<std::string>());
  CHECK(tiny.gdp.decay_activation ==
        pinned["gdp"]["decay"]["activation"].get<std::string>());
  CHECK(tiny.gdp.decay_lower_bound == std::nullopt);
}


struct Fixture {
  vllm::NemoChonkConfig config;
  vllm::HfConfig hf;
  std::unique_ptr<StTempFile> st;
  std::shared_ptr<std::vector<vllm::SafetensorsFile>> shards;

  explicit Fixture(const std::string& pattern)
      : config(TinyConfig(pattern)), hf(vllm::NemoChonkHfConfig(config)) {
    st = std::make_unique<StTempFile>(BuildSt(TinyCheckpoint(config)));
    shards = std::make_shared<std::vector<vllm::SafetensorsFile>>();
    shards->push_back(vllm::SafetensorsFile::Open(st->path()));
  }

  // The eager (CPU-policy) load: no keepalive, no deferral.
  std::unique_ptr<vllm::LoadedModel> Load() const {
    return vllm::ModelRegistry::Load(hf, vllm::ModelSource::FromSafetensors(*shards));
  }

  // The W6 deferred load: OWNED shards plus a TT load queue is the registry's
  // deferral contract, so the returned model's routed experts live in the
  // shard mmap and its forward streams them per layer. `load_queue` is a
  // device-type carrier for the load decision; Prepare still runs on the
  // real backend queue.
  std::unique_ptr<vllm::LoadedModel> LoadDeferredOn(vt::Queue* load_queue) const {
    return vllm::ModelRegistry::Load(hf,
                                     vllm::ModelSource::FromSafetensorsOwned(shards, load_queue));
  }
};

// ─── the registry-driven step and the greedy decode ─────────────────────────

Queue CpuQ() { return Queue{Device{DeviceType::kCPU, 0}, nullptr}; }

// One step through the registered factory on `queue`. The W1 forward is the
// host/device PREFILL of one sequence with no caches: the guard at
// nemochonk_registry.cpp:91 refuses cache-driven calls on both arms, so every
// step recomputes the grown prefix from scratch on both arms identically.
vllm::ForwardLogits Step(vllm::LoadedModel& model, const vllm::HfConfig& hf,
                         Queue& queue, const std::vector<int32_t>& tokens) {
  vllm::v1::CommonAttentionMetadata attn_meta{};
  vllm::v1::GDNAttentionMetadata gdn_meta{};
  std::vector<vllm::PagedKvCache> no_kv;
  std::vector<vllm::GdnStateCache> no_gdn;
  std::vector<int32_t> positions(tokens.size());
  for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<int32_t>(i);
  const std::vector<int32_t> no_indices;
  const vllm::ModelForwardInput in{tokens,      positions, attn_meta, gdn_meta,
                                   no_kv,       no_gdn,    hf,        queue,
                                   no_indices};
  return vllm::ModelRegistry::Forward(model, in);
}

int32_t Argmax(const std::vector<float>& row) {
  int32_t best = 0;
  for (size_t i = 1; i < row.size(); ++i) {
    if (row[i] > row[static_cast<size_t>(best)]) best = static_cast<int32_t>(i);
  }
  return best;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float worst = 0.0f;
  if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]));
  }
  return worst;
}

struct DecodeTrace {
  std::vector<int32_t> tokens;               // the generated ids, one per step
  std::vector<std::vector<float>> last_rows;  // the last-row logits, one per step
  std::vector<float> gaps;                    // the top-2 argmax gap, one per step
};

// N-step greedy decode: both arms are fed the identical grown prefix each step
// (the spec's case-1 driver shape).
DecodeTrace GreedyDecode(vllm::LoadedModel& model, const vllm::HfConfig& hf,
                         Queue& queue, const std::vector<int32_t>& prompt,
                         int steps) {
  DecodeTrace trace;
  std::vector<int32_t> prefix = prompt;
  for (int s = 0; s < steps; ++s) {
    const vllm::ForwardLogits out = Step(model, hf, queue, prefix);
    REQUIRE(out.host.size() == static_cast<size_t>(prefix.size() * out.vocab));
    std::vector<float> row(out.host.end() - static_cast<long>(out.vocab),
                           out.host.end());
    const int32_t id = Argmax(row);
    float best = 0.0f, second = 0.0f;
    for (float v : row) {
      if (v > best) {
        second = best;
        best = v;
      } else if (v > second) {
        second = v;
      }
    }
    trace.tokens.push_back(id);
    trace.last_rows.push_back(std::move(row));
    trace.gaps.push_back(best - second);
    prefix.push_back(id);
  }
  return trace;
}

// Hand-built host weights for a `*` pattern (case 3): since the W7 CPU lift
// the CPU row DECODES the pattern, so the builder fills the DSA store too (the
// indexer + sparse MQA tensors per the tiny config's dims) alongside the GDP
// blocks. The TT refusal is asserted at the FORWARD on the same weights.
vllm::NemoChonkHostWeights DsaPatternWeights(const vllm::NemoChonkConfig& c) {
  vllm::NemoChonkHostWeights w;
  w.dtype = vllm::NemoChonkDType::kF32;
  const int64_t hidden = c.dim;
  const int64_t vocab = c.vocab_size;
  const int64_t streams = c.residual.num_residuals;
  const int64_t heads = c.gdp.n_v_heads;
  const int64_t qk = c.gdp.qk_head_dim;
  const int64_t vd = c.gdp.v_head_dim;
  const int64_t hh = c.gdp.num_householder;
  const int64_t kernel = c.gdp.conv_kernel_size;
  const int64_t q_width = c.gdp.n_qk_heads * qk;
  const int64_t k_width = c.gdp.n_qk_heads * hh * qk;
  const int64_t v_width = heads * hh * vd;
  const int64_t gate_width = heads * vd;

  uint32_t seed = 7000;
  auto fill = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = Synth(seed, 0.5f);
    ++seed;
    return v;
  };
  w.embed = fill(static_cast<size_t>(vocab * hidden));
  w.output = fill(static_cast<size_t>(vocab * hidden));
  w.final_norm = fill(static_cast<size_t>(hidden));
  w.readout.read_logit = fill(static_cast<size_t>(streams));
  w.blocks.resize(static_cast<size_t>(c.schedule.num_blocks));
  for (int64_t b = 0; b < c.schedule.num_blocks; ++b) {
    vllm::NemoChonkBlockWeights& bw = w.blocks[static_cast<size_t>(b)];
    bw.attn_norm = fill(static_cast<size_t>(hidden));
    bw.attn_conn.read_logit = fill(static_cast<size_t>(streams));
    bw.attn_conn.write_logit = fill(static_cast<size_t>(streams));
    bw.attn_conn.retention_logit = fill(static_cast<size_t>(streams));
    if (c.schedule.mixer_types[static_cast<size_t>(b)] != "linear_attention") {
      // The DSA store (the W7 shapes): indexer dsa.n_heads x dsa.head_dim;
      // MQA n_heads x head_dim with ONE shared KV head.
      const int64_t ih = c.dsa.n_heads;
      const int64_t id = c.dsa.head_dim;
      const int64_t mqa_q = c.n_heads * c.head_dim;
      bw.dsa.q_input_norm = fill(static_cast<size_t>(hidden));
      bw.dsa.q_input_norm_bias = fill(static_cast<size_t>(hidden));
      bw.dsa.k_norm = fill(static_cast<size_t>(id));
      bw.dsa.k_norm_bias = fill(static_cast<size_t>(id));
      bw.dsa.wq_b = fill(static_cast<size_t>(ih * id * hidden));
      bw.dsa.index_wk = fill(static_cast<size_t>(id * hidden));
      bw.dsa.weights_proj = fill(static_cast<size_t>(ih * hidden));
      bw.dsa.wq = fill(static_cast<size_t>(mqa_q * hidden));
      bw.dsa.wk = fill(static_cast<size_t>(c.head_dim * hidden));
      bw.dsa.wv = fill(static_cast<size_t>(c.head_dim * hidden));
      bw.dsa.wo = fill(static_cast<size_t>(hidden * mqa_q));
      continue;
    }
    bw.gdp.wq = fill(static_cast<size_t>(q_width * hidden));
    bw.gdp.wk = fill(static_cast<size_t>(k_width * hidden));
    bw.gdp.wv = fill(static_cast<size_t>(v_width * hidden));
    bw.gdp.wo_gate = fill(static_cast<size_t>(gate_width * hidden));
    bw.gdp.wo = fill(static_cast<size_t>(hidden * gate_width));
    bw.gdp.q_conv = fill(static_cast<size_t>(q_width * kernel));
    bw.gdp.k_conv = fill(static_cast<size_t>(k_width * kernel));
    bw.gdp.v_conv = fill(static_cast<size_t>(v_width * kernel));
    bw.gdp.w_decay = fill(static_cast<size_t>(heads * hidden));
    bw.gdp.w_beta = fill(static_cast<size_t>(heads * hh * hidden));
    bw.gdp.a_log = fill(static_cast<size_t>(heads));
    bw.gdp.dt_bias = fill(static_cast<size_t>(heads));
    bw.gdp.o_norm = fill(static_cast<size_t>(gate_width));
  }
  w.materialized = true;
  return w;
}

// ─── the gates ───────────────────────────────────────────────────────────────

// Case 1 (the reachability gate): the registered factory serves the tiny
// synthetic checkpoint on a TENSTORRENT queue and greedy-decodes to the same
// tokens as the CPU queue. Red-first note: before the W4 dispatch landed, this
// case failed on the registry's own by-name refusal of the missing TT arm.
TEST_CASE("nemochonk tt W4: ModelRegistry::Forward on a TENSTORRENT queue greedy-decodes a tiny synthetic NemoChonk config to the same tokens as the CPU queue") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CheckMirrorsPinned(PinnedParams());

  Fixture fx("MEM-");  // 4 sublayers, 2 blocks: M + E (MoE), then M + - (dense;
  //                      `-` is itself the dense-FFN symbol, not a separator)
  std::unique_ptr<vllm::LoadedModel> cpu_model = fx.Load();
  // The W6 deferred arm: the TT model loads with OWNED shards on a TT load
  // queue, so its routed experts live in the shard mmap and every forward
  // streams the MoE block's experts in and out (the reader's keepalive
  // contract). The CPU model stays eager - the byte-parity below is exactly
  // the deferred-plumbing regression detector: a wrong per-layer
  // materialization moves these tokens, and the tolerance checks in case 2
  // move with it.
  Queue tt_load_q{Device{kTT, 0}, nullptr};
  std::unique_ptr<vllm::LoadedModel> tt_model = fx.LoadDeferredOn(&tt_load_q);
  REQUIRE(cpu_model != nullptr);
  REQUIRE(tt_model != nullptr);
  Queue cpu_q = CpuQ();
  vllm::ModelRegistry::Prepare(*cpu_model, fx.hf, cpu_q);
  Queue tt_q = vt::GetBackend(kTT).CreateQueue();
  vllm::ModelRegistry::Prepare(*tt_model, fx.hf, tt_q);

  const std::vector<int32_t> prompt{3, 1, 4, 1, 5};
  const int steps = 3;
  const DecodeTrace cpu = GreedyDecode(*cpu_model, fx.hf, cpu_q, prompt, steps);
  DecodeTrace tt;
  try {
    tt = GreedyDecode(*tt_model, fx.hf, tt_q, prompt, steps);
  } catch (const std::exception& e) {
    const std::string refused = e.what();
    FAIL("the TT registry forward refused: ", refused);
  }
  for (int s = 0; s < steps; ++s) {
    MESSAGE("step ", s, ": cpu token ", cpu.tokens[static_cast<size_t>(s)],
            " tt token ", tt.tokens[static_cast<size_t>(s)],
            " cpu argmax gap ", cpu.gaps[static_cast<size_t>(s)],
            " tt argmax gap ", tt.gaps[static_cast<size_t>(s)]);
    CHECK(tt.tokens[static_cast<size_t>(s)] == cpu.tokens[static_cast<size_t>(s)]);
  }
}

// Case 2: the same comparison on the logits rows - the per-step last-row band.
// Loose first (0.01, the W3 composition envelope), tightened to 0.001: the
// measured worst is 5.7e-4 across every recorded run (the tiny-shape device
// path is bit-deterministic run to run, so 1.7x is a stable margin), and the
// mutation set moves above it at EVERY step (mutation/): the relu swap
// 1.2e-2..5.8e-2 with a token flip, the conv swap 1.4e-3..5.3e-3.
TEST_CASE("nemochonk tt W4: the CPU-vs-TT per-step last-row logits stay inside the recorded bands") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Fixture fx("MEM-");
  std::unique_ptr<vllm::LoadedModel> cpu_model = fx.Load();
  // The W6 deferred arm (case 1's contract): the TT model streams its experts
  // per layer during every forward step, so this band is asserted across a
  // materialize/free cycle per step, not over resident weights.
  Queue tt_load_q{Device{kTT, 0}, nullptr};
  std::unique_ptr<vllm::LoadedModel> tt_model = fx.LoadDeferredOn(&tt_load_q);
  REQUIRE(cpu_model != nullptr);
  REQUIRE(tt_model != nullptr);
  Queue cpu_q = CpuQ();
  vllm::ModelRegistry::Prepare(*cpu_model, fx.hf, cpu_q);
  Queue tt_q = vt::GetBackend(kTT).CreateQueue();
  vllm::ModelRegistry::Prepare(*tt_model, fx.hf, tt_q);

  const std::vector<int32_t> prompt{3, 1, 4, 1, 5};
  const int steps = 3;
  const DecodeTrace cpu = GreedyDecode(*cpu_model, fx.hf, cpu_q, prompt, steps);
  const DecodeTrace tt = GreedyDecode(*tt_model, fx.hf, tt_q, prompt, steps);
  REQUIRE(tt.last_rows.size() == cpu.last_rows.size());
  constexpr float kBand = 0.001f;
  for (int s = 0; s < steps; ++s) {
    const float worst = MaxAbsDiff(cpu.last_rows[static_cast<size_t>(s)],
                                   tt.last_rows[static_cast<size_t>(s)]);
    MESSAGE("step ", s, ": last-row max_abs=", worst, " band=", kBand);
    CHECK(std::isfinite(worst));
    CHECK(worst <= kBand);
  }
}

// Case 3, the W7 narrowing: the CPU row DECODES a `*` pattern (its DSA
// weights ride the builder), and the TT arm still refuses BY NAME - DSA
// named, the sublayer index named, the message contract unchanged from W4.
// The arms no longer share the refusal text because the CPU arm no longer
// refuses.
TEST_CASE("nemochonk tt W7: a * pattern decodes on the CPU arm and refuses BY "
          "NAME on the TT arm") {
  // The refusal narrowing (the W7 stage-1 CPU lift, issue
  // ISSUE-LOCAL-01MAV792681SC19NE742PQRC1T): the CPU row SERVES a DSA sublayer
  // (its DSA weights are in the builder below), so the arms no longer agree on
  // the refusal. The TT arm keeps the by-name refusal - the same message
  // contract, now naming its own stage - until the stage-2 device gates run;
  // the CPU decode here is the oracle those gates will token-match.
  const vllm::NemoChonkConfig config = TinyConfig("M*");  // block 1 is DSA
  // (`-` is the dense-FFN symbol, so the DSA pattern is literally "M*").
  const vllm::NemoChonkHostWeights w = DsaPatternWeights(config);
  const std::vector<int32_t> ids{3, 1, 4};
  std::string cpu_error;
  std::vector<float> cpu_logits;
  try {
    cpu_logits = vllm::NemoChonkForward(config, w, ids);
  } catch (const std::exception& e) {
    cpu_error = e.what();
  }
  REQUIRE_MESSAGE(cpu_error.empty(), "the CPU arm refused a DSA sublayer after the W7 lift: "
                                         << cpu_error);
  REQUIRE(cpu_logits.size() == ids.size() * static_cast<size_t>(config.vocab_size));
  for (float v : cpu_logits) CHECK(std::isfinite(v));
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box (the CPU decode checked)");
    return;
  }
  Queue tt_q = vt::GetBackend(kTT).CreateQueue();
  std::string tt_message;
  try {
    (void)vllm::ForwardNemoChonkTT(config, w, ids, tt_q);
  } catch (const std::exception& e) {
    tt_message = e.what();
  }
  REQUIRE_MESSAGE(!tt_message.empty(), "the TT arm did not refuse the DSA sublayer");
  CHECK(tt_message.find("DSA") != std::string::npos);
  CHECK(tt_message.find("sublayer 1") != std::string::npos);
}

}  // namespace nemochonk_tt_w4
