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
#include <map>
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
#include "vllm/model_executor/models/nemochonk_mtp.h"
#include "vllm/model_executor/models/nemochonk_tt_forward.h"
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

// The logits matrix is [tokens, vocab] row-major; one decode step compares the
// LAST token's row.
std::vector<float> LastRow(const std::vector<float>& logits, int64_t vocab) {
  return std::vector<float>(logits.end() - static_cast<long>(vocab), logits.end());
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

// ─── the W7 stage-2 host rig (the kolibri1 B2Bi census pattern) ─────────────
//
// The stage-2 lane is CPU-FIRST: card 0 is held by another session, and the
// DEVICE gates for the served DSA path are QUEUED for the next card window
// (the W7 spec's stage-2 gate list). What THIS lane can still gate is the
// COMPOSITION: whether the TT forward's own op sequence serves a DSA sublayer
// and lands token-exact against the CPU arm. A host-memory backend registered
// in the kTENSTORRENT slot (the CensusTTQueue pattern) plus FORWARDING op
// providers over the existing vt::OpProvider seam run the production
// `ForwardNemoChonkTT` end-to-end on the host: every op the arm calls is
// intercepted at priority 100 and handed to the REGISTERED CPU reference
// kernel — the same kernel the TT arms' own host-staged stages resolve
// (`tenstorrent_ops.cpp` kDsaTopkSelect/kDsaIndexerLogits). No device kernel
// executes; no parallel forward path exists. The census records which ops
// fired, so the reachability property ("the DSA call site ran") is asserted,
// not inferred from tokens alone.
namespace {

std::map<std::string, int>& HostOpCensus() {
  static std::map<std::string, int> c;
  return c;
}

class HostTTBackend final : public vt::Backend {
 public:
  void* Alloc(size_t bytes) override {
    return std::calloc(1, bytes == 0 ? 1 : bytes);
  }
  void Free(void* p) override { std::free(p); }
  void Memset(vt::Queue&, void* p, int v, size_t n) override {
    std::memset(p, v, n);
  }
  void Copy(vt::Queue&, void* dst, const void* src, size_t n) override {
    std::memcpy(dst, src, n);
  }
  vt::Queue CreateQueue() override {
    return vt::Queue{vt::Device{vt::DeviceType::kTENSTORRENT, 0}, nullptr};
  }
  bool UnifiedMemory() const override { return true; }
  bool DeviceMemoryIsHostAddressable() const override { return true; }
};

HostTTBackend* HostTTBackendPtr() {
  static HostTTBackend backend;
  return &backend;  // NOLINT
}

constexpr const char* kHostProvider = "nemochonk-tt-w7-host";

// One forwarder per op id the arm can call on the W7 patterns: resolve the
// registered CPU reference and call it (the TT host-staged arms' own shape).
template <typename FnT, typename... Args>
void ForwardToCpu(vt::OpId op, const char* tag, Args&&... args) {
  HostOpCensus()[tag] += 1;
  auto cpu_fn = vt::GetTypedOp<FnT>(op, vt::DeviceType::kCPU);
  VT_CHECK(cpu_fn != nullptr,
           std::string("nemochonk tt W7 host provider: no CPU reference for ") +
               tag);
  cpu_fn(static_cast<Args&&>(args)...);
}

void ProvEmbedding(vt::Queue& q, vt::Tensor& out, const vt::Tensor& table,
                   const vt::Tensor& ids) {
  ForwardToCpu<vt::EmbeddingFn>(vt::OpId::kEmbedding, "Embedding", q, out, table, ids);
}
void ProvMatmulBT(vt::Queue& q, vt::Tensor& out, const vt::Tensor& a,
                  const vt::Tensor& b) {
  ForwardToCpu<vt::MatmulFn>(vt::OpId::kMatmulBT, "MatmulBT", q, out, a, b);
}
void ProvRmsNorm(vt::Queue& q, vt::Tensor& out, const vt::Tensor& x,
                 const vt::Tensor& w, const vt::RmsNormArgs& args,
                 vt::Tensor* residual) {
  ForwardToCpu<vt::RmsNormFn>(vt::OpId::kRmsNorm, "RmsNorm", q, out, x, w, args, residual);
}
void ProvLayerNorm(vt::Queue& q, vt::Tensor& out, const vt::Tensor& x,
                   const vt::Tensor* weight, const vt::Tensor* bias,
                   const vt::LayerNormArgs& args) {
  ForwardToCpu<vt::LayerNormFn>(vt::OpId::kLayerNorm, "LayerNorm", q, out, x,
                                weight, bias, args);
}
void ProvCausalConv(vt::Queue& q, vt::Tensor& out, const vt::Tensor& x,
                    const vt::Tensor& w, const vt::Tensor* bias,
                    vt::Tensor& state, const vt::Tensor& query_start_loc,
                    const vt::Tensor& host_state_idx,
                    const vt::CausalConv1dArgs& args) {
  ForwardToCpu<vt::CausalConv1dFwdFn>(vt::OpId::kCausalConv1dFwd, "CausalConv1dFwd",
                                      q, out, x, w, bias, state, query_start_loc,
                                      host_state_idx, args);
}
void ProvGdpDeltaRule(vt::Queue& q, vt::Tensor& out, const vt::Tensor& q_in,
                      const vt::Tensor& k, const vt::Tensor& v,
                      const vt::Tensor& g, const vt::Tensor& beta,
                      vt::Tensor& state, const vt::Tensor& cu_seqlens,
                      const vt::GdnArgs& args) {
  ForwardToCpu<vt::GdpDeltaRuleFn>(vt::OpId::kGdpDeltaRule, "GdpDeltaRule", q, out,
                                   q_in, k, v, g, beta, state, cu_seqlens, args);
}
void ProvDsaIndexerLogits(vt::Queue& q, vt::Tensor& logits,
                          const vt::Tensor& q_states, const vt::Tensor& k,
                          const vt::Tensor& weights,
                          const vt::Tensor& win_start, const vt::Tensor& win_end,
                          const vt::DsaIndexerLogitsArgs& args) {
  ForwardToCpu<vt::DsaIndexerLogitsFn>(vt::OpId::kDsaIndexerLogits, "DsaIndexerLogits",
                                       q, logits, q_states, k, weights, win_start,
                                       win_end, args);
}
void ProvDsaTopkSelect(vt::Queue& q, vt::Tensor& indices, vt::Tensor& counts,
                       const vt::Tensor& logits, const vt::Tensor& win_start,
                       const vt::Tensor& win_end) {
  ForwardToCpu<vt::DsaTopkSelectFn>(vt::OpId::kDsaTopkSelect, "DsaTopkSelect", q,
                                    indices, counts, logits, win_start, win_end);
}
void ProvReshapeAndCache(vt::Queue& q, const vt::Tensor& k, const vt::Tensor& v,
                         vt::Tensor& k_cache, vt::Tensor& v_cache,
                         const vt::Tensor& slot_mapping) {
  ForwardToCpu<vt::ReshapeAndCacheFn>(vt::OpId::kReshapeAndCache, "ReshapeAndCache",
                                      q, k, v, k_cache, v_cache, slot_mapping);
}
void ProvAdd(vt::Queue& q, vt::Tensor& out, const vt::Tensor& a,
             const vt::Tensor& b) {
  ForwardToCpu<vt::AddFn>(vt::OpId::kAdd, "Add", q, out, a, b);
}
void ProvMulScalar(vt::Queue& q, vt::Tensor& out, const vt::Tensor& x,
                   double scalar) {
  ForwardToCpu<vt::MulScalarFn>(vt::OpId::kMulScalar, "MulScalar", q, out, x,
                                scalar);
}
// kClampSquareRelu has no portable CPU kernel to forward to (the CPU tier is
// its SOURCE, nemochonk_tt_forward.cpp's ClampSquareReluTT note), so this
// provider IS the reference formula the TT kernel mirrors: the clamped
// squared ReLU, relu(clamp*tanh(x/clamp))^2 (moe.py:195-199, the same body
// NemoChonkClampedRelu2 carries on the CPU arm).
void ProvClampSquareRelu(vt::Queue& q, vt::Tensor& out, const vt::Tensor& x,
                         float clamp) {
  (void)q;
  HostOpCensus()["ClampSquareRelu"] += 1;
  const float* src = static_cast<const float*>(x.data);
  float* dst = static_cast<float*>(out.data);
  const int64_t n = x.shape[0] * x.shape[1];
  for (int64_t i = 0; i < n; ++i) {
    const float clamped = clamp * std::tanh(src[i] / clamp);
    const float relu = clamped > 0.0f ? clamped : 0.0f;
    dst[i] = relu * relu;
  }
}
void ProvSigmoidBiasTopK(vt::Queue& q, vt::Tensor& weights, vt::Tensor& indices,
                         const vt::Tensor& logits, const vt::Tensor& bias,
                         int top_k) {
  ForwardToCpu<vt::SigmoidBiasTopKFn>(vt::OpId::kSigmoidBiasTopK, "SigmoidBiasTopK",
                                      q, weights, indices, logits, bias, top_k);
}
void ProvQsaGatherAttention(vt::Queue& q, vt::Tensor& out,
                            const vt::Tensor& query, const vt::Tensor& key,
                            const vt::Tensor& value, const vt::Tensor& block_ids,
                            const vt::Tensor& kv_lens,
                            const vt::Qwen4ExpQsaAttnArgs& args) {
  ForwardToCpu<vt::Qwen4ExpQsaGatherAttentionFn>(vt::OpId::kQwen4ExpQsaGatherAttention,
                                                 "QsaGatherAttention", q, out, query,
                                                 key, value, block_ids, kv_lens, args);
}
// The W9 stage-2 consumer: the packed-row sparse SDPA. Forwarded to the
// registered CPU reference like every provider here — the reference decodes
// the packed rows with the in-tree codec and runs the fork consumer's own
// math, the contract the stage-1 device probe validated against decoded
// operands. No device kernel executes under the rig even on a card box (the
// priority-100 provider wins the resolution), which is what makes this lane
// CPU-first.
void ProvDsaSparseSdpa(vt::Queue& q, vt::Tensor& out, const vt::Tensor& q_states,
                       const vt::Tensor& kv_rows, const vt::Tensor& indices,
                       const vt::DsaSparseSdpaArgs& args) {
  ForwardToCpu<vt::DsaSparseSdpaFn>(vt::OpId::kDsaSparseSdpa, "DsaSparseSdpa", q, out,
                                    q_states, kv_rows, indices, args);
}
void ProvDsaSparseSdpaDecode(vt::Queue& q, vt::Tensor& out, const vt::Tensor& q_states,
                             const vt::Tensor& kv_rows, const vt::Tensor& indices,
                             const vt::DsaSparseSdpaArgs& args) {
  // The decode arm's own census tag — the stage-3 red-first detector. The
  // CPU reference is the SAME registered body (the numeric model is one);
  // the decode identity is the op id the composition called.
  ForwardToCpu<vt::DsaSparseSdpaFn>(vt::OpId::kDsaSparseSdpaDecode,
                                    "DsaSparseSdpaDecode", q, out, q_states,
                                    kv_rows, indices, args);
}

// The census snapshot/delta pair: the map is process-global and every earlier
// case in this binary has already incremented it, so a case that must prove a
// NEGATIVE ("this path did NOT route through the paged cache") reads its own
// deltas, not the cumulative counts (a cumulative >= check can only prove a
// positive).
std::map<std::string, int> CensusSnapshot() { return HostOpCensus(); }

int CensusDelta(const std::map<std::string, int>& before, const char* tag) {
  const auto it = before.find(tag);
  const int was = it == before.end() ? 0 : it->second;
  return HostOpCensus()[tag] - was;
}

void RegisterHostOps() {
  static const bool done = [] {
    const auto reg = [&](vt::OpId op, void* fn) {
      vt::RegisterOpProvider(op, vt::DeviceType::kTENSTORRENT,
                             {kHostProvider, 100, nullptr, fn});
    };
    reg(vt::OpId::kEmbedding,
        reinterpret_cast<void*>(static_cast<vt::EmbeddingFn>(&ProvEmbedding)));
    reg(vt::OpId::kMatmulBT,
        reinterpret_cast<void*>(static_cast<vt::MatmulFn>(&ProvMatmulBT)));
    reg(vt::OpId::kRmsNorm,
        reinterpret_cast<void*>(static_cast<vt::RmsNormFn>(&ProvRmsNorm)));
    reg(vt::OpId::kLayerNorm,
        reinterpret_cast<void*>(static_cast<vt::LayerNormFn>(&ProvLayerNorm)));
    reg(vt::OpId::kCausalConv1dFwd,
        reinterpret_cast<void*>(static_cast<vt::CausalConv1dFwdFn>(&ProvCausalConv)));
    reg(vt::OpId::kGdpDeltaRule,
        reinterpret_cast<void*>(static_cast<vt::GdpDeltaRuleFn>(&ProvGdpDeltaRule)));
    reg(vt::OpId::kDsaIndexerLogits,
        reinterpret_cast<void*>(static_cast<vt::DsaIndexerLogitsFn>(
            &ProvDsaIndexerLogits)));
    reg(vt::OpId::kDsaTopkSelect,
        reinterpret_cast<void*>(static_cast<vt::DsaTopkSelectFn>(&ProvDsaTopkSelect)));
    reg(vt::OpId::kReshapeAndCache,
        reinterpret_cast<void*>(static_cast<vt::ReshapeAndCacheFn>(
            &ProvReshapeAndCache)));
    reg(vt::OpId::kAdd,
        reinterpret_cast<void*>(static_cast<vt::AddFn>(&ProvAdd)));
    reg(vt::OpId::kMulScalar,
        reinterpret_cast<void*>(static_cast<vt::MulScalarFn>(&ProvMulScalar)));
    reg(vt::OpId::kClampSquareRelu,
        reinterpret_cast<void*>(static_cast<vt::ClampSquareReluFn>(
            &ProvClampSquareRelu)));
    reg(vt::OpId::kSigmoidBiasTopK,
        reinterpret_cast<void*>(static_cast<vt::SigmoidBiasTopKFn>(
            &ProvSigmoidBiasTopK)));
    reg(vt::OpId::kQwen4ExpQsaGatherAttention,
        reinterpret_cast<void*>(static_cast<vt::Qwen4ExpQsaGatherAttentionFn>(
            &ProvQsaGatherAttention)));
    reg(vt::OpId::kDsaSparseSdpa,
        reinterpret_cast<void*>(static_cast<vt::DsaSparseSdpaFn>(
            &ProvDsaSparseSdpa)));
    reg(vt::OpId::kDsaSparseSdpaDecode,
        reinterpret_cast<void*>(static_cast<vt::DsaSparseSdpaFn>(
            &ProvDsaSparseSdpaDecode)));
    return true;
  }();
  (void)done;
}

// RAII: the host backend takes the kTENSTORRENT slot and the forwarding
// providers arm for the scope; the previous registration is restored after
// (a card box keeps its real backend and its real kernels, so the device
// legs in cases 1-3 still select the native kernels exactly as landed).
class HostTTGuard {
 public:
  HostTTGuard() {
    RegisterHostOps();
    vt::DisableOpProvider(kHostProvider, false);
    prev_backend_ = vt::TryGetBackend(vt::DeviceType::kTENSTORRENT);
    vt::RegisterBackend(vt::DeviceType::kTENSTORRENT, HostTTBackendPtr());
  }
  ~HostTTGuard() {
    vt::DisableOpProvider(kHostProvider, true);
    if (prev_backend_ != nullptr) {
      vt::RegisterBackend(vt::DeviceType::kTENSTORRENT, prev_backend_);
    }
  }
  HostTTGuard(const HostTTGuard&) = delete;
  HostTTGuard& operator=(const HostTTGuard&) = delete;

 private:
  vt::Backend* prev_backend_ = nullptr;
};

}  // namespace

TEST_CASE("nemochonk tt W8: an FP8-flagged DSA config whose dims have no FP8 "
          "row format refuses BY NAME on both arms") {
  // The W8 refusal lift removed the arms' FP8 refusal wholesale (case 5 now
  // SERVES the FP8-flagged ** pattern). What each arm still refuses BY NAME is
  // the shape the FP8 row formats cannot represent: the 132-byte indexer row
  // pins index head_dim 128 and the fp8_ds_mla rows quantize whole 128-wide
  // groups, so the W7-era tiny fixture (indexer 4, MQA 8) — which the W7 case
  // here served on the CPU arm under the flags-are-descriptive reading — is
  // refused by the arms' own checks. This case pins that named surface, both
  // arms, so a silently-served nonsense FP8 path (quantizing across heads, a
  // scale slot read as key bytes) cannot come back.
  const vllm::NemoChonkConfig config = TinyConfig("**");  // BOTH blocks are DSA
  REQUIRE(config.dsa.fp8_indexer);
  REQUIRE(config.dsa.fp8_kv_cache);
  const vllm::NemoChonkHostWeights w = DsaPatternWeights(config);
  const std::vector<int32_t> ids{3, 1, 4};

  // The CPU arm refuses: the fp8_ds_mla group check fires first there (the
  // mixer builds its KV rows before the indexer scores).
  std::string cpu_error;
  try {
    (void)vllm::NemoChonkForward(config, w, ids);
  } catch (const std::exception& e) {
    cpu_error = e.what();
  }
  REQUIRE_MESSAGE(!cpu_error.empty(),
                  "the CPU arm served an FP8-flagged config whose dims have no "
                  "FP8 row format");
  CHECK(cpu_error.find("fp8") != std::string::npos);
  CHECK(cpu_error.find("128") != std::string::npos);

  // The TT arm refuses the same config at ITS indexer shape check (the score
  // stage runs before the cache write there).
  HostTTGuard guard;
  Queue tt_q{Device{kTT, 0}, nullptr};
  std::string tt_message;
  try {
    (void)vllm::ForwardNemoChonkTT(config, w, ids, tt_q);
  } catch (const std::exception& e) {
    tt_message = e.what();
  }
  REQUIRE_MESSAGE(!tt_message.empty(),
                  "the TT arm served an FP8-flagged config whose dims have no "
                  "FP8 row format");
  CHECK(tt_message.find("FP8") != std::string::npos);
  CHECK(tt_message.find("indexer") != std::string::npos);
  CHECK(tt_message.find("128") != std::string::npos);
}

// Case 4, the W7 stage-2 serve gate: the TT arm composes a DSA sublayer
// (indexer score via kDsaIndexerLogits, selection via kDsaTopkSelect's host
// selection, the K|V through the paged cache path via kReshapeAndCache, the
// consumer restricted reads via kQwen4ExpQsaGatherAttention's paged address
// mode) and decodes token-exact against the CPU arm. The config is the
// non-FP8 REFERENCE config: the pinned file carries dsa.fp8_indexer and
// dsa.fp8_kv_cache TRUE, the fork serves those FP8 arms, and both are Owed
// (the W7 spec's ## Owed) - so the synthetic config flips both flags off,
// which is exactly the mirrored non-FP8 branch the spec names the reference.
// The FP8-flagged config refuses BY NAME on the TT arm (case 5); the CPU arm
// serves both, because the flags are descriptive on the reference branch.
TEST_CASE("nemochonk tt W7 stage-2: a non-FP8 ** pattern decodes on the TT arm "
          "through the DSA composition, token-exact vs the CPU arm") {
  vllm::NemoChonkConfig config = TinyConfig("**");  // BOTH blocks are DSA
  config.dsa.fp8_indexer = false;
  config.dsa.fp8_kv_cache = false;
  const vllm::NemoChonkHostWeights w = DsaPatternWeights(config);
  // 12 tokens > dsa.topk 8: the indexer's score-based top-k branch runs, not
  // only the short-context all-select.
  const std::vector<int32_t> prompt{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8};
  const int steps = 2;

  HostTTGuard guard;
  Queue tt_q{Device{kTT, 0}, nullptr};
  std::vector<int32_t> cpu_prefix = prompt;
  std::vector<int32_t> tt_prefix = prompt;
  for (int s = 0; s < steps; ++s) {
    const std::vector<float> cpu_logits =
        vllm::NemoChonkForward(config, w, cpu_prefix);
    std::vector<float> tt_logits;
    std::string tt_error;
    try {
      tt_logits = vllm::ForwardNemoChonkTT(config, w, tt_prefix, tt_q);
    } catch (const std::exception& e) {
      tt_error = e.what();
    }
    REQUIRE_MESSAGE(tt_error.empty(), "the TT arm refused the non-FP8 DSA sublayer: "
                                          << tt_error);
    REQUIRE(tt_logits.size() == cpu_logits.size());
    REQUIRE(cpu_logits.size() == cpu_prefix.size() *
                                     static_cast<size_t>(config.vocab_size));
    const int32_t cpu_id = Argmax(LastRow(cpu_logits, config.vocab_size));
    const int32_t tt_id = Argmax(LastRow(tt_logits, config.vocab_size));
    const float worst = MaxAbsDiff(LastRow(cpu_logits, config.vocab_size),
                                   LastRow(tt_logits, config.vocab_size));
    MESSAGE("step ", s, ": cpu token ", cpu_id, " tt token ", tt_id,
            " last-row max_abs=", worst);
    CHECK(tt_id == cpu_id);
    CHECK(std::isfinite(worst));
    // Loose first, tightened to the measured worst: both sides run the
    // registered CPU references, so what this band measures is the
    // composition's own rounding-point differences, and the green run
    // measured 2.2e-8 across both steps - 1e-5 is a 450x margin over that and
    // still 1000x under the stage-1 zeroed-mixer mutation's 1.7e-2 move. A
    // composition defect moves tokens (asserted above), not just the band.
    constexpr float kBand = 1e-5f;
    CHECK(worst <= kBand);
    cpu_prefix.push_back(cpu_id);
    tt_prefix.push_back(tt_id);
  }

  // THE COMPOSITION CENSUS: the DSA op sequence the arm is specified to run
  // actually fired (the reachability property - a deleted production call
  // site fails here before the token assertions can pass by luck).
  CHECK(HostOpCensus()["LayerNorm"] >= 4);  // q_input_norm + k_norm, x 2 blocks
  CHECK(HostOpCensus()["DsaIndexerLogits"] >= 2);
  CHECK(HostOpCensus()["DsaTopkSelect"] >= 2);
  CHECK(HostOpCensus()["ReshapeAndCache"] >= 2);
  CHECK(HostOpCensus()["QsaGatherAttention"] >= 2);
}

// Case 5, the W8→W9 arc: the FP8-flagged ** pattern (both flags TRUE as the
// fixture parses them, the pinned file's declaration) SERVES on the TT arm —
// since W8 through the FP8 arms, and since the W9 stage-2 byte path (spec
// nemochonk-nano-tt-w9-device-fp8.md) with the KV rows consumed as BYTES: the
// 1040-byte pin row the stage-1 probe proved (v_dim 512 / K_DIM 768), staged
// FP8_E4M3 verbatim, through the sparse_sdpa consumer the probe EXECUTED —
// replacing the W8 staging-dequant + gather-attention read. The token gate is
// the CPU arm (the W7 stage-2a pattern): the rig forwards every op to the
// registered CPU reference, so the comparison is the TT composition's own
// rounding points (the bf16 q staging and the op's bf16 output store, both
// fork-native roundings) against the CPU arm's f32 consumer. What an
// FP8-flagged config still refuses BY NAME is a head dim with no proven pin
// row mapping (case 5b below); the device FP8 compute window is the spec's
// QUEUED gate, not this case's.
TEST_CASE("nemochonk tt W9 stage-2: an FP8 ** pattern consumes the packed FP8 "
          "rows through the sdpa consumer, token-exact vs the CPU arm") {
  vllm::NemoChonkConfig config = TinyConfig("**");
  config.head_dim = 256;
  config.dsa.head_dim = 128;
  REQUIRE(config.dsa.fp8_indexer);
  REQUIRE(config.dsa.fp8_kv_cache);
  const vllm::NemoChonkHostWeights w = DsaPatternWeights(config);
  // 12 tokens > dsa.topk 8: the indexer's score-based top-k branch runs.
  const std::vector<int32_t> prompt{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8};
  const int steps = 2;

  HostTTGuard guard;
  Queue tt_q{Device{kTT, 0}, nullptr};
  const std::map<std::string, int> census0 = CensusSnapshot();
  std::vector<int32_t> cpu_prefix = prompt;
  std::vector<int32_t> tt_prefix = prompt;
  for (int s = 0; s < steps; ++s) {
    const std::vector<float> cpu_logits =
        vllm::NemoChonkForward(config, w, cpu_prefix);
    std::vector<float> tt_logits;
    std::string tt_error;
    try {
      tt_logits = vllm::ForwardNemoChonkTT(config, w, tt_prefix, tt_q);
    } catch (const std::exception& e) {
      tt_error = e.what();
    }
    REQUIRE_MESSAGE(tt_error.empty(), "the TT arm refused the FP8-flagged DSA "
                                          "sublayer the arm serves: "
                                          << tt_error);
    REQUIRE(tt_logits.size() == cpu_logits.size());
    const int32_t cpu_id = Argmax(LastRow(cpu_logits, config.vocab_size));
    const int32_t tt_id = Argmax(LastRow(tt_logits, config.vocab_size));
    const float worst = MaxAbsDiff(LastRow(cpu_logits, config.vocab_size),
                                   LastRow(tt_logits, config.vocab_size));
    MESSAGE("step ", s, ": cpu token ", cpu_id, " tt token ", tt_id,
            " last-row max_abs=", worst);
    CHECK(tt_id == cpu_id);
    CHECK(std::isfinite(worst));
    // The W4 band policy, measured loose-first then tightened: the rig runs
    // the registered CPU reference on both sides, so what the band measures is
    // the composition's own rounding points — the bf16 q staging and the op's
    // bf16 output store. The green run measured 5.99e-4 across both steps;
    // 1e-3 is a 1.67x margin and still 30x under the bf16 rounding class's
    // worst case (~2^-9 relative). A composition defect moves tokens first
    // (asserted above).
    constexpr float kBand = 1e-3f;
    CHECK(worst <= kBand);
    cpu_prefix.push_back(cpu_id);
    tt_prefix.push_back(tt_id);
  }

  // THE COMPOSITION CENSUS, as deltas: the byte path fired — the sdpa consumer
  // ran for every DSA block and step — and the W8 staging-dequant fallback did
  // NOT: no paged-cache write and no gather-attention read may fire on the
  // FP8-flagged path any more (the dequant fallback detected here is the exact
  // gap this stage closes). The non-FP8 branch keeps those ops, but this
  // config is FP8-flagged in BOTH blocks, so their deltas must be zero.
  CHECK(CensusDelta(census0, "DsaSparseSdpa") >= 2 * steps);
  CHECK(CensusDelta(census0, "ReshapeAndCache") == 0);
  CHECK(CensusDelta(census0, "QsaGatherAttention") == 0);
  // The indexer arm's own op sequence still fired (unchanged by this stage).
  CHECK(CensusDelta(census0, "DsaIndexerLogits") >= 2 * steps);
  CHECK(CensusDelta(census0, "DsaTopkSelect") >= 2 * steps);
}

// Case 5b, the W9 geometry guard: an FP8-flagged DSA config whose MQA head dim
// has no PROVEN pin row mapping refuses BY NAME on the TT arm. The stage-1
// probe proved the packed-row mapping at head_dim 256 only (v_dim 512 /
// K_DIM 768, 1040 B — the op's v_dim ≡ 0 mod 512 rule at
// sparse_sdpa_device_operation.cpp:134-142 has no other solution for the
// fork's [K|V] row). head_dim 384 passes the fork row-format check (384 is a
// multiple of 128) and the CPU arm — whose consumer dequantizes the fork rows
// and needs no pin geometry — still serves it; the TT composition refuses.
TEST_CASE("nemochonk tt W9 stage-2: an FP8 DSA config with no proven pin row "
          "mapping refuses BY NAME on the TT arm") {
  vllm::NemoChonkConfig config = TinyConfig("**");
  config.head_dim = 384;
  config.dsa.head_dim = 128;
  REQUIRE(config.dsa.fp8_kv_cache);
  const vllm::NemoChonkHostWeights w = DsaPatternWeights(config);
  const std::vector<int32_t> ids{3, 1, 4};

  // The CPU arm serves (its consumer reads the fork rows; the guard is the TT
  // composition's, not the row format's).
  std::string cpu_error;
  try {
    (void)vllm::NemoChonkForward(config, w, ids);
  } catch (const std::exception& e) {
    cpu_error = e.what();
  }
  CHECK(cpu_error.empty());

  HostTTGuard guard;
  Queue tt_q{Device{kTT, 0}, nullptr};
  std::string tt_message;
  try {
    (void)vllm::ForwardNemoChonkTT(config, w, ids, tt_q);
  } catch (const std::exception& e) {
    tt_message = e.what();
  }
  REQUIRE_MESSAGE(!tt_message.empty(),
                  "the TT arm served an FP8 DSA config whose head dim has no "
                  "proven pin row mapping");
  CHECK(tt_message.find("1040") != std::string::npos);
  CHECK(tt_message.find("256") != std::string::npos);
}

// Case 5c, the scale-floor obligation: the FP8 ** pattern with a DEEP-UNDERFLOW
// K group decodes token-exact on both arms. The stage-1 probe measured the
// trap: with the fork's default floor 0, 225/512 swept groups produce scales
// below the pin window floor 2^-23, and the pin kernel flushes them to SILENT
// ZEROS — so both arms quantize the cache rows with the floor lifted to 2^-23
// (the effective floor the pin-consumed path requires) and identical dequant.
// The fixture scales one K-projection group to ~1e-13, which at floor 0 lands
// its UE8M0 scale at ~2^-70, far below the window: the arms' row-write must
// lift it to 2^-23 (bytes flush to zero — the value the pin kernel would have
// produced silently, now produced exactly, on BOTH arms), and the op's scale
// window validation refuses any row that still carries an out-of-window scale
// (the skip-the-floor mutation's detector).
TEST_CASE("nemochonk tt W9 stage-2: a deep-underflow K group decodes "
          "token-exact with the scale floor lifted at both cache writes") {
  vllm::NemoChonkConfig config = TinyConfig("**");
  config.head_dim = 256;
  config.dsa.head_dim = 128;
  REQUIRE(config.dsa.fp8_kv_cache);
  vllm::NemoChonkHostWeights w = DsaPatternWeights(config);
  // K rows 128..255 (the second 128-wide group) pushed to ~1e-13: at floor 0
  // the group's UE8M0 scale is ~2^-70, below the pin window floor 2^-23.
  const int64_t wk_row = config.dim;  // wk is [head_dim, dim]; key = wk · x
  for (int64_t d = 128; d < 256; ++d) {
    float* row = w.blocks[0].dsa.wk.data() + static_cast<size_t>(d) * wk_row;
    for (int64_t c = 0; c < wk_row; ++c) row[c] *= 1e-13f;
  }
  const std::vector<int32_t> prompt{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8};
  const int steps = 2;

  HostTTGuard guard;
  Queue tt_q{Device{kTT, 0}, nullptr};
  const std::map<std::string, int> census0 = CensusSnapshot();
  std::vector<int32_t> cpu_prefix = prompt;
  std::vector<int32_t> tt_prefix = prompt;
  for (int s = 0; s < steps; ++s) {
    const std::vector<float> cpu_logits =
        vllm::NemoChonkForward(config, w, cpu_prefix);
    std::vector<float> tt_logits;
    std::string tt_error;
    try {
      tt_logits = vllm::ForwardNemoChonkTT(config, w, tt_prefix, tt_q);
    } catch (const std::exception& e) {
      tt_error = e.what();
    }
    REQUIRE_MESSAGE(tt_error.empty(),
                    "the TT arm refused the deep-underflow FP8 sublayer: "
                        << tt_error);
    REQUIRE(tt_logits.size() == cpu_logits.size());
    const int32_t cpu_id = Argmax(LastRow(cpu_logits, config.vocab_size));
    const int32_t tt_id = Argmax(LastRow(tt_logits, config.vocab_size));
    const float worst = MaxAbsDiff(LastRow(cpu_logits, config.vocab_size),
                                   LastRow(tt_logits, config.vocab_size));
    MESSAGE("step ", s, ": cpu token ", cpu_id, " tt token ", tt_id,
            " last-row max_abs=", worst);
    CHECK(tt_id == cpu_id);
    // The same tightened band class case 5 carries; this run measured 3.5e-4.
    constexpr float kBand = 1e-3f;
    CHECK(std::isfinite(worst));
    CHECK(worst <= kBand);
    cpu_prefix.push_back(cpu_id);
    tt_prefix.push_back(tt_id);
  }
  // The byte path fired on the deep-underflow fixture too (the floor lift
  // kept every row in-window, so the op's scale validation never refused).
  CHECK(CensusDelta(census0, "DsaSparseSdpa") >= 2 * steps);
}

// Case 6, the W9 stage-3 decode case: the FP8-flagged ** pattern's DECODE STEP
// consumes the packed FP8 rows DIRECTLY through the decode consumer — the
// fork's decode arm (sparse_mqa.py:14-16, triton_sparse_mqa_fp8_fwd), not the
// prefill dequant design the arms mirror elsewhere. The step's decode queries
// (the tokens after the step's num_computed mark — the registry metadata field
// the fork's own classification reads) are served by a seq-D call against the
// FULL staged row set (S decode queries, T staged rows, S != T — the shape the
// stage-2 batched call never produces), while the prefill queries keep the
// stage-2 consumer; both calls read THE SAME composed row buffer, so the
// decode read inherits the written bytes with no requant. The drive is the
// PRODUCTION registry entry on the host-provider rig (the realckpt pattern:
// one loaded model forwarded on a CPU queue and on a host-TT queue), because
// the classification lives at the registry's TT dispatch
// (attn_meta.num_computed_tokens_cpu, upstream's decode-step field).
// Red-first note: on the pre-change tree the TT dispatch ignores the
// metadata, the decode queries are served by the batched prefill consumer,
// and this case is RED on the decode consumer's census delta alone — parity
// and band still green, because the prefill consumer is numerically
// equivalent (the exact dequant), which is why the census is the detector.
TEST_CASE("nemochonk tt W9 stage-3: the FP8 ** pattern's decode step consumes "
          "the packed rows FP8-direct through the decode consumer, token-exact "
          "vs the CPU arm") {
  // The registry re-parses config.raw, so the FP8-format dims are overridden
  // in BOTH the parsed config and the doc it re-reads (the W8 forward-test's
  // registry recipe).
  vllm::NemoChonkConfig config = TinyConfig("**");  // BOTH blocks are DSA
  config.head_dim = 256;
  config.dsa.head_dim = 128;
  config.raw["head_dim"] = 256;
  config.raw["dsa"]["head_dim"] = 128;
  REQUIRE(config.dsa.fp8_indexer);
  REQUIRE(config.dsa.fp8_kv_cache);
  const vllm::HfConfig hf = vllm::NemoChonkHfConfig(config);
  nemochonk_test::StTempFile st(
      nemochonk_test::BuildSt(nemochonk_test::TinyCheckpoint(config)));
  std::shared_ptr<std::vector<vllm::SafetensorsFile>> shards;
  shards = std::make_shared<std::vector<vllm::SafetensorsFile>>();
  shards->push_back(vllm::SafetensorsFile::Open(st.path()));
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(hf, vllm::ModelSource::FromSafetensors(*shards));
  REQUIRE(model->registration().architecture == "NemoChonkForCausalLM");

  HostTTGuard guard;
  Queue tt_q{Device{kTT, 0}, nullptr};
  Queue cpu_q = CpuQ();
  vllm::ModelRegistry::Prepare(*model, hf, cpu_q);

  vllm::v1::CommonAttentionMetadata attn_meta{};
  vllm::v1::GDNAttentionMetadata gdn_meta{};
  std::vector<vllm::PagedKvCache> no_kv;
  std::vector<vllm::GdnStateCache> no_gdn;
  const std::vector<int32_t> no_indices;
  // One forward through the PRODUCTION registry entry; `num_computed` is the
  // step's decode classification (upstream's "tokens computed before this
  // step"): empty on the prefill step, {prefix_len} on a decode step — the
  // last token is the step's decode query. The CPU queue dispatches the CPU
  // arm, which ignores the classification (its one consumer serves every
  // query — the parity definition).
  auto forward_on = [&](vt::Queue& queue, const std::vector<int32_t>& ids,
                        const std::vector<int32_t>& num_computed) {
    std::vector<int32_t> positions(ids.size());
    for (size_t i = 0; i < positions.size(); ++i) {
      positions[i] = static_cast<int32_t>(i);
    }
    attn_meta.num_computed_tokens_cpu = num_computed;
    const vllm::ModelForwardInput in{ids,       positions, attn_meta, gdn_meta,
                                     no_kv,     no_gdn,    hf,        queue,
                                     no_indices};
    const vllm::ForwardLogits out = vllm::ModelRegistry::Forward(*model, in);
    return std::vector<float>(out.host.begin(), out.host.end());
  };

  const std::map<std::string, int> census0 = CensusSnapshot();
  // 12 tokens > dsa.topk 8: the indexer's score-based top-k branch runs.
  const std::vector<int32_t> prompt{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8};
  const int kDecodeSteps = 2;

  // Step 0, the PREFILL: default metadata, D = 0, the stage-2 batched path.
  std::vector<float> cpu_logits = forward_on(cpu_q, prompt, {});
  std::vector<float> tt_logits = forward_on(tt_q, prompt, {});
  REQUIRE(cpu_logits.size() == prompt.size() * static_cast<size_t>(hf.vocab_size));
  REQUIRE(tt_logits.size() == cpu_logits.size());

  // The decode steps: the grow-by-one pattern the realckpt cases use. Each
  // step's last token is the decode query; the TT arm must serve it through
  // the decode consumer against the full staged set.
  std::vector<int32_t> cpu_prefix = prompt;
  std::vector<int32_t> tt_prefix = prompt;
  for (int s = 0; s < kDecodeSteps; ++s) {
    cpu_prefix.push_back(Argmax(LastRow(cpu_logits, config.vocab_size)));
    tt_prefix.push_back(Argmax(LastRow(tt_logits, config.vocab_size)));
    cpu_logits = forward_on(cpu_q, cpu_prefix, {});
    tt_logits = forward_on(tt_q, tt_prefix,
                           {static_cast<int32_t>(tt_prefix.size()) - 1});
    REQUIRE(cpu_logits.size() ==
            cpu_prefix.size() * static_cast<size_t>(hf.vocab_size));
    REQUIRE(tt_logits.size() == cpu_logits.size());
    const int32_t cpu_id = Argmax(LastRow(cpu_logits, config.vocab_size));
    const int32_t tt_id = Argmax(LastRow(tt_logits, config.vocab_size));
    const float worst = MaxAbsDiff(LastRow(cpu_logits, config.vocab_size),
                                   LastRow(tt_logits, config.vocab_size));
    MESSAGE("decode step ", s, ": cpu token ", cpu_id, " tt token ", tt_id,
            " last-row max_abs=", worst);
    CHECK(tt_id == cpu_id);
    CHECK(std::isfinite(worst));
    // The W4 band policy, measured loose-first then tightened (NOT the
    // probe's strict bar): the rig runs the registered CPU references on both
    // sides, so the band measures the composition's own rounding points — the
    // bf16 q staging and the op's bf16 output store. This run measured 0
    // (bit-identical): the checkpoint fixture's model dtype is bf16, so every
    // staged value is already model-dtype-rounded and the composition's two
    // rounding points are exact on it. The band stays in case 5's class
    // (1e-3, the stage-2 record's value) rather than collapsing to the
    // measured 0: the class covers a future fixture whose weights carry
    // sub-bf16 precision, and the mutation detector sits ~19x above it
    // (stage-3 MUT1's scale corruption moves 1.86e-2; the 4.7e-2 figure was
    // stage-2's MUT1).
    constexpr float kBand = 1e-3f;
    CHECK(worst <= kBand);
  }

  // THE CENSUS, as deltas: the decode consumer fired for every DSA block of
  // every decode step (2 blocks x kDecodeSteps), the stage-2 batched consumer
  // served the prefill queries of every step (2 blocks x [1 prefill +
  // kDecodeSteps]), and the dequant fallback stayed ZERO on the FP8-flagged
  // path (the paged-cache write and the gather-attention read).
  CHECK(CensusDelta(census0, "DsaSparseSdpaDecode") >= 2 * kDecodeSteps);
  CHECK(CensusDelta(census0, "DsaSparseSdpa") >= 2 * (1 + kDecodeSteps));
  CHECK(CensusDelta(census0, "ReshapeAndCache") == 0);
  CHECK(CensusDelta(census0, "QsaGatherAttention") == 0);
  // The indexer arm's own op sequence still fired for every step.
  CHECK(CensusDelta(census0, "DsaIndexerLogits") >= 2 * (1 + kDecodeSteps));
  CHECK(CensusDelta(census0, "DsaTopkSelect") >= 2 * (1 + kDecodeSteps));
}

// ─── the W8 MTP TT composition (the host rig the W7 stage-2 lane built) ─────

namespace {

// Hand-built draft weights at the tiny dims (the W8 forward-test's builder;
// the TT draft composes the DRAFT's own indexer + MQA + MoE stores).
vllm::NemoChonkMtpWeights MtpTinyWeightsTT(const vllm::NemoChonkConfig& c, int seed) {
  vllm::NemoChonkMtpWeights m;
  const int64_t hidden = c.dim;
  const int64_t ih = c.mtp.dsa.n_heads;
  const int64_t id = c.mtp.dsa.head_dim;
  const int64_t mqa_q = c.n_heads * c.head_dim;
  const int64_t latent = c.moe.expert_latent_dim;
  const int64_t inter = c.moe.expert_hidden_dim;
  const int64_t shared_hidden = inter * c.moe.num_shared_experts;
  uint32_t s = static_cast<uint32_t>(seed) * 7919u;
  auto fill = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = nemochonk_test::Synth(s, 0.6f);
    ++s;
    return v;
  };
  m.eagle_linear = fill(static_cast<size_t>(hidden * 2 * hidden));
  m.norm = fill(static_cast<size_t>(hidden));
  m.norm_e = fill(static_cast<size_t>(hidden));
  m.norm_h = fill(static_cast<size_t>(hidden));
  m.layer_attn_norm = fill(static_cast<size_t>(hidden));
  m.layer_ffn_norm = fill(static_cast<size_t>(hidden));
  m.layer_shortcut_norm = fill(static_cast<size_t>(hidden));
  m.layer_dsa.q_input_norm = fill(static_cast<size_t>(hidden));
  m.layer_dsa.q_input_norm_bias = fill(static_cast<size_t>(hidden));
  m.layer_dsa.k_norm = fill(static_cast<size_t>(id));
  m.layer_dsa.k_norm_bias = fill(static_cast<size_t>(id));
  m.layer_dsa.wq_b = fill(static_cast<size_t>(ih * id * hidden));
  m.layer_dsa.index_wk = fill(static_cast<size_t>(id * hidden));
  m.layer_dsa.weights_proj = fill(static_cast<size_t>(ih * hidden));
  m.layer_dsa.wq = fill(static_cast<size_t>(mqa_q * hidden));
  m.layer_dsa.wk = fill(static_cast<size_t>(c.head_dim * hidden));
  m.layer_dsa.wv = fill(static_cast<size_t>(c.head_dim * hidden));
  m.layer_dsa.wo = fill(static_cast<size_t>(hidden * mqa_q));
  m.layer_moe.gate = fill(static_cast<size_t>(c.moe.num_experts * hidden));
  m.layer_moe.router_bias = fill(static_cast<size_t>(c.moe.num_experts));
  m.layer_moe.down = fill(static_cast<size_t>(latent * hidden));
  m.layer_moe.norm = fill(static_cast<size_t>(latent));
  m.layer_moe.up = fill(static_cast<size_t>(hidden * latent));
  m.layer_moe.shared_w1 = fill(static_cast<size_t>(shared_hidden * hidden));
  m.layer_moe.shared_w2 = fill(static_cast<size_t>(hidden * shared_hidden));
  m.layer_moe.experts.resize(static_cast<size_t>(c.moe.num_experts));
  for (auto& ew : m.layer_moe.experts) {
    ew.w1 = fill(static_cast<size_t>(inter * latent));
    ew.w2 = fill(static_cast<size_t>(latent * inter));
  }
  m.materialized = true;
  return m;
}

}  // namespace

// Case 6, the W8 TT draft: the draft head composed on the TT arm (the host
// rig - no device executes; every op the arm calls is intercepted at priority
// 100 and handed the registered CPU reference, exactly the W7 stage-2 lane's
// shape) decodes token-exact against the CPU arm's draft forward. The
// non-FP8 REFERENCE config: the pinned draft's fp8_indexer is true and the
// tiny dims have no FP8 row format, so both arms take the flags-off reading
// the W7/W8 reference branch takes.
TEST_CASE("nemochonk tt W8: the MTP draft forward composes on the TT arm, "
          "token-exact vs the CPU arm") {
  vllm::NemoChonkConfig config = nemochonk_test::TinyConfig("*E");
  config.dsa.fp8_indexer = false;
  config.dsa.fp8_kv_cache = false;
  config.mtp.dsa.fp8_indexer = false;
  HostTTGuard guard;
  Queue tt_q{Device{kTT, 0}, nullptr};

  vllm::NemoChonkMtpWeights mtp = MtpTinyWeightsTT(config, 11);
  vllm::NemoChonkHostWeights target = DsaPatternWeights(config);
  REQUIRE(target.materialized);
  // 6 tokens, past the draft indexer's short-context all-select.
  const std::vector<int32_t> ids{3, 1, 4, 1, 5, 9};
  const int64_t tokens = static_cast<int64_t>(ids.size());
  std::vector<float> eagle_hidden(static_cast<size_t>(tokens * config.dim));
  {
    uint32_t fs = 7100;
    for (float& x : eagle_hidden) x = nemochonk_test::Synth(fs, 0.4f);
  }

  const std::vector<float> cpu_hidden =
      vllm::NemoChonkMtpForward(config, mtp, target, ids, eagle_hidden);
  std::vector<float> tt_hidden;
  std::string tt_error;
  try {
    tt_hidden = vllm::ForwardNemoChonkMtpTT(config, target, mtp, ids, eagle_hidden, tt_q);
  } catch (const std::exception& e) {
    tt_error = e.what();
  }
  REQUIRE_MESSAGE(tt_error.empty(),
                  "the TT arm refused the MTP draft forward: " << tt_error);
  REQUIRE(tt_hidden.size() == cpu_hidden.size());
  float worst = 0.0f;
  for (size_t i = 0; i < cpu_hidden.size(); ++i) {
    worst = std::max(worst, std::fabs(cpu_hidden[i] - tt_hidden[i]));
  }
  MESSAGE("mtp draft tt: max_abs=" << worst);
  CHECK(std::isfinite(worst));
  constexpr float kBand = 1e-5f;  // both sides run the registered CPU references
  CHECK(worst <= kBand);
  // THE COMPOSITION CENSUS: the draft's op sequence fired (a deleted call
  // site fails here before the token assertions can pass by luck).
  CHECK(HostOpCensus()["LayerNorm"] >= 2);       // the draft indexer's two norms
  CHECK(HostOpCensus()["DsaIndexerLogits"] >= 1);
  CHECK(HostOpCensus()["DsaTopkSelect"] >= 1);
  CHECK(HostOpCensus()["ReshapeAndCache"] >= 1);
  CHECK(HostOpCensus()["QsaGatherAttention"] >= 1);
  CHECK(HostOpCensus()["RmsNorm"] >= 6);  // norm_e/norm_h, attn/ffn/shortcut, final
}

// Case 7: the draft's fp8_kv_cache=true is refused BY NAME on the TT arm
// (the W7 Owed FP8-KV arm; the pinned draft carries false).
TEST_CASE("nemochonk tt W8: a draft fp8_kv_cache config refuses by name") {
  vllm::NemoChonkConfig config = nemochonk_test::TinyConfig("*E");
  config.dsa.fp8_indexer = false;
  config.dsa.fp8_kv_cache = false;
  config.mtp.dsa.fp8_indexer = false;
  config.mtp.dsa.fp8_kv_cache = true;
  HostTTGuard guard;
  Queue tt_q{Device{kTT, 0}, nullptr};
  vllm::NemoChonkMtpWeights mtp = MtpTinyWeightsTT(config, 13);
  vllm::NemoChonkHostWeights target = DsaPatternWeights(config);
  const std::vector<int32_t> ids{3, 1, 4};
  const std::vector<float> eh(static_cast<size_t>(ids.size() * config.dim), 0.25f);
  std::string tt_message;
  try {
    (void)vllm::ForwardNemoChonkMtpTT(config, target, mtp, ids, eh, tt_q);
  } catch (const std::exception& e) {
    tt_message = e.what();
  }
  REQUIRE_MESSAGE(!tt_message.empty(), "the TT arm served a draft fp8_kv_cache config");
  CHECK(tt_message.find("fp8_kv_cache") != std::string::npos);
}

}  // namespace nemochonk_tt_w4

