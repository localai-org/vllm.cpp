// Flint on Tenstorrent — the STAGE-2 MODEL-LEVEL device-attention gate
// (spec .agents/specs/flint-p150-stage2-gate.md, issue
// ISSUE-LOCAL-01M6HF07NW0NQPVC5V21EGZJ8M, owning row FLINT-P150-ATTENTION
// stage 2).
//
// The W0 gate (test_flint_tt_w0.cpp) always runs the HOST attention arm — it
// never references VT_FLINT_TT_DEVICE_ATTN. This TU is the missing case: the
// SAME keep-quant paged recipe run TWICE through the registry — the host arm
// (env unset) and the device arm (VT_FLINT_TT_DEVICE_ATTN=1, read at forward
// time by DeviceAttnEnabled(), flint_tt.cpp:106, at the three model-level
// blocks flint_tt.cpp:745/:832/:914) — asserting the SAME drift-tolerant
// band (rel_rms < 0.50, max_abs < 64.0) for the device arm and RECORDING
// both arms' measured numbers + greedy chains. The device arm's numbers are
// the ADOPTION INPUTS, not a foregone conclusion: if the band holds the
// wiring default flips to ON, if not it stays env-gated default-off with
// the gap named (the spec forces no verdict).
//
// Card + operator-run under the gpu.lock mutex; skip (host legs) without
// FLINT_TT_W0_MODEL pointing at the published flint GGUF container.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include <unistd.h>

#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/tokenizer/tokenizer.h"
#include "vllm/model_executor/models/flint.h"
#include "vllm/model_executor/models/flint_gguf_weights.h"
#include "vllm/model_executor/models/flint_tt.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/qwen3_5.h"  // ForwardLogits, ModelForwardInput
#include "vllm/transformers_utils/hf_config.h"
#include "vt/backend.h"
#include "vt/device.h"

namespace {

// TEST-ONLY accessor into RmsNormKernel's composed row-scale delivery
// (tenstorrent_ops.cpp; row BACKEND-TENSTORRENT-RMSNORM-COMPOSED-STALE).
// Declared locally, like the other internal surfaces in test_tenstorrent_backend
// .cpp, so this TU needs no internal header. The hook is null in production.
using RmsNormComposedDebugHook = void (*)(uint32_t rows, uint32_t d,
                                          const float* inv, const float* norm,
                                          const float* product);

}  // namespace
namespace vt::tenstorrent {
void SetRmsNormComposedDebugHookForTest(RmsNormComposedDebugHook hook);
}  // namespace vt::tenstorrent
namespace {

constexpr const char* kPublishedGguf =
    "/mnt/models/flint-GGUF/flint-Q4_K_M.gguf";
constexpr const char* kDeviceAttnEnv = "VT_FLINT_TT_DEVICE_ATTN";
constexpr int kGreedySteps = 8;
// THE DRIFT-TOLERANT BAND, the same fence the host arm's W0 gate asserts
// (test_flint_tt_w0.cpp:379-380): the ~20 percent cross-epoch drift record
// lives there; an absolute band tighter than the drift measures the EPOCH.
constexpr double kBandRelRms = 0.50;
constexpr double kBandMaxAbs = 64.0;

bool TenstorrentPresent() {
  return vt::TryGetBackend(vt::DeviceType::kTENSTORRENT) != nullptr;
}

using vllm::HfConfig;

// Step owns the metadata and carries the input built over its own members —
// ModelForwardInput holds REFERENCES, so this must outlive it (the W0 /
// test_flint_gguf.cpp loop-scope pattern).
struct Step {
  std::vector<int32_t> positions;
  std::vector<vllm::PagedKvCache> attn_kv;
  std::vector<vllm::GdnStateCache> gdn_state;
  std::vector<int32_t> logits_indices;
  vllm::v1::CommonAttentionMetadata meta;
  vllm::v1::GDNAttentionMetadata gdn;
  vllm::ModelForwardInput input;

  Step(const std::vector<int32_t>& ids, const HfConfig& config,
       vt::Queue& queue)
      : positions(ids.size()), input(MakeInput(ids, config, queue, *this)) {}

 private:
  static vllm::ModelForwardInput MakeInput(const std::vector<int32_t>& ids,
                                           const HfConfig& config,
                                           vt::Queue& queue, Step& self) {
    for (int64_t i = 0; i < static_cast<int64_t>(ids.size()); ++i)
      self.positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    self.meta.num_reqs = 1;
    self.meta.num_actual_tokens = static_cast<int>(ids.size());
    self.meta.max_query_len = static_cast<int>(ids.size());
    self.meta.max_seq_len = static_cast<int>(ids.size());
    self.meta.causal = true;
    return vllm::ModelForwardInput{
        .token_ids = ids,
        .positions = self.positions,
        .attn_meta = self.meta,
        .gdn_meta = self.gdn,
        .attn_kv = self.attn_kv,
        .gdn_state = self.gdn_state,
        .config = config,
        .queue = queue,
        .logits_indices = self.logits_indices,
        .num_reqs = 1,
    };
  }
};

struct ArmResult {
  double rel_rms = 0.0;
  double max_abs = 0.0;
  std::vector<int32_t> chain;
  std::string chain_str;
};

ArmResult RunArm(const std::vector<int32_t>& prompt_ids,
                 const std::vector<float>& cpu_first,
                 const HfConfig& config, vt::Queue& q,
                 vllm::LoadedModel& model, const char* label,
                 int chain_steps = kGreedySteps) {
  const auto forward = [&](const std::vector<int32_t>& ids) {
    Step s(ids, config, q);
    return vllm::ModelRegistry::Forward(model, s.input);
  };

  // First-token logits distance vs the CPU dequant reference — the SAME
  // metric the host arm's W0 gate measures.
  const vllm::ForwardLogits first = forward(prompt_ids);
  REQUIRE(first.host.size() == cpu_first.size());
  ArmResult r;
  double sum_sq = 0.0, sum_cpu_sq = 0.0;
  for (size_t i = 0; i < cpu_first.size(); ++i) {
    const double diff = double(first.host[i]) - double(cpu_first[i]);
    r.max_abs = std::max(r.max_abs, std::abs(diff));
    sum_sq += diff * diff;
    sum_cpu_sq += double(cpu_first[i]) * double(cpu_first[i]);
  }
  const double rms = std::sqrt(sum_sq / double(cpu_first.size()));
  r.rel_rms = rms / std::sqrt(sum_cpu_sq / double(cpu_first.size()));

  // The greedy chain: the arm's OWN tokens (adjudicated-divergent vs the CPU
  // row — RECORDED, not pinned; the W0 record explains why: the chain is
  // epoch-dependent and the distance legs carry the regression power).
  std::vector<int32_t> ids = prompt_ids;
  for (int step = 0; step < chain_steps; ++step) {
    const vllm::ForwardLogits l = forward(ids);
    const int64_t last = static_cast<int64_t>(ids.size() - 1) *
                         static_cast<int64_t>(config.vocab_size);
    const int32_t t = static_cast<int32_t>(
        std::max_element(l.host.begin() + last, l.host.end()) -
        (l.host.begin() + last));
    r.chain.push_back(t);
    r.chain_str += " " + std::to_string(t);
    ids.push_back(t);
  }
  std::fprintf(stderr,
               "[flint-tt-stage2-gate] arm=%s rel_rms=%.3e max_abs=%.3e "
               "chain=[%s ] forward_calls=%lld\n",
               label, r.rel_rms, r.max_abs, r.chain_str.c_str(),
               static_cast<long long>(vllm::FlintTTForwardCalls()));
  return r;
}

// The accessor's capture buffer: one entry per RmsNormKernel composed call,
// in call order. Cleared by the test between forwards.
struct NormCall {
  uint32_t rows = 0;
  uint32_t d = 0;
  std::vector<float> inv;
  std::vector<float> norm;
  std::vector<float> product;
};
std::vector<NormCall> g_norm_calls;

void CaptureNormCall(uint32_t rows, uint32_t d, const float* inv,
                     const float* norm, const float* product) {
  NormCall c;
  c.rows = rows;
  c.d = d;
  c.inv.assign(inv, inv + rows);
  c.norm.assign(norm, norm + static_cast<size_t>(rows) * d);
  c.product.assign(product, product + static_cast<size_t>(rows) * d);
  g_norm_calls.push_back(std::move(c));
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

}  // namespace

TEST_CASE("flint TT stage-2 gate: the device-attention arm holds the host "
          "arm's drift-tolerant band at model level") {
  if (!std::filesystem::exists(kPublishedGguf)) {
    MESSAGE("SKIP: " << kPublishedGguf << " not mounted");
    return;
  }
  if (!TenstorrentPresent()) {
    MESSAGE("SKIP: no Tenstorrent device backend");
    return;
  }
  const char* keep_quant = std::getenv("VT_FLINT_KEEP_QUANT");
  const bool keep_quant_on = keep_quant != nullptr && keep_quant[0] == '1';
  REQUIRE(keep_quant_on);  // THE RECIPE IS THE KEEP-QUANT PAGED SERVING RECIPE
                           // — the gate means nothing on another config.
  // The gate owns the switch and pins BOTH arms explicitly — VT_FLINT_TT_DEVICE_ATTN=0
  // for the host shadow, =1 for the device arm — so the case is INVARIANT to
  // the adopted default (unset now means device attention since the
  // FLINT-P150-STAGE2-GATE flip).
  setenv(kDeviceAttnEnv, "0", 1);

  vllm::GgufFile gguf = vllm::GgufFile::Open(kPublishedGguf);
  const HfConfig config = vllm::FlintHfConfigFromGguf(gguf);
  const vllm::ModelRegistration& reg = vllm::ModelRegistry::Resolve(config);
  REQUIRE(reg.architecture == "FlintForCausalLM");
  reg.factory->parse_config(config);
  vllm::ModelSource source =
      vllm::ModelSource::FromGguf(gguf, vt::DeviceType::kTENSTORRENT);
  std::unique_ptr<vllm::LoadedModel> model = vllm::ModelRegistry::Load(
      config, source);
  REQUIRE(model != nullptr);

  vt::Backend& be = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  vt::Queue q = be.CreateQueue();
  reg.factory->prepare(*model, config, q);

  vllm::tok::Tokenizer tok = vllm::tok::Tokenizer::FromGguf(gguf);
  const std::vector<int32_t> prompt_ids =
      tok.Encode("The capital of France is");
  REQUIRE(!prompt_ids.empty());

  // THE CPU REFERENCE: the keep-quant arm's registry CPU forward refuses by
  // name, so the reference is the bf16 arm over the SAME quantized container
  // (LoadFlintFromGguf dequantizes at load) — the W0 frame, unchanged.
  const std::unique_ptr<vllm::FlintWeights> cpu_ref_weights =
      std::make_unique<vllm::FlintWeights>(
          vllm::LoadFlintFromGguf(gguf, config));
  std::vector<int32_t> pos(prompt_ids.size());
  for (size_t i = 0; i < pos.size(); ++i)
    pos[i] = static_cast<int32_t>(i);
  const std::vector<float> cpu_first = vllm::FlintModel::Forward(
      prompt_ids, pos, *cpu_ref_weights, config);
  REQUIRE(!cpu_first.empty());

  // THE HOST ARM (env pinned to 0 — the SinksAttention shadow, the
  // same-binary rollback of the adopted default): the same numbers the W0
  // gate measures, re-recorded here so the two arms sit side by side in one
  // log.
  const ArmResult host = RunArm(prompt_ids, cpu_first, config, q, *model,
                                "host");
  CHECK(host.max_abs < kBandMaxAbs);
  CHECK(host.rel_rms < kBandRelRms);

  // THE DEVICE ARM: set BEFORE the forwards — DeviceAttnEnabled() reads the
  // env at FORWARD time (flint_tt.cpp:106), so the same loaded model and
  // device context flip arms in place. The device attention scalars stage
  // LAZILY on this arm's first forward (flint_tt.cpp:618-626); the staging
  // shifts the pool/slot sequence for everything AFTER the host arm — the
  // recorded allocation-order hazard — which is why the host arm runs
  // FIRST here, matching the serving recipes and the pre-adoption gate
  // history.
  setenv(kDeviceAttnEnv, "1", 1);
  const ArmResult device = RunArm(prompt_ids, cpu_first, config, q, *model,
                                  "device");
  unsetenv(kDeviceAttnEnv);

  // THE MODEL-LEVEL GATE: the device arm holds the SAME drift-tolerant band
  // the host arm holds. This is the deliverable; its verdict is the
  // adoption input (spec: flip the default if it holds, keep it OFF and
  // name the gap if not).
  CHECK(device.max_abs < kBandMaxAbs);
  CHECK(device.rel_rms < kBandRelRms);

  // THE CHAINS ARE RECORDED, NOT PINNED (the W0 adjudicated-divergent
  // record): each arm's per-leg chain stays in the log for the evidence.
  (void)host.chain;
  (void)device.chain;
}

// ---- THE PERMUTATION MATRIX (red-before, TEST-ONLY) ------------------------
//
// The FINDING in docs/bench-evidence/flint-p150-stage2-gate-20261101/README.md
// records that identical device-attention forwards measure different
// first-token distances depending on their in-process predecessor (fresh
// device-first 2.540e-2, host-then-device 2.200e-1 recorded, device-then-device
// 5.050e-1 -- 1 percent OVER the 0.50 fence). This case runs the arm ORDERS in
// one process and RECORDS the matrix (issue
// ISSUE-LOCAL-01M9A7KZ1Q1ZW93QHEZ64KQKTN).
//
// It asserts NO fence on the orders: the verdict is not established yet. It
// asserts only invariants that must hold independent of the mechanism -- every
// rel_rms/max_abs is finite and every requested chain token is recorded.
//
// HISTORY IS THE ORDER: the driver runs ONE order per process
// (FLINT_TT_PERM_ORDERS=<order> plus the doctest case filter), so that order's
// history is exactly the order. Running several orders in one process is
// allowed but cumulative: each order inherits the previous one's pool/slot
// sequence, and the printed matrix labels that.
//
// FLINT_TT_PERM_CHAIN_STEPS (default 1, clamped to [0, kGreedySteps]) is the
// greedy chain each arm records. The default is 1 to fit the gate budget; the
// pre-adoption gate ran 8, so FLINT_TT_PERM_CHAIN_STEPS=8 restores exactly that
// longer in-process history and is the run that can test whether the recorded
// 5.050e-1 needs it.
TEST_CASE("flint TT stage-2 gate: the device-attention first-token band "
          "under arm-order permutations (recorded, no fence)") {
  if (!std::filesystem::exists(kPublishedGguf)) {
    MESSAGE("SKIP: " << kPublishedGguf << " not mounted");
    return;
  }
  if (!TenstorrentPresent()) {
    MESSAGE("SKIP: no Tenstorrent device backend");
    return;
  }
  const char* keep_quant = std::getenv("VT_FLINT_KEEP_QUANT");
  REQUIRE(keep_quant != nullptr);
  REQUIRE(keep_quant[0] == '1');

  int chain_steps = 1;
  if (const char* cs = std::getenv("FLINT_TT_PERM_CHAIN_STEPS")) {
    chain_steps = std::atoi(cs);
    if (chain_steps < 0) chain_steps = 0;
    if (chain_steps > kGreedySteps) chain_steps = kGreedySteps;
  }

  vllm::GgufFile gguf = vllm::GgufFile::Open(kPublishedGguf);
  const HfConfig config = vllm::FlintHfConfigFromGguf(gguf);
  const vllm::ModelRegistration& reg = vllm::ModelRegistry::Resolve(config);
  REQUIRE(reg.architecture == "FlintForCausalLM");
  reg.factory->parse_config(config);
  vllm::ModelSource source =
      vllm::ModelSource::FromGguf(gguf, vt::DeviceType::kTENSTORRENT);
  std::unique_ptr<vllm::LoadedModel> model = vllm::ModelRegistry::Load(
      config, source);
  REQUIRE(model != nullptr);

  vt::Backend& be = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  vt::Queue q = be.CreateQueue();
  reg.factory->prepare(*model, config, q);

  vllm::tok::Tokenizer tok = vllm::tok::Tokenizer::FromGguf(gguf);
  const std::vector<int32_t> prompt_ids =
      tok.Encode("The capital of France is");
  REQUIRE(!prompt_ids.empty());

  const std::unique_ptr<vllm::FlintWeights> cpu_ref_weights =
      std::make_unique<vllm::FlintWeights>(
          vllm::LoadFlintFromGguf(gguf, config));
  std::vector<int32_t> pos(prompt_ids.size());
  for (size_t i = 0; i < pos.size(); ++i)
    pos[i] = static_cast<int32_t>(i);
  const std::vector<float> cpu_first = vllm::FlintModel::Forward(
      prompt_ids, pos, *cpu_ref_weights, config);
  REQUIRE(!cpu_first.empty());

  // The four orders: D = the device arm (VT_FLINT_TT_DEVICE_ATTN=1), H = the
  // host arm (=0). (a) device-first is the fresh-process control.
  const auto sequence_of = [](char order) -> const char* {
    switch (order) {
      case 'a': return "D";
      case 'b': return "HD";
      case 'c': return "DD";
      case 'd': return "DHD";
      default: return nullptr;
    }
  };

  const char* orders_env = std::getenv("FLINT_TT_PERM_ORDERS");
  const std::string orders = orders_env != nullptr ? orders_env : "a,b,c,d";
  size_t at = 0;
  while (at <= orders.size()) {
    size_t comma = orders.find(',', at);
    if (comma == std::string::npos) comma = orders.size();
    const std::string name = orders.substr(at, comma - at);
    at = comma + 1;
    if (name.empty()) continue;
    const char order = name[0];
    const char* seq = sequence_of(order);
    if (seq == nullptr) {
      CHECK_MESSAGE(false, "unknown order '" << name << "' (expected a, b, c or d)");
      continue;
    }
    for (int step = 0; seq[step] != '\0'; ++step) {
      const char arm = seq[step];
      setenv(kDeviceAttnEnv, arm == 'D' ? "1" : "0", 1);
      const std::string label = std::string("perm-") + order + "-" +
                                std::to_string(step + 1) + "-" + arm;
      const ArmResult r = RunArm(prompt_ids, cpu_first, config, q, *model,
                                 label.c_str(), chain_steps);
      std::fprintf(stderr,
                   "[flint-tt-perm] order=%c step=%d arm=%c rel_rms=%.3e "
                   "max_abs=%.3e chain=[%s ]\n",
                   order, step + 1, arm, r.rel_rms, r.max_abs,
                   r.chain_str.c_str());
      // ORDER-INDEPENDENT INVARIANTS ONLY -- no fence on the band yet.
      CHECK(std::isfinite(r.rel_rms));
      CHECK(std::isfinite(r.max_abs));
      CHECK(r.chain.size() == static_cast<size_t>(chain_steps));
    }
    unsetenv(kDeviceAttnEnv);
  }
}

// BACKEND-TENSTORRENT-RMSNORM-COMPOSED-STALE red-first regression. The
// composed row-scale multiply must depend only on its LOGICAL operands. The
// test-only accessor (tenstorrent_ops.cpp) captures, per norm call, the
// logical `inv`/`norm` and the pre-gamma product; the oracle is the exact f32
// product inv[r] * norm[r,j], computed on the host. A stale tile-padding read
// recycles a previous tenant's bytes into the product while the logical
// operands stay unchanged, so repeating the SAME forward sees identical
// operands but a different product. This is the invariant the model-level
// rel_rms band cannot see (every norm arm drifts there).
TEST_CASE("flint TT composed RmsNorm: the row-scale product depends only on "
          "its logical operands") {
  if (!std::filesystem::exists(kPublishedGguf)) {
    MESSAGE("SKIP: " << kPublishedGguf << " not mounted");
    return;
  }
  if (!TenstorrentPresent()) {
    MESSAGE("SKIP: no Tenstorrent device backend");
    return;
  }
  const char* keep_quant = std::getenv("VT_FLINT_KEEP_QUANT");
  const bool keep_quant_on = keep_quant != nullptr && keep_quant[0] == '1';
  REQUIRE(keep_quant_on);

  vllm::GgufFile gguf = vllm::GgufFile::Open(kPublishedGguf);
  const HfConfig config = vllm::FlintHfConfigFromGguf(gguf);
  const vllm::ModelRegistration& reg = vllm::ModelRegistry::Resolve(config);
  REQUIRE(reg.architecture == "FlintForCausalLM");
  reg.factory->parse_config(config);
  vllm::ModelSource source =
      vllm::ModelSource::FromGguf(gguf, vt::DeviceType::kTENSTORRENT);
  std::unique_ptr<vllm::LoadedModel> owned =
      vllm::ModelRegistry::Load(config, source);
  REQUIRE(owned != nullptr);
  vllm::LoadedModel& model = *owned;

  vt::Backend& be = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  vt::Queue q = be.CreateQueue();
  reg.factory->prepare(model, config, q);
  vllm::tok::Tokenizer tok = vllm::tok::Tokenizer::FromGguf(gguf);
  const std::vector<int32_t> prompt_ids =
      tok.Encode("The capital of France is");
  REQUIRE(!prompt_ids.empty());
  setenv(kDeviceAttnEnv, "1", 1);

  struct Unhook {
    ~Unhook() { vt::tenstorrent::SetRmsNormComposedDebugHookForTest(nullptr); }
  } unhook;
  vt::tenstorrent::SetRmsNormComposedDebugHookForTest(&CaptureNormCall);

  auto forward = [&](const std::vector<int32_t>& ids) {
    Step s(ids, config, q);
    return vllm::ModelRegistry::Forward(model, s.input);
  };
  g_norm_calls.clear();
  (void)forward(prompt_ids);
  std::vector<NormCall> first = std::move(g_norm_calls);
  g_norm_calls.clear();
  (void)forward(prompt_ids);
  std::vector<NormCall> second = std::move(g_norm_calls);
  vt::tenstorrent::SetRmsNormComposedDebugHookForTest(nullptr);
  unsetenv(kDeviceAttnEnv);

  MESSAGE("captured norm calls: first=", first.size(),
          " second=", second.size());
  REQUIRE(!first.empty());
  REQUIRE(first.size() == second.size());

  // (a) The first site is the embedding-fed layer-0 norm: its logical inputs
  // cannot depend on anything an earlier forward left behind.
  CHECK(first[0].rows == second[0].rows);
  CHECK(first[0].d == second[0].d);
  CHECK(SameBits(first[0].inv, second[0].inv));
  CHECK(SameBits(first[0].norm, second[0].norm));

  // (b) Every product equals the exact f32 product of its own logical
  // operands (the CPU reference), and (c) whenever the logical operands are
  // identical across the two calls the products must be identical too.
  size_t bad_oracle = 0, bad_repeat = 0, compared = 0;
  for (size_t i = 0; i < first.size(); ++i) {
    const NormCall& f = first[i];
    const NormCall& s = second[i];
    REQUIRE(f.rows == s.rows);
    REQUIRE(f.d == s.d);
    for (const NormCall* c : {&f, &s}) {
      bool ok = true;
      for (uint32_t r = 0; r < c->rows && ok; ++r) {
        for (uint32_t j = 0; j < c->d && ok; ++j) {
          const float expect = c->norm[size_t(r) * c->d + j] * c->inv[r];
          const float got = c->product[size_t(r) * c->d + j];
          if (std::memcmp(&expect, &got, sizeof(float)) != 0) {
            if (bad_oracle < 4)
              MESSAGE("oracle mismatch site=", i, " row=", r, " col=", j,
                      " expect=", expect, " got=", got);
            ok = false;
          }
        }
      }
      if (!ok) ++bad_oracle;
    }
    if (SameBits(f.inv, s.inv) && SameBits(f.norm, s.norm)) {
      ++compared;
      if (!SameBits(f.product, s.product)) {
        if (bad_repeat < 4) MESSAGE("repeat-product mismatch at site ", i);
        ++bad_repeat;
      }
    }
  }
  MESSAGE("oracle failures: ", bad_oracle, " repeat mismatches: ", bad_repeat,
          " compared sites: ", compared);
  CHECK(bad_oracle == 0);
  CHECK(bad_repeat == 0);
}

// ---- THE OUT-WRITE SLICE CANARY (red-first) --------------------------------
//
// The int8dot kernel's out write loop zero-fills a whole tile row and then
// writes every 4-column group up to tcols/4, ignoring the core's real width
// rowc (src/vt/tenstorrent/tenstorrent_keepquant.cpp:2084 vs :1957). The last
// active core therefore writes its all-zero pad groups past its slice: into the
// next row inside dev_out, and for the last row into whatever buffer the ttnn
// allocator placed after dev_out. On the measured dense-MLP shape that
// neighbour was the live committed gate buffer, whose face0 rows 0-1 of tiles
// 0-4 (160 bf16 elements) it zeroed before MoeSiluMul consumed them.
//
// WHY NO UNIT-LEVEL CANARY: dev_out is allocated inside the host dispatch
// (ttnn::empty at tenstorrent_keepquant.cpp:2701) and is never handed to the
// caller, and this backend test TU is deliberately free of internal tt-metal
// includes, so a test cannot place or inspect a canary next to it. The
// observable the corruption changes, without any new seam, is the existing
// FLINT_TT_W0_DUMP layer-0 gate sum: a clean forward is deterministic, so every
// repeated forward must print the SAME g sum. On this build the mutated
// (pre-fix) kernel read -14198.1 against -14213.871292; post-fix all four read
// the latter. The exact corrupted value is allocator-state dependent (the
// measured report's own run read -14127.841193), which is why the assertion is
// equality across forwards plus a loose band on the correct value.
//
// This runs order c (device arm twice) with a one-step chain, the sequence the
// measured report used (/tmp/flint-gate-writer-20261209/REPORT.md).
TEST_CASE("flint TT keep-quant: the int8dot out write stays inside the core "
          "slice (L0 gate sums identical across forwards)") {
  if (!std::filesystem::exists(kPublishedGguf)) {
    MESSAGE("SKIP: " << kPublishedGguf << " not mounted");
    return;
  }
  if (!TenstorrentPresent()) {
    MESSAGE("SKIP: no Tenstorrent device backend");
    return;
  }
  const char* keep_quant = std::getenv("VT_FLINT_KEEP_QUANT");
  REQUIRE(keep_quant != nullptr);
  REQUIRE(keep_quant[0] == '1');

  vllm::GgufFile gguf = vllm::GgufFile::Open(kPublishedGguf);
  const HfConfig config = vllm::FlintHfConfigFromGguf(gguf);
  const vllm::ModelRegistration& reg = vllm::ModelRegistry::Resolve(config);
  REQUIRE(reg.architecture == "FlintForCausalLM");
  reg.factory->parse_config(config);
  vllm::ModelSource source =
      vllm::ModelSource::FromGguf(gguf, vt::DeviceType::kTENSTORRENT);
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(config, source);
  REQUIRE(model != nullptr);

  vt::Backend& be = vt::GetBackend(vt::DeviceType::kTENSTORRENT);
  vt::Queue q = be.CreateQueue();
  reg.factory->prepare(*model, config, q);

  vllm::tok::Tokenizer tok = vllm::tok::Tokenizer::FromGguf(gguf);
  const std::vector<int32_t> prompt_ids =
      tok.Encode("The capital of France is");
  REQUIRE(!prompt_ids.empty());

  const std::unique_ptr<vllm::FlintWeights> cpu_ref_weights =
      std::make_unique<vllm::FlintWeights>(
          vllm::LoadFlintFromGguf(gguf, config));
  std::vector<int32_t> pos(prompt_ids.size());
  for (size_t i = 0; i < pos.size(); ++i)
    pos[i] = static_cast<int32_t>(i);
  const std::vector<float> cpu_first = vllm::FlintModel::Forward(
      prompt_ids, pos, *cpu_ref_weights, config);
  REQUIRE(!cpu_first.empty());

  // The dump is what makes the internal gate buffer observable; the device
  // attention arm is the measured sequence. Restore both whatever happens.
  const char* prev_dump = std::getenv("FLINT_TT_W0_DUMP");
  const std::string saved_dump =
      prev_dump != nullptr ? std::string(prev_dump) : std::string();
  const bool had_dump = prev_dump != nullptr;
  const char* prev_attn = std::getenv(kDeviceAttnEnv);
  const std::string saved_attn =
      prev_attn != nullptr ? std::string(prev_attn) : std::string();
  const bool had_attn = prev_attn != nullptr;
  ::setenv("FLINT_TT_W0_DUMP", "1", 1);
  ::setenv(kDeviceAttnEnv, "1", 1);
  std::fflush(stderr);
  const int saved_stderr = dup(fileno(stderr));
  char log_path[] = "/tmp/flint-tt-l0-XXXXXX";
  const int log_fd = mkstemp(log_path);
  REQUIRE(log_fd >= 0);
  REQUIRE(dup2(log_fd, fileno(stderr)) >= 0);
  RunArm(prompt_ids, cpu_first, config, q, *model, "perm-c-1-D", 1);
  RunArm(prompt_ids, cpu_first, config, q, *model, "perm-c-2-D", 1);
  std::fflush(stderr);
  REQUIRE(dup2(saved_stderr, fileno(stderr)) >= 0);
  close(saved_stderr);
  close(log_fd);
  if (had_dump) ::setenv("FLINT_TT_W0_DUMP", saved_dump.c_str(), 1);
  else ::unsetenv("FLINT_TT_W0_DUMP");
  if (had_attn) ::setenv(kDeviceAttnEnv, saved_attn.c_str(), 1);
  else ::unsetenv(kDeviceAttnEnv);

  // Parse the layer-0 gate sums (the "[FLINT-TT] L0 g sum=..." dump lines).
  std::vector<double> gate_sums;
  {
    std::ifstream in(log_path);
    std::string line;
    while (std::getline(in, line)) {
      char tag[16] = {0};
      double sum = 0.0, sumsq = 0.0;
      if (std::sscanf(line.c_str(), "[FLINT-TT] L0 %15s sum=%lf sumsq=%lf", tag,
                      &sum, &sumsq) == 3 &&
          std::string(tag) == "g") {
        gate_sums.push_back(sum);
      }
    }
  }
  std::remove(log_path);

  REQUIRE_MESSAGE(gate_sums.size() == 4,
                  "expected four L0 gate sums, read " << gate_sums.size());
  for (size_t i = 0; i < gate_sums.size(); ++i)
    MESSAGE("L0 gate sum[" << i << "] = " << gate_sums[i]);
  for (size_t i = 1; i < gate_sums.size(); ++i)
    CHECK_MESSAGE(gate_sums[i] == doctest::Approx(gate_sums[0]).epsilon(1e-9),
                  "forward " << i << " gate sum " << gate_sums[i]
                             << " differs from forward 0's " << gate_sums[0]
                             << " -- a previous GEMM wrote past its slice");
  // The recorded correct value for this artifact and prompt. The corruption
  // delta is ~86, so this tolerance separates it from reduction-order jitter.
  CHECK_MESSAGE(std::abs(gate_sums[0] - (-14213.871292)) < 0.5,
                "L0 gate sum " << gate_sums[0]
                               << " is not the recorded correct -14213.871292");
}
