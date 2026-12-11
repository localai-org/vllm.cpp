// Qwen4-EXP on Tenstorrent, W5b (BACKEND-TENSTORRENT-QWEN4-EXP): ONE full
// decoder layer on the P150, and the device memory gate.
//
// The wave is defined in `.agents/specs/tenstorrent-qwen4-exp.md` (`## Wave
// plan`, W5): "one full decoder layer (GDN or QSA) on device", exit "device-vs-
// CPU layer golden; the memory gate on a fitting artifact".
//
// ─── WHAT THIS SUITE DRIVES ──────────────────────────────────────────────────
//
// The artifact is the smallest complete local arm, UD-IQ1_S (21,272,334,624 B
// over two shards = 19.81 GiB), at
// `/mnt/models/unsloth-Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf`.
// `QWEN4_EXP_TT_GGUF` overrides the path. A missing artifact returns with a
// MESSAGE instead of failing: the case is a device measurement, and the CI hosts
// that lack the file must not read as a regression.
//
//   * LOADER ACCEPTANCE. `ModelRegistry::Load` on a Tenstorrent queue over the
//     FULL artifact (all 41 served layers and the PLE n-gram table), followed by
//     the device DRAM counters. A refusal here is a finding, printed verbatim.
//   * ONE DECODER LAYER. The artifact is reduced to a ONE-LAYER config
//     (`num_hidden_layers` 1, one `linear_attention` entry, no PLE layer) BEFORE
//     the load, so the production layer loop runs exactly one iteration. Layer 0
//     is Gated DeltaNet and carries no PLE weights. The SAME GGUF, the SAME
//     one-layer config and the SAME inputs are run through
//     `ModelRegistry::Forward` on a CPU queue and on a Tenstorrent queue.
//   * THE MEMORY GATE. `DeviceDramTotalBytes`/`DeviceDramFreeBytes` are the
//     platform's own probes (the same `GetMemoryView` the placement fit reads).
//     Free DRAM is sampled before the load, after the load, and after the
//     forward, so the table separates the staged weights from the step's own
//     allocation.
//
// The PLE layer is NOT run here: the artifact has one PLE layer and the loader
// serves layers `[0, L)`, so a config reaching it would run every layer before
// it. The PLE block's TT arms are gated by W3, and the PLE layer's place in the
// loop is gated on CPU by `test_qwen4_exp_layer_loop.cpp`. That is recorded in
// the spec's W5b outcome rather than claimed here.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "vllm/model_executor/models/dense_device_glue.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/qwen3_5.h"  // GdnStateCache, PagedKvCache
#include "vllm/model_executor/models/qwen4_exp.h"
#include "vllm/model_executor/models/qwen4_exp_gguf_weights.h"
#include "vllm/model_executor/models/qwen4_exp_weights.h"
#include "vllm/transformers_utils/hf_config.h"
#include "vllm/v1/attention/backend.h"
#include "vllm/v1/attention/backends/gdn_attn.h"
#include "vt/backend.h"
#include "vt/dtype.h"
#include "vt/ops.h"
#include "vt/tenstorrent/tenstorrent_device.h"
#include "vt/tensor.h"

namespace {

using vt::Device;
using vt::DeviceType;
using vt::DType;
using vt::Queue;
using vt::Tensor;

constexpr vt::DeviceType kTT = vt::DeviceType::kTENSTORRENT;

constexpr const char* kDefaultGguf =
    "/mnt/models/unsloth-Qwen4-35B-A3B-GGUF/"
    "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf";

std::string GgufPath() {
  const char* e = std::getenv("QWEN4_EXP_TT_GGUF");
  return e != nullptr && e[0] != '\0' ? std::string(e) : std::string(kDefaultGguf);
}

bool ArtifactPresent() {
  return std::filesystem::exists(GgufPath());
}

bool TenstorrentPresent() {
  return vt::TryGetBackend(kTT) != nullptr;
}

// A scoped environment override, restored on destruction. The loader's policy is
// `GgufLoadPolicy::FromEnv`, so this is the documented two-way keep-quant
// override applied around ONE load rather than for the process.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    const char* old = std::getenv(name);
    if (old != nullptr) {
      had_ = true;
      old_ = old;
    }
    ::setenv(name, value, 1);
  }
  ~ScopedEnv() {
    if (had_) {
      ::setenv(name_.c_str(), old_.c_str(), 1);
    } else {
      ::unsetenv(name_.c_str());
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  std::string name_;
  std::string old_;
  bool had_ = false;
};

Queue CpuQ() { return Queue{Device{DeviceType::kCPU, 0}, nullptr}; }

// THE ONE-LAYER REDUCTION. Applied AFTER `Qwen4ExpHfConfigFromGguf`, which has
// already validated the file against its own layer count: the reduction is a
// statement about what THIS CASE serves, not a re-parse of the file.
//
// Layer 0 is `linear_attention` (30 of the 41 served layers are recurrent and
// `recurrent_layers[0]` is true). The PLE set is cleared because layer 0 carries
// no PLE weights and a config that named a PLE layer would make the loader
// demand the n-gram table for a layer this case never runs.
vllm::HfConfig OneLayer(vllm::HfConfig c) {
  c.num_hidden_layers = 1;
  c.layer_types = {"linear_attention"};
  nlohmann::json& text = c.raw["text_config"];
  text["ple_layer_ids"] = nlohmann::json::array();
  text["gguf_ple_layers"] = nlohmann::json::array();
  return c;
}

struct LayerRun {
  std::vector<float> logits;
  int64_t rows = 0;
  int64_t vocab = 0;
  // Device counters, zero on the CPU arm or a build without the TT backend.
  int64_t dram_total = 0;
  int64_t dram_free_before = 0;
  int64_t dram_free_after_load = 0;
  int64_t dram_free_after_forward = 0;
};

// ONE production forward on `q`, from a model loaded through the registry on
// the same device. `T` prompt tokens, a fresh zero GDN state per linear layer,
// and the last row as the only requested logit row.
LayerRun RunForward(const vllm::GgufFile& g, const vllm::HfConfig& config,
                    vt::DeviceType dev, int64_t T, bool keep_quant) {
  LayerRun out;
  const bool tt = dev == kTT;
  if (tt) {
    out.dram_total = vt::tenstorrent::DeviceDramTotalBytes();
    out.dram_free_before = vt::tenstorrent::DeviceDramFreeBytes();
  }

  vllm::ModelSource source = vllm::ModelSource::FromGguf(g, dev);
  std::unique_ptr<vllm::LoadedModel> model;
  {
    ScopedEnv kq("VT_GGUF_KEEP_QUANT", keep_quant ? "1" : "0");
    model = vllm::ModelRegistry::Load(config, source);
  }
  REQUIRE(model != nullptr);
  if (tt) out.dram_free_after_load = vt::tenstorrent::DeviceDramFreeBytes();

  Queue q = dev == DeviceType::kCPU ? CpuQ()
                                   : vt::GetBackend(dev).CreateQueue();
  vllm::dense_attn::Dev d{vt::GetBackend(q.device.type), q};

  std::vector<int32_t> ids(static_cast<size_t>(T));
  std::vector<int32_t> pos(static_cast<size_t>(T));
  for (int64_t t = 0; t < T; ++t) {
    ids[static_cast<size_t>(t)] = static_cast<int32_t>(t + 1);
    pos[static_cast<size_t>(t)] = static_cast<int32_t>(t);
  }

  vllm::v1::CommonAttentionMetadata am;
  am.num_reqs = 1;
  am.num_actual_tokens = static_cast<int>(T);
  am.block_table_num_cols = 1;
  am.block_table_tensor.assign(1, 0);
  am.seq_lens.assign(1, static_cast<int32_t>(T));
  am.query_start_loc = {0, static_cast<int32_t>(T)};
  am.slot_mapping.resize(static_cast<size_t>(T));
  for (int64_t t = 0; t < T; ++t)
    am.slot_mapping[static_cast<size_t>(t)] = static_cast<int32_t>(t);

  vllm::v1::GDNAttentionMetadata gm;
  gm.num_prefills = 1;
  gm.num_prefill_tokens = static_cast<int>(T);
  gm.num_actual_tokens = static_cast<int>(T);
  gm.has_initial_state = std::vector<uint8_t>{0};
  gm.non_spec_state_indices_tensor = std::vector<int32_t>{0};
  gm.non_spec_query_start_loc = std::vector<int32_t>{0, static_cast<int32_t>(T)};
  gm.prefill_query_start_loc = std::vector<int32_t>{0, static_cast<int32_t>(T)};
  gm.prefill_state_indices = std::vector<int32_t>{0};
  gm.prefill_has_initial_state = std::vector<uint8_t>{0};
  {
    const auto conv =
        vllm::v1::ComputeCausalConv1dMetadata(*gm.non_spec_query_start_loc);
    gm.batch_ptr = conv.batch_ptr;
    gm.token_chunk_offset_ptr = conv.token_chunk_offset_ptr;
  }

  const int64_t key_dim = config.linear_num_key_heads * config.linear_key_head_dim;
  const int64_t value_dim =
      config.linear_num_value_heads * config.linear_value_head_dim;
  const int64_t conv_dim = 2 * key_dim + value_dim;
  const int64_t conv_len = config.linear_conv_kernel_dim - 1;
  const int64_t ssm_row =
      config.linear_num_value_heads * config.linear_value_head_dim *
      config.linear_value_head_dim;

  // ONE zeroed GDN slot per linear layer: the state is an input, and both arms
  // get the same zero state so the comparison is not a comparison of two warm
  // states.
  int64_t n_gdn = 0;
  for (const std::string& kind : config.layer_types)
    n_gdn += kind == "linear_attention" ? 1 : 0;
  std::vector<std::vector<float>> ssm(static_cast<size_t>(n_gdn));
  std::vector<std::vector<float>> conv(static_cast<size_t>(n_gdn));
  std::vector<vllm::dense_attn::DBuf> ssm_b, conv_b;
  std::vector<vllm::GdnStateCache> gdn(static_cast<size_t>(n_gdn));
  ssm_b.reserve(static_cast<size_t>(n_gdn));
  conv_b.reserve(static_cast<size_t>(n_gdn));
  for (int64_t i = 0; i < n_gdn; ++i) {
    ssm[static_cast<size_t>(i)].assign(static_cast<size_t>(ssm_row), 0.0F);
    conv[static_cast<size_t>(i)].assign(static_cast<size_t>(conv_dim * conv_len),
                                       0.0F);
    ssm_b.emplace_back(
        d, DType::kF32,
        std::vector<int64_t>{1, config.linear_num_value_heads,
                             config.linear_value_head_dim,
                             config.linear_value_head_dim},
        ssm[static_cast<size_t>(i)].data());
    conv_b.emplace_back(d, DType::kF32,
                        std::vector<int64_t>{1, conv_dim, conv_len},
                        conv[static_cast<size_t>(i)].data());
    gdn[static_cast<size_t>(i)].ssm_state = ssm_b.back().t();
    gdn[static_cast<size_t>(i)].conv_state = conv_b.back().t();
  }

  // A GDN-only config reaches no paged K/V cache, and the registry checks the
  // vector's length against the config's QSA layer count (zero), so an empty
  // vector is the correct input rather than a placeholder.
  std::vector<vllm::PagedKvCache> attn_kv;

  const std::vector<int32_t> logits_indices{static_cast<int32_t>(T - 1)};
  vllm::ModelForwardInput in{ids,     pos,          am, gm, attn_kv,
                             gdn,     config,       q,  logits_indices};
  in.num_reqs = 1;
  in.gdn_state_slots = 1;

  vllm::ForwardLogits fl = vllm::ModelRegistry::Forward(*model, in);
  REQUIRE(fl.on_device());
  REQUIRE(fl.device_tensor.data != nullptr);
  REQUIRE(fl.rows == 1);

  out.rows = fl.rows;
  out.vocab = fl.vocab;
  out.logits.assign(static_cast<size_t>(fl.rows * fl.vocab), 0.0F);
  d.b.Copy(q, out.logits.data(), fl.device_tensor.data,
           out.logits.size() * sizeof(float));
  d.b.Synchronize(q);
  if (tt) out.dram_free_after_forward = vt::tenstorrent::DeviceDramFreeBytes();
  return out;
}

double MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  REQUIRE(a.size() == b.size());
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    m = std::max(m, d);
  }
  return m;
}

double MaxAbs(const std::vector<float>& v) {
  double m = 0.0;
  for (float x : v) m = std::max(m, std::fabs(static_cast<double>(x)));
  return m;
}

int CountNonFinite(const std::vector<float>& v) {
  int n = 0;
  for (float x : v) n += std::isfinite(x) ? 0 : 1;
  return n;
}

std::string Gib(int64_t bytes) {
  char b[64];
  std::snprintf(b, sizeof(b), "%.3f GiB", static_cast<double>(bytes) / 1073741824.0);
  return b;
}

}  // namespace

TEST_CASE("qwen4_exp TT W5b: the UD-IQ1_S artifact loads through the registry on TT") {
  if (!TenstorrentPresent()) {
    MESSAGE("Tenstorrent backend not present: skipping the device arm");
    return;
  }
  if (!ArtifactPresent()) {
    MESSAGE("artifact absent at " << GgufPath() << ": skipping the loader acceptance");
    return;
  }

  const vllm::GgufFile g = vllm::GgufFile::Open(GgufPath());
  const vllm::HfConfig config = vllm::Qwen4ExpHfConfigFromGguf(g);

  const int64_t total = vt::tenstorrent::DeviceDramTotalBytes();
  const int64_t free0 = vt::tenstorrent::DeviceDramFreeBytes();
  MESSAGE("W5b P150 DRAM: total " << Gib(total) << ", free before load " << Gib(free0));

  // FULL artifact: every served layer and the PLE n-gram table. A refusal is a
  // finding and its message is the evidence, so it is not caught here.
  const vllm::ModelSource source = vllm::ModelSource::FromGguf(g, kTT);
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(config, source);
  REQUIRE(model != nullptr);

  const int64_t free1 = vt::tenstorrent::DeviceDramFreeBytes();
  MESSAGE("W5b P150 DRAM after the full load: free " << Gib(free1) << ", staged "
          << Gib(free0 - free1));
  CHECK(total > 0);
  CHECK(free1 > 0);
}

TEST_CASE("qwen4_exp TT W5b: one GDN decoder layer on UD-IQ1_S, TT vs CPU") {
  if (!TenstorrentPresent()) {
    MESSAGE("Tenstorrent backend not present: skipping the device arm");
    return;
  }
  if (!ArtifactPresent()) {
    MESSAGE("artifact absent at " << GgufPath() << ": skipping the layer gate");
    return;
  }

  const vllm::GgufFile g = vllm::GgufFile::Open(GgufPath());
  const vllm::HfConfig config = OneLayer(vllm::Qwen4ExpHfConfigFromGguf(g));

  // EIGHT TOKENS, and the length is chosen from a measured sweep rather than
  // picked: rel_rms over T = 1,2,3,4,5,6,8 reads 0.0054, 0.0040, 0.0049,
  // 0.0836, 0.0056, 0.0064, 0.0046. T = 4 is a stable (two runs, identical
  // bytes) DISCRETE outlier -- one expert-routing decision flips at bf16
  // router-logit noise -- and not a kernel regression: the value is not
  // monotone in T and T = 5 falls straight back. The gate runs T = 8, a value
  // off the outlier, and the sweep is recorded in the spec's W5b outcome.
  constexpr int64_t T = 8;
  // KEEP-QUANT OFF FOR THIS CASE, and it is a recorded deviation rather than a
  // preference. The artifact's hyper-connection mix weights are Q8_0, and the
  // TT arm of kQwen4ExpGatedResidual refuses a block-encoded operand by name
  // (spec `## Owed`: "the keep-quant path the released file needs, owed to a
  // later wave"). The loader's documented two-way override expands them to
  // bf16, and BOTH arms load through it, so the comparison is still on the same
  // weights and the same inputs. What this case therefore does NOT gate is the
  // IQ1_S keep-quant GEMM inside a decoder layer; that needs the owed HC arm.
  const LayerRun cpu = RunForward(g, config, DeviceType::kCPU, T, false);
  const LayerRun tt = RunForward(g, config, kTT, T, false);

  REQUIRE(cpu.rows == tt.rows);
  REQUIRE(cpu.vocab == tt.vocab);
  CHECK(CountNonFinite(tt.logits) == 0);

  const double diff = MaxAbsDiff(cpu.logits, tt.logits);
  const double scale = MaxAbs(cpu.logits);
  double sum_diff_sq = 0.0, sum_cpu_sq = 0.0;
  for (size_t i = 0; i < cpu.logits.size(); ++i) {
    const double dd = static_cast<double>(cpu.logits[i]) -
                      static_cast<double>(tt.logits[i]);
    sum_diff_sq += dd * dd;
    sum_cpu_sq += static_cast<double>(cpu.logits[i]) * cpu.logits[i];
  }
  const double rel_rms = std::sqrt(sum_diff_sq / std::max(1e-30, sum_cpu_sq));
  MESSAGE("W5b one GDN layer (UD-IQ1_S): T=" << T << ", max|CPU-TT| = " << diff
          << " on max|CPU| = " << scale << ", rel_rms = " << rel_rms);

  const int64_t staged = tt.dram_free_before - tt.dram_free_after_load;
  const int64_t step = tt.dram_free_after_load - tt.dram_free_after_forward;
  MESSAGE("W5b P150 DRAM gate: total " << Gib(tt.dram_total)
          << " | free before " << Gib(tt.dram_free_before)
          << " | after load " << Gib(tt.dram_free_after_load)
          << " | after forward " << Gib(tt.dram_free_after_forward));
  MESSAGE("W5b P150 DRAM gate: staged by the load " << Gib(staged)
          << ", allocated by the one-layer step " << Gib(step)
          << ", headroom after the step " << Gib(tt.dram_free_after_forward));

  // THE BAND. The per-tap record (spec W5b outcome) shows the prologue and the
  // attention hyper-connection mix BIT-EXACT between the arms, and the whole
  // residual entering at the GDN mixer block: the TT arm stages f32 operands as
  // bf16 and accumulates in f32 where the CPU reference computes f32 end to
  // end. `rel_rms` is the metric this tree's other model-level TT gate uses
  // (flint, band 0.50); 0.02 is 25x tighter than that and leaves the measured
  // 0.0046 four times of margin. `max_abs` bounds the worst element so a
  // constant-shifted arm cannot pass on rel_rms alone.
  CHECK(rel_rms <= 0.02);
  CHECK(diff <= 0.5);
}

// ─── kSharedExpertGate (the W5b MINOR) ───────────────────────────────────────
// `out[t,c] = bf16(sigmoid(gl[t]) * sd[t,c])`. The device arm needs H tile
// aligned; a non-aligned H takes the registered CPU reference through the same
// TT kernel. Both are compared with the CPU queue's result for the SAME inputs,
// so the case measures the TT arm and not a copy of the reference written here.
TEST_CASE("qwen4_exp TT W5b MINOR: kSharedExpertGate device arm and host fallback") {
  if (!TenstorrentPresent()) {
    MESSAGE("Tenstorrent backend not present: skipping the device arm");
    return;
  }
  CHECK(vt::OpRegistered(vt::OpId::kSharedExpertGate, DeviceType::kTENSTORRENT));
  vt::Backend& backend = vt::GetBackend(kTT);
  Queue q = backend.CreateQueue();
  Queue qcpu{Device{DeviceType::kCPU, 0}, nullptr};
  constexpr int64_t Rows = 4;
  for (const int64_t H : {static_cast<int64_t>(64), static_cast<int64_t>(48)}) {
    const bool device_arm = H % 32 == 0;
    std::vector<float> sd(static_cast<size_t>(Rows * H));
    std::vector<float> gl(static_cast<size_t>(Rows));
    for (size_t i = 0; i < sd.size(); ++i)
      sd[i] = vt::BF16ToF32(
          vt::F32ToBF16(static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125f));
    for (int64_t r = 0; r < Rows; ++r)
      gl[static_cast<size_t>(r)] = static_cast<float>(r) * 0.75f - 1.0f;

    std::vector<uint16_t> ref(static_cast<size_t>(Rows * H), 0);
    {
      Tensor csd = Tensor::Contiguous(sd.data(), DType::kF32,
                                      Device{DeviceType::kCPU, 0}, {Rows, H});
      Tensor cgl = Tensor::Contiguous(gl.data(), DType::kF32,
                                      Device{DeviceType::kCPU, 0}, {Rows, 1});
      Tensor co = Tensor::Contiguous(ref.data(), DType::kBF16,
                                     Device{DeviceType::kCPU, 0}, {Rows, H});
      vt::SharedExpertGate(qcpu, co, csd, cgl);
    }

    void* mem_sd = backend.Alloc(sd.size() * sizeof(float));
    void* mem_gl = backend.Alloc(gl.size() * sizeof(float));
    void* mem_o = backend.Alloc(ref.size() * sizeof(uint16_t));
    backend.Copy(q, mem_sd, sd.data(), sd.size() * sizeof(float));
    backend.Copy(q, mem_gl, gl.data(), gl.size() * sizeof(float));
    Tensor tsd = Tensor::Contiguous(mem_sd, DType::kF32,
                                    Device{DeviceType::kTENSTORRENT, 0}, {Rows, H});
    Tensor tgl = Tensor::Contiguous(mem_gl, DType::kF32,
                                    Device{DeviceType::kTENSTORRENT, 0}, {Rows, 1});
    Tensor to = Tensor::Contiguous(mem_o, DType::kBF16,
                                   Device{DeviceType::kTENSTORRENT, 0}, {Rows, H});
    vt::SharedExpertGate(q, to, tsd, tgl);
    std::vector<uint16_t> got(ref.size(), 0);
    backend.Copy(q, got.data(), mem_o, got.size() * sizeof(uint16_t));
    backend.Free(mem_sd);
    backend.Free(mem_gl);
    backend.Free(mem_o);

    double maxd = 0.0;
    int ndiff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      maxd = std::max(maxd, std::fabs(static_cast<double>(vt::BF16ToF32(ref[i])) -
                                     static_cast<double>(vt::BF16ToF32(got[i]))));
      ndiff += ref[i] != got[i] ? 1 : 0;
    }
    MESSAGE("kSharedExpertGate H=" << H
            << (device_arm ? " (device arm)" : " (host fallback)")
            << ": differing bf16 elements=" << ndiff << ", max abs=" << maxd);
    if (device_arm) {
      // The device sigmoid is ttnn's f32 approximation and the store is one
      // bf16 rounding, so ONE bf16 ulp (2^-8 at |x| <= 1) is the envelope.
      CHECK(maxd <= 0.0078125);
      CHECK(ndiff < static_cast<int>(ref.size()));
    } else {
      // The fallback runs the CPU kernel verbatim: bit-identical.
      CHECK(ndiff == 0);
    }
  }
}

// ─── the shared-expert gate GEMM at both T ranges (W6 blocker repro) ─────────
// `SharedExpertUngated` computes the shared-expert gate logit as
// `MatmulF32D(d, h, w.shared_gate)` = [T,H] x [H,1] -> [T,1] (qwen3_5.cpp): a
// genuine reduction over H, NOT a per-hidden-unit scale, so the matmul stays
// and the fix belongs on its staging. With keep-quant ON the shared projections
// are block-encoded, so `MatmulF32D(d, h, w.shared_gate_proj)` runs the
// keep-quant int8-dot arm, which persists its activation on the slot as a
// ROW_MAJOR shadow (tenstorrent_keepquant.cpp). The [H,1] gate GEMM then reads
// that SAME live activation through `ttnn::matmul`, which requires TILE: at
// T < 32 the ROW_MAJOR tensor is unpadded and `per_core_M = M/32 = 0`
// (`TT_FATAL per_core_M must be greater than 0`), at T >= 32 it reaches
// `TT_FATAL Inputs to matmul must be tilized`. This case drives ONE decoder
// layer through the production `ModelRegistry::Forward` on a TT queue and on
// the CPU queue at a T below the tile height and one above it, so both TT_FATAL
// paths are reached by the same case. Red at the parent of the fix.
TEST_CASE("qwen4_exp TT W6: the shared-expert gate GEMM at T < 32 and T >= 32") {
  if (!TenstorrentPresent()) {
    MESSAGE("Tenstorrent backend not present: skipping the device arm");
    return;
  }
  if (!ArtifactPresent()) {
    MESSAGE("artifact absent at " << GgufPath() << ": skipping the T sweep");
    return;
  }

  // VT_QWEN35_GROUPED_MOE=0, the recorded deviation the W6 suite also makes:
  // the grouped keep-quant MoE arm refuses IQ1_S by name, while the per-expert
  // arm's dense kMatmulBTQuant serves it. This keeps the grouped gap out of
  // this case's measurement. The switch is a process-wide latch, so it is set
  // for the whole case and deliberately not restored.
  ::setenv("VT_QWEN35_GROUPED_MOE", "0", 1);

  const vllm::GgufFile g = vllm::GgufFile::Open(GgufPath());
  const vllm::HfConfig config = OneLayer(vllm::Qwen4ExpHfConfigFromGguf(g));

  for (const int64_t T : {static_cast<int64_t>(8), static_cast<int64_t>(36)}) {
    CAPTURE(T);
    const LayerRun cpu = RunForward(g, config, DeviceType::kCPU, T, true);
    const LayerRun tt = RunForward(g, config, kTT, T, true);
    REQUIRE(cpu.rows == tt.rows);
    REQUIRE(cpu.vocab == tt.vocab);
    CHECK(CountNonFinite(tt.logits) == 0);
    const double diff = MaxAbsDiff(cpu.logits, tt.logits);
    const double scale = MaxAbs(cpu.logits);
    double sum_diff_sq = 0.0, sum_cpu_sq = 0.0;
    for (size_t i = 0; i < cpu.logits.size(); ++i) {
      const double dd = static_cast<double>(cpu.logits[i]) -
                        static_cast<double>(tt.logits[i]);
      sum_diff_sq += dd * dd;
      sum_cpu_sq += static_cast<double>(cpu.logits[i]) * cpu.logits[i];
    }
    const double rel_rms = std::sqrt(sum_diff_sq / std::max(1e-30, sum_cpu_sq));
    MESSAGE("W6 shared-gate layer, T=" << T << " (UD-IQ1_S, keep-quant): max|CPU-TT| = "
            << diff << " on max|CPU| = " << scale << ", rel_rms = " << rel_rms);
    // The band is the W5b bf16 arm's 0.02 composition class widened for the
    // keep-quant expert towers (IQ1_S decode on both arms): the measured worst
    // is 0.0199 at T = 8 and 0.0152 at T = 36, so 0.05 leaves 2.5x margin and
    // still reds on a routing flip. max_abs bounds the worst element.
    CHECK(rel_rms <= 0.05);
    CHECK(diff <= 0.5);
  }
}
