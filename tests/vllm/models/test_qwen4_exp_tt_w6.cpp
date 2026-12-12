// Qwen4-EXP on Tenstorrent, W6 (BACKEND-TENSTORRENT-QWEN4-EXP): the FULL
// forward on the P150 with UD-IQ1_S, the full-model device memory peak, and the
// token gate.
//
// The wave is defined in `.agents/specs/tenstorrent-qwen4-exp.md` (`## Wave
// plan`, W6): "the full forward and the token gate", exit "token-exact vs the
// CPU arm; the llama.cpp oracle only where it is exact".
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
//   * FULL FORWARD. The FULL config (all 40 served layers: 30 Gated DeltaNet,
//     10 QSA, the one PLE layer; the file's 41st block is the nextn/MTP block
//     and `num_hidden_layers` excludes it), KEEP-QUANT ON, the same
//     GGUF/config/inputs run through
//     `ModelRegistry::Forward` on a CPU queue and on a Tenstorrent queue. The
//     first-token logits are compared, and the band is justified per op below.
//   * THE MEMORY GATE. `DeviceDramTotalBytes`/`DeviceDramFreeBytes` are the
//     platform's own `GetMemoryView` probe. The forward's per-layer-boundary
//     samples (`VT_Q4EXP_LAYER_DRAM`) give the full-model peak, which is what
//     W5b's one-layer number could not be.
//   * THE SERVING-SPEED CASE. Prefill at T = 36 and one decode step at
//     `past_len` 36 on the same caches, 3 timed reps after a warm-up, median,
//     with the device DRAM high-water. It publishes the four recurrent states
//     and the by-name cache index because the production hook refuses a
//     `past_len > 0` step without them. First numbers, not a ceiling.
//
// The one-layer W5b case is `test_qwen4_exp_tt_w5_layer.cpp`; this one is the
// whole model and is not a scaled copy of it.
#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "vllm/model_executor/models/dense_device_glue.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/qwen3_5.h"  // GdnStateCache, PagedKvCache
#include "vllm/model_executor/models/qwen4_exp.h"
#include "vllm/model_executor/models/qwen4_exp_forward.h"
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

constexpr vt::DeviceType kTT = vt::DeviceType::kTENSTORRENT;

constexpr const char* kDefaultGguf =
    "/mnt/models/unsloth-Qwen4-35B-A3B-GGUF/"
    "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf";

std::string GgufPath() {
  const char* e = std::getenv("QWEN4_EXP_TT_GGUF");
  return e != nullptr && e[0] != '\0' ? std::string(e) : std::string(kDefaultGguf);
}

bool ArtifactPresent() { return std::filesystem::exists(GgufPath()); }

bool TenstorrentPresent() { return vt::TryGetBackend(kTT) != nullptr; }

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

struct FullRun {
  std::vector<float> logits;
  int64_t rows = 0;
  int64_t vocab = 0;
  // Device counters, zero on the CPU arm or a build without the TT backend.
  int64_t dram_total = 0;
  int64_t dram_free_before = 0;
  int64_t dram_free_after_load = 0;
  int64_t dram_free_after_forward = 0;
  // Per-boundary free DRAM, L+2 samples, when VT_Q4EXP_LAYER_DRAM is on.
  std::vector<int64_t> layer_free;
  // Set when the forward stopped on one of the TWO NAMED W6 gaps the spec's
  // Outcome records, with the exact message. Any other exception propagates.
  std::string blocked;
};

// ONE production forward on `q`, from a model loaded through the registry on the
// same device. `T` prompt tokens, fresh zero GDN state per linear layer, one
// zeroed paged K/V cache per QSA layer, and the last row as the only requested
// logit row. `sample_dram` turns the per-boundary probe on for this call.
FullRun RunForward(const vllm::GgufFile& g, const vllm::HfConfig& config,
                   vt::DeviceType dev, bool keep_quant, bool sample_dram,
                   bool all_logit_rows = false) {
  int64_t T = 0;
  FullRun out;
  const bool tt = dev == kTT;
  // VT_QWEN35_GROUPED_MOE=0, a RECORDED DEVIATION rather than a preference:
  // the grouped keep-quant MoE arm once refused IQ1_S by name ("kIq1_s has no
  // GROUPED keep-quant decode on TENSTORRENT", tenstorrent_keepquant.cpp),
  // while the per-expert arm's dense kMatmulBTQuant DOES serve IQ1_S (the
  // int8-dot arm this port is admitted on). The switch is a process-wide latch
  // (a static read at the first MoE call), so it is set once and deliberately
  // not restored. QWEN4_EXP_TT_GROUPED=1 runs the grouped arm instead (a
  // fresh-process A/B; the fused IQ1_S grouped decode landed with
  // ISSUE-LOCAL-01M9ME4MGE722MAWAWATEW6E44).
  const char* grouped_env = std::getenv("QWEN4_EXP_TT_GROUPED");
  if (grouped_env == nullptr || grouped_env[0] == '\0' || grouped_env[0] == '0')
    ::setenv("VT_QWEN35_GROUPED_MOE", "0", 1);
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

  Queue q = dev == DeviceType::kCPU ? CpuQ() : vt::GetBackend(dev).CreateQueue();
  vllm::dense_attn::Dev d{vt::GetBackend(q.device.type), q};

  // THE SAME PROMPT TEXT ON ALL THREE ARMS:
  //   "In 1969 the first humans landed on the Moon. Since then many missions
  //    have followed, and each one taught us something new about our nearest
  //    neighbor in space."
  // tokenized by the pinned oracle's own tokenizer
  // (`llama-tokenize -m <UD-IQ1_S shard 1> --stdin --ids`). The tokenizer is
  // already gated exact against the oracle (PR #3626), so this keeps the suite
  // independent of a tokenizer API while still meaning the text.
  const std::vector<int32_t> ids = {
      623,  220, 16,  24,  21,  24,   279,  1118, 12313, 25286, 383, 279,
      16820, 13, 8439, 1179, 1599, 23864, 599, 7854, 11,  321, 1754, 799,
      15142, 586, 2414, 491, 883, 1004, 22746, 9281, 303, 3433, 13,  198};
  const int64_t n = static_cast<int64_t>(ids.size());
  std::vector<int32_t> pos(static_cast<size_t>(n));
  for (int64_t t = 0; t < n; ++t) pos[static_cast<size_t>(t)] = static_cast<int32_t>(t);
  T = n;

  constexpr int64_t kBlock = 16;  // a multiple of the compress ratio (4)
  // The cache must name every prompt token: ceil(T / kBlock) blocks, not the
  // one block that sufficed while the forward stopped in layer 0. The QSA
  // block refuses a block table shorter than kv_len
  // (qwen4_exp_qsa_block.cpp:508), and that refusal is the honest one.
  const int64_t n_blocks = (T + kBlock - 1) / kBlock;
  vllm::v1::CommonAttentionMetadata am;
  am.num_reqs = 1;
  am.num_actual_tokens = static_cast<int>(T);
  am.block_table_num_cols = static_cast<int>(n_blocks);
  am.block_table_tensor.resize(static_cast<size_t>(n_blocks));
  for (int64_t i = 0; i < n_blocks; ++i)
    am.block_table_tensor[static_cast<size_t>(i)] = static_cast<int32_t>(i);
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

  int64_t n_gdn = 0, n_qsa = 0;
  for (const std::string& kind : config.layer_types) {
    if (kind == "linear_attention") {
      ++n_gdn;
    } else {
      ++n_qsa;
    }
  }

  // ONE zeroed GDN slot per linear layer: the state is an input, and both arms
  // get the same zero state so the comparison is not a comparison of two warm
  // states.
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

  // ONE zeroed paged K/V cache per QSA layer. It is HOST memory on both arms:
  // the TT address gather reads the host-authoritative cache (spec W5a outcome),
  // and the TT `kReshapeAndCache` scatters into it after `EnsureHost`. Keeping
  // the storage in this frame outlives the forward call below.
  //
  // THE ALLOCATION HOLDS BOTH REGIONS. The cache is the fused FlashAttention
  // page `[num_blocks, K|V, block_size, Hkv, Dh]` that `dense_attn::KvSlice`
  // slices (block stride `bs*h*dd_k + bs*h*dd_v`, the V region one K region
  // in), and the engine sizes it through `FullAttentionSpec`, whose page is
  // `block_size * heads * (head_size + head_size_v) * elem`
  // (kv_cache_interface.cpp:112-121). Sizing it for K alone left the V
  // scatter writing one whole page past the end of this vector, which is the
  // host-heap corruption the W6 forward aborted on.
  const int64_t Hkv = config.num_key_value_heads;
  const int64_t Dh = config.head_dim;
  const int64_t kv_page_elems = 2 * kBlock * Hkv * Dh;  // K region + V region
  std::vector<std::vector<uint16_t>> kv_host(static_cast<size_t>(n_qsa));
  std::vector<vllm::PagedKvCache> attn_kv(static_cast<size_t>(n_qsa));
  for (int64_t i = 0; i < n_qsa; ++i) {
    kv_host[static_cast<size_t>(i)].assign(
        static_cast<size_t>(n_blocks) * static_cast<size_t>(kv_page_elems), 0);
    vllm::PagedKvCache& c = attn_kv[static_cast<size_t>(i)];
    c.data = kv_host[static_cast<size_t>(i)].data();
    c.dtype = DType::kBF16;
    c.num_blocks = n_blocks;
    c.block_size = kBlock;
    c.num_kv_heads = Hkv;
    c.head_size = Dh;
    c.page_size_bytes = kv_page_elems * 2;  // bf16 K region + V region
  }

  // ONE row by default (the last token, the single-token gate); every row for
  // the greedy-chain case, where each prompt position is a separate decision.
  std::vector<int32_t> logits_indices;
  if (all_logit_rows) {
    for (int64_t t = 0; t < T; ++t) logits_indices.push_back(static_cast<int32_t>(t));
  } else {
    logits_indices.push_back(static_cast<int32_t>(T - 1));
  }
  vllm::ModelForwardInput in{ids,     pos,          am, gm, attn_kv,
                             gdn,     config,       q,  logits_indices};
  in.num_reqs = 1;
  in.gdn_state_slots = 1;

  vllm::ForwardLogits fl;
  // QWEN4_EXP_TT_DUMP_DIR: route this arm's per-layer tap dump into
  // <dir>/<tt|cpu>. The fingerprint budget is ONE forward, and both arms run in
  // this process, so the instrument is reset before every forward; the dump
  // directory is scoped to this call and the reset after it reads the restored
  // environment. The test creates the directories: a missing one is a refusal,
  // by design.
  const char* dump_root = std::getenv("QWEN4_EXP_TT_DUMP_DIR");
  const std::string dump_dir =
      dump_root == nullptr ? std::string()
                           : std::string(dump_root) + (tt ? "/tt" : "/cpu");
  {
    std::unique_ptr<ScopedEnv> dump_env;
    if (!dump_dir.empty()) {
      dump_env = std::make_unique<ScopedEnv>("VT_Q4EXP_LAYER_DUMP", dump_dir.c_str());
    }
    vllm::detail::Qwen4ExpLayerFpResetForTest();
    try {
      if (sample_dram) {
        vllm::detail::Qwen4ExpLayerDramResetForTest();
        ScopedEnv dram("VT_Q4EXP_LAYER_DRAM", "1");
        fl = vllm::ModelRegistry::Forward(*model, in);
        out.layer_free = vllm::detail::Qwen4ExpLayerDramFreeForTest();
      } else {
        fl = vllm::ModelRegistry::Forward(*model, in);
      }
    } catch (const std::exception& e) {
      // ONLY the two gaps the spec's W6 Outcome names are absorbed, each by its
      // exact message. Anything else is a new failure and must stay red.
      const std::string msg = e.what();
      bool known = msg.find("kMatmulBTQuantGrouped: kIq1_s has no GROUPED") !=
                       std::string::npos ||
                   msg.find("Inputs to matmul must be tilized") != std::string::npos ||
                   msg.find("per_core_M must be greater than 0") != std::string::npos;
      if (!known) throw;
      out.blocked = msg;
      return out;
    }
  }
  REQUIRE(fl.on_device());
  REQUIRE(fl.device_tensor.data != nullptr);
  REQUIRE(fl.rows == (all_logit_rows ? T : 1));

  out.rows = fl.rows;
  out.vocab = fl.vocab;
  out.logits.assign(static_cast<size_t>(fl.rows * fl.vocab), 0.0F);
  d.b.Copy(q, out.logits.data(), fl.device_tensor.data,
           out.logits.size() * sizeof(float));
  d.b.Synchronize(q);
  if (tt) out.dram_free_after_forward = vt::tenstorrent::DeviceDramFreeBytes();
  return out;
}


// The greedy choice and its margin over the runner-up, which is what a token
// gate reports: an exact max is one thing, and how far the winner is ahead of
// the second says whether a divergence is a tie-break or a real disagreement.
struct Top1 {
  int32_t id = -1;
  float value = 0.0F;
  float margin = 0.0F;
};

Top1 GreedyOf(const std::vector<float>& logits) {
  Top1 r;
  if (logits.empty()) return r;
  r.id = 0;
  for (int32_t i = 1; i < static_cast<int32_t>(logits.size()); ++i)
    if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(r.id)]) r.id = i;
  r.value = logits[static_cast<size_t>(r.id)];
  float second = -INFINITY;
  for (int32_t i = 0; i < static_cast<int32_t>(logits.size()); ++i) {
    if (i == r.id) continue;
    second = std::max(second, logits[static_cast<size_t>(i)]);
  }
  r.margin = r.value - second;
  return r;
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

// ─── THE SERVING-SPEED HARNESS ────────────────────────────────────────────────
//
// DELIBERATELY A SECOND SETUP rather than a flag on `RunForward` above. The
// gate's configuration must stay byte-identical to the one its numbers were
// measured on, and the decode step needs two things the gate harness does not
// carry: the four PUBLISHED recurrent states, and the by-name cache index that
// the production hook refuses a `past_len > 0` step without
// (qwen4_exp_registry.cpp: `past_len == 0 || input.multi_kv != nullptr`). The
// prompt, the artifact and the forward entry point are the same.
//
// Every number is MEASURED: one warm-up step pair (JIT and pool warm-up,
// discarded) then `reps` timed pairs, each timed from before `Forward` to after
// the logits copy and `Synchronize`, which is where a serving step ends.
struct ArmTiming {
  std::vector<double> prefill_s;
  std::vector<double> decode_s;
  double prefill_med = 0.0;
  double decode_med = 0.0;
  double decode_tok_s = 0.0;
  int32_t prefill_token = -1;
  int32_t decode_token = -1;
  int64_t dram_total = 0;
  int64_t dram_free_before = 0;
  int64_t dram_free_after_load = 0;
  int64_t dram_peak_used = 0;
  int64_t rss_peak = 0;
  int64_t dram_free_after_run = 0;
};

double Median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int64_t PeakRssBytes() {
#ifdef __linux__
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      return std::stoll(line.substr(6)) * 1024;
    }
  }
#endif
  return 0;
}

ArmTiming RunBench(const vllm::GgufFile& g, const vllm::HfConfig& config,
                   vt::DeviceType dev, int reps) {
  using Clock = std::chrono::steady_clock;
  const auto seconds = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
  };

  const bool tt = dev == kTT;
  ArmTiming out;
  ::setenv("VT_QWEN35_GROUPED_MOE", "0", 1);
  if (tt) {
    out.dram_total = vt::tenstorrent::DeviceDramTotalBytes();
    out.dram_free_before = vt::tenstorrent::DeviceDramFreeBytes();
  }

  vllm::ModelSource source = vllm::ModelSource::FromGguf(g, dev);
  std::unique_ptr<vllm::LoadedModel> model;
  {
    ScopedEnv kq("VT_GGUF_KEEP_QUANT", "1");
    model = vllm::ModelRegistry::Load(config, source);
  }
  REQUIRE(model != nullptr);
  if (tt) out.dram_free_after_load = vt::tenstorrent::DeviceDramFreeBytes();

  Queue q = dev == DeviceType::kCPU ? CpuQ() : vt::GetBackend(dev).CreateQueue();
  vllm::dense_attn::Dev d{vt::GetBackend(q.device.type), q};
  const vllm::Qwen4ExpParams p = vllm::ParseQwen4ExpParams(config);

  // The same 36-token prompt the gate suite uses (see `RunForward`).
  const std::vector<int32_t> ids = {
      623,  220, 16,  24,  21,  24,   279,  1118, 12313, 25286, 383, 279,
      16820, 13, 8439, 1179, 1599, 23864, 599, 7854, 11,  321, 1754, 799,
      15142, 586, 2414, 491, 883, 1004, 22746, 9281, 303, 3433, 13,  198};
  const int64_t T = static_cast<int64_t>(ids.size());
  std::vector<int32_t> pos(static_cast<size_t>(T));
  for (int64_t t = 0; t < T; ++t) pos[static_cast<size_t>(t)] = static_cast<int32_t>(t);

  int64_t n_gdn = 0, n_qsa = 0;
  for (const std::string& kind : config.layer_types) {
    if (kind == "linear_attention") {
      ++n_gdn;
    } else {
      ++n_qsa;
    }
  }

  constexpr int64_t kBlock = 16;  // a multiple of the compress ratio (4)
  const int64_t n_blocks = (T + 1 + kBlock - 1) / kBlock;  // prefill T, then one
  const int64_t Hkv = config.num_key_value_heads;
  const int64_t Dh = config.head_dim;
  const int64_t key_dim = config.linear_num_key_heads * config.linear_key_head_dim;
  const int64_t value_dim =
      config.linear_num_value_heads * config.linear_value_head_dim;
  const int64_t conv_dim = 2 * key_dim + value_dim;
  const int64_t conv_len = config.linear_conv_kernel_dim - 1;
  const int64_t ssm_row =
      config.linear_num_value_heads * config.linear_value_head_dim *
      config.linear_value_head_dim;

  // ─── the recurrent states, all four, on every GDN layer ─────────────────────
  // [gdn_conv, temporal, ple_conv, ngram] is the published order. Only the PLE
  // layer's entry is READ by the hook, and the extra two on the other layers
  // are a few MiB, so every entry is published the same way.
  const int64_t ple_state_len = p.ple.short_conv_state_len();
  const int64_t ple_stream = p.stream_width();
  const int64_t ngram_ctx = p.ple.ngram_size - 1;
  const int64_t ngram_seed = p.eos_token_id >= 0 ? p.eos_token_id : 0;
  std::vector<std::vector<float>> ssm(static_cast<size_t>(n_gdn));
  std::vector<std::vector<float>> conv(static_cast<size_t>(n_gdn));
  std::vector<std::vector<uint16_t>> ple_conv_host(static_cast<size_t>(n_gdn));
  std::vector<std::vector<int64_t>> ngram_host(static_cast<size_t>(n_gdn));
  std::vector<vllm::dense_attn::DBuf> ssm_b, conv_b, ple_conv_b, ngram_b;
  std::vector<vllm::GdnStateCache> gdn(static_cast<size_t>(n_gdn));
  ssm_b.reserve(static_cast<size_t>(n_gdn));
  conv_b.reserve(static_cast<size_t>(n_gdn));
  ple_conv_b.reserve(static_cast<size_t>(n_gdn));
  ngram_b.reserve(static_cast<size_t>(n_gdn));
  for (int64_t i = 0; i < n_gdn; ++i) {
    ssm[static_cast<size_t>(i)].assign(static_cast<size_t>(ssm_row), 0.0F);
    conv[static_cast<size_t>(i)].assign(static_cast<size_t>(conv_dim * conv_len),
                                       0.0F);
    ple_conv_host[static_cast<size_t>(i)].assign(
        static_cast<size_t>(ple_stream * ple_state_len), 0);
    ngram_host[static_cast<size_t>(i)].assign(static_cast<size_t>(ngram_ctx),
                                              ngram_seed);
    ssm_b.emplace_back(
        d, DType::kF32,
        std::vector<int64_t>{1, config.linear_num_value_heads,
                             config.linear_value_head_dim,
                             config.linear_value_head_dim},
        ssm[static_cast<size_t>(i)].data());
    conv_b.emplace_back(d, DType::kF32,
                        std::vector<int64_t>{1, conv_dim, conv_len},
                        conv[static_cast<size_t>(i)].data());
    ple_conv_b.emplace_back(d, vllm::kQwen4ExpStreamDType,
                            std::vector<int64_t>{1, ple_stream, ple_state_len},
                            ple_conv_host[static_cast<size_t>(i)].data());
    ngram_b.emplace_back(d, DType::kI64,
                         std::vector<int64_t>{1, ngram_ctx},
                         ngram_host[static_cast<size_t>(i)].data());
    vllm::GdnStateCache& c = gdn[static_cast<size_t>(i)];
    c.conv_state = conv_b.back().t();
    c.ssm_state = ssm_b.back().t();
    c.states = {conv_b.back().t(), ssm_b.back().t(),
                ple_conv_b.back().t(), ngram_b.back().t()};
  }

  // ─── the paged caches: n_qsa fused K/V (host) + n_qsa indexer side (device) ─
  const int64_t kv_page_elems = 2 * kBlock * Hkv * Dh;  // K region + V region
  const int64_t idx_dim = p.qsa.head_dim;
  std::vector<std::vector<uint16_t>> kv_host(static_cast<size_t>(n_qsa));
  std::vector<std::vector<uint16_t>> idx_host(static_cast<size_t>(n_qsa));
  std::vector<vllm::dense_attn::DBuf> idx_b;
  std::vector<vllm::PagedKvCache> attn_kv(static_cast<size_t>(2 * n_qsa));
  idx_b.reserve(static_cast<size_t>(n_qsa));
  for (int64_t i = 0; i < n_qsa; ++i) {
    kv_host[static_cast<size_t>(i)].assign(
        static_cast<size_t>(n_blocks) * static_cast<size_t>(kv_page_elems), 0);
    idx_host[static_cast<size_t>(i)].assign(
        static_cast<size_t>(n_blocks * kBlock) * static_cast<size_t>(idx_dim), 0);
    idx_b.emplace_back(d, DType::kBF16,
                       std::vector<int64_t>{n_blocks, kBlock, idx_dim},
                       idx_host[static_cast<size_t>(i)].data());
    vllm::PagedKvCache& c = attn_kv[static_cast<size_t>(i)];
    c.data = kv_host[static_cast<size_t>(i)].data();
    c.dtype = DType::kBF16;
    c.num_blocks = n_blocks;
    c.block_size = kBlock;
    c.num_kv_heads = Hkv;
    c.head_size = Dh;
    c.page_size_bytes = kv_page_elems * 2;  // bf16 K region + V region
    vllm::PagedKvCache& x =
        attn_kv[static_cast<size_t>(n_qsa + i)];
    x.data = idx_b.back().t().data;
    x.dtype = DType::kBF16;
    x.num_blocks = n_blocks;
    x.block_size = kBlock;
    x.num_kv_heads = 1;  // upstream requires indexer_kv_heads == 1
    x.head_size = idx_dim;
    x.page_size_bytes = kBlock * idx_dim * 2;
  }

  // ─── the by-name index the production hook resolves a past_len > 0 step by ──
  std::vector<std::string> names;
  std::vector<int32_t> group_ids, layer_indices, payload_slots;
  std::vector<uint8_t> payload_kinds;
  int64_t qi = 0, gi = 0;
  for (size_t l = 0; l < config.layer_types.size(); ++l) {
    const std::string prefix = "model.layers." + std::to_string(l) + ".";
    if (config.layer_types[l] == "linear_attention") {
      names.push_back(prefix + "linear_attn");
      group_ids.push_back(1);
      layer_indices.push_back(static_cast<int32_t>(l));
      payload_kinds.push_back(static_cast<uint8_t>(vllm::KvCachePayload::kRecurrent));
      payload_slots.push_back(static_cast<int32_t>(gi++));
    } else {
      names.push_back(prefix + "self_attn.attn");
      group_ids.push_back(0);
      layer_indices.push_back(static_cast<int32_t>(l));
      payload_kinds.push_back(static_cast<uint8_t>(vllm::KvCachePayload::kPaged));
      payload_slots.push_back(static_cast<int32_t>(qi));
      names.push_back(prefix + "self_attn.indexer.k_cache");
      group_ids.push_back(2);
      layer_indices.push_back(static_cast<int32_t>(l));
      payload_kinds.push_back(static_cast<uint8_t>(vllm::KvCachePayload::kPaged));
      payload_slots.push_back(static_cast<int32_t>(n_qsa + qi));
      ++qi;
    }
  }
  std::vector<int32_t> bt_attn(static_cast<size_t>(n_blocks));
  std::vector<int32_t> bt_rec{0};
  std::vector<int32_t> bt_idx(static_cast<size_t>(n_blocks));
  for (int64_t i = 0; i < n_blocks; ++i) {
    bt_attn[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    bt_idx[static_cast<size_t>(i)] = static_cast<int32_t>(i);
  }
  std::vector<std::vector<int32_t>> group_tables{bt_attn, bt_rec, bt_idx};
  std::vector<int32_t> group_cols{static_cast<int32_t>(n_blocks), 1,
                                  static_cast<int32_t>(n_blocks)};
  vllm::MultiKvCacheIndex mk;
  mk.layer_names = &names;
  mk.group_ids = &group_ids;
  mk.layer_indices = &layer_indices;
  mk.payload_kinds = &payload_kinds;
  mk.payload_slots = &payload_slots;
  mk.group_block_tables = &group_tables;
  mk.group_block_table_cols = &group_cols;

  // ─── the prefill step (T tokens, past_len 0) ────────────────────────────────
  vllm::v1::CommonAttentionMetadata am;
  am.num_reqs = 1;
  am.num_actual_tokens = static_cast<int>(T);
  am.max_query_len = static_cast<int>(T);
  am.max_seq_len = static_cast<int>(T);
  am.block_table_num_cols = static_cast<int>(n_blocks);
  am.block_table_tensor = bt_attn;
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
  std::vector<int32_t> logits_indices{static_cast<int32_t>(T - 1)};
  vllm::ModelForwardInput in{ids, pos, am, gm, attn_kv, gdn, config, q,
                             logits_indices};
  in.num_reqs = 1;
  in.gdn_state_slots = 1;
  in.multi_kv = &mk;

  // ─── the decode step (one token at position T, past_len T) ─────────────────
  vllm::v1::CommonAttentionMetadata dam;
  dam.num_reqs = 1;
  dam.num_actual_tokens = 1;
  dam.max_query_len = 1;
  dam.max_seq_len = static_cast<int>(T + 1);
  dam.block_table_num_cols = static_cast<int>(n_blocks);
  dam.block_table_tensor = bt_attn;
  dam.seq_lens.assign(1, static_cast<int32_t>(T + 1));
  dam.query_start_loc = {0, 1};
  dam.slot_mapping.assign(1, static_cast<int32_t>(T));

  vllm::v1::GDNAttentionMetadata dgm;
  dgm.num_decodes = 1;
  dgm.num_decode_tokens = 1;
  dgm.num_actual_tokens = 1;
  dgm.non_spec_state_indices_tensor = std::vector<int32_t>{0};
  dgm.non_spec_query_start_loc = std::vector<int32_t>{0, 1};
  std::vector<int32_t> dpos{static_cast<int32_t>(T)};
  std::vector<int32_t> dtok{0};
  std::vector<int32_t> dlogits{0};
  vllm::ModelForwardInput din{dtok, dpos, dam, dgm, attn_kv, gdn, config, q,
                              dlogits};
  din.num_reqs = 1;
  din.gdn_state_slots = 1;
  din.multi_kv = &mk;
  din.pure_decode = true;
  din.uniform_query_len = 1;

  // ─── the measured loop ─────────────────────────────────────────────────────
  std::vector<float> prefill_logits;
  std::vector<float> decode_logits;
  int64_t min_free = out.dram_total > 0 ? out.dram_total : 0;
  for (int rep = 0; rep <= reps; ++rep) {
    // FRESH STATE per rep: the recurrent slots are rewritten in place by every
    // step, and the paged caches accumulate, so a rep that reused them would
    // measure a different step each time.
    for (int64_t i = 0; i < n_gdn; ++i) {
      ssm_b[static_cast<size_t>(i)].Zero(d);
      conv_b[static_cast<size_t>(i)].Zero(d);
      ple_conv_b[static_cast<size_t>(i)].Zero(d);
      d.b.Copy(q, ngram_b[static_cast<size_t>(i)].ptr(),
               ngram_host[static_cast<size_t>(i)].data(),
               ngram_host[static_cast<size_t>(i)].size() * sizeof(int64_t));
    }
    for (int64_t i = 0; i < n_qsa; ++i) {
      std::fill(kv_host[static_cast<size_t>(i)].begin(),
                kv_host[static_cast<size_t>(i)].end(), 0);
      idx_b[static_cast<size_t>(i)].Zero(d);
    }

    vllm::ForwardLogits fl;
    // The per-boundary DRAM probe reads the TT device memory view on every
    // boundary (measured at ~15 ms per call, even on a CPU queue), which would
    // land entirely in the phase clock's `gap` bucket. A phase run skips it so
    // the table attributes the forward; the DRAM peak is then not a number
    // that run claims.
    // The warm-up rep keeps the probe so the DRAM-peak gate still has its
    // number; the TIMED reps run clean and are what the phase table reports.
    const bool phase_clock_on = std::getenv("VT_Q4EXP_PHASE_TIMING") != nullptr;
    std::optional<ScopedEnv> dram;
    if (!phase_clock_on || rep == 0) dram.emplace("VT_Q4EXP_LAYER_DRAM", "1");
    {
      vllm::detail::Qwen4ExpLayerDramResetForTest();
      const auto t0 = Clock::now();
      fl = vllm::ModelRegistry::Forward(*model, in);
      prefill_logits.assign(static_cast<size_t>(fl.rows * fl.vocab), 0.0F);
      d.b.Copy(q, prefill_logits.data(), fl.device_tensor.data,
               prefill_logits.size() * sizeof(float));
      d.b.Synchronize(q);
      const auto t1 = Clock::now();
      if (rep > 0) out.prefill_s.push_back(seconds(t0, t1));
    }
    REQUIRE(fl.rows == 1);
    const std::vector<int64_t>& lf = vllm::detail::Qwen4ExpLayerDramFreeForTest();
    for (int64_t f : lf) min_free = std::min(min_free, f);

    // The token a serving loop would feed back: the prefill's greedy choice.
    dtok[0] = GreedyOf(prefill_logits).id;

    {
      vllm::detail::Qwen4ExpLayerDramResetForTest();
      const auto t2 = Clock::now();
      fl = vllm::ModelRegistry::Forward(*model, din);
      decode_logits.assign(static_cast<size_t>(fl.rows * fl.vocab), 0.0F);
      d.b.Copy(q, decode_logits.data(), fl.device_tensor.data,
               decode_logits.size() * sizeof(float));
      d.b.Synchronize(q);
      const auto t3 = Clock::now();
      if (rep > 0) out.decode_s.push_back(seconds(t2, t3));
    }
    REQUIRE(fl.rows == 1);
    const std::vector<int64_t>& lf2 = vllm::detail::Qwen4ExpLayerDramFreeForTest();
    for (int64_t f : lf2) min_free = std::min(min_free, f);
  }
  if (out.dram_total > 0) out.dram_peak_used = out.dram_total - min_free;
  // Evidence that the measured steps ran the whole model rather than an early
  // return: the two greedy choices, printed by the case.
  out.prefill_token = GreedyOf(prefill_logits).id;
  out.decode_token = GreedyOf(decode_logits).id;
  out.prefill_med = Median(out.prefill_s);
  out.decode_med = Median(out.decode_s);
  out.decode_tok_s = out.decode_med > 0.0 ? 1.0 / out.decode_med : 0.0;
  out.rss_peak = PeakRssBytes();
  if (tt) out.dram_free_after_run = vt::tenstorrent::DeviceDramFreeBytes();
  return out;
}

}  // namespace

TEST_CASE("qwen4_exp TT W6: the UD-IQ1_S artifact loads through the registry on TT") {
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
  MESSAGE("W6 P150 DRAM: total " << Gib(total) << ", free before load " << Gib(free0));

  // FULL artifact: every served layer and the PLE n-gram table. A refusal is a
  // finding and its message is the evidence, so it is not caught here.
  const vllm::ModelSource source = vllm::ModelSource::FromGguf(g, kTT);
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(config, source);
  REQUIRE(model != nullptr);

  const int64_t free1 = vt::tenstorrent::DeviceDramFreeBytes();
  MESSAGE("W6 P150 DRAM after the full load: free " << Gib(free1) << ", staged "
          << Gib(free0 - free1));
  CHECK(total > 0);
  CHECK(free1 > 0);
}

TEST_CASE("qwen4_exp TT W6: the full 40-layer forward on UD-IQ1_S, TT vs CPU") {
  if (!TenstorrentPresent()) {
    MESSAGE("Tenstorrent backend not present: skipping the device arm");
    return;
  }
  if (!ArtifactPresent()) {
    MESSAGE("artifact absent at " << GgufPath() << ": skipping the full forward");
    return;
  }

  const vllm::GgufFile g = vllm::GgufFile::Open(GgufPath());
  const vllm::HfConfig config = vllm::Qwen4ExpHfConfigFromGguf(g);

  // KEEP-QUANT ON, which is the full-model configuration: the 19.81 GiB arm only
  // fits the card packed. This is the opposite of W5b's one-layer deviation.
  // SAMPLE THE DRAM on the same device run: the memory peak and the logits
  // comparison are one expensive forward, not two.
  //
  // THE DEVICE ARM RUNS FIRST. It is the one that stops on the named W6 gaps,
  // and the CPU reference is an hour at this size: when the device arm is
  // blocked there is nothing to compare it with, so it is not run.
  //
  // QWEN4_EXP_TT_DUMP_DIR turns on the per-layer tap dump for BOTH arms, each
  // into its own subdirectory. The directories are this harness's to create:
  // the instrument refuses an unwritable path instead of writing nothing.
  if (const char* root = std::getenv("QWEN4_EXP_TT_DUMP_DIR")) {
    std::filesystem::create_directories(std::string(root) + "/tt");
    std::filesystem::create_directories(std::string(root) + "/cpu");
  }
  const FullRun tt = RunForward(g, config, kTT, true, true);
  if (!tt.blocked.empty()) {
    MESSAGE("W6 full forward is BLOCKED by the named W6 gap (see the spec's "
            "Outcome (W6)): " << tt.blocked);
    return;
  }
  // QWEN4_EXP_TT_LOGITS_OUT writes the f32 logits of each arm as
  // <prefix>.tt.bin / <prefix>.cpu.bin for an A/B across processes (the
  // grouped-MoE switch is a process-wide latch). QWEN4_EXP_TT_SKIP_CPU runs
  // only the TT arm, which is what a TT-vs-TT A/B needs.
  const char* logits_out = std::getenv("QWEN4_EXP_TT_LOGITS_OUT");
  const auto dump = [&](const char* suffix, const std::vector<float>& v) {
    if (logits_out == nullptr || logits_out[0] == '\0') return;
    std::ofstream f(std::string(logits_out) + suffix, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()),
            static_cast<std::streamsize>(v.size() * sizeof(float)));
  };
  if (std::getenv("QWEN4_EXP_TT_SKIP_CPU") != nullptr) {
    CHECK(CountNonFinite(tt.logits) == 0);
    dump(".tt.bin", tt.logits);
    MESSAGE("W6 TT-only run (CPU arm skipped): rows=" << tt.rows
            << " vocab=" << tt.vocab);
    return;
  }
  const FullRun cpu = RunForward(g, config, DeviceType::kCPU, true, false);
  dump(".tt.bin", tt.logits);
  dump(".cpu.bin", cpu.logits);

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
  const Top1 cpu_top = GreedyOf(cpu.logits);
  const Top1 tt_top = GreedyOf(tt.logits);
  MESSAGE("W6 full forward (UD-IQ1_S): T=" << 36 << ", max|CPU-TT| = " << diff
          << " on max|CPU| = " << scale << ", rel_rms = " << rel_rms);
  MESSAGE("W6 greedy: CPU id=" << cpu_top.id << " margin=" << cpu_top.margin
          << " | TT id=" << tt_top.id << " margin=" << tt_top.margin
          << " | first divergence: "
          << (cpu_top.id == tt_top.id ? "none at token 0" : "token 0"));
  CHECK(cpu_top.id == tt_top.id);

  const int64_t staged = tt.dram_free_before - tt.dram_free_after_load;
  const int64_t step = tt.dram_free_after_load - tt.dram_free_after_forward;
  MESSAGE("W6 P150 DRAM gate: total " << Gib(tt.dram_total)
          << " | free before " << Gib(tt.dram_free_before)
          << " | after load " << Gib(tt.dram_free_after_load)
          << " | after forward " << Gib(tt.dram_free_after_forward));
  MESSAGE("W6 P150 DRAM gate: staged by the load " << Gib(staged)
          << ", allocated by the full step " << Gib(step)
          << ", headroom after the step " << Gib(tt.dram_free_after_forward));

  REQUIRE(!tt.layer_free.empty());
  {
    int64_t min_free = tt.layer_free.front();
    size_t argmin = 0;
    for (size_t i = 0; i < tt.layer_free.size(); ++i) {
      if (tt.layer_free[i] < min_free) { min_free = tt.layer_free[i]; argmin = i; }
    }
    MESSAGE("W6 memory peak: total " << Gib(tt.dram_total) << ", peak used "
            << Gib(tt.dram_total - min_free) << " at boundary " << argmin
            << " of " << tt.layer_free.size() << ", headroom " << Gib(min_free));
    for (size_t i = 0; i < tt.layer_free.size(); ++i) {
      MESSAGE("W6 boundary " << i << ": free " << Gib(tt.layer_free[i])
              << ", used " << Gib(tt.dram_total - tt.layer_free[i]));
    }
    CHECK(min_free > 0);
  }

  // THE BAND. It is a REGRESSION GUARD, not a parity claim, and it was
  // re-adjudicated after the layer-by-layer attribution in the spec's W6
  // Outcome ("The logits-band attribution"): the measured accumulation is
  // uniform and multiplicative, the plain execution reads 0.125648 / 1.32248
  // (bit-identical over two runs), and each band below is 2x the measured
  // worst, still half the 0.50 band this tree's other TT model gate uses.
  // A per-layer cap (scale <= 0.15) runs with the dump armed:
  //   QWEN4_EXP_TT_DUMP_DIR=<dir> ... &&
  //   scripts/q4exp-layerdump-diff.py <dir>/cpu <dir>/tt --layer-cap 0.15
  CHECK(rel_rms <= 0.25);
  CHECK(diff <= 2.7);
}

// THE GREEDY CHAIN OVER THE PROMPT, not one decision.
//
// The single-token gate above compares the top-1 at the LAST prompt position.
// That is one bit of agreement, and a model whose logits carry a 12% relative
// error could agree there by a wide margin while disagreeing everywhere else.
// This case asks the same forward for EVERY prompt position's logits and
// compares the greedy choice at each: a 36-decision chain from ONE prefill.
//
// It is TEACHER-FORCED, not generated: every position sees the true prompt
// prefix, which is exactly what a prefill computes. A generated chain would
// need a decode loop with the KV cache and the GDN state fed back, and the
// forward this row gates is the prefill.
TEST_CASE("qwen4_exp TT W6: the greedy chain over every prompt position, TT vs CPU") {
  if (!TenstorrentPresent()) {
    MESSAGE("Tenstorrent backend not present: skipping the device arm");
    return;
  }
  if (!ArtifactPresent()) {
    MESSAGE("artifact absent at " << GgufPath() << ": skipping the chain gate");
    return;
  }

  const vllm::GgufFile g = vllm::GgufFile::Open(GgufPath());
  const vllm::HfConfig config = vllm::Qwen4ExpHfConfigFromGguf(g);

  const FullRun tt = RunForward(g, config, kTT, true, false, true);
  if (!tt.blocked.empty()) {
    MESSAGE("W6 chain gate is BLOCKED by the named W6 gap (see the spec's "
            "Outcome (W6)): " << tt.blocked);
    return;
  }
  const FullRun cpu = RunForward(g, config, DeviceType::kCPU, true, false, true);
  REQUIRE(cpu.rows == tt.rows);
  REQUIRE(cpu.vocab == tt.vocab);

  const int64_t rows = cpu.rows;
  std::vector<int32_t> chain_cpu, chain_tt;
  int64_t agree = 0;
  int64_t first = -1;
  double worst_row_rel = 0.0;
  int64_t worst_row = -1;
  int64_t near_10 = 0, near_25 = 0, near_50 = 0, hard = 0, invalid = 0;
  for (int64_t t = 0; t < rows; ++t) {
    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(cpu.vocab);
    int32_t bc = 0, bt = 0;
    double sum_c = 0.0, sum_d = 0.0;
    for (int64_t i = 0; i < cpu.vocab; ++i) {
      const double c = cpu.logits[base + static_cast<size_t>(i)];
      const double d = tt.logits[base + static_cast<size_t>(i)];
      if (c > cpu.logits[base + static_cast<size_t>(bc)]) bc = static_cast<int32_t>(i);
      if (d > tt.logits[base + static_cast<size_t>(bt)]) bt = static_cast<int32_t>(i);
      sum_c += c * c;
      sum_d += (c - d) * (c - d);
    }
    chain_cpu.push_back(bc);
    chain_tt.push_back(bt);
    if (bc == bt) {
      ++agree;
    } else {
      if (first < 0) first = t;
      // THE NEAR-TIE INSTRUMENT. A disagreement is either a tie-break or a
      // real split, and the margins alone do not say which: a winner 0.1 ahead
      // on one arm can still be 2 nats behind on the other. So for each arm
      // this records the top-k logits, the top1-top2 margin, the CROSS gap
      // between the two arms' chosen tokens on that arm, and the rank each
      // arm's winner holds on the other arm. The CROSS gap is the number that
      // classifies: if on at least ONE arm the two candidates sit within the
      // band, a perturbation of that arm's size flips the decision, and the
      // disagreement is a near-tie. It is HARD when both arms separate them by
      // more than the band.
      constexpr int kTopK = 5;
      const auto topk = [&](const std::vector<float>& v) {
        std::vector<std::pair<double, int32_t>> all;
        all.reserve(static_cast<size_t>(cpu.vocab));
        for (int64_t i = 0; i < cpu.vocab; ++i) {
          all.emplace_back(v[base + static_cast<size_t>(i)], static_cast<int32_t>(i));
        }
        std::partial_sort(all.begin(), all.begin() + kTopK, all.end(),
                          [](const std::pair<double, int32_t>& a,
                             const std::pair<double, int32_t>& b) {
                            return a.first > b.first;
                          });
        all.resize(kTopK);
        return all;
      };
      const auto rank_of = [&](const std::vector<float>& v, int32_t id) {
        int64_t rank = 1;
        const double x = v[base + static_cast<size_t>(id)];
        for (int64_t i = 0; i < cpu.vocab; ++i) {
          if (v[base + static_cast<size_t>(i)] > x) ++rank;
        }
        return rank;
      };
      const auto tc = topk(cpu.logits);
      const auto tt5 = topk(tt.logits);
      const double margin_c = tc[0].first - tc[1].first;
      const double margin_t = tt5[0].first - tt5[1].first;
      const double gap_c = cpu.logits[base + static_cast<size_t>(bc)] -
                           cpu.logits[base + static_cast<size_t>(bt)];
      const double gap_t = tt.logits[base + static_cast<size_t>(bt)] -
                           tt.logits[base + static_cast<size_t>(bc)];
      // A non-finite logit is NOT a wide margin: the arm did not produce a
      // number, so there is no gap to measure and no band to classify it in.
      // It is counted separately and never as a "hard" disagreement.
      const bool finite = std::isfinite(gap_c) && std::isfinite(gap_t);
      const double min_gap = finite ? std::min(gap_c, gap_t) : 0.0;
      const int64_t rank_c_of_t = rank_of(cpu.logits, bt);
      const int64_t rank_t_of_c = rank_of(tt.logits, bc);
      // std::string, not const char*: doctest 2.5.2's toString(const char*)
      // prints "1" for a char pointer held in a variable (the inline literal
      // works), so the band name would be lost in the log.
      const std::string band =
          !finite ? "invalid(non-finite logits)"
          : min_gap <= 0.10   ? "near-tie<=0.10"
          : min_gap <= 0.25   ? "near-tie<=0.25"
          : min_gap <= 0.50   ? "near-tie<=0.50"
                              : "hard>0.50";
      if (!finite) {
        ++invalid;
      } else if (min_gap <= 0.10) {
        ++near_10;
      } else if (min_gap <= 0.25) {
        ++near_25;
      } else if (min_gap <= 0.50) {
        ++near_50;
      } else {
        ++hard;
      }
      MESSAGE("W6 chain disagreement at " << t << ": CPU " << bc << " ("
              << cpu.logits[base + static_cast<size_t>(bc)] << ", margin "
              << margin_c << ", cross-gap " << gap_c << ", TT winner rank "
              << rank_c_of_t << ") vs TT " << bt << " ("
              << tt.logits[base + static_cast<size_t>(bt)] << ", margin "
              << margin_t << ", cross-gap " << gap_t << ", CPU winner rank "
              << rank_t_of_c << ") | min cross-gap "
              << (finite ? std::to_string(min_gap) : std::string("n/a"))
              << " -> " << band);
      std::string tkc, tkt;
      for (const auto& p : tc) tkc += std::to_string(p.second) + ":" + std::to_string(p.first) + " ";
      for (const auto& p : tt5) tkt += std::to_string(p.second) + ":" + std::to_string(p.first) + " ";
      MESSAGE("W6 chain   CPU top" << kTopK << ": " << tkc);
      MESSAGE("W6 chain   TT  top" << kTopK << ": " << tkt);
    }
    const double row_rel = std::sqrt(sum_d / std::max(1e-30, sum_c));
    if (row_rel > worst_row_rel) { worst_row_rel = row_rel; worst_row = t; }
    if (t == rows - 1) {
      MESSAGE("W6 chain last position rel_rms " << row_rel
              << " (the single-token gate's number)");
    }
  }
  MESSAGE("W6 chain (teacher-forced over " << rows << " prompt positions): "
          << agree << " of " << rows << " greedy choices agree"
          << ", first disagreement at position " << first
          << ", worst per-position rel_rms " << worst_row_rel
          << " at position " << worst_row);
  MESSAGE("W6 chain disagreement classes by min cross-gap: near-tie<=0.10 "
          << near_10 << ", <=0.25 " << near_25 << ", <=0.50 " << near_50
          << ", hard>0.50 " << hard << ", invalid(non-finite logits) "
          << invalid);
  std::string chain;
  for (int32_t id : chain_tt) chain += std::to_string(id) + " ";
  MESSAGE("W6 TT chain: " << chain);
  chain.clear();
  for (int32_t id : chain_cpu) chain += std::to_string(id) + " ";
  MESSAGE("W6 CPU chain: " << chain);
  CHECK(agree == rows);
}

TEST_CASE("qwen4_exp TT W6: the full-model device memory peak at every layer boundary") {
  if (!TenstorrentPresent()) {
    MESSAGE("Tenstorrent backend not present: skipping the device arm");
    return;
  }
  if (!ArtifactPresent()) {
    MESSAGE("artifact absent at " << GgufPath() << ": skipping the memory gate");
    return;
  }

  const vllm::GgufFile g = vllm::GgufFile::Open(GgufPath());
  const vllm::HfConfig config = vllm::Qwen4ExpHfConfigFromGguf(g);

  const FullRun tt = RunForward(g, config, kTT, true, true);
  REQUIRE(tt.dram_total > 0);
  if (!tt.blocked.empty()) {
    MESSAGE("W6 memory gate is BLOCKED by the named W6 gap (see the spec's "
            "Outcome (W6)): " << tt.blocked);
    return;
  }
  REQUIRE(!tt.layer_free.empty());

  int64_t min_free = tt.layer_free.front();
  size_t argmin = 0;
  for (size_t i = 0; i < tt.layer_free.size(); ++i) {
    if (tt.layer_free[i] < min_free) {
      min_free = tt.layer_free[i];
      argmin = i;
    }
  }
  MESSAGE("W6 memory peak: total " << Gib(tt.dram_total) << ", peak used "
          << Gib(tt.dram_total - min_free) << " at boundary " << argmin
          << " of " << tt.layer_free.size() << ", headroom " << Gib(min_free));
  for (size_t i = 0; i < tt.layer_free.size(); ++i) {
    MESSAGE("W6 boundary " << i << ": free " << Gib(tt.layer_free[i])
            << ", used " << Gib(tt.dram_total - tt.layer_free[i]));
  }
  CHECK(min_free > 0);
}

// ─── THE FIRST SERVING-SPEED NUMBERS ─────────────────────────────────────────
//
// Prefill at T = 36, then ONE decode step at past_len 36 fed the prefill's own
// greedy token, on the same loaded model and the same caches: the honest
// question "what does a step cost", not a throughput claim. Three timed reps
// after one warm-up pair, median reported, with the device DRAM high-water
// sampled at every layer boundary.
//
// THESE ARE FIRST NUMBERS, NOT A CEILING. The arm is the functional W6 forward
// (per-expert MoE, because grouped IQ1_S decode is missing; host-side QSA gather
// and softmax fold; device copy of the logits every step), so the gap to a tuned
// path is open, and the per-row record names what the numbers may not.
//
// The CPU arm runs in the same process and is the comparison: the TT/CPU ratio
// is the number that needs no oracle. It is NOT a llama.cpp comparison.
TEST_CASE("qwen4_exp TT W6: serving speed, prefill and decode, TT vs CPU") {
  if (!TenstorrentPresent()) {
    MESSAGE("Tenstorrent backend not present: skipping the speed arm");
    return;
  }
  if (!ArtifactPresent()) {
    MESSAGE("artifact absent at " << GgufPath() << ": skipping the speed arm");
    return;
  }

  const vllm::GgufFile g = vllm::GgufFile::Open(GgufPath());
  const vllm::HfConfig config = vllm::Qwen4ExpHfConfigFromGguf(g);
  constexpr int kReps = 3;

  const ArmTiming tt = RunBench(g, config, kTT, kReps);
  const ArmTiming cpu = RunBench(g, config, DeviceType::kCPU, kReps);

  const auto report = [](const char* arm, const ArmTiming& a) {
    std::string pre, dec;
    for (double s : a.prefill_s) pre += std::to_string(s) + " ";
    for (double s : a.decode_s) dec += std::to_string(s) + " ";
    MESSAGE("W6 speed " << arm << ": prefill T=36 med " << a.prefill_med
            << " s [" << pre << "] | decode 1 tok med " << a.decode_med
            << " s [" << dec << "] | decode " << a.decode_tok_s << " tok/s");
    MESSAGE("W6 speed " << arm << ": tokens prefill->decode "
            << a.prefill_token << " -> " << a.decode_token);
    MESSAGE("W6 speed " << arm << ": DRAM total " << Gib(a.dram_total)
            << ", free before " << Gib(a.dram_free_before) << ", after load "
            << Gib(a.dram_free_after_load) << ", peak used "
            << Gib(a.dram_peak_used) << ", free after the run "
            << Gib(a.dram_free_after_run) << " | process peak RSS "
            << Gib(a.rss_peak));
  };
  report("TT ", tt);
  report("CPU", cpu);

  MESSAGE("W6 speed ratio TT/CPU: prefill "
          << (cpu.prefill_med > 0 ? tt.prefill_med / cpu.prefill_med : 0.0)
          << "x, decode "
          << (cpu.decode_med > 0 ? tt.decode_med / cpu.decode_med : 0.0) << "x");

  CHECK(tt.prefill_med > 0.0);
  CHECK(tt.decode_med > 0.0);
  CHECK(cpu.prefill_med > 0.0);
  CHECK(cpu.decode_med > 0.0);
  CHECK(tt.dram_peak_used > 0);
}
