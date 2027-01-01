// W2StripeK32 bench + real-checkpoint bit-identity driver (EVIDENCE SCRATCH,
// not product code): the pinned NemoChonk-Nano-95B-A7B-Preview checkpoint
// loaded through the W6 deferred resident shape (OWNED shards -> the
// load_layer_experts closure) and prefilled through NemoChonkForward - the
// exact function the registry CPU arm dispatches to
// (nemochonk_registry.cpp:158); the registered Load path is not used because
// node-3 carries no TT card for the tt_load_queue gate
// (nemochonk_registry.cpp:113). Same driver bytes run against the dense base
// (893714d00) and the W2StripeK32 head; outputs:
//   - per-forward wall clock + prefill t/s over N tokens (2 runs, best+all)
//   - peak RSS
//   - the full logits buffer's sha256 + length (the bit-identity compare)
//   - the NUMA page spread of this process from /proc/self/numa_maps
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "vt/backend.h"   // vt::Queue - its ctor registers the CPU op providers
#include "vllm/model_executor/model_loader/safetensors_reader.h"
#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/model_executor/models/nemochonk_weights.h"

namespace {

int64_t PeakRssKb() {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("VmHWM:", 0) == 0) return std::atoll(line.c_str() + 6);
  }
  return -1;
}

// Raw + interleave page counts per NUMA node, verbatim from numa_maps.
std::string NumaSpread() {
  std::ifstream in("/proc/self/numa_maps");
  std::string line, out;
  long long n0 = 0, n1 = 0, n2 = 0, n3 = 0, interleave = 0;
  while (std::getline(in, line)) {
    // numa_maps format: "N0=123 N1=456 ..." per mapping (no colon), and a
    // policy field "interleave:0-3" / "bind:0" when set.
    auto count = [&](const char* key) {
      const std::string k = std::string(key) + "=";
      const size_t at = line.find(k);
      return at == std::string::npos ? 0LL : std::atoll(line.c_str() + at + k.size());
    };
    n0 += count(" N0");
    n1 += count(" N1");
    n2 += count(" N2");
    n3 += count(" N3");
    if (line.find("interleave") != std::string::npos) ++interleave;
  }
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "numa pages N0=%lld N1=%lld N2=%lld N3=%lld mappings_with_interleave=%lld", n0,
                n1, n2, n3, interleave);
  return buf;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <ckpt_dir> <prompt_tokens>\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  const int64_t prompt = std::atoll(argv[2]);
  const std::string tag = argc > 3 ? argv[3] : "run";

  // The CPU op providers (the DSA indexer among them) register with the CPU
  // backend, which a Queue construction builds - the realckpt harness does the
  // same before its registered forwards.
  vt::Queue cpu_queue{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  (void)cpu_queue;

  const vllm::NemoChonkConfig config = vllm::ParseNemoChonkParamsFile(dir + "/params.json");
  std::printf("config: dim=%lld layers=%lld moe(experts=%lld topk=%lld inter=%lld latent=%lld) "
              "dtype=bf16\n",
              (long long)config.dim, (long long)config.n_layers,
              (long long)config.moe.num_experts, (long long)config.moe.num_experts_per_tok,
              (long long)config.moe.expert_hidden_dim,
              (long long)config.moe.expert_latent_dim);

  auto owned = std::make_shared<std::vector<vllm::SafetensorsFile>>();
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
      owned->push_back(vllm::SafetensorsFile::Open(entry.path().string()));
    }
  }
  const auto load_begin = std::chrono::steady_clock::now();
  vllm::NemoChonkHostWeights weights = vllm::LoadNemoChonkSafetensors(config, *owned, owned);
  const auto load_end = std::chrono::steady_clock::now();
  std::printf("load: deferred=%d %.1f s peakRSS=%.1f GB\n",
              weights.load_layer_experts != nullptr ? 1 : 0,
              std::chrono::duration<double>(load_end - load_begin).count(),
              PeakRssKb() / (1024.0 * 1024.0));
  vllm::NemoChonkValidateWeights(config, weights);

  std::vector<int32_t> tokens(static_cast<size_t>(prompt));
  for (int64_t i = 0; i < prompt; ++i) {
    tokens[static_cast<size_t>(i)] = static_cast<int32_t>((i * 7919 + 13) % config.vocab_size);
  }

  double best = 1e30;
  std::vector<float> logits;
  for (int run = 1; run <= 2; ++run) {
    const auto begin = std::chrono::steady_clock::now();
    logits = vllm::NemoChonkForward(config, weights, tokens);
    const auto end = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(end - begin).count();
    best = std::min(best, seconds);
    std::printf("%s run%d: %.2f s  prefill %.4f t/s  peakRSS=%.1f GB\n", tag.c_str(), run,
                seconds, prompt / seconds, PeakRssKb() / (1024.0 * 1024.0));
    std::fflush(stdout);
  }
  // The bit-identity artifact: the raw logits buffer of the LAST run, hashed
  // outside the driver (sha256sum) against the other side's dump.
  const std::string dump = tag + ".logits.f32";
  {
    std::ofstream out(dump, std::ios::binary);
    out.write(reinterpret_cast<const char*>(logits.data()),
              static_cast<std::streamsize>(logits.size() * sizeof(float)));
  }
  std::printf("%s logits[%zu] first8=%.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", tag.c_str(),
              logits.size(), logits[0], logits[1], logits[2], logits[3], logits[4], logits[5],
              logits[6], logits[7]);
  std::printf("%s DUMP=%s\n", tag.c_str(), dump.c_str());
  std::printf("%s BEST: %.2f s  prefill %.4f t/s\n", tag.c_str(), best, prompt / best);
  std::printf("%s %s\n", tag.c_str(), NumaSpread().c_str());
  return 0;
}
