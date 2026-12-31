// nemochonk_floor_driver — SCRATCH measurement driver, NOT repository code.
// Drives vllm.cpp's registered NemoChonk CPU text forward (the W1 host
// prefill) the way tests/vllm/models/test_nemochonk_realckpt.cpp does, for
// the .agents/evidence/nemochonk-cpu-floor-20261231 CPU floor measurement.
//   nemochonk_floor_driver <ckpt_dir> bench [reps] [prompt_tokens]
//   nemochonk_floor_driver <ckpt_dir> qa [gen_steps]
#include <chrono>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "vllm/model_executor/model_loader/safetensors_reader.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/model_executor/models/nemochonk_weights.h"
#include "vllm/model_executor/models/qwen3_5.h"  // ForwardLogits + the v1 metadata carriers
#include "vllm/tokenizer/tokenizer.h"
#include "vt/backend.h"
#include "vt/device.h"

int64_t PeakRssKb() {
  std::ifstream in("/proc/self/status");
  std::string k;
  long long v = 0;
  while (in >> k) {
    if (k == "VmHWM:") { in >> v; return v; }
    std::getline(in, k);
  }
  return 0;
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s <ckpt_dir> bench [reps=3] [prompt_tokens=512]\n"
                 "       %s <ckpt_dir> qa [gen_steps=32]\n",
                 argv[0], argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  const std::string mode = argv[2];

  const vllm::NemoChonkConfig config =
      vllm::ParseNemoChonkParamsFile(dir + "/params.json");
  const vllm::HfConfig hf = vllm::NemoChonkHfConfig(config);

  auto owned = std::make_shared<std::vector<vllm::SafetensorsFile>>();
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
      owned->push_back(vllm::SafetensorsFile::Open(entry.path().string()));
    }
  }
  if (owned->size() != 4) {
    std::fprintf(stderr, "expected 4 shards, found %zu\n", owned->size());
    return 2;
  }
  // The DEFERRED load shape (the production one): a TENSTORRENT-typed load
  // queue triggers the W6 deferral in the registry; with a null queue the
  // CPU arm's eager policy materializes ~361 GB of f32 experts and cannot
  // fit a 255 GB host. The queue carries handle=nullptr: no TT backend
  // exists in this CPU-only build and the CPU forward touches none — the
  // streaming closure dequants from the shard mmap on CPU
  // (nemochonk_weights.cpp:266).
  vt::Queue load_q{vt::Device{vt::DeviceType::kTENSTORRENT, 0}, nullptr};
  const auto load_begin = std::chrono::steady_clock::now();
  std::unique_ptr<vllm::LoadedModel> model = vllm::ModelRegistry::Load(
      hf, vllm::ModelSource::FromSafetensorsOwned(owned, &load_q));
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - load_begin).count();
  std::printf("load %.1f s, arch %s, peak RSS %.1f GB\n", load_s,
              std::string(model->registration().architecture).c_str(),
              PeakRssKb() / (1024.0 * 1024.0));

  vt::Queue cpu{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  vllm::v1::CommonAttentionMetadata attn_meta{};
  vllm::v1::GDNAttentionMetadata gdn_meta{};
  std::vector<vllm::PagedKvCache> no_kv;
  std::vector<vllm::GdnStateCache> no_gdn;
  const std::vector<int32_t> no_indices;

  auto forward_on = [&](const std::vector<int32_t>& ids) {
    std::vector<int32_t> positions(ids.size());
    for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<int32_t>(i);
    const vllm::ModelForwardInput in{ids,  positions, attn_meta, gdn_meta,
                                     no_kv, no_gdn,    hf,        cpu, no_indices};
    const vllm::ForwardLogits out = vllm::ModelRegistry::Forward(*model, in);
    return std::vector<float>(out.host.begin(), out.host.end());
  };
  const size_t vocab = static_cast<size_t>(hf.vocab_size);

  if (mode == "bench") {
    const int reps = argc > 3 ? std::atoi(argv[3]) : 3;
    const int n_prompt = argc > 4 ? std::atoi(argv[4]) : 512;
    std::vector<int32_t> ids(static_cast<size_t>(n_prompt));
    for (int i = 0; i < n_prompt; ++i) ids[static_cast<size_t>(i)] = (i % 1024) + 1;
    for (int r = 1; r <= reps; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      const std::vector<float> logits = forward_on(ids);
      const double s = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - t0).count();
      if (logits.size() < vocab) { std::fprintf(stderr, "short logits\n"); return 1; }
      std::printf("rep %d: prefill %d tokens in %.2f s = %.2f t/s (peak RSS %.1f GB)\n",
                  r, n_prompt, s, n_prompt / s, PeakRssKb() / (1024.0 * 1024.0));
    }
  } else if (mode == "qa") {
    const int steps = argc > 3 ? std::atoi(argv[3]) : 32;
    auto tok = vllm::tok::Tokenizer::FromTekkenJson(dir + "/tekken.json");
    std::vector<int32_t> ids =
        tok.Encode("Question: What is the capital of France? Answer:");
    for (int s = 0; s < steps; ++s) {
      const std::vector<float> logits = forward_on(ids);
      const size_t base = logits.size() - vocab;
      size_t best = base;
      for (size_t i = base + 1; i < logits.size(); ++i) {
        if (logits[i] > logits[best]) best = i;
      }
      ids.push_back(static_cast<int32_t>(best - base));
    }
    std::printf("greedy ids (%zu):", ids.size());
    for (int32_t id : ids) std::printf(" %d", id);
    std::printf("\ndecoded: %s\n", tok.Decode(ids).c_str());
  } else {
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
  }
  return 0;
}
