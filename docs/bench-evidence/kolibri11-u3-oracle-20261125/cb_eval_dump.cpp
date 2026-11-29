// U3 numeric audit: llama.cpp PR head 5f4d22289 with cb_eval capture.
// Feeds the first raw golden prompt token ids and dumps op tensors at the
// decode that produces the first divergent token (j=2, 7 KV entries).
#include "llama.h"
#include "llama-batch.h"
#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

struct Capture {
  int decode = 0;
  std::vector<std::string> op_names;
  FILE * f = nullptr;
};

const char * name_of(ggml_tensor * t) {
  const char * n = ggml_get_name(t);
  return n != nullptr ? n : "(unnamed)";
}

bool cb(ggml_tensor * t, bool ask, void * ud) {
  auto * c = static_cast<Capture *>(ud);
  const char * n = name_of(t);
  const bool interesting = std::strstr(n, "nvfp4") != nullptr ||
                           std::strstr(n, "kqv_out") != nullptr ||
                           std::strstr(n, "kq_mask_sparse") != nullptr ||
                           std::strstr(n, "route_score") != nullptr ||
                           std::strstr(n, "route_top_k") != nullptr ||
                           std::strstr(n, "attn_out") != nullptr ||
                           std::strstr(n, "attn_norm") != nullptr ||
                           std::strstr(n, "Kcur_normed") != nullptr ||
                           std::strstr(n, "Kcur_rope") != nullptr ||
                           std::strstr(n, "Kcur-") != nullptr ||
                           std::strstr(n, "ffn_moe_") != nullptr ||
                           std::strstr(n, "ffn_inp") != nullptr ||
                           std::strstr(n, "ffn_norm") != nullptr ||
                           std::strstr(n, "ffn_out") != nullptr ||
                           std::strstr(n, "ffn_moe_topk") != nullptr ||
                           std::strstr(n, "ffn_gate") != nullptr ||
                           std::strstr(n, "ffn_up") != nullptr ||
                           std::strstr(n, "ffn_swiglu") != nullptr ||
                           std::strstr(n, "ffn_down") != nullptr ||
                           std::strstr(n, "ffn_out") != nullptr ||
                           std::strstr(n, "l_out") != nullptr ||
                           std::strstr(n, "flash_attn") != nullptr ||
                           std::strstr(n, "soft_max_ext") != nullptr ||
                           std::strstr(n, "kq_mask") != nullptr ||
                           std::strstr(n, "Qcur") != nullptr ||
                           std::strstr(n, "Vcur") != nullptr;
  if (ask) {
    if (c->decode == 2) {
      static FILE * names = nullptr;
      if (names == nullptr) names = fopen("/tmp/kolibri11-u3-oracle-tap/op-names.txt", "a");
      if (names != nullptr) { fprintf(names, "%s\n", n); fflush(names); }
    }
    return interesting && c->decode <= 3;
  }
  if (c->decode > 3 || !interesting) return true;
  // The op output is ready; copy it (and, for round, its source) into our own
  // buffers inside the callback, never holding a graph pointer past this call.
  auto dump = [&](const char * tag, ggml_tensor * x) {
    if (x == nullptr) return;
    if (x->type == GGML_TYPE_I32) {
      const int64_t ic = ggml_nelements(x);
      if (ic <= 0 || ic > 1000000) return;
      std::vector<int32_t> iv((size_t) ic);
      ggml_backend_tensor_get(x, iv.data(), 0, (size_t) ic * sizeof(int32_t));
      const char * ip = getenv("LLAMA_KOLIBRI1_U3_I32_OUT");
      static FILE * ifs = ip != nullptr ? fopen(ip, "a") : nullptr;
      if (ifs != nullptr) {
        for (int64_t k = 0; k < ic; ++k)
          fprintf(ifs, "%d\tids\t%s\t%lld\t%d\n", c->decode, n,
                  (long long) k, iv[(size_t) k]);
        fflush(ifs);
      }
      return;
    }
    if (x->type != GGML_TYPE_F32) return;
    const int64_t count = ggml_nelements(x);
    if (count <= 0 || count > 1000000) return;
    std::vector<float> v((size_t) count);
    ggml_backend_tensor_get(x, v.data(), 0, (size_t) count * sizeof(float));
    if (c->f == nullptr) return;
    for (int64_t i = 0; i < count && i < 4096; ++i)
      fprintf(c->f, "%d\t%s\t%s\t%lld\t%.9g\n", c->decode, tag, n,
              (long long) i, (double) v[(size_t) i]);
  };
  if (std::strstr(n, "nvfp4") != nullptr) {
    dump("pre", t->src[0]);
    dump("post", t);
  } else {
    dump("op", t);
  }
  return true;
}

}  // namespace

int main(int argc, char ** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <model.gguf> <out-prefix>\n", argv[0]);
    return 2;
  }
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 0;
  llama_model * model = llama_model_load_from_file(argv[1], mp);
  if (model == nullptr) return 1;

  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = 1024;
  cp.n_batch = 8;
  cp.n_threads = 32;
  cp.n_threads_batch = 32;
  Capture cap;
  cap.f = fopen((std::string(argv[2]) + ".tsv").c_str(), "w");
  cp.cb_eval = &cb;
  cp.cb_eval_user_data = &cap;
  llama_context * ctx = llama_init_from_model(model, cp);
  if (ctx == nullptr || cap.f == nullptr) return 1;

  // Exact raw golden prompt tokens for "The capital of France is" (no BOS).
  const bool one = getenv("U3_ONE_TOKEN") != nullptr;
  const llama_token prompt[] = {325, 9255, 279, 6619, 735};
  const int np = one ? 1 : (int)(sizeof(prompt)/sizeof(prompt[0]));

  const auto decode = [&](const llama_token * toks, int n, llama_pos pos0) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (int i = 0; i < n; ++i) {
      int idx = llama_batch_ext_add_token(batch, 0, toks[i]);
      llama_pos p = pos0 + i;
      llama_batch_ext_set_pos(batch, idx, &p);
    }
    llama_batch_ext_set_output_logits(batch, n - 1, true);
    int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_clear(batch);
    cap.decode++;
    return rc;
  };

  for (int step = 0; step < (one ? 1 : 3); ++step) {
    llama_token tok;
    if (step == 0) {
      if (decode(prompt, np, 0) != 0) return 1;
    } else {
      float * logits = llama_get_logits(ctx);
      const llama_vocab * vocab = llama_model_get_vocab(model);
      const int nv = llama_vocab_n_tokens(vocab);
      tok = 0;
      float best = logits[0];
      for (int i = 1; i < nv; ++i)
        if (logits[i] > best) { best = logits[i]; tok = i; }
      fprintf(stderr, "generated j=%d token=%d logit=%.6f\n", step - 1, tok, best);
      if (decode(&tok, 1, np + step - 1) != 0) return 1;
    }
  }
  fclose(cap.f);
  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
