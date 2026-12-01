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
#include <cstring>
#include <vector>

namespace {

struct Capture {
  int decode = 0;
  bool dump_set[16] = {};
  bool dump_decode() const {
    return decode >= 0 && decode < 16 && dump_set[decode];
  }
  std::vector<std::string> op_names;
  FILE * f = nullptr;
};

static const std::string kqv_prefix =
    std::string("kqv_out-") + (getenv("U3_FLASH_LAYER") ? getenv("U3_FLASH_LAYER") : "2");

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
                           std::strstr(n, "q_route") != nullptr ||
                           std::strstr(n, "attn_out") != nullptr ||
                           std::strstr(n, "attn_norm") != nullptr ||
                           std::strstr(n, "Qcur_rope") != nullptr ||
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
    if (c->dump_decode()) return (std::strcmp(n, kqv_prefix.c_str()) == 0);
    // U3_DECODE_ALL: capture every interesting op at decode 1..2 as well
    // (per-layer attn_norm at the failing decode steps, the L34+ entry wave).
    static const bool dall = getenv("U3_DECODE_ALL") != nullptr;
    if (dall) return interesting && c->decode <= 2;
    return interesting && c->decode == 0;
  }
  const bool dd = c->dump_decode() && (std::strcmp(n, kqv_prefix.c_str()) == 0);
  static const bool dall2 = getenv("U3_DECODE_ALL") != nullptr;
  if (!dd && !dall2 && (c->decode > 0 || !interesting)) return true;
  if (!dd && dall2 && (c->decode > 2 || !interesting)) return true;
  if (dall2 && std::strstr(n, "ffn_moe_weighted") != nullptr) return true; // skip huge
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
      // also into the main TSV as integer rows
      if (c->f != nullptr) {
        for (int64_t k = 0; k < ic; ++k)
          fprintf(c->f, "%d\t%s\t%s\t%lld\t%d\n", c->decode, tag, n,
                  (long long) k, iv[(size_t) k]);
        fflush(c->f);
      }
      return;
    }
    if (x->type == GGML_TYPE_F16) {
      // kq_mask_sparse is F16 (0 / -inf kept-cell mask); dump as f32 values
      // in the main TSV so the comparator can diff it against our f32 mask.
      const int64_t count = ggml_nelements(x);
      if (count <= 0 || count > 1000000) return;
      std::vector<ggml_fp16_t> hv((size_t) count);
      ggml_backend_tensor_get(x, hv.data(), 0, (size_t) count * sizeof(ggml_fp16_t));
      if (c->f == nullptr) return;
      for (int64_t i = 0; i < count; ++i)
        fprintf(c->f, "%d\t%s\t%s\t%lld\t%.9g\n", c->decode, tag, n,
                (long long) i, (double) ggml_fp16_to_fp32(hv[(size_t) i]));
      return;
    }
    if (x->type != GGML_TYPE_F32) return;
    const int64_t count = ggml_nelements(x);
    if (count <= 0 || count > 1000000) return;
    std::vector<float> v((size_t) count);
    ggml_backend_tensor_get(x, v.data(), 0, (size_t) count * sizeof(float));
    if (c->f == nullptr) return;
    for (int64_t i = 0; i < count; ++i)
      fprintf(c->f, "%d\t%s\t%s\t%lld\t%.9g\n", c->decode, tag, n,
              (long long) i, (double) v[(size_t) i]);
  };
  if (dd) {
    ggml_tensor * fl = t->src[0];  // kqv_out is the post-reshape view; src[0] IS the flash node
    static bool shapes = false;
    if (!shapes) {
      shapes = true;
      ggml_tensor * srcs[6] = {fl->src[0], fl->src[1], fl->src[2], fl->src[3], fl->src[4], fl->src[5]};
      const char * sn[6] = {"q", "kcache", "vcache", "mask", "sinks", "kv_rows"};
      for (int i = 0; i < 6; ++i) {
        if (srcs[i] == nullptr) { fprintf(stderr, "src %s NULL\n", sn[i]); continue; }
        fprintf(stderr, "src %s ne=%lld %lld %lld %lld type=%s\n", sn[i],
                (long long) srcs[i]->ne[0], (long long) srcs[i]->ne[1],
                (long long) srcs[i]->ne[2], (long long) srcs[i]->ne[3],
                ggml_type_name(srcs[i]->type));
      }
      fprintf(stderr, "flash ne=%lld %lld %lld %lld\n",
              (long long) fl->ne[0], (long long) fl->ne[1],
              (long long) fl->ne[2], (long long) fl->ne[3]);
    }
    if (fl->src[0]) dump("q", fl->src[0]);
    if (fl->src[1]) dump("kcache", fl->src[1]);
    if (fl->src[2]) dump("vcache", fl->src[2]);
    if (fl->src[3]) dump("mask", fl->src[3]);
    if (fl->src[4]) dump("sinks", fl->src[4]);
    if (fl->src[5]) dump("kv_rows", fl->src[5]);
    dump("op", fl);
    return true;
  }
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
  if (const char * dde = getenv("U3_DECODE_DUMPS")) {
    const char * p = dde;
    while (*p) {
      char * end = nullptr;
      long v = strtol(p, &end, 10);
      if (end == p) break;
      if (v >= 0 && v < 16) cap.dump_set[v] = true;
      p = (*end == ',') ? end + 1 : end;
    }
  }
  cap.f = fopen((std::string(argv[2]) + ".tsv").c_str(), "w");
  cp.cb_eval = &cb;
  cp.cb_eval_user_data = &cap;
  llama_context * ctx = llama_init_from_model(model, cp);
  if (ctx == nullptr || cap.f == nullptr) return 1;

  // Exact raw golden prompt tokens for "The capital of France is" (no BOS).
  const bool one = getenv("U3_ONE_TOKEN") != nullptr;
  const bool two = getenv("U3_TWO_TOKEN") != nullptr;
  const llama_token prompt[] = {325, 9255, 279, 6619, 735};
  const int np = one ? 1 : (two ? 2 : (int)(sizeof(prompt)/sizeof(prompt[0])));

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

  const int nsteps = getenv("U3_STEPS") ? atoi(getenv("U3_STEPS")) : 3;
  for (int step = 0; step < (one || two ? 1 : nsteps); ++step) {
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
