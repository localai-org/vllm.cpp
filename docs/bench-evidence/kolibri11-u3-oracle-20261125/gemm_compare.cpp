// U3 L1 wo GEMM adjudicator (scratch, model-free).
// Question: at prefill M=5, does the LIVE ggml_gemm_q4_K_8x8_q8_K reproduce
// the oracle's attn_out-1 pos3 row, and does our production output deviate?
// Inputs: our GGUF blk.1.attn_output.weight (Q4_K), the attention-core rows
// (our dump attn_out_pre_norm_core-1, bit-exact to the oracle's own core),
// oracle attn_out-1 taps (oracle-l2dec.tsv decode 0), our production
// oproj_pos0-1 (our-l2prefill.tsv decode 1).
#include "gguf_reader.h"
#include "gguf_keep_quant.h"
// (OwnGgufQuantBlocks bypassed: raw GGUF bytes feed the repack buffer)
#include "qwen3_5_gguf_weights.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
void ggml_gemv_q4_K_8x8_q8_K(int n, float* s, size_t bs, const void* vx,
                             const void* vy, int nr, int nc);
void ggml_gemm_q4_K_8x8_q8_K(int n, float* s, size_t bs, const void* vx,
                             const void* vy, int nr, int nc);
void quantize_row_q8_K(const float* src, void* dst, int64_t n);
void ggml_quantize_mat_q8_K_4x8(const float* x, void* vy, int64_t k);
}

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();

namespace {
struct Rec { std::string name; std::vector<float> v; };
static std::vector<Rec> Load(const char* path, int dec, bool engine) {
    std::vector<Rec> recs;
    FILE* f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        char* p = line;
        char* tok = strtok(p, "\t"); if (!tok) continue;
        if (atoi(tok) != dec) continue;
        tok = strtok(nullptr, "\t"); if (!tok) continue;
        std::string tag = tok;
        tok = strtok(nullptr, "\t"); if (!tok) continue;
        std::string name = engine ? tag : tok;
        tok = strtok(nullptr, "\t"); if (!tok) continue;
        long long idx = atoll(tok);
        tok = strtok(nullptr, "\t"); if (!tok) continue;
        float val = (float)atof(tok);
        Rec* r = nullptr;
        for (auto& rr : recs) if (rr.name == name) { r = &rr; break; }
        if (!r) { recs.push_back({name, {}}); r = &recs.back(); }
        if ((size_t)idx + 1 > r->v.size()) r->v.resize((size_t)idx + 1, 0.0f);
        r->v[(size_t)idx] = val;
    }
    fclose(f);
    return recs;
}
static const Rec* First(const std::vector<Rec>& rs, const std::string& n) {
    for (auto& r : rs) if (r.name == n) return &r;
    return nullptr;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <gguf>\n", argv[0]); return 2; }
    const char* gguf = argv[1];
    const char* base = argc > 2 ? argv[2] : "/tmp/kolibri11-u3-oracle-tap";
    std::string b = base;
    auto oracle = Load((b + "/u3dump/oracle-l2dec.tsv").c_str(), 0, false);
    auto ours   = Load((b + "/our-l2prefill.tsv").c_str(), 1, true);
    auto core   = Load((b + "/our-l2prefill.tsv").c_str(), 1, true);

    const int K = 6144, N = 2560, T = 5;
    auto* g = new auto(vllm::GgufFile::Open(gguf));
    const auto& t = g->Get("blk.1.attn_output.weight");
    fprintf(stderr, "blk.1.attn_output ggml_type=%d shape=%zu [%lld,%lld]\n",
            (int)t.ggml_type, t.shape.size(),
            (long long)t.shape[0], (long long)t.shape[1]);

    const Rec* xin = First(core, "attn_out_pre_norm_core-1");
    const Rec* want = First(oracle, "attn_out-1");
    const Rec* prod = First(ours, "oproj_pos0-1");
    if (!xin || xin->v.size() < (size_t)T * K) { fprintf(stderr, "core rows missing\n"); return 1; }

    size_t nbytes = ggml_row_size(GGML_TYPE_Q4_K, K) * (size_t)N;
    ggml_cpu_init();
    fprintf(stderr, "neon=%d i8mm=%d dot=%d\n", ggml_cpu_has_neon(), ggml_cpu_has_matmul_int8(), ggml_cpu_has_dotprod());
    ggml_init_params gp{512 * 1024 * 1024, nullptr, true};
    ggml_context* ctx = ggml_init(gp);
    ggml_tensor* gt = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_repack_buffer_type();
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, nbytes);
    gt->buffer = buf;
    gt->data = ggml_backend_buffer_get_base(buf);
    buf->iface.init_tensor(buf, gt);
    fprintf(stderr, "init_tensor done extra=%p\n", gt->extra); fflush(stderr);
    fprintf(stderr, "pre set nbytes=%zu\n", nbytes); fflush(stderr);
    buf->iface.set_tensor(buf, gt, t.data, 0, nbytes);
    fprintf(stderr, "set done\n"); fflush(stderr);

    // quantize the 5 activation rows (ggml mul_mat quantizes per row)
    size_t q8row = ggml_row_size(GGML_TYPE_Q8_K, K);
    std::vector<uint8_t> acts(q8row * 8);
    // rows 0-3: the ggml_quantize_mat_q8_K_4x4 packed plane (INTER_SIZE=4 for q4_K_8x8)
    ggml_quantize_mat_q8_K_4x8(xin->v.data(), acts.data(), K);
    // remainder rows: per-row from_float
    for (int r = 4; r < 5; ++r)
        quantize_row_q8_K(xin->v.data() + (size_t)r * K, acts.data() + (size_t)r * q8row, K);

    std::vector<float> gemm((size_t)N * 8, 0.0f), gemv(N, 0.0f), gemv_all((size_t)N * 5);
    // ggml gemm signature: (n, s, bs, vx, vy, nr, nc); s is [N x nc]? empirically row-major [nc][N]
    fprintf(stderr, "checkpoint pre-gemm\n"); fflush(stderr);
    ggml_gemm_q4_K_8x8_q8_K(K, gemm.data(), N, gt->data, acts.data(), 4, N);
    fprintf(stderr, "checkpoint post-gemm\n"); fflush(stderr);
    for (int r = 0; r < 5; ++r) {
      quantize_row_q8_K(xin->v.data() + (size_t)r * K, acts.data() + 4 * q8row, K);
      ggml_gemv_q4_K_8x8_q8_K(K, gemv_all.data() + (size_t)r * N, N, gt->data, acts.data() + 4 * q8row, 1, N);
    }
    quantize_row_q8_K(xin->v.data() + 3 * (size_t)K, acts.data(), K);
    ggml_gemv_q4_K_8x8_q8_K(K, gemv.data(), N, gt->data, acts.data(), 1, N);

    for (int r = 0; r < T; ++r) {
        double m_g = 0, m_p = 0, m_v = 0, rms = 0; (void)m_v; (void)m_v;
        double sg = 0, sp = 0;
        for (int i = 0; i < N; ++i) {
            double w = want->v[(size_t)r * N + i];
            double dg = std::fabs((double)gemm.data()[(size_t)r * N + i] - w);
            double dp = std::fabs((double)prod->v[(size_t)r * N + i] - w);
            if (r == 3) {
                double dv = std::fabs((double)gemv[i] - w);
                m_v = std::max(m_v, dv);
            }
            m_g = std::max(m_g, dg); sg += dg;
            m_p = std::max(m_p, dp); sp += dp;
            rms += w * w;
        }
        rms = std::sqrt(rms / N);
        double m_gv = 0;
        for (int i = 0; i < N; ++i) {
          double w = (double)gemm.data()[(size_t)r * N + i] - gemv_all.data()[(size_t)r * N + i];
          if (std::fabs(w) > m_gv) m_gv = std::fabs(w);
        }
        printf("row %d: live_gemm vs oracle max=%.3g relRMS=%.3g | production vs oracle max=%.3g relRMS=%.3g | gemm-vs-gemv(max)=%.3g\n",
               r, m_g, sg / N / rms, m_p, sp / N / rms, m_gv);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return 0;
}
