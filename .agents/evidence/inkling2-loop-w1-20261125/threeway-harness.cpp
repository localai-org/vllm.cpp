// Three-way probe: oracle kproj tap vs ggml mul_mat on the oracle's own captured
// inputs and weights. Scratch instrument, /tmp only.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "ggml-backend-impl.h"
#include <dlfcn.h>
using repack_buft_fn = ggml_backend_buffer_type_t (*)(void);
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <cstdint>

int main(int argc, char ** argv) {
    const char * gguf_path = argv[1];
    const char * tap_path  = argv[2];
    int n_tok = atoi(argv[3]);

    // ---- load taps (kproj_in and kproj, il=0, the record with this token count) ----
    // tap file format: INK2TAP1, then per record: il(4) qlen(4) q taglen(4) tag count(8) f32*
    std::vector<float> kproj_in, kproj;
    int64_t in_rows = 0, out_rows = 0;
    {
        FILE * f = fopen(tap_path, "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", tap_path); return 1; }
        char magic[8]; fread(magic, 1, 8, f);
        while (true) {
            int32_t il, qlen;
            if (fread(&il, 4, 1, f) != 1) break;
            fread(&qlen, 4, 1, f);
            char q[128]; fread(q, 1, qlen, f); q[qlen] = 0;
            int32_t tl; fread(&tl, 4, 1, f);
            char tag[256]; fread(tag, 1, tl, f); tag[tl] = 0;
            int64_t n; fread(&n, 8, 1, f);
            std::vector<float> v(n);
            fread(v.data(), 4, n, f);
            if (il == 0 && strcmp(q, "kproj_in") == 0 && n / 2304 == n_tok) {
                kproj_in = v; in_rows = 2304;
                fprintf(stderr, "kproj_in rec: n=%lld tag=%s\n", (long long) n, tag);
            }
            if (il == 0 && strcmp(q, "kproj") == 0 && n / 1024 == n_tok) {
                kproj = v; out_rows = 1024;
                fprintf(stderr, "kproj rec: n=%lld tag=%s\n", (long long) n, tag);
            }
        }
        fclose(f);
    }
    if (kproj_in.empty() || kproj.empty()) { fprintf(stderr, "taps not found\n"); return 1; }

    // ---- load weight ----
    gguf_init_params params = { true, nullptr };
    gguf_context * gu = gguf_init_from_file(gguf_path, params);
    if (!gu) { fprintf(stderr, "gguf load failed\n"); return 1; }
    const char * wname = "blk.0.attn_k.weight";
    int wi = gguf_find_tensor(gu, wname);
    if (wi < 0) { fprintf(stderr, "tensor %s not found\n", wname); return 2; }
    enum ggml_type wt = gguf_get_tensor_type(gu, wi);
    size_t wofs = gguf_get_data_offset(gu) + gguf_get_tensor_offset(gu, wi);
    // dims from gguf
    int64_t wne[4];
    { const int64_t * wne_p = gguf_get_tensor_ne(gu, wi); for (int k = 0; k < 4; ++k) wne[k] = wne_p[k]; }

    ggml_init_params ip = { 1024ull*1024*64, NULL, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * wt_meta = ggml_new_tensor(wctx, wt, 4, wne);
    size_t wnbytes = ggml_nbytes(wt_meta);
    fprintf(stderr, "weight %s type=%s ne=[%lld,%lld,%lld,%lld] bytes=%zu\n", wname, ggml_type_name(wt),
            (long long) wne[0], (long long) wne[1], (long long) wne[2], (long long) wne[3], wnbytes);
    ggml_free(wctx);

    void * wdata = malloc(wnbytes);
    {
        FILE * f = fopen(gguf_path, "rb");
        fseek(f, wofs, SEEK_SET);
        if (fread(wdata, 1, wnbytes, f) != wnbytes) { fprintf(stderr, "weight read failed\n"); return 1; }
        fclose(f);
    }

    fprintf(stderr, "weight %s type=%s ne=[%lld,%lld,%lld,%lld] bytes=%zu\n", wname, ggml_type_name(wt),
            (long long) wne[0], (long long) wne[1], (long long) wne[2], (long long) wne[3], wnbytes);

    // ---- build both computations ----
    size_t buf_sz = 512ull * 1024 * 1024;
    void * buf = malloc(buf_sz);
    ggml_context * ctx = ggml_init({ buf_sz, buf, false });
    ggml_tensor * W = ggml_new_tensor(ctx, wt, 4, wne);
    {   // route the weight exactly like llama-server: CPU_REPACK buffer -> gemm q8_0_4x8
        void * hcpu = dlopen("/tmp/llamacpp-inkling-tap-build/bin/libggml-cpu.so.1", 2 | 0x100);
        auto fn = (repack_buft_fn) dlsym(hcpu, "_Z35ggml_backend_cpu_repack_buffer_typev");
        if (!fn) { fprintf(stderr, "dlsym repack buft failed: %s\n", dlerror()); return 3; }
        ggml_backend_buffer_type_t rbuft = fn();
        ggml_backend_buffer_t wbuf = ggml_backend_buft_alloc_buffer(rbuft, wnbytes + 4096);
        W->buffer = wbuf;
        W->data   = ggml_backend_buffer_get_base(wbuf);
        wbuf->iface.init_tensor(wbuf, W);
        wbuf->iface.set_tensor(wbuf, W, wdata, 0, wnbytes);
        fprintf(stderr, "weight routed through %s buffer\n", ggml_backend_buft_name(rbuft));
    }
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in_rows, n_tok);
    memcpy(X->data, kproj_in.data(), 4 * kproj_in.size());

    ggml_tensor * Yfull = ggml_mul_mat(ctx, W, X);                       // nrc = n_tok (oracle route)
    ggml_tensor * X1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in_rows, 1);
    memcpy(X1->data, kproj_in.data(), 4 * in_rows);                      // column 0 only
    ggml_tensor * Yone = ggml_mul_mat(ctx, W, X1);                       // nrc = 1 (vec_dot route)

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Yfull);
    ggml_build_forward_expand(gf, Yone);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);
    ggml_backend_graph_compute(cpu, gf);

    std::vector<float> yfull(4 * Yfull->ne[0]), yone(Yone->ne[0]);
    memcpy(yfull.data(), Yfull->data, 4 * yfull.size());
    memcpy(yone.data(),  Yone->data, 4 * yone.size());

    // ---- compare column 0 (prompt position 1) and all columns ----
    printf("col | maxabs(oracle vs full-route) | maxabs(oracle vs one-route) | bitwise-full bitwise-one\n");
    for (int c = 0; c < n_tok; ++c) {
        double m_full = 0, m_one = 0; int bf = 0, bo = 0;
        for (int r = 0; r < out_rows; ++r) {
            float o = kproj[c * out_rows + r];
            float a = yfull[c * out_rows + r];
            float b = yone[r];
            double d1 = fabs((double) o - a), d2 = fabs((double) o - b);
            if (d1 > m_full) m_full = d1;
            if (d2 > m_one) m_one = d2;
            unsigned iu; memcpy(&iu, &o, 4); unsigned au; memcpy(&au, &a, 4);
            unsigned bu; memcpy(&bu, &b, 4);
            if (iu != au) ++bf;
            if (iu != bu) ++bo;
        }
        int ulp1f = 0, ulp2f = 0, bigf = 0;
        for (int r = 0; r < out_rows; ++r) {
            unsigned iu; memcpy(&iu, &kproj.data()[c*out_rows+r], 4);
            unsigned au; memcpy(&au, &yfull.data()[c*out_rows+r], 4);
            unsigned dd = iu > au ? iu - au : au - iu;
            if (dd == 1) ++ulp1f; else if (dd <= 3) ++ulp2f; else ++bigf;
        }
        printf("%3d | %.6e | %.6e | bf=%d/%d bo=%d/%d ulp1=%d ulp<=3=%d big=%d\n", c, m_full, m_one,
               (int) bf, (int) out_rows, (int) bo, (int) out_rows, ulp1f, ulp2f, bigf);
    }
    return 0;
}
