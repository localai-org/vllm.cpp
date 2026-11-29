// QUANT-GGUF-CIQ-GEMM q4k/q6k repack seam — fixture GENERATOR (scratch, runs
// OUTSIDE the tree against the tap build at llama.cpp 5f4d22289
// (/tmp/llamacpp-kolibri11-32891-build/bin)). Not compiled by the project; the
// generator writes tests/fixtures/quant-q4k-q6k-repack-oracle-f32.bin (+.idx)
// that the in-tree test test_quant_repack_kq_repack consumes.
//
// Per case: TAP repack + TAP ggml_gemv/gemm_{q4_K,q6_K}_8x8_q8_K outputs.
// Weights are synthesized from a shared xorshift32 LCG (identical code lives in
// the in-tree test) so the fixture need not embed weight bytes, except the two
// small REPACKED-weight pin cases which store the tap's repacked bytes
// verbatim. The live kolibri11 rows come from
// tests/fixtures/kolibri11-q4k-gemv-oracle-f32.bin (the U3 lane's captures).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
void ggml_gemv_q4_K_8x8_q8_K(int n, float* s, size_t bs, const void* vx,
                             const void* vy, int nr, int nc);
void ggml_gemv_q6_K_8x8_q8_K(int n, float* s, size_t bs, const void* vx,
                             const void* vy, int nr, int nc);
void ggml_gemm_q4_K_8x8_q8_K(int n, float* s, size_t bs, const void* vx,
                             const void* vy, int nr, int nc);
void ggml_gemm_q6_K_8x8_q8_K(int n, float* s, size_t bs, const void* vx,
                             const void* vy, int nr, int nc);
void quantize_row_q8_K(const float* src, void* dst, int64_t n);
void ggml_quantize_mat_q8_K_4x8(const float* x, void* vy, int64_t k);
}

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();

namespace {

constexpr uint32_t kQK_K = 256;

// The shared deterministic weight synthesizer. xorshift32; identical body in
// the in-tree test. Row-block bytes: scales/delta bytes and quant bytes are
// drawn from the LCG stream in a fixed order, so both sides agree byte-for-byte
// without embedding weights in the fixture.
struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  uint32_t next() {
    uint32_t x = s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s = x;
    return x;
  }
  uint8_t byte() { return static_cast<uint8_t>(next() >> 24); }
  void fill(uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) p[i] = byte();
  }
};

// f16 with a random 16-bit pattern (any bits decode to a finite/infinite f16;
// kernels only multiply — keep patterns in the normal range by masking the
// exponent to < 0x7800 to avoid NaN x NaN polluting a bit-exactness check).
uint16_t rand_f16(Lcg& lcg) {
  uint16_t bits = static_cast<uint16_t>(lcg.next() >> 16);
  bits &= 0x83FF;  // keep exponent small, allow sign + mantissa noise
  return bits;
}

struct Case {
  std::string name;
  int gtype;  // 12 = Q4_K, 14 = Q6_K
  int64_t n, k, m;
  bool live_row;  // x row 0 taken from the kolibri fixture
  int64_t live_k, live_n;
  std::vector<float> x_live;
};

std::vector<Case> LoadKolibriFixture(const std::string& fpath) {
  std::ifstream in(fpath, std::ios::binary);
  if (!in.good()) return {};
  char hdr[11];
  in.read(hdr, 11);
  if (std::memcmp(hdr, "VTU3Q4KFIX1", 11) != 0) return {};
  std::ifstream idx_in(fpath + ".idx");
  std::vector<std::pair<std::string, uint32_t>> index;
  std::string line;
  while (std::getline(idx_in, line)) {
    if (line.empty()) continue;
    const auto sp = line.rfind(' ');
    index.push_back({line.substr(0, sp),
                     static_cast<uint32_t>(std::atoi(line.c_str() + sp + 1))});
  }
  std::vector<Case> cases;
  for (const auto& e : index) {
    const auto bar = e.first.find('|');
    // first record of each tag only (c == 0); the idx field is the byte
    // offset of the entry's FIRST record.
    Case cs;
    cs.name = e.first.substr(0, bar);
    int64_t kk = 0, nn = 0;
    in.read(reinterpret_cast<char*>(&kk), 8);
    in.read(reinterpret_cast<char*>(&nn), 8);
    cs.live_k = kk;
    cs.live_n = nn;
    cs.x_live.resize(static_cast<size_t>(kk));
    in.read(reinterpret_cast<char*>(cs.x_live.data()),
            static_cast<std::streamsize>(kk) * 4);
    std::vector<float> y(nn);
    in.read(reinterpret_cast<char*>(y.data()),
            static_cast<std::streamsize>(nn) * 4);
    (void)y;
    cases.push_back(std::move(cs));
    // skip the remaining (count - 1) seeded-random records of this entry
    const uint64_t rec_bytes = 16 + static_cast<uint64_t>(kk + nn) * 4;
    in.seekg(static_cast<std::streamoff>(static_cast<uint64_t>(e.second - 1) * rec_bytes),
             std::ios::cur);
  }
  return cases;
}

size_t PlainRowBytes(int gtype, int64_t k) {
  const int64_t nb = k / static_cast<int64_t>(kQK_K);
  return gtype == 12 ? static_cast<size_t>(nb) * 144 : static_cast<size_t>(nb) * 210;
}

void SynthWeight(int gtype, int64_t n, int64_t k, uint32_t seed,
                 std::vector<uint8_t>& w) {
  w.resize(PlainRowBytes(gtype, k) * static_cast<size_t>(n));
  Lcg lcg(seed);
  const int64_t nb = k / static_cast<int64_t>(kQK_K);
  size_t off = 0;
  for (int64_t r = 0; r < n; ++r) {
    for (int64_t b = 0; b < nb; ++b) {
      if (gtype == 12) {  // BlockQ4_K: d, dmin, scales[12], qs[128]
        *reinterpret_cast<uint16_t*>(w.data() + off) = rand_f16(lcg);
        off += 2;
        *reinterpret_cast<uint16_t*>(w.data() + off) = rand_f16(lcg);
        off += 2;
        lcg.fill(w.data() + off, 12);
        off += 12;
        lcg.fill(w.data() + off, 128);
        off += 128;
      } else {  // BlockQ6_K: ql[128], qh[64], scales[16] (int8), d
        lcg.fill(w.data() + off, 128);
        off += 128;
        lcg.fill(w.data() + off, 64);
        off += 64;
        lcg.fill(w.data() + off, 16);
        off += 16;
        *reinterpret_cast<uint16_t*>(w.data() + off) = rand_f16(lcg);
        off += 2;
      }
    }
  }
}

struct Writer {
  std::ofstream out;
  std::ofstream idx;
  int64_t pos = 0;
  void Open(const std::string& base) {
    out.open(base, std::ios::binary);
    idx.open(base + ".idx");
    out.write("VTQ4K6KREP1", 11);
    pos = 11;
  }
  void Case(const std::string& name, int64_t n, int64_t k, int64_t m) {

    out.write(reinterpret_cast<const char*>(&k), 8);
    out.write(reinterpret_cast<const char*>(&n), 8);
    out.write(reinterpret_cast<const char*>(&m), 8);
    const int64_t bytes = 24 + static_cast<int64_t>((k + n) * m) * 4;
    idx << name << " " << pos << " " << bytes << "\n";
    pos += bytes;
  }
  void Extra(const std::string& name, int64_t bytes) {
    idx << name << " " << pos << " " << bytes << "\n";
    pos += bytes;
  }
  void F32(const std::vector<float>& v) {
    out.write(reinterpret_cast<const char*>(v.data()),
              static_cast<std::streamsize>(v.size()) * 4);
  }
  void Bytes(const void* p, size_t n) {
    out.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
  }
};

void RunCase(Writer& w, const Case& cs) {
  const int64_t nb = cs.k / static_cast<int64_t>(kQK_K);
  const int64_t act_row = 4 * nb + cs.k + (cs.k / 16) * 2;  // BlockQ8_K x nb
  std::vector<uint8_t> plain;
  SynthWeight(cs.gtype, cs.n, cs.k, 0x1234567u + (cs.gtype == 12 ? 11u : 29u),
              plain);

  // TAP repack through the repack buffer type (same method as gemv_compare).
  ggml_init_params gp{512 * 1024 * 1024, nullptr, true};
  ggml_context* ctx = ggml_init(gp);
  ggml_tensor* gt = ggml_new_tensor_2d(
      ctx, cs.gtype == 12 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K, cs.k, cs.n);
  ggml_backend_buffer_type_t buft = ggml_backend_cpu_repack_buffer_type();
  const size_t nbytes = PlainRowBytes(cs.gtype, cs.k) * static_cast<size_t>(cs.n);
  ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, nbytes);
  gt->buffer = buf;
  gt->data = ggml_backend_buffer_get_base(buf);
  buf->iface.init_tensor(buf, gt);
  buf->iface.set_tensor(buf, gt, plain.data(), 0, nbytes);

  // activations: m rows; row 0 = the live row when requested (length must
  // equal k), the rest seeded random.
  std::vector<float> x(static_cast<size_t>(cs.m) * cs.k);
  Lcg lx(0x9E3779B9u + static_cast<uint32_t>(cs.k));
  for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(static_cast<int32_t>(lx.next() >> 8)) / 8388608.0f - 1.0f;
  if (cs.live_row && cs.live_k == cs.k) {
    std::memcpy(x.data(), cs.x_live.data(), static_cast<size_t>(cs.k) * 4);
  }

  std::vector<float> y(static_cast<size_t>(cs.m) * cs.n, 0.0f);
  const bool q4k = cs.gtype == 12;
  // Full 4-row groups through the i8mm gemm (m > 3); leftover rows through the
  // gemv — the oracle's forward_mul_mat shape.
  if (cs.m > 3) {
    const int64_t groups = cs.m / 4;
    const size_t q8k4 = static_cast<size_t>(nb) * (16 + 4 * kQK_K + (kQK_K / 4) * 2);
    std::vector<uint8_t> actm(groups * q8k4);
    for (int64_t g = 0; g < groups; ++g) {
      ggml_quantize_mat_q8_K_4x8(x.data() + static_cast<size_t>(g) * 4 * cs.k,
                                 actm.data() + static_cast<size_t>(g) * q8k4,
                                 cs.k);
    }
    for (int64_t g = 0; g < groups; ++g) {
      if (q4k) ggml_gemm_q4_K_8x8_q8_K(static_cast<int>(cs.k), y.data() + static_cast<size_t>(g) * 4 * cs.n, cs.n, gt->data, actm.data() + static_cast<size_t>(g) * q8k4, 4, static_cast<int>(cs.n));
      else ggml_gemm_q6_K_8x8_q8_K(static_cast<int>(cs.k), y.data() + static_cast<size_t>(g) * 4 * cs.n, cs.n, gt->data, actm.data() + static_cast<size_t>(g) * q8k4, 4, static_cast<int>(cs.n));
    }
    for (int64_t i = groups * 4; i < cs.m; ++i) {
      std::vector<uint8_t> act(static_cast<size_t>(act_row));
      quantize_row_q8_K(x.data() + static_cast<size_t>(i) * cs.k, act.data(), cs.k);
      if (q4k) ggml_gemv_q4_K_8x8_q8_K(static_cast<int>(cs.k), y.data() + static_cast<size_t>(i) * cs.n, cs.n, gt->data, act.data(), 1, static_cast<int>(cs.n));
      else ggml_gemv_q6_K_8x8_q8_K(static_cast<int>(cs.k), y.data() + static_cast<size_t>(i) * cs.n, cs.n, gt->data, act.data(), 1, static_cast<int>(cs.n));
    }
  } else {
    for (int64_t i = 0; i < cs.m; ++i) {
      std::vector<uint8_t> act(static_cast<size_t>(act_row));
      quantize_row_q8_K(x.data() + static_cast<size_t>(i) * cs.k, act.data(), cs.k);
      if (q4k) ggml_gemv_q4_K_8x8_q8_K(static_cast<int>(cs.k), y.data() + static_cast<size_t>(i) * cs.n, cs.n, gt->data, act.data(), 1, static_cast<int>(cs.n));
      else ggml_gemv_q6_K_8x8_q8_K(static_cast<int>(cs.k), y.data() + static_cast<size_t>(i) * cs.n, cs.n, gt->data, act.data(), 1, static_cast<int>(cs.n));
    }
  }

  w.Case(cs.name + "|g" + std::to_string(cs.gtype) + "|n" + std::to_string(cs.n) +
             "|k" + std::to_string(cs.k) + "|m" + std::to_string(cs.m),
         cs.n, cs.k, cs.m);
  w.F32(x);
  w.F32(y);
  ggml_backend_buffer_free(buf);
  ggml_free(ctx);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <kolibri-fixture.bin> <out-fixture.bin>\n", argv[0]);
    return 2;
  }
  Writer w;
  w.Open(argv[2]);

  // 1. The tap's own q8_K quantizer bytes on the live rows: pins
  //    QuantizeRowQ8KFused (the oracle-binary contract arm).
  auto kf = LoadKolibriFixture(argv[1]);
  std::fprintf(stderr, "kolibri cases: %zu\n", kf.size()); for (auto& c : kf) std::fprintf(stderr, "  %s k=%" PRIi64 " n=%" PRIi64 "\n", c.name.c_str(), c.live_k, c.live_n);
  for (const auto& cs : kf) {
    if (cs.live_k % 256 != 0 || cs.live_k == 0) continue;
    std::vector<uint8_t> q8(static_cast<size_t>(4 * (cs.live_k / 256) + cs.live_k + (cs.live_k / 16) * 2));
    quantize_row_q8_K(cs.x_live.data(), q8.data(), cs.live_k);
    w.Extra("q8k|" + cs.name, static_cast<int64_t>(q8.size()));
    w.Bytes(q8.data(), q8.size());
  }
  // ... and the 4x8 mat quantizer on four seeded rows.
  {
    const int64_t k = 2560;
    std::vector<float> x(4 * k);
    Lcg lcg(0xC0FFEEu);
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(lcg.next()) / 2137483648.0f - 1.0f;
    std::vector<uint8_t> q8m((k / 256) * (16 + 4 * kQK_K + (kQK_K / 4) * 2));
    ggml_quantize_mat_q8_K_4x8(x.data(), q8m.data(), k);
    w.Extra("q8k4x8|k2560", static_cast<int64_t>(q8m.size()));
    w.Bytes(q8m.data(), q8m.size());
    w.Extra("q8k4x8|x", static_cast<int64_t>(x.size()) * 4);
    w.Bytes(x.data(), x.size() * 4);
  }

  // 2. The tap's REPACKED weight bytes for one small shape per type: pins
  //    QuantRepackWeight byte-for-byte.
  for (int g : {12, 14}) {
    const int64_t n = 512, k = 2560;
    std::vector<uint8_t> plain;
    SynthWeight(g, n, k, g == 12 ? 0x4B455931u : 0x4B455932u, plain);
    ggml_init_params gp{512 * 1024 * 1024, nullptr, true};
    ggml_context* ctx = ggml_init(gp);
    ggml_tensor* gt = ggml_new_tensor_2d(
        ctx, g == 12 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K, k, n);
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_repack_buffer_type();
    const size_t nbytes = PlainRowBytes(g, k) * static_cast<size_t>(n);
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, nbytes);
    gt->buffer = buf;
    gt->data = ggml_backend_buffer_get_base(buf);
    buf->iface.init_tensor(buf, gt);
    buf->iface.set_tensor(buf, gt, plain.data(), 0, nbytes);
    const std::string name = std::string("repk|g") + std::to_string(g);
    w.Extra(name + "|plain", static_cast<int64_t>(nbytes));
    w.Bytes(plain.data(), nbytes);
    w.Extra(name + "|repacked", static_cast<int64_t>(nbytes));
    w.Bytes(gt->data, nbytes);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
  }

  // 3. Kernel output cases. Live-row Q4_K cases from the kolibri fixture at
  //    m=1 (gemv) and m=4 (gemm); random Q4_K/Q6_K at m in {1,2,3,4,5,8}.
  for (const auto& cs : kf) {
    if (cs.live_n % 8 != 0 || cs.live_k % 256 != 0) continue;
    for (int64_t m : {1, 4}) {
      Case c = cs;
      c.gtype = 12;  // kolibri fixture cases are all Q4_K tensors
      c.k = cs.live_k;
      c.n = cs.live_n;
      c.m = m;
      c.live_row = (m == 1);
      std::fprintf(stderr, "case %s m=%" PRIi64 "\n", cs.name.c_str(), m); RunCase(w, c);
    }
  }
  struct RS { int g; int64_t n, k; };
  const RS rnd[] = {{12, 512, 2560}, {12, 256, 512}, {14, 512, 2560},
                    {14, 128, 512}, {12, 1024, 2048}};
  for (const auto& r : rnd) {
    for (int64_t m : {1, 2, 3, 4, 5, 8}) {
      std::fprintf(stderr, "rnd case g=%d n=%" PRIi64 " k=%" PRIi64 " m=%" PRIi64 "\n", r.g, r.n, r.k, m);
      Case c;
      c.name = "rnd";
      c.gtype = r.g;
      c.n = r.n;
      c.k = r.k;
      c.m = m;
      c.live_row = false;
      std::fprintf(stderr, "case %s m=%" PRIi64 "\n", c.name.c_str(), m); RunCase(w, c);
    }
  }
  // Self-verification: reopen and check every kernel-case header sits where
  // the idx claims.
  {
    std::ifstream in(argv[2], std::ios::binary);
    w.out.flush();
    w.idx.flush();
    std::ifstream idx_in(std::string(argv[2]) + ".idx");
    std::string line;
    int checked = 0, lines = 0;
    while (std::getline(idx_in, line)) {
      ++lines;
      const auto sp1 = line.find(' ');
      const auto sp2 = line.rfind(' ');
      const uint64_t off = std::strtoull(line.c_str() + sp1 + 1, nullptr, 10);
      const std::string name = line.substr(0, sp1);
      if (name.rfind("|m", 0) == std::string::npos && name.find("|g") == std::string::npos) continue;
      in.seekg(static_cast<std::streamoff>(off));
      int64_t kk = 0, nn = 0, mm = 0;
      in.read(reinterpret_cast<char*>(&kk), 8);
      in.read(reinterpret_cast<char*>(&nn), 8);
      in.read(reinterpret_cast<char*>(&mm), 8);
      // name carries |k<K>|m<M> suffixes
      size_t p = name.find("|k"), q = name.find("|m");
      if (p == std::string::npos || q == std::string::npos) continue;
      const int64_t ek = std::atoll(name.c_str() + p + 2);
      const int64_t em = std::atoll(name.c_str() + q + 2);
      if (kk != ek || mm != em) {
        std::fprintf(stderr, "MISMATCH %s: hdr(%" PRIi64 ",%" PRIi64 ",%" PRIi64 ") want k=%" PRIi64 " m=%" PRIi64 "\n", name.c_str(), kk, nn, mm, ek, em);
        return 3;
      }
      ++checked;
    }
    std::fprintf(stderr, "self-check ok: %d case headers (lines seen %d)\n", checked, lines);
  }
  std::printf("wrote %s (%" PRIi64 " bytes)\n", argv[2], w.pos);
  return 0;
}
