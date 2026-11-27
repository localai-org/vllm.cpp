// QUANT-GGUF-CIQ-GEMM seam bit-proof (ISSUE-LOCAL-01M8EVYQFB7561HSRHS4DF2KGJ).
//
// The repacked Q8_0 GEMM is a SHARED seam: Kolibri and Inkling projections both
// route through it. This suite byte-compares vt::cpu::QuantRepackMatmul against
// the pinned llama.cpp tap's ggml_gemm_q8_0_4x8_q8_0 on identical repacked bytes
// (weights AND activations interleaved the same way), so a port's accumulation
// order cannot drift from the oracle unnoticed. 100 randomized [4,2304] x
// [16,2304] cases plus large-magnitude and block-boundary rows; 6400 outputs.
#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>

#include "vt/cpu/cpu_quant_blocks.h"
#include "vt/cpu/cpu_quant_repack.h"
#include "vt/device.h"
#include "vt/dtype.h"
#include "vt/quant.h"
#include "vt/tensor.h"

// The pinned tap build exports this symbol; see tests/CMakeLists.txt for the
// link. Declaring it here keeps the test off ggml's internal headers.
extern "C" void ggml_gemm_q8_0_4x8_q8_0(int n, float* s, std::size_t bs,
                                        const void* vx, const void* vy,
                                        int nr, int nc);

namespace {

constexpr int64_t kM = 4;
constexpr int64_t kN = 16;
constexpr int64_t kK = 2304;

std::uint64_t BitHash(std::uint64_t h, const float* v, std::size_t n) {
  const auto* bytes = reinterpret_cast<const unsigned char*>(v);
  for (std::size_t i = 0; i < n * sizeof(float); ++i) {
    h ^= bytes[i];
    h *= 1099511628211ULL;
  }
  return h;
}

}  // namespace

TEST_CASE("Q8_0 repacked gemm is bit-identical to ggml's gemm") {
  if (!vt::cpu::QuantRepackActive()) {
    MESSAGE("[SKIP] i8mm repack tier is not live on this host");
    std::exit(77);
  }

  vt::Queue q{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  const auto from_float = vt::cpu::QuantTraits(vt::DType::kQ8_0).from_float;
  const int64_t nblocks = kK / vt::cpu::kQK8_0;
  std::mt19937 rng(0x4656414DU);
  std::uint64_t golden = 14695981039346656037ULL;
  std::uint64_t mismatches = 0;

  for (int c = 0; c < 100; ++c) {
    const float mag = (c % 5 == 0) ? 1000.0F : 1.0F;
    std::uniform_real_distribution<float> dist(-mag, mag);
    std::vector<float> a(static_cast<std::size_t>(kM) * kK);
    for (float& v : a) v = dist(rng);
    if (c % 5 == 1) {
      for (int64_t p = 0; p < vt::cpu::kQK8_0; ++p) a[p] = 0.0F;
    }
    if (c % 5 == 2) {
      for (int64_t p = 0; p < kK; ++p) a[p] = (p % 2 == 0) ? mag : -mag;
    }

    std::vector<uint8_t> plain(
        static_cast<std::size_t>(kN) * nblocks * sizeof(vt::cpu::BlockQ8_0));
    std::vector<float> row(static_cast<std::size_t>(kK));
    for (int64_t r = 0; r < kN; ++r) {
      for (int64_t p = 0; p < kK; ++p) row[p] = dist(rng);
      from_float(row.data(), plain.data() + static_cast<std::size_t>(r) * nblocks *
                                                sizeof(vt::cpu::BlockQ8_0), kK);
    }
    std::vector<uint8_t> wrp = plain;
    vt::cpu::QuantRepackWeight(vt::DType::kQ8_0, wrp.data(), kN, kK);

    // The activation side of ggml's gemm must carry the SAME interleave vt
    // builds internally: quantize each row, then interleave four rows per group.
    std::vector<vt::cpu::BlockQ8_0> arow(
        static_cast<std::size_t>(kM) * nblocks);
    for (int64_t r = 0; r < kM; ++r) {
      from_float(a.data() + r * kK, arow.data() + r * nblocks, kK);
    }
    std::vector<vt::cpu::BlockQ8_0x4> act(static_cast<std::size_t>(nblocks) *
                                          (kM / vt::cpu::kQ8_0xNrowsInterleaved));
    for (int64_t g = 0; g < kM / vt::cpu::kQ8_0xNrowsInterleaved; ++g) {
      vt::cpu::InterleaveQ8_0Rows4(
          arow.data() + (g * 4 + 0) * nblocks, arow.data() + (g * 4 + 1) * nblocks,
          arow.data() + (g * 4 + 2) * nblocks, arow.data() + (g * 4 + 3) * nblocks,
          act.data() + g * nblocks, nblocks);
    }

    std::vector<float> got(static_cast<std::size_t>(kM) * kN, 0.0F);
    std::vector<float> ref(static_cast<std::size_t>(kM) * kN, 0.0F);
    {
      vt::Tensor at = vt::Tensor::Contiguous(a.data(), vt::DType::kF32, q.device,
                                             {kM, kK});
      vt::Tensor bt = vt::Tensor::Contiguous(wrp.data(), vt::DType::kF32,
                                             q.device, {kN, kK});
      bt.dtype = vt::DType::kQ8_0;
      bt.repacked = true;
      vt::Tensor ot = vt::Tensor::Contiguous(got.data(), vt::DType::kF32,
                                             q.device, {kM, kN});
      vt::cpu::QuantRepackMatmul(ot, at, bt);
    }
    ggml_gemm_q8_0_4x8_q8_0(static_cast<int>(kK), ref.data(),
                            static_cast<std::size_t>(kN), wrp.data(), act.data(),
                            static_cast<int>(kM), static_cast<int>(kN));

    golden = BitHash(golden, ref.data(), ref.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (std::memcmp(&got[i], &ref[i], sizeof(float)) == 0) continue;
      ++mismatches;
      if (mismatches <= 3) {
        MESSAGE("case " << c << " output " << i << ": vt=" << got[i]
                        << " ggml=" << ref[i]);
      }
    }
  }

  std::ostringstream hex;
  hex << "0x" << std::hex << golden;
  MESSAGE("mismatches=" << mismatches << " of "
          << 100 * static_cast<std::uint64_t>(kM * kN)
          << " golden=" << hex.str());
  CHECK(mismatches == 0);
  CHECK(golden == 0x2297b6b80999049eULL);  // pinned oracle bits, see evidence
}
