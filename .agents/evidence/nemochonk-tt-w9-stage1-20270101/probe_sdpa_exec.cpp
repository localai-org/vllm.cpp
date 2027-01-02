// W9 stage 1 — probe 1 (DEVICE): does transformer::sparse_sdpa with
// SparseKVFormat::SCALED_FP8 actually EXECUTE on the P150 at pin 9cca6a3e893
// (install 6d4d8323dc, identity check in NOTES.md), and does a FORK-MAPPED row
// set survive it?
//
// SCRATCH STAGE-1 PROBE — deliberately NOT registered in any CMake target or
// test suite that gates run. Built by the explicit standalone-CMake invocation
// recorded in this directory's NOTES.md; run only under the device ritual
// (flock, luwen reset, shm cleanup, metal-cache wipe, TT_METAL_RUNTIME_ROOT,
// taskset). Spec: .agents/specs/nemochonk-nano-tt-w9-device-fp8.md stage 1.
//
// Phase A — the op's own DSA geometry (K_DIM 576, v_dim 512, 656-byte rows):
// an FP8_E4M3 q, a packed SCALED_FP8 kv, uint32 indices with a sentinel tail,
// explicit scale 1.0. Output BF16 [1,H,S,v_dim], compared against a CPU
// double reference computed on the DECODED operands (fp8 bytes through the
// in-tree codec, pow2 scales, bf16 tail — all exact decode legs). The op's
// internal SFPU softmax and fp32 accumulation order are the divergence the
// W4 band policy tolerates; the probe reports max_abs/max_rel and applies a
// 1% relative bar as the sanity verdict.
//
// Phase B — the fork-mapped row set, the mapping stage 1 records
// (probe_geometry_map.cpp): v_dim 512 (V latent + zero pad), K_DIM 768 (the
// BF16 tail IS the fork's K, carried wider because the op reads V as the
// leading v_dim columns of the same row), q = [0 | q_k] so the score sees
// q_k . K only. Same CPU double reference on decoded operands.
//
// Readback route: cpu() then host_tensor().buffer().apply(...) raw bytes —
// the route the spike proved (spike NOTES.md, device-run3/4/5 logs);
// to_vector aborts on FP8_E4M3 and get_shard SEGFAULTs at this pin.
// The op is called INSIDE try/catch with everything flushed: a refusal is
// recorded as the exact error text, and a hard crash still leaves the log.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/float8.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <ttnn/core.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/transformer/sdpa/sparse_sdpa.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "vt/fp8_kv.h"  // the in-tree codec: the fork's exact algorithm

namespace {

constexpr uint32_t kHeads = 32;  // H, a multiple of 32 per the op's contract
constexpr uint32_t kSeq = 1;     // S
constexpr uint32_t kTokens = 8;  // T cache rows
constexpr uint32_t kTopk = 64;   // TOPK; k_chunk_size 64 divides it
constexpr uint32_t kChunk = 64;
constexpr uint32_t kSentinel = 0xFFFFFFFFu;

struct RmShape { uint32_t a, b, c, d; };

tt::tt_metal::TensorSpec RmSpec(const RmShape& s, ttnn::DataType dtype) {
  return tt::tt_metal::TensorSpec(
      tt::tt_metal::Shape({s.a, s.b, s.c, s.d}),
      tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                                 tt::tt_metal::MemoryConfig{}));
}

// An FP8_E4M3 host tensor built BYTE-EXACTLY: the element type is one byte,
// so a from_bits image IS the packed byte stream (the spike's route).
ttnn::Tensor Fp8TensorFromBytes(const std::vector<uint8_t>& bytes, const RmShape& s,
                                tt::tt_metal::distributed::MeshDevice* device) {
  std::vector<::float8_e4m3> elems;
  elems.reserve(bytes.size());
  for (uint8_t b : bytes) elems.push_back(::float8_e4m3::from_bits(b));
  ttnn::Tensor host{tt::tt_metal::HostBuffer(std::move(elems)), RmSpec(s, ttnn::DataType::FP8_E4M3)};
  return host.to_device(device, tt::tt_metal::MemoryConfig{});
}

ttnn::Tensor U32TensorFromHost(std::vector<uint32_t> vals, const RmShape& s, tt::tt_metal::distributed::MeshDevice* device) {
  ttnn::Tensor host{tt::tt_metal::HostBuffer(std::move(vals)), RmSpec(s, ttnn::DataType::UINT32)};
  return host.to_device(device, tt::tt_metal::MemoryConfig{});
}

// Byte-exact BF16 readback of a device tensor through cpu() + apply().
std::vector<uint16_t> ReadbackBf16(const ttnn::Tensor& dev, size_t expect_values) {
  static std::vector<uint8_t> got;
  got.clear();
  const ttnn::Tensor cpu = dev.cpu();  // named: host_tensor() refuses temporaries
  cpu.host_tensor().buffer().apply([](const tt::tt_metal::HostBuffer& b) {
    const auto span = b.view_bytes();
    got.assign(reinterpret_cast<const uint8_t*>(span.data()),
               reinterpret_cast<const uint8_t*>(span.data()) + span.size());
  });
  if (got.size() != expect_values * 2) {
    std::printf("readback: got %zu bytes, expected %zu\n", got.size(), expect_values * 2);
  }
  std::vector<uint16_t> out(got.size() / 2);
  std::memcpy(out.data(), got.data(), out.size() * 2);
  return out;
}

// The in-tree vt::F32ToBF16 (src/vt/dtype.cpp:340-347), mirrored LOCALLY
// because the scratch probe deliberately does not link the tree's objects:
// NaN quiet-truncate, otherwise round to nearest even.
uint16_t F32ToBf16Mirror(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x7FFFFFu)) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + rounding) >> 16);
}

float Bf16ToF32(uint16_t bits) {
  uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float v;
  std::memcpy(&v, &wide, 4);
  return v;
}

// Generic raw-byte readback of ANY device tensor through cpu() + apply() —
// the only route this pin serves for FP8_E4M3 (spike finding) and the
// route used here to verify the staged kv bytes.
std::vector<uint8_t> ReadbackBytes(const ttnn::Tensor& dev) {
  static std::vector<uint8_t> got;
  got.clear();
  const ttnn::Tensor cpu = dev.cpu();  // named: host_tensor() refuses temporaries
  cpu.host_tensor().buffer().apply([](const tt::tt_metal::HostBuffer& b) {
    const auto span = b.view_bytes();
    got.assign(reinterpret_cast<const uint8_t*>(span.data()),
               reinterpret_cast<const uint8_t*>(span.data()) + span.size());
  });
  return got;
}

ttnn::Tensor Bf16TensorFromBits(std::vector<uint16_t> bits, const RmShape& s, tt::tt_metal::distributed::MeshDevice* device) {
  ttnn::Tensor host{tt::tt_metal::HostBuffer(std::move(bits)), RmSpec(s, ttnn::DataType::BFLOAT16)};
  return host.to_device(device, tt::tt_metal::MemoryConfig{});
}

// An exact e4m3-grid value: (1 + m/8) * 2^e — decode is identity on these.
float GridValue(std::mt19937& rng, std::uniform_real_distribution<float>& unit) {
  const float base = std::ldexp(1.0f + std::floor(unit(rng) * 8.0f) / 8.0f,
                                -3 + static_cast<int>(unit(rng) * 4.0f));
  return (unit(rng) < 0.5f ? 1.0f : -1.0f) * base;
}

struct PhaseResult {
  int failures = 0;
  double max_abs = 0.0;
  double max_rel = 0.0;
};

// The shared comparison: a 1% relative bar as the device-sanity verdict (the
// op's SFPU softmax and fp32 accumulation order are the expected divergence;
// the DECODE legs are exact and are pinned on host by probe_geometry_map).
PhaseResult Compare(const std::string& tag, const std::vector<float>& got,
                    const std::vector<double>& want, uint32_t v_dim) {
  PhaseResult r;
  // PCC over the full output: the tree's standard loose-band measure.
  double mg = 0, mw = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    mg += got[i];
    mw += want[i];
  }
  mg /= static_cast<double>(want.size());
  mw /= static_cast<double>(want.size());
  double cov = 0, vg = 0, vw = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double dg = got[i] - mg, dw = want[i] - mw;
    cov += dg * dw;
    vg += dg * dg;
    vw += dw * dw;
  }
  const double pcc = (vg > 0 && vw > 0) ? cov / std::sqrt(vg * vw) : 0.0;
  std::vector<int> per_head(16, 0);
  for (size_t i = 0; i < want.size(); ++i) {
    const double d = std::fabs(static_cast<double>(got[i]) - want[i]);
    const double rel = d / std::max(1e-12, std::fabs(want[i]));
    r.max_abs = std::max(r.max_abs, d);
    r.max_rel = std::max(r.max_rel, rel);
    if (d > 0.01 * std::fabs(want[i]) && d > 1e-4) {
      if (r.failures < 8) {
        std::printf("%s: OUT-OF-BAND idx=%zu got=%.9g want=%.9g\n", tag.c_str(), i, got[i],
                    want[i]);
      }
      ++r.failures;
      if (i / v_dim < per_head.size()) ++per_head[i / v_dim];
    }
  }
  std::printf("%s: max_abs=%.3g max_rel=%.3g out_of_band=%d of %zu PCC=%.6f\n", tag.c_str(),
              r.max_abs, r.max_rel, r.failures, want.size(), pcc);
  std::printf("%s: per-head out-of-band:", tag.c_str());
  for (int c : per_head) std::printf(" %d", c);
  std::printf("\n");
  return r;
}

// The CPU double reference over DECODED operands. scores_j = q . K_j over the
// full K_DIM (latent scaled + tail), sentinel-masked softmax with the op's
// scale folded in (1.0 here), out = sum_j p_j * V_j (the dequantized leading
// v_dim of the row).
std::vector<double> Reference(const std::vector<float>& q_f32, const std::vector<float>& v_f32,
                              const std::vector<float>& k_f32, const std::vector<uint32_t>& idx) {
  const size_t H = kHeads, kdim = q_f32.size() / H;
  const size_t T = k_f32.size() / kdim;
  const size_t vdim = v_f32.size() / T;
  std::vector<double> out(H * vdim, 0.0);
  std::vector<uint32_t> valid;
  for (uint32_t j : idx) {
    if (j != kSentinel) valid.push_back(j);
  }
  std::vector<double> scores(valid.size());
  for (size_t h = 0; h < H; ++h) {
    double max_s = -1e300;
    for (size_t j = 0; j < valid.size(); ++j) {
      double acc = 0.0;
      for (size_t d = 0; d < kdim; ++d) {
        acc += static_cast<double>(q_f32[h * kdim + d]) *
               static_cast<double>(k_f32[static_cast<size_t>(valid[j]) * kdim + d]);
      }
      scores[j] = acc;
      max_s = std::max(max_s, acc);
    }
    double sum = 0.0;
    for (double& s : scores) {
      s = std::exp(s - max_s);
      sum += s;
    }
    for (size_t c = 0; c < vdim; ++c) {
      double acc = 0.0;
      for (size_t j = 0; j < valid.size(); ++j) {
        acc += scores[j] / sum * static_cast<double>(v_f32[static_cast<size_t>(valid[j]) * vdim + c]);
      }
      out[h * vdim + c] = acc;
    }
  }
  return out;
}

// One packed SCALED_FP8 row image + its exact decoded operands. latent_bytes
// is the v_dim FP8 field; scales the v_dim/128 FP32 slots; tail the bf16
// RoPE-field values (K_DIM - v_dim of them).
struct PackedRow {
  std::vector<uint8_t> bytes;
  std::vector<float> v_decoded;  // the full v_dim latent, decoded
  std::vector<float> k_decoded;  // the full K_DIM row (latent scaled + tail)
};

PackedRow BuildPackedRow(uint32_t k_dim, uint32_t v_dim, std::mt19937& rng,
                         std::uniform_real_distribution<float>& unit, bool boundary) {
  PackedRow r;
  const uint32_t n_scales = v_dim / 128;
  r.bytes.assign(static_cast<size_t>(v_dim) + n_scales * 4 + static_cast<size_t>(k_dim - v_dim) * 2,
                 0);
  float scales[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  if (boundary) {
    // The window edges from the header: floor 2^-23 and ceil 2^7, payload at
    // the byte 448 so the block values are 448*2^-23 and 448*2^7 = 57344.
    scales[0] = std::ldexp(1.0f, -23);
    scales[1] = std::ldexp(1.0f, 7);
  } else {
    scales[0] = std::ldexp(1.0f, -7);
    scales[1] = 2.0f;
    scales[2] = 0.5f;
    scales[3] = 1.0f;
  }
  r.v_decoded.assign(v_dim, 0.0f);
  r.k_decoded.assign(k_dim, 0.0f);
  // Latent: block-constant exact grid values (any bfp8_b stage stays exact).
  for (uint32_t g = 0; g < n_scales; ++g) {
    const float block_val = boundary && g < 2 ? 448.0f : GridValue(rng, unit);
    for (uint32_t i = 0; i < 128; ++i) {
      const uint8_t byte = vt::F32ToF8E4M3(block_val);
      r.bytes[static_cast<size_t>(g) * 128 + i] = byte;
      const float v = vt::F8E4M3ToF32(byte) * scales[g];
      r.v_decoded[static_cast<size_t>(g) * 128 + i] = v;
      r.k_decoded[static_cast<size_t>(g) * 128 + i] = v;
    }
  }
  std::memcpy(r.bytes.data() + v_dim, scales, n_scales * 4);
  // Tail (bf16): the rest of K, decoded exact by construction.
  uint8_t* tail_base = r.bytes.data() + v_dim + n_scales * 4;
  for (uint32_t d = v_dim; d < k_dim; ++d) {
    const float v = GridValue(rng, unit);
    const uint16_t bf = F32ToBf16Mirror(v);
    std::memcpy(tail_base + static_cast<size_t>(d - v_dim) * 2, &bf, 2);
    r.k_decoded[d] = v;
  }
  return r;
}

// Runs one sparse_sdpa call end to end and compares against the decoded
// reference. Returns the phase failure count. Everything prints BEFORE the
// call: a hard crash must leave the construction story in the log.
int RunPhaseQ0(tt::tt_metal::distributed::MeshDevice* device, std::mt19937& rng,
               std::uniform_real_distribution<float>& unit) {
  // The op's DSA geometry, q bytes ALL ZERO: every score is q.K = 0, so a
  // correct op must return the UNIFORM average of the valid rows' dequantized
  // latent. This isolates the V gather + output write from the score path.
  const std::string tag = "phase-a-q0";
  constexpr uint32_t k_dim = 576, v_dim = 512;
  const size_t row_bytes = 656;
  std::printf("%s: q all-zero, uniform-average expectation\n", tag.c_str());
  std::vector<uint8_t> q_bytes(static_cast<size_t>(kHeads) * k_dim, 0);
  std::vector<float> q_f32(static_cast<size_t>(kHeads) * k_dim, 0.0f);
  std::vector<uint8_t> kv_bytes;
  std::vector<float> v_f32, k_f32;
  for (uint32_t t = 0; t < kTokens; ++t) {
    const PackedRow row = BuildPackedRow(k_dim, v_dim, rng, unit, /*boundary=*/t == 0);
    kv_bytes.insert(kv_bytes.end(), row.bytes.begin(), row.bytes.end());
    v_f32.insert(v_f32.end(), row.v_decoded.begin(), row.v_decoded.end());
    k_f32.insert(k_f32.end(), row.k_decoded.begin(), row.k_decoded.end());
  }
  std::vector<uint32_t> idx(kTopk, kSentinel);
  for (uint32_t t = 0; t < kTokens; ++t) idx[t] = t;
  int failures = 0;
  try {
    ttnn::Tensor q_dev = Fp8TensorFromBytes(q_bytes, RmShape{1, kHeads, kSeq, k_dim}, device);
    ttnn::Tensor kv_dev =
        Fp8TensorFromBytes(kv_bytes, RmShape{1, 1, kTokens, static_cast<uint32_t>(row_bytes)}, device);
    ttnn::Tensor idx_dev = U32TensorFromHost(idx, RmShape{1, 1, kSeq, kTopk}, device);
    ttnn::Tensor out = ttnn::transformer::sparse_sdpa(
        q_dev, kv_dev, idx_dev, v_dim, ttnn::transformer::SparseKVFormat::SCALED_FP8, 1.0f, kChunk);
    const size_t out_values = static_cast<size_t>(kHeads) * kSeq * v_dim;
    const std::vector<uint16_t> got_bits = ReadbackBf16(out, out_values);
    std::vector<float> got(got_bits.size());
    for (size_t i = 0; i < got_bits.size(); ++i) got[i] = Bf16ToF32(got_bits[i]);
    const std::vector<double> want = Reference(q_f32, v_f32, k_f32, idx);
    const PhaseResult r = Compare(tag, got, want, v_dim);
    failures += r.failures;
  } catch (const std::exception& e) {
    std::printf("%s: REFUSED with exception: %s\n", tag.c_str(), e.what());
    failures += 1000;
  }
  return failures;
}

int RunPhase(const std::string& tag, uint32_t k_dim, uint32_t v_dim, tt::tt_metal::distributed::MeshDevice* device,
             std::mt19937& rng, std::uniform_real_distribution<float>& unit, bool use_sentinels) {
  const uint32_t n_scales = v_dim / 128;
  const size_t row_bytes = static_cast<size_t>(v_dim) + n_scales * 4 +
                           static_cast<size_t>(k_dim - v_dim) * 2;
  std::printf("%s: k_dim=%u v_dim=%u row_bytes=%zu t=%u topk=%u\n", tag.c_str(), k_dim, v_dim,
              row_bytes, kTokens, kTopk);

  // q: fp8 bytes + the exact decoded copy. The fork-mapped phase (k_dim 768)
  // zero-fills the latent half so the op's score sees only q_k . K.
  const bool fork_mapped = (k_dim - v_dim) == v_dim / 2;  // B: 768-512 = 256
  std::vector<uint8_t> q_bytes(static_cast<size_t>(kHeads) * k_dim, 0);
  std::vector<float> q_f32(static_cast<size_t>(kHeads) * k_dim, 0.0f);
  for (uint32_t h = 0; h < kHeads; ++h) {
    for (uint32_t d = 0; d < k_dim; ++d) {
      const bool in_score = !fork_mapped || d >= v_dim;
      if (!in_score) continue;
      const float v = GridValue(rng, unit);
      q_bytes[static_cast<size_t>(h) * k_dim + d] = vt::F32ToF8E4M3(v);
      q_f32[static_cast<size_t>(h) * k_dim + d] = vt::F8E4M3ToF32(q_bytes[static_cast<size_t>(h) * k_dim + d]);
    }
  }
  std::printf("%s: q bytes %zu (fork-mapped composition: %s)\n", tag.c_str(), q_bytes.size(),
              fork_mapped ? "yes" : "no");

  // kv: kTokens packed rows + their exact decoded operands.
  const uint32_t t_rows = use_sentinels ? kTokens : kTopk;
  std::vector<uint8_t> kv_bytes;
  std::vector<float> v_f32, k_f32;
  kv_bytes.reserve(static_cast<size_t>(t_rows) * row_bytes);
  for (uint32_t t = 0; t < t_rows; ++t) {
    const PackedRow row = BuildPackedRow(k_dim, v_dim, rng, unit, /*boundary=*/t == 0);
    kv_bytes.insert(kv_bytes.end(), row.bytes.begin(), row.bytes.end());
    v_f32.insert(v_f32.end(), row.v_decoded.begin(), row.v_decoded.end());
    k_f32.insert(k_f32.end(), row.k_decoded.begin(), row.k_decoded.end());
  }
  std::printf("%s: kv bytes %zu\n", tag.c_str(), kv_bytes.size());

  // indices: the kTokens valid keys, then the contiguous sentinel tail.
  std::vector<uint32_t> idx(kTopk, kSentinel);
  for (uint32_t t = 0; t < t_rows; ++t) idx[t] = t;
  std::printf("%s: indices %u (%u valid, sentinel tail: %s)\n", tag.c_str(), kTopk, t_rows,
              use_sentinels ? "yes" : "no");

  int failures = 0;
  try {
    ttnn::Tensor q_dev = Fp8TensorFromBytes(q_bytes, RmShape{1, kHeads, kSeq, k_dim}, device);
    std::printf("%s: q on device\n", tag.c_str());
    ttnn::Tensor kv_dev =
        Fp8TensorFromBytes(kv_bytes, RmShape{1, 1, t_rows, static_cast<uint32_t>(row_bytes)}, device);
    std::printf("%s: kv on device\n", tag.c_str());
    {
      // The staging roundtrip: what the DEVICE actually holds for the kv
      // tensor must equal the host byte image, or every later finding is
      // about staging, not the op.
      const std::vector<uint8_t> dev_kv = ReadbackBytes(kv_dev);
      size_t mismatches = 0;
      const size_t check = std::min(dev_kv.size(), kv_bytes.size());
      for (size_t i = 0; i < check; ++i) {
        if (dev_kv[i] != kv_bytes[i]) ++mismatches;
      }
      std::printf("%s: kv roundtrip %zu/%zu bytes, %zu mismatches%s\n", tag.c_str(), dev_kv.size(),
                  kv_bytes.size(), mismatches,
                  (mismatches == 0 && dev_kv.size() == kv_bytes.size()) ? " (byte-exact)"
                                                                        : " (STAGING DIVERGES)");
      if (mismatches != 0 || dev_kv.size() != kv_bytes.size()) ++failures;
    }
    ttnn::Tensor idx_dev = U32TensorFromHost(idx, RmShape{1, 1, kSeq, kTopk}, device);
    std::printf("%s: indices on device, CALLING sparse_sdpa\n", tag.c_str());
    ttnn::Tensor out = ttnn::transformer::sparse_sdpa(
        q_dev, kv_dev, idx_dev, /*v_dim=*/v_dim,
        ttnn::transformer::SparseKVFormat::SCALED_FP8, /*scale=*/1.0f, /*k_chunk_size=*/kChunk);
    std::printf("%s: op RETURNED, reading back\n", tag.c_str());
    const size_t out_values = static_cast<size_t>(kHeads) * kSeq * v_dim;
    const std::vector<uint16_t> got_bits = ReadbackBf16(out, out_values);
    std::vector<float> got(got_bits.size());
    for (size_t i = 0; i < got_bits.size(); ++i) got[i] = Bf16ToF32(got_bits[i]);
    const std::vector<double> want = Reference(q_f32, v_f32, k_f32, idx);
    const PhaseResult r = Compare(tag, got, want, v_dim);
    failures += r.failures;
  } catch (const std::exception& e) {
    std::printf("%s: REFUSED with exception: %s\n", tag.c_str(), e.what());
    failures += 1000;  // a refusal is a recorded outcome, not silently a pass
  } catch (...) {
    std::printf("%s: REFUSED with a non-standard exception\n", tag.c_str());
    failures += 1000;
  }
  return failures;
}

// The BF16 control: the SAME geometry through the op's BF16 format, with V
// = the leading 512 columns of K (the prefix relation the op requires), q
// bf16. A PASS isolates any SCALED_FP8-only divergence to the packed-field
// path; a FAIL indicts the shared framing (shapes, indices, readback,
// reference) instead.
int RunControlBf16(tt::tt_metal::distributed::MeshDevice* device, std::mt19937& rng,
                   std::uniform_real_distribution<float>& unit, bool use_sentinels) {
  const std::string tag =
      use_sentinels ? "control-bf16" : "control-bf16-allvalid";
  constexpr uint32_t k_dim = 576, v_dim = 512;
  std::printf("%s: k_dim=%u v_dim=%u t=%u topk=%u\n", tag.c_str(), k_dim, v_dim, kTokens, kTopk);
  std::vector<uint16_t> q_bits(static_cast<size_t>(kHeads) * k_dim);
  std::vector<float> q_f32(static_cast<size_t>(kHeads) * k_dim);
  for (size_t i = 0; i < q_bits.size(); ++i) {
    q_bits[i] = F32ToBf16Mirror(GridValue(rng, unit));
    q_f32[i] = Bf16ToF32(q_bits[i]);
  }
  const uint32_t t_rows = use_sentinels ? kTokens : kTopk;
  std::vector<uint16_t> kv_bits(static_cast<size_t>(t_rows) * k_dim);
  std::vector<float> v_f32, k_f32;
  for (uint32_t t = 0; t < t_rows; ++t) {
    uint16_t* row = kv_bits.data() + static_cast<size_t>(t) * k_dim;
    for (uint32_t d = 0; d < k_dim; ++d) {
      row[d] = F32ToBf16Mirror(GridValue(rng, unit));
      k_f32.push_back(Bf16ToF32(row[d]));
      if (d < v_dim) v_f32.push_back(Bf16ToF32(row[d]));
    }
  }
  std::vector<uint32_t> idx(kTopk, kSentinel);
  for (uint32_t t = 0; t < t_rows; ++t) idx[t] = t;
  int failures = 0;
  try {
    ttnn::Tensor q_dev = Bf16TensorFromBits(q_bits, RmShape{1, kHeads, kSeq, k_dim}, device);
    ttnn::Tensor kv_dev = Bf16TensorFromBits(kv_bits, RmShape{1, 1, t_rows, k_dim}, device);
    ttnn::Tensor idx_dev = U32TensorFromHost(idx, RmShape{1, 1, kSeq, kTopk}, device);
    std::printf("%s: inputs on device, CALLING sparse_sdpa\n", tag.c_str());
    ttnn::Tensor out = ttnn::transformer::sparse_sdpa(
        q_dev, kv_dev, idx_dev, /*v_dim=*/v_dim,
        ttnn::transformer::SparseKVFormat::BF16, /*scale=*/1.0f, /*k_chunk_size=*/kChunk);
    std::printf("%s: op RETURNED, reading back\n", tag.c_str());
    const size_t out_values = static_cast<size_t>(kHeads) * kSeq * v_dim;
    const std::vector<uint16_t> got_bits = ReadbackBf16(out, out_values);
    std::vector<float> got(got_bits.size());
    for (size_t i = 0; i < got_bits.size(); ++i) got[i] = Bf16ToF32(got_bits[i]);
    const std::vector<double> want = Reference(q_f32, v_f32, k_f32, idx);
    const PhaseResult r = Compare(tag, got, want, v_dim);
    failures += r.failures;
  } catch (const std::exception& e) {
    std::printf("%s: REFUSED with exception: %s\n", tag.c_str(), e.what());
    failures += 1000;
  } catch (...) {
    std::printf("%s: REFUSED with a non-standard exception\n", tag.c_str());
    failures += 1000;
  }
  return failures;
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("probe-sdpa: start\n");
  auto device = ttnn::open_mesh_device(/*device_id=*/0, /*l1_small_size=*/DEFAULT_L1_SMALL_SIZE,
                                       /*trace_region_size=*/0);
  std::printf("probe-sdpa: device open, chips=%zu\n", device->num_devices());
  std::mt19937 rng(20270101u);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  int failures = 0;
  // Control first: the BF16 framing check, with and without a sentinel tail.
  failures += RunControlBf16(device.get(), rng, unit, /*use_sentinels=*/true);
  failures += RunControlBf16(device.get(), rng, unit, /*use_sentinels=*/false);
  // Phase A: the op's own DSA geometry, 656-byte rows, a plain fp8 q.
  failures += RunPhase("phase-a", /*k_dim=*/576, /*v_dim=*/512, device.get(), rng, unit,
                       /*use_sentinels=*/true);
  failures += RunPhase("phase-a-allvalid", /*k_dim=*/576, /*v_dim=*/512, device.get(), rng, unit,
                       /*use_sentinels=*/false);
  // The q=0 uniform-average discriminator on the SCALED_FP8 path.
  failures += RunPhaseQ0(device.get(), rng, unit);
  // Phase B: the fork-mapped geometry, 1040-byte rows, q = [0 | q_k].
  failures += RunPhase("phase-b", /*k_dim=*/768, /*v_dim=*/512, device.get(), rng, unit,
                       /*use_sentinels=*/true);
  std::printf("probe-sdpa %s: failures=%d\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
