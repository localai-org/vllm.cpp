// W9 stage-0 spike — probe 3 (matmul): one small bfp8_b matmul on the P150 vs
// a CPU double reference over the SAME decoded operands; record max_abs, the
// accumulate dtype the op reports, and the scale granularity the format
// imposes (bfp8_b shares ONE exponent per 16 elements —
// tt_metal/impl/data_format/bfloat8.cpp:133 `data_index >> 4` @ pin
// 9cca6a3e893 — vs the fork's per-token-group-of-128 explicit UE8M0 scales,
// sparse_mqa_fp8_cache.py:15-18).
//
// SCRATCH SPIKE CODE — deliberately NOT registered in any CMake target or
// test suite that gates run. Spec: .agents/specs/nemochonk-nano-tt-w9-device-fp8-spike.md
// method step 3. Generic matmul at the pin has NO FP8_E4M3 arm (its device op
// handles BFLOAT8_B/BFLOAT4_B/MXFP4 pairs only), so the probe runs bfp8_b.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <sstream>
#include <vector>

#include <ttnn/core.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "vt/fp8_kv.h"  // the in-tree codec, for the per-128 UE8M0 contrast row

namespace {

constexpr uint32_t kM = 128, kK = 128, kN = 128;

tt::tt_metal::TensorSpec TileSpec(ttnn::DataType dtype) {
  return tt::tt_metal::TensorSpec(
      tt::tt_metal::Shape({kM, kK}),
      tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                                 tt::tt_metal::MemoryConfig{}));
}

std::vector<float> FixtureA() {
  // Row 0 carries the granularity contrast: pairs of 16-blocks with a 1e3
  // dynamic range INSIDE one 128-group (where the fork's scheme applies ONE
  // UE8M0 scale), so bfp8_b's per-16 exponents adapt where a per-128 scale
  // cannot. Rows 1+ are a deterministic fill.
  std::vector<float> a(kM * kK);
  for (uint32_t blk = 0; blk < kK / 16; ++blk) {
    const float v = (blk % 2 == 0) ? 1.0f : 1e-3f;
    for (uint32_t j = 0; j < 16; ++j) a[blk * 16 + j] = v;
  }
  for (uint32_t i = 1; i < kM; ++i) {
    for (uint32_t j = 0; j < kK; ++j) {
      a[i * kK + j] = static_cast<float>((i * 31 + j * 7) % 89) * 0.03125f - 1.0f;
    }
  }
  return a;
}

std::vector<float> FixtureB() {
  std::vector<float> b(kK * kN);
  for (uint32_t i = 0; i < kK; ++i) {
    for (uint32_t j = 0; j < kN; ++j) {
      b[i * kN + j] = static_cast<float>((i * 13 + j * 5) % 61) * 0.015625f - 0.5f;
    }
  }
  return b;
}

}  // namespace

int main() {
  auto device = ttnn::open_mesh_device(/*device_id=*/0, /*l1_small_size=*/DEFAULT_L1_SMALL_SIZE,
                                       /*trace_region_size=*/0);
  const std::vector<float> a_f32 = FixtureA();
  const std::vector<float> b_f32 = FixtureB();

  // Upload f32 TILE, quantize ON DEVICE to BFLOAT8_B (the op the enumeration
  // proved), then decode the quantized operands back — the reference below
  // multiplies EXACTLY what the device multiplied.
  ttnn::Tensor a_dev = ttnn::Tensor::from_vector<float>(a_f32, TileSpec(ttnn::DataType::FLOAT32), device.get());
  ttnn::Tensor b_dev = ttnn::Tensor::from_vector<float>(b_f32, TileSpec(ttnn::DataType::FLOAT32), device.get());
  ttnn::Tensor a_q = ttnn::typecast(a_dev, ttnn::DataType::BFLOAT8_B);
  ttnn::Tensor b_q = ttnn::typecast(b_dev, ttnn::DataType::BFLOAT8_B);
  const std::vector<float> a_dec = ttnn::typecast(a_q, ttnn::DataType::FLOAT32).cpu().to_vector<float>();
  const std::vector<float> b_dec = ttnn::typecast(b_q, ttnn::DataType::FLOAT32).cpu().to_vector<float>();

  // bfp8_b operand roundtrip granularity, measured on row 0: max abs error
  // per 16-block (the format's exponent block) and the same row quantized by
  // the fork's per-128 UE8M0 scheme for contrast.
  double worst_16 = 0.0, worst_128_ue8m0_rel = 0.0;
  for (uint32_t blk = 0; blk < kK / 16; ++blk) {
    double blk_max = 0.0;
    for (uint32_t j = 0; j < 16; ++j) {
      blk_max = std::max(blk_max, std::fabs(static_cast<double>(a_dec[blk * 16 + j] - a_f32[blk * 16 + j])));
    }
    worst_16 = std::max(worst_16, blk_max);
  }
  {
    std::vector<uint8_t> bytes(kK);
    std::vector<float> scales(1);
    vt::QuantE4m3Ue8m0Groups(a_f32.data(), kK, /*group=*/128, /*amax_floor=*/0.0f, bytes.data(),
                             scales.data());
    for (uint32_t j = 0; j < kK; ++j) {
      const double deq = static_cast<double>(vt::F8E4M3ToF32(bytes[j])) * scales[0];
      worst_128_ue8m0_rel = std::max(worst_128_ue8m0_rel, std::fabs(deq - static_cast<double>(a_f32[j])));
    }
  }
  std::printf(
      "probe3-roundtrip: bfp8b_row0_max_abs_per16=%.3g fp8_ue8m0_128_max_abs=%.3g\n",
      worst_16, worst_128_ue8m0_rel);

  // The matmul: bfp8_b inputs, FLOAT32 output (per matmul_device_operation.cpp
  // @ pin: bfp8_b pairs take MathFidelity::LoFi and, with a FLOAT32 output,
  // default_fp32_acc — an FP32 accumulate).
  ttnn::Tensor c = ttnn::operations::matmul::matmul(a_q, b_q, /*transpose_a=*/false,
                                                    /*transpose_b=*/false,
                                                    /*memory_config=*/std::nullopt,
                                                    /*dtype=*/ttnn::DataType::FLOAT32);
  std::ostringstream dt; dt << c.dtype();
  std::printf("probe3-out: dtype=%s rows=%u cols=%u\n", dt.str().c_str(),
              static_cast<uint32_t>(c.logical_shape()[-2]), static_cast<uint32_t>(c.logical_shape()[-1]));
  const std::vector<float> c_dev = c.cpu().to_vector<float>();

  // CPU double references: over the DECODED operands (the apples-to-apples
  // compute comparison) and over the ORIGINAL f32 (the end-to-end number).
  double max_abs_dec = 0.0, max_abs_orig = 0.0;
  for (uint32_t i = 0; i < kM; ++i) {
    for (uint32_t j = 0; j < kN; ++j) {
      double s_dec = 0.0, s_orig = 0.0;
      for (uint32_t k = 0; k < kK; ++k) {
        s_dec += static_cast<double>(a_dec[i * kK + k]) * static_cast<double>(b_dec[k * kN + j]);
        s_orig += static_cast<double>(a_f32[i * kK + k]) * static_cast<double>(b_f32[k * kN + j]);
      }
      const double g = static_cast<double>(c_dev[i * kN + j]);
      max_abs_dec = std::max(max_abs_dec, std::fabs(g - s_dec));
      max_abs_orig = std::max(max_abs_orig, std::fabs(g - s_orig));
    }
  }
  std::printf(
      "probe3-matmul: max_abs_vs_decoded_double=%.3g max_abs_vs_f32_double=%.3g "
      "(accumulate=fp32 per matmul_device_operation.cpp:3828-3836+3871-3876 @ pin)\n",
      max_abs_dec, max_abs_orig);

  // The decoded-operand reference isolates COMPUTE error from quantization:
  // it must sit at fp32-accumulate scale, not at bfp8-quantization scale.
  const bool pass = max_abs_dec <= 1e-3 * std::max(1.0, worst_16 * static_cast<double>(kK));
  std::printf("probe3 %s: max_abs_dec=%.3g\n", pass ? "PASS" : "FAIL", max_abs_dec);
  return pass ? 0 : 1;
}
