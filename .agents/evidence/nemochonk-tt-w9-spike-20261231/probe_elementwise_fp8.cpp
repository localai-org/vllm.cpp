// W9 stage-0 spike — probe 2 (elementwise): does the pinned tt-metal's
// FP8_E4M3 surface decode/encode the IN-TREE codec's bytes correctly on the
// P150?
//
// SCRATCH SPIKE CODE — deliberately NOT registered in any CMake target or
// test suite that gates run. Built and run by the explicit invocation recorded
// in .agents/evidence/nemochonk-tt-w9-spike-20261231/NOTES.md. Spec:
// .agents/specs/nemochonk-nano-tt-w9-device-fp8-spike.md method step 2.
//
// The CPU reference is the in-tree codec (include/vt/fp8_kv.h, vt::F8E4M3ToF32
// / vt::F32ToF8E4M3) — the bytes the W8 tests pin. NOT a reimplementation.
// The device carrier is ttnn::typecast (the only core op the pin's
// enumeration shows consuming FP8_E4M3 in both directions,
// ttnn/operations/copy/typecast/typecast.cpp:61 @ pin 9cca6a3e893).
//
// Direction A (decode): host tensor built BYTE-EXACTLY from all 256 E4M3
// byte codes via tt's float8_e4m3::from_bits + the raw HostBuffer tensor
// constructor (from_vector would re-encode on host through tt's own codec),
// typecast FP8_E4M3 -> FLOAT32 on device, read back, compare against
// vt::F8E4M3ToF32 per byte class (subnormals are expected to diverge: the
// pin's HW/host semantics flush them; the in-tree decode does not).
//
// Direction B (encode): the W8 contract f32 values (RNE ties, saturation,
// NaN) typecast FLOAT32 -> FP8_E4M3 on device, bytes read back via
// cpu().host_tensor().view_bytes(), compared BYTE-exactly against
// vt::F32ToF8E4M3.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <tt-metalium/data_formats/float8.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <ttnn/core.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "vt/fp8_kv.h"  // the in-tree CPU codec under comparison

namespace {

constexpr uint32_t kRows = 64;
constexpr uint32_t kCols = 64;  // >=32x32, tile-shaped, row-major

tt::tt_metal::TensorSpec RmSpec(ttnn::DataType dtype) {
  return tt::tt_metal::TensorSpec(
      tt::tt_metal::Shape({kRows, kCols}),
      tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                                 tt::tt_metal::MemoryConfig{}));
}

bool BothNan(float a, float b) { return std::isnan(a) && std::isnan(b); }

}  // namespace

int main() {
  // Unbuffered: a device-side crash must not take earlier findings with it.
  setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("probe2: start\n");
  auto device = ttnn::open_mesh_device(/*device_id=*/0, /*l1_small_size=*/DEFAULT_L1_SMALL_SIZE,
                                       /*trace_region_size=*/0);
  int failures = 0;
  double max_abs_normal = 0.0, max_abs_subnormal = 0.0;
  int subnormal_divergences = 0, normal_mismatches = 0;

  // ── Direction A: byte-exact decode of ALL 256 E4M3 codes ──────────────
  {
    // NB: float8_e4m3 lives in the GLOBAL namespace at this pin (the header has
// no namespace declaration), unlike most tt-metalium types.
std::vector<::float8_e4m3> bytes;
    bytes.reserve(kRows * kCols);
    std::vector<uint8_t> sentinels;
    for (uint32_t i = 0; i < kRows * kCols; ++i) {
      const uint8_t b = static_cast<uint8_t>(i & 0xFFu);
      bytes.push_back(::float8_e4m3::from_bits(b));
      sentinels.push_back(b);
    }
    ttnn::Tensor host{tt::tt_metal::HostBuffer(std::move(bytes)), RmSpec(ttnn::DataType::FP8_E4M3)};
    ttnn::Tensor dev = host.to_device(device.get(), tt::tt_metal::MemoryConfig{});
    std::printf("probe2-decode: tensor on device\n");
    ttnn::Tensor decoded = ttnn::typecast(dev, ttnn::DataType::FLOAT32);
    std::printf("probe2-decode: typecast done, reading back\n");
    const std::vector<float> got = decoded.cpu().to_vector<float>();
    for (uint32_t i = 0; i < kRows * kCols; ++i) {
      const uint8_t b = sentinels[i];
      const float want = vt::F8E4M3ToF32(b);  // the IN-TREE codec
      const float g = got[i];
      const bool subnormal = ((b >> 3) & 0xFu) == 0u && (b & 0x7u) != 0u;
      if (BothNan(want, g)) continue;
      const double d = std::fabs(static_cast<double>(g) - static_cast<double>(want));
      if (subnormal) {
        max_abs_subnormal = std::max(max_abs_subnormal, d);
        if (g != want) ++subnormal_divergences;
      } else {
        max_abs_normal = std::max(max_abs_normal, d);
        if (g != want) {
          ++normal_mismatches;
          std::printf("DECODE MISMATCH byte=0x%02X want=%.9g got=%.9g\n", b, want, g);
        }
      }
    }
    std::printf(
        "probe2-decode: normals_max_abs=%.3g normal_mismatches=%d "
        "subnormals_max_abs=%.3g subnormal_divergences=%d (14 subnormal codes x 16 copies)\n",
        max_abs_normal, normal_mismatches, max_abs_subnormal, subnormal_divergences);
    failures += normal_mismatches;
  }

  // ── Direction B: byte-exact encode of the W8 contract values ──────────
  {
    // The values tests/vt/test_ops_dsa_indexer.cpp:1025-1048 pins on the
    // in-tree codec, plus the same values negated and padded to 64 columns.
    const std::vector<float> contract = {
        0.0f,        -0.0f,       1.0f,        448.0f,      449.0f,      1e30f,   -449.0f,
        1.0625f,     1.1875f,     0.001953125f, 0.0009765625f, 0.25f,  3.0f,    2.5f,
        std::numeric_limits<float>::quiet_NaN(),
        64.0f, 128.0f, 0.03125f, 7.96875f, 8.0f, 0.015625f, 272.0f, 447.9f, 448.1f};
    std::vector<float> vals(kRows * kCols, 0.0f);
    for (uint32_t i = 0; i < contract.size(); ++i) vals[i] = contract[i];
    for (uint32_t i = contract.size(); i < kRows * kCols; ++i) {
      vals[i] = static_cast<float>(i % 97) * 0.125f;  // RNE-exercising fill
    }
    const std::vector<float> expected_vals = vals;  // HostBuffer ctor below MOVES vals
    ttnn::Tensor host{tt::tt_metal::HostBuffer(std::move(vals)), RmSpec(ttnn::DataType::FLOAT32)};
    ttnn::Tensor dev = host.to_device(device.get(), tt::tt_metal::MemoryConfig{});
    std::printf("probe2-encode: f32 tensor on device, typecast to FP8\n");
    ttnn::Tensor quantized = ttnn::typecast(dev, ttnn::DataType::FP8_E4M3);
    std::printf("probe2-encode: FP8 typecast done, reading bytes\n");
    // Byte-exact readback of the FP8 tensor: to_vector<uint8_t> is REFUSED
    // (host_tensor_factory.cpp:220 @ pin) and get_shard with a rank-2
    // coordinate SEGFAULTS on the cpu()'d tensor (device-run2/3 logs), so
    // extract the shard bytes via apply(), which lets the buffer supply the
    // coordinate itself.
    static std::vector<uint8_t> got_bytes_vec;
    got_bytes_vec.clear();
    const ttnn::Tensor cpu_q = quantized.cpu();  // named: host_tensor() refuses temporaries
    cpu_q.host_tensor().buffer().apply(
        [](const tt::tt_metal::HostBuffer& b) {
          const auto span = b.view_bytes();
          got_bytes_vec.assign(reinterpret_cast<const uint8_t*>(span.data()),
                               reinterpret_cast<const uint8_t*>(span.data()) + span.size());
        });
    const uint8_t* got_bytes = got_bytes_vec.data();
    std::printf("probe2-encode: read %zu bytes\n", got_bytes_vec.size());
    int encode_mismatches = 0, encode_subnormal = 0;
    for (uint32_t i = 0; i < kRows * kCols; ++i) {
      const uint8_t want = vt::F32ToF8E4M3(expected_vals[i]);  // the IN-TREE codec
      const uint8_t got = got_bytes[i];
      if (got == want) continue;
      // A normal-domain divergence is a failure; a subnormal-domain
      // divergence is the recorded HW-flush semantics finding.
      const float dec = vt::F8E4M3ToF32(want);
      if (((want >> 3) & 0xFu) == 0u || ((got >> 3) & 0xFu) == 0u) {
        ++encode_subnormal;
        std::printf("ENCODE SUBNORMAL diff idx=%u val=%.9g want=0x%02X got=0x%02X\n", i, expected_vals[i],
                    want, got);
      } else if (BothNan(dec, vt::F8E4M3ToF32(got))) {
        continue;
      } else {
        ++encode_mismatches;
        const double d =
            std::fabs(static_cast<double>(vt::F8E4M3ToF32(got)) - static_cast<double>(dec));
        const double rel = d / std::max(1e-30, std::fabs(static_cast<double>(dec)));
        std::printf("ENCODE MISMATCH idx=%u val=%.9g want=0x%02X got=0x%02X rel=%.3g\n", i, expected_vals[i],
                    want, got, rel);
      }
    }
    std::printf("probe2-encode: byte_mismatches=%d subnormal_diffs=%d\n", encode_mismatches,
                encode_subnormal);
    failures += encode_mismatches;
  }

  std::printf("probe2 %s: failures=%d\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
