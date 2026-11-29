// Red-first regression for ISSUE-LOCAL-01M8K5E8SE3M2BT5AR70D290Q5: the CPU
// arm's StageDump allocated its download buffer at a hard-coded 2 bytes per
// element while DBuf::Download copies SizeOf(dtype) bytes, so an F32-shaped
// stage buffer wrote n*4 bytes into an n*2 allocation (heap overflow,
// observed as a double-free abort on the kolibri11 U3 f32 dump path) and the
// checksum decoded the bytes as bf16 pairs, i.e. garbage. This test drives
// the exported StageDump on an F32 buffer with known values and asserts the
// printed checksum equals the exact expected sum and first values.
#include <doctest/doctest.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "vllm/model_executor/models/dense_device_glue.h"
#include "vllm/model_executor/models/kolibri1_forward.h"
#include "vt/ops.h"

namespace {

// Redirects stderr into a temp file for the scope's lifetime so the test can
// read StageDump's [STAGE][CPU] line without polluting the gate log.
class StderrCapture {
 public:
  StderrCapture() {
    path_ = "/tmp/kolibri11_stagedump_test.XXXXXX";
    std::vector<char> buf(path_.begin(), path_.end());
    buf.push_back('\0');
    const int fd = mkstemp(buf.data());
    REQUIRE(fd >= 0);
    path_ = std::string(buf.data());
    ::close(fd);
    std::fflush(stderr);
    ::fstat(::fileno(stderr), &saved_);
    saved_fd_ = ::dup(::fileno(stderr));
    captured_ = ::open(path_.c_str(), O_WRONLY | O_TRUNC);
    ::dup2(captured_, ::fileno(stderr));
  }
  ~StderrCapture() {
    std::fflush(stderr);
    ::dup2(saved_fd_, ::fileno(stderr));
    ::close(saved_fd_);
    ::close(captured_);
    ::remove(path_.c_str());
  }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
  struct stat saved_{};
  int saved_fd_ = -1;
  int captured_ = -1;
};

struct StageLine {
  double sum = 0;
  std::string raw;
};

StageLine ReadLastStageLine(const std::string& path) {
  std::ifstream in(path);
  std::string line;
  StageLine out;
  while (std::getline(in, line)) {
    if (line.find("[STAGE][CPU]") == std::string::npos) continue;
    out.raw = line;
    const size_t pos = line.find("sum=");
    REQUIRE(pos != std::string::npos);
    out.sum = std::strtod(line.c_str() + pos + 4, nullptr);
  }
  return out;
}

}  // namespace

TEST_CASE("kolibri11: StageDump checksums an F32 stage buffer correctly") {
  // The env gate caches on first use; set it before any StageDump call.
  setenv("VT_KOLIBRI1_TT_STAGE_DUMP", "1", 1);

  auto& backend = vt::GetBackend(vt::DeviceType::kCPU);
  vt::Queue q;
  q.device = vt::Device{vt::DeviceType::kCPU, 0};
  const vllm::dense_attn::Dev d{backend, q};

  // Known F32 values, exactly representable in double accumulation.
  const std::vector<float> vals{1.5F, -2.25F, 3.125F, 0.5F,
                                10.0F, -7.75F, 0.125F, 4.0F};
  const std::vector<int64_t> shape{2, 4};
  double want_sum = 0;
  for (float v : vals) want_sum += v;

  {
    vllm::dense_attn::DBuf buf(d, vt::DType::kF32, shape, vals.data());
    StderrCapture cap;
    vllm::StageDump("f32_probe", -3, buf, d);
    std::fflush(stderr);
    const StageLine got = ReadLastStageLine(cap.path());
    REQUIRE_MESSAGE(!got.raw.empty(), "StageDump printed no [STAGE][CPU] line");
    // Pre-fix the checksum decoded F32 bytes as bf16 pairs: for these values
    // the printed sum cannot equal the exact 9.25 here.
    CHECK_MESSAGE(got.sum == doctest::Approx(want_sum).epsilon(1e-9),
                  "F32 stage checksum wrong: got sum=", got.sum,
                  " want=", want_sum, " line=", got.raw);
    CHECK_MESSAGE(got.raw.find("first=[1.500000 -2.250000 3.125000 0.500000]") !=
                      std::string::npos,
                  "first values not the F32 head: ", got.raw);
  }

  // The bf16 arm must keep its existing semantics (bf16-exact values).
  const std::vector<uint16_t> bf{0x3F80u /*1.0*/, 0xC000u /*-2.0*/,
                                 0x3F00u /*0.5*/, 0x4200u /*32.0*/};
  {
    vllm::dense_attn::DBuf buf(d, vt::DType::kBF16, {1, 4}, bf.data());
    StderrCapture cap;
    vllm::StageDump("bf16_probe", -3, buf, d);
    std::fflush(stderr);
    const StageLine got = ReadLastStageLine(cap.path());
    REQUIRE_MESSAGE(!got.raw.empty(), "StageDump printed no [STAGE][CPU] line");
    CHECK_MESSAGE(got.sum == doctest::Approx(31.5).epsilon(1e-9),
                  "bf16 stage checksum wrong: ", got.raw);
  }
}
