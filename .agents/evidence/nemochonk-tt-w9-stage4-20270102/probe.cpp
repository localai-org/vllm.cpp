// W9 stage-4 smoke probe: our arm's fp8_ds_mla row writer + dequantizer on
// the same f32 fixture bytes, for the fork-runner comparison. Scratch tool,
// not a tree file (fp8_kv.h is header-only).
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include "vt/fp8_kv.h"

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: probe <kv.bin> <out-prefix> [floor]\n"); return 2; }
  FILE* in = fopen(argv[1], "rb");
  if (!in) { perror("open"); return 1; }
  fseek(in, 0, SEEK_END);
  const long bytes = ftell(in);
  fseek(in, 0, SEEK_SET);
  std::vector<float> data(static_cast<size_t>(bytes) / 4);
  if (fread(data.data(), 4, data.size(), in) != data.size()) { return 1; }
  fclose(in);
  const int64_t head = 256;
  const int64_t tokens = static_cast<int64_t>(data.size()) / (2 * head);
  const float floor_ = argc > 3 ? static_cast<float>(atof(argv[3])) : 0.0f;
  const int64_t row_bytes = vt::Fp8DsMlaForkRowBytes(head);
  std::vector<uint8_t> rows(static_cast<size_t>(row_bytes * tokens), 0xAB);
  for (int64_t t = 0; t < tokens; ++t) {
    vt::WriteFp8DsMlaRow(&data[static_cast<size_t>(2 * t * head)],
                         &data[static_cast<size_t>((2 * t + 1) * head)],
                         head, floor_, &rows[static_cast<size_t>(row_bytes * t)]);
  }
  FILE* out = fopen((std::string(argv[2]) + ".our-rows.bin").c_str(), "wb");
  fwrite(rows.data(), 1, rows.size(), out);
  fclose(out);
  // Our dequant on our rows (the arm's reader), bf16 out.
  std::vector<uint16_t> deq(static_cast<size_t>(2 * head * tokens));
  for (int64_t t = 0; t < tokens; ++t) {
    vt::DequantFp8DsMlaRow(&rows[static_cast<size_t>(row_bytes * t)], head,
                           &deq[static_cast<size_t>(2 * head * t)],
                           &deq[static_cast<size_t>(2 * head * t + head)]);
  }
  out = fopen((std::string(argv[2]) + ".our-deq.bin").c_str(), "wb");
  fwrite(deq.data(), 2, deq.size(), out);
  fclose(out);
  fprintf(stderr, "our rows %lld x %lld, deq %zu bf16 (floor %g)\n",
          static_cast<long long>(tokens), static_cast<long long>(row_bytes),
          deq.size(), static_cast<double>(floor_));
  return 0;
}
