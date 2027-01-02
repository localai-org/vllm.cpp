#!/usr/bin/env bash
# SCRATCH (w9 stage-4 capture) apply/restore of the dump hook + the scratch
# test + its CMake registration. Byte-for-byte restore is sha-verified.
set -e
cd /home/lu_zero/Sources/vllm.cpp-w9wave
MODE="$1"  # apply | restore
case "$MODE" in
apply)
  python3 - <<'PYEOF'
import hashlib, pathlib
fwd = pathlib.Path("src/vllm/model_executor/models/nemochonk_forward.cpp")
src = fwd.read_text()
anchor = """    VT_CHECK(vt::Fp8DsMlaForkRowScalesInWindow(
                 &kv_rows[kv_row_bytes * static_cast<size_t>(t)], hd),
             "NemoChonk DSA mixer (FP8 KV cache): token " + std::to_string(t) +
                 " quantized to a scale outside the pin window {0} \u222a [2^-23, "
                 "2^7] \u2014 the cache-write floor did not lift (the pin kernel "
                 "would flush it to a silent zero)");
  }
"""
assert src.count(anchor) == 1, ("anchor count", src.count(anchor))
hook = anchor + """
  // SCRATCH capture hook (w9 stage 4, NEVER committed): with VT_W9S4_DUMP
  // set, append one record per DSA-mixer call \u2014 [tokens, hd] u64, the f32 K
  // rows, the f32 V rows, the produced 528-byte fork rows \u2014 so the stage-4
  // anchor fixture is captured from the pinned artifact's real forward. The
  // tree is restored byte-for-byte after the capture run (sha-verified).
  if (const char* w9s4_dump = std::getenv("VT_W9S4_DUMP")) {
    static std::FILE* w9s4_out = nullptr;
    if (w9s4_out == nullptr) w9s4_out = std::fopen(w9s4_dump, "wb");
    const std::uint64_t w9s4_header[2] = {static_cast<std::uint64_t>(tokens),
                                          static_cast<std::uint64_t>(hd)};
    std::fwrite(w9s4_header, 8, 2, w9s4_out);
    std::fwrite(key.data(), 4,
                static_cast<size_t>(tokens) * static_cast<size_t>(hd), w9s4_out);
    std::fwrite(value.data(), 4,
                static_cast<size_t>(tokens) * static_cast<size_t>(hd), w9s4_out);
    std::fwrite(kv_rows.data(), 1, kv_rows.size(), w9s4_out);
    std::fflush(w9s4_out);
  }
"""
src = src.replace(anchor, hook, 1)
src = src.replace("#include <cstring>", "#include <cstdio>\n#include <cstring>", 1)
fwd.write_text(src)
print("hook applied; sha", hashlib.sha256(fwd.read_bytes()).hexdigest()[:16])
PYEOF
  cp /tmp/w9s4-staging/test_nemochonk_w9s4_capture.cpp tests/vllm/models/test_nemochonk_w9s4_capture.cpp
  python3 - <<'PYEOF'
import pathlib
cm = pathlib.Path("tests/CMakeLists.txt")
src = cm.read_text()
line = "vllm_cpp_add_test(test_nemochonk_w9s4_capture vllm/models/test_nemochonk_w9s4_capture.cpp)\n"
if line not in src:
    anchor = 'vllm_cpp_add_test(test_nemochonk_realckpt vllm/models/test_nemochonk_realckpt.cpp)\n'
    assert src.count(anchor) == 1
    i = src.index(anchor) + len(anchor)
    # after the realckpt target_compile_definitions block (2 lines)
    src = src[:i] + 'target_compile_definitions(test_nemochonk_realckpt PRIVATE\n  NEMOCHONK_FIXTURE_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures/nemochonk")\n' + "# SCRATCH (w9 stage-4 capture, never committed).\n" + line + src[i:]
    cm.write_text(src)
print("cmake ok")
PYEOF
  cmake -S . -B /tmp/w9stage3-tt > /tmp/w9s4-staging/cmake.log 2>&1 || { tail -5 /tmp/w9s4-staging/cmake.log; exit 1; }
  ninja -C /tmp/w9stage3-tt test_nemochonk_w9s4_capture
  ;;
restore)
  git checkout -- src/vllm/model_executor/models/nemochonk_forward.cpp tests/CMakeLists.txt
  rm -f tests/vllm/models/test_nemochonk_w9s4_capture.cpp
  sha256sum src/vllm/model_executor/models/nemochonk_forward.cpp tests/CMakeLists.txt
  git status --short
  ;;
esac
