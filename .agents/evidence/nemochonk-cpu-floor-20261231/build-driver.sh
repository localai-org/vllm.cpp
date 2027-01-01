#!/usr/bin/env bash
B=/home/lu_zero/Sources/vllm.cpp-nemochonk-cpu-floor/build-cpu
BLZ=$(find $B/CMakeFiles/blake3_vendored.dir -name '*.o' | tr '\n' ' ')
g++ -std=c++20 -O2 -I/home/lu_zero/Sources/vllm.cpp-nemochonk-cpu-floor/include -I/home/lu_zero/Sources/vllm.cpp-nemochonk-cpu-floor/third_party /tmp/nemochonk-cpu-floor-logs/nemochonk_floor_driver.cpp -o /tmp/nemochonk-cpu-floor-logs/nemochonk_floor_driver -Wl,--whole-archive $B/libvllm.a -Wl,--no-whole-archive $BLZ -lpthread
