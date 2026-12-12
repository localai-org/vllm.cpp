// A thread-local phase clock for attribution instruments.
//
// The shape is `VT_FLINT_PHASE_TIMING`'s (`flint.cpp`: a scoped timer whose
// destination is a thread-local accumulator), factored out so more than one
// translation unit can bracket its own call sites into ONE table. A forward
// installs a `Sink` for the duration of a step; every `Scope` constructed
// meanwhile reports its wall time to it, and a `Scope` outside that window is a
// single null check. The instrument never touches an operand: it reads the
// clock, and in `drain` mode waits for work already submitted.
//
// `drain` exists because a Tenstorrent queue is ASYNCHRONOUS: a host-side scope
// around an enqueue measures dispatch, not device time. When a caller asks for
// synchronous attribution the sink supplies a drain, which the scope runs
// BEFORE it reads the clock, so the elapsed time is the phase's device cost.
#pragma once

#include <chrono>

namespace vllm {
namespace phase_clock {

struct Sink {
  // Receives one completed scope. `name` is the caller's static string.
  void (*add)(const char* name, double ms) = nullptr;
  // Optional: wait for all prior work before the elapsed time is read. Null
  // means host-side attribution only.
  void (*drain)() = nullptr;
};

// The sink the current step installed, or null when no instrument is armed.
inline thread_local Sink* g_sink = nullptr;

inline double Ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// Brackets one phase. Costs one thread-local load and compare when no sink is
// installed.
class Scope {
 public:
  explicit Scope(const char* name) : name_(name), t0_(std::chrono::steady_clock::now()) {}
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
  // Closes the phase early. Idempotent, so a caller can end a scope before the
  // end of its C++ block and the destructor stays a no-op.
  void Stop() {
    if (done_) return;
    done_ = true;
    Sink* s = g_sink;
    if (s == nullptr) return;
    if (s->drain != nullptr) s->drain();
    if (s->add != nullptr) s->add(name_, Ms(t0_, std::chrono::steady_clock::now()));
  }
  ~Scope() { Stop(); }

 private:
  const char* name_;
  std::chrono::steady_clock::time_point t0_;
  bool done_ = false;
};

}  // namespace phase_clock
}  // namespace vllm
