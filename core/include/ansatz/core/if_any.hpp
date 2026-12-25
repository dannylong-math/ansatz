/// @file
/// The one kind of branch on a value that kernels use, and counts of how often it is taken.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/enzyme.hpp>
#include <ansatz/core/simd.hpp>

#include <atomic>
#include <concepts>
#include <cstdint>
#include <source_location>
#include <vector>

namespace ansatz::core {

/// How often one call of `if_any` in the source was reached and ran its work.
///
/// All lanes together count once, so numbers for `Simd` are smaller than for plain numbers.
struct IfAnyCount {
  /// Place of the call.
  std::source_location where;

  /// Number of times that the call was reached.
  std::int64_t reached;

  /// Number of times that a lane needed the work, so that it ran.
  std::int64_t taken;
};

namespace detail {

// Counts for one call of if_any. All that were ever reached form a list.
struct IfAnyCounter {
  std::atomic<std::int64_t> reached{0};
  std::atomic<std::int64_t> taken{0};
  std::atomic<bool> listed{false};
  std::source_location where{};
  IfAnyCounter* next = nullptr;
};

inline constinit std::atomic<IfAnyCounter*> if_any_counters{nullptr};

// One for each type of work. Every lambda has a type of its own, so that is one for each call.
template <class Work> inline constinit IfAnyCounter if_any_counter{};

ANSATZ_NOT_DIFFERENTIATED inline void count_if_any(IfAnyCounter& counter, bool taken,
                                                   const std::source_location& where) {
  if (!counter.listed.exchange(true, std::memory_order_relaxed)) {
    counter.where = where;
    counter.next = if_any_counters.load(std::memory_order_relaxed);
    while (!if_any_counters.compare_exchange_weak(counter.next, &counter,
                                                  std::memory_order_release,
                                                  std::memory_order_relaxed)) {
    }
  }
  counter.reached.fetch_add(1, std::memory_order_relaxed);
  counter.taken.fetch_add(taken ? 1 : 0, std::memory_order_relaxed);
}

} // namespace detail

/// How often each call of `if_any` was reached and ran its work, since the start or the last
/// reset.
///
/// A kernel that was compiled for several number types has an entry for each of them. The numbers
/// cover this process, all threads together.
///
/// @return Entries in no particular order, for the calls reached at least once since the start.
///         Empty in builds without assertions, which do not count.
inline std::vector<IfAnyCount> if_any_counts() {
  std::vector<IfAnyCount> counts;
  for (const auto* counter = detail::if_any_counters.load(std::memory_order_acquire);
       counter != nullptr; counter = counter->next) {
    counts.push_back({.where = counter->where,
                      .reached = counter->reached.load(std::memory_order_relaxed),
                      .taken = counter->taken.load(std::memory_order_relaxed)});
  }
  return counts;
}

/// Sets all counts of `if_any` back to zero.
inline void reset_if_any_counts() {
  for (auto* counter = detail::if_any_counters.load(std::memory_order_acquire); counter != nullptr;
       counter = counter->next) {
    counter->reached.store(0, std::memory_order_relaxed);
    counter->taken.store(0, std::memory_order_relaxed);
  }
}

/// Runs `work` if any lane needs it, to skip expensive work that few points need.
///
/// `work` runs for all lanes together, so merge its results with `select`:
///
/// ```cpp
/// Real correction = 0;
/// core::if_any(T > T_limit, [&] { correction = core::select(T > T_limit, expensive(T), 0); });
/// ```
///
/// In builds with assertions, `if_any_counts` tells how often that happened.
///
/// @param mask Which lanes need the work: a `SimdMask`, or a `bool` for plain numbers.
/// @param work Function without arguments. Pass a lambda written in the call, as calls that
///             pass the same type of function are counted together.
/// @param where Place of the call, filled in by the compiler.
template <class Mask, std::invocable Work>
ANSATZ_FUNCTION void if_any(Mask mask, const Work& work,
                            [[maybe_unused]] const std::source_location& where =
                                std::source_location::current()) {
  const bool needed = any_of(mask);
#ifndef NDEBUG
  detail::count_if_any(detail::if_any_counter<Work>, needed, where);
#endif
  if (needed) {
    work();
  }
}

} // namespace ansatz::core
