/// @file
/// Takes the times of several ways to do the same work, for the programs in this folder.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <functional>
#include <iomanip>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace ansatz::benchmarks {

/// One of the ways to do the work.
struct Variant {
  /// Name in the output.
  std::string name;

  /// Does the work once. It calls `keep` on its result. If it waits for other processes, they have to
  /// measure `Together`, or each of them chooses on its own how often to repeat the work.
  std::function<void()> run;
};

/// How long one run of a variant takes.
struct Timing {
  /// Shortest time, which other programs on the machine disturb least.
  std::chrono::duration<double, std::nano> best;

  /// Time that half of the rounds stay below. Far above `best`, the machine was busy.
  std::chrono::duration<double, std::nano> median;

  /// Time that three quarters of the rounds stay below. It shows how much the times differ.
  std::chrono::duration<double, std::nano> upper_quartile{};
};

/// How often to measure.
struct Repeats {
  /// Number of times that each variant is measured.
  std::size_t rounds = 1000;

  /// Least time for one measurement. Shorter runs are repeated within it. It is much longer than
  /// the clock needs, and short enough that many measurements pass without an interruption.
  std::chrono::nanoseconds shortest_sample = std::chrono::microseconds(20);
};

/// How several processes measure the same work. By default there is only this one.
struct Together {
  /// Returns when all processes are here.
  std::function<void()> start = [] {};

  /// Returns the longest of the times that the processes took. It is the same on all of them, so
  /// they repeat the work equally often.
  std::function<std::chrono::nanoseconds(std::chrono::nanoseconds)> slowest = std::identity();
};

/// Makes the compiler believe that somebody reads the memory behind a pointer, and may change any
/// memory, so that it can neither leave out the work nor do it only once.
/// @param result Start of the array with the results.
inline void keep(const void* result) { asm volatile("" : : "r"(result) : "memory"); }

/// Measures all variants once, then all once more, and so on.
///
/// If the machine gets slower for a while, it does so for all variants. Each runs once before each
/// measurement, so that its data and code are in the cache.
///
/// @tparam Clock Clock to use, for tests.
/// @param variants What to measure.
/// @param repeats How often.
/// @param together Connects the processes that do this at the same time, with the same arguments.
/// @return Times of the variants, in the same order.
/// @pre `repeats.rounds` is at least 1.
template <class Clock = std::chrono::steady_clock>
std::vector<Timing> time_in_turns(const std::vector<Variant>& variants, const Repeats& repeats,
                                  const Together& together = {}) {
  const auto time_of = [&](const Variant& variant, std::size_t count) {
    together.start();
    const auto start = Clock::now();
    for (std::size_t i = 0; i < count; ++i) variant.run();
    return together.slowest(Clock::now() - start);
  };

  std::vector<std::size_t> counts;
  for (const Variant& variant : variants) {
    std::size_t count = 1;
    while (time_of(variant, count) < repeats.shortest_sample) count *= 2;
    counts.push_back(count);
  }

  using Times = std::vector<std::chrono::duration<double, std::nano>>;
  std::vector<Times> times(variants.size());
  for (std::size_t round = 0; round < repeats.rounds; ++round) {
    for (std::size_t i = 0; i < variants.size(); ++i) {
      variants[i].run();
      const Times::value_type time = time_of(variants[i], counts[i]);
      times[i].push_back(time / static_cast<double>(counts[i]));
    }
  }

  std::vector<Timing> timings;
  for (Times& all : times) {
    std::ranges::sort(all);
    timings.push_back({.best = all.front(),
                       .median = all[all.size() / 2],
                       .upper_quartile = all[all.size() * 3 / 4]});
  }
  return timings;
}

/// Writes one row of a Markdown table: the best time per value, and the median in parentheses.
/// @param out Where to write.
/// @param name First cell.
/// @param timings Times of one run, one for each further cell.
/// @param values Number of values that one run calculates.
inline void print_row(std::ostream& out, std::string_view name, const std::vector<Timing>& timings,
                      std::size_t values) {
  const auto count = static_cast<double>(values);
  out << "| " << name << std::fixed << std::setprecision(3);
  for (const Timing& timing : timings) {
    out << " | " << timing.best.count() / count << " (" << timing.median.count() / count << ")";
  }
  out << " |\n";
}

} // namespace ansatz::benchmarks
