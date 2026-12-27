/// @file
/// What the programs that measure on several ranks have in common.
#pragma once

#include "ranks.hpp"
#include "results.hpp"
#include "timing.hpp"

#include <ansatz/core/mpi.hpp>

#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <functional>
#include <iostream>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace ansatz::benchmarks {

/// How much to measure.
enum class Amount {
  check,  ///< Only whether everything works.
  little, ///< A few seconds.
  normal, ///< One or two minutes.
  large,  ///< Also fields that are larger than the caches.
};

/// What the user asks for.
struct Arguments {
  Amount amount = Amount::normal;
  bool for_defaults = false; ///< This computer is like those of real runs, and there are enough times.
  bool sockets = false;      ///< Also let only the ranks on a socket share memory.
  int ranks = 0;             ///< How many ranks there have to be, or 0 for any number.
};

/// Reads the arguments of a program.
/// @param words The arguments, without the name of the program.
/// @return What they mean, or nothing if one is wrong.
inline std::optional<Arguments> read_arguments(std::span<const std::string_view> words) {
  Arguments arguments;
  constexpr std::string_view ranks = "--ranks=";
  for (const std::string_view word : words) {
    if (word == "--check") arguments.amount = Amount::check;
    else if (word == "--short") arguments.amount = Amount::little;
    else if (word == "--large") arguments.amount = Amount::large;
    else if (word == "--for-defaults") arguments.for_defaults = true;
    else if (word == "--sockets") arguments.sockets = true;
    else if (word.starts_with(ranks)) {
      const char* const end = word.data() + word.size();
      const auto [rest, error] = std::from_chars(word.data() + ranks.size(), end, arguments.ranks);
      if (error != std::errc() || rest != end || arguments.ranks < 1) return std::nullopt;
    } else {
      return std::nullopt;
    }
  }
  const bool measures_little =
      arguments.amount == Amount::check || arguments.amount == Amount::little;
  if (measures_little) arguments.for_defaults = false;
  return arguments;
}

/// What a benchmark needs.
struct Program {
  core::comm::Mpi ranks;  ///< All ranks.
  Arguments arguments;    ///< What the user asks for.
  Results& results;       ///< Where the times go.
  bool is_correct = true; ///< Whether all variants gave the right results.

  /// How often to measure.
  /// @param size Amount of work on each rank.
  /// @return Fewer rounds if the user wants less, or if each takes long.
  [[nodiscard]] Repeats repeats(long size) const {
    using namespace std::chrono_literals;
    if (arguments.amount == Amount::check) return {.rounds = 1, .shortest_sample = 0ns};
    if (arguments.amount == Amount::little) return {.rounds = 5, .shortest_sample = 500us};
    return {.rounds = size < 32L * 32 * 32 ? 15U : 7U, .shortest_sample = 1ms};
  }

  /// Measures variants on all ranks together, and writes a line for each.
  /// @param what What all have in common.
  /// @param variants What to measure.
  /// @param runs How often a variant does the work each time.
  /// @return The times of one run.
  std::vector<Timing> measure(Measurement what, const std::vector<Variant>& variants, int runs = 1) {
    std::vector<Timing> timings = time_in_turns(variants, repeats(what.size), together(ranks));
    for (std::size_t i = 0; i < variants.size(); ++i) {
      timings[i].best /= runs;
      timings[i].median /= runs;
      timings[i].upper_quartile /= runs;
      what.variant = variants[i].name;
      results.add(what, timings[i]);
    }
    return timings;
  }

  /// Notes whether something is right, on any rank. All ranks call this together.
  /// @param is_right Whether it is on this one.
  /// @param what What to print if not.
  void expect(bool is_right, std::string_view what) {
    std::array<int, 1> wrong{is_right ? 0 : 1};
    ranks.max(wrong);
    if (wrong[0] == 0) return;
    is_correct = false;
    if (ranks.rank() == 0) std::cerr << "wrong: " << what << '\n';
  }
};

/// The `main` of a benchmark. Rank 0 writes the results to the standard output.
/// @param argc As in `main`.
/// @param argv As in `main`.
/// @param commit Version of the source code.
/// @param measure Does the work.
/// @return What `main` returns.
inline int run_program(int argc, char** argv, std::string_view commit,
                       const std::function<void(Program&)>& measure) {
  const core::comm::Mpi ranks;
  const bool is_first = ranks.rank() == 0;
  const std::vector<std::string_view> words(argv + 1, argv + argc);
  const std::optional<Arguments> arguments = read_arguments(words);
  if (!arguments) {
    if (is_first) {
      std::cerr << "Use " << argv[0]
                << " [--check | --short | --large] [--for-defaults] [--sockets] [--ranks=<number>]\n";
    }
    return 2;
  }
  if (arguments->ranks != 0 && arguments->ranks != ranks.size()) {
    std::cerr << "There should be " << arguments->ranks << " ranks, but MPI has " << ranks.size()
              << ". Was the program started by the launcher of another MPI library?\n";
    return 2;
  }
  const Run run = describe_run(ranks, std::string(commit), BENCHMARK_OPTIONS, arguments->for_defaults);
  std::ostream nowhere(nullptr);
  Results results(is_first ? std::cout : nowhere, run);
  Program program{.ranks = ranks, .arguments = *arguments, .results = results};
  measure(program);
  if (is_first && run.suitable != "yes") {
    std::cerr << "Do not choose defaults from these times (" << run.suitable << ").\n";
  }
  return program.is_correct ? 0 : 1;
}

} // namespace ansatz::benchmarks
