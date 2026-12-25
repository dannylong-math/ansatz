/// @file
/// How the ranks of a run reach each other.
#pragma once

#include <concepts>
#include <cstdlib>

namespace ansatz::core {

/// A type that connects the ranks of a run.
///
/// - `rank()` is the number of this rank, from 0.
/// - `size()` is the number of ranks.
/// - `end_run()` ends all ranks at once, as a failure. If it returns, this rank is aborted. It is `static`, because the handler of
///   uncaught errors calls it, which knows no object.
template <class C>
concept Communication = std::move_constructible<C> && requires(const C& communication) {
  { communication.rank() } -> std::same_as<int>;
  { communication.size() } -> std::same_as<int>;
  { C::end_run() } noexcept -> std::same_as<void>;
};

/// The ways to communicate. Each satisfies the concept `ansatz::core::Communication`.
namespace comm {

/// A run with a single process. This is the default, and needs nothing but the standard library.
class Single {
public:
  /// The number of this rank.
  ///
  /// @return Always 0.
  [[nodiscard]] static constexpr int rank() noexcept { return 0; }

  /// The number of ranks.
  ///
  /// @return Always 1.
  [[nodiscard]] static constexpr int size() noexcept { return 1; }

  /// Ends the program with `std::abort`, which stops a debugger at this place.
  [[noreturn]] static void end_run() noexcept { std::abort(); }
};

} // namespace comm
} // namespace ansatz::core
