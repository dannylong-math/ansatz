/// @file
/// Schedules decide when something is due, such as output or the update of a preconditioner.
#pragma once

#include <ansatz/core/error.hpp>

#include <concepts>
#include <cstddef>
#include <string>
#include <type_traits>

namespace ansatz::core {

/// A type that decides whether something is due.
///
/// Whoever owns the loop, such as a time stepper or an iterative solver, asks it after each step:
/// `schedule.is_due(statistics)` returns a `bool`. The statistics describe the state of the loop
/// and depend on who owns it, so a schedule may only work with some of them.
///
/// A schedule may keep a state, such as when it was last due. So ask it once per step.
///
/// ```cpp
/// // Due after a step that needed many iterations.
/// struct AfterHardSteps {
///   bool is_due(const StepStatistics& statistics) const { return statistics.iterations > 20; }
/// };
/// ```
///
/// @tparam S Type of the schedule.
/// @tparam Statistics Type of the statistics.
template <class S, class Statistics>
concept Schedule = requires(S& schedule, const Statistics& statistics) {
  { schedule.is_due(statistics) } -> std::same_as<bool>;
};

/// Statistics that count steps.
///
/// The member `step` is an integer: the number of steps so far, not negative. For an iterative
/// solver, a step is an iteration.
template <class Statistics>
concept CountsSteps = requires(const Statistics& statistics) {
  requires std::integral<std::remove_cvref_t<decltype(statistics.step)>>;
  requires !std::same_as<std::remove_cvref_t<decltype(statistics.step)>, bool>;
};

/// A schedule that is due every time it is asked, whatever the statistics are.
struct Always {
  /// Always due.
  ///
  /// @return `true`.
  [[nodiscard]] static constexpr bool is_due(const auto& /*statistics*/) noexcept { return true; }
};

/// A schedule that is due at every `n`-th step.
///
/// These are the steps 0, `n`, `2 * n` and so on. Step 0 only matters to a loop that asks before
/// its first step.
class EverySteps {
public:
  /// Sets the distance.
  ///
  /// @param n Number of steps from one time to the next.
  /// @throws FatalError if `n` is not positive.
  template <std::integral Integer>
    requires(!std::same_as<Integer, bool>)
  explicit constexpr EverySteps(Integer n) : n_(static_cast<std::size_t>(n)) {
    if (n <= 0) fatal("a schedule cannot be due every " + std::to_string(n) + " steps");
  }

  /// Whether the number of steps is a multiple of `n`.
  ///
  /// @param statistics Where to find the number of steps.
  /// @return `true` if it is due.
  [[nodiscard]] constexpr bool is_due(const CountsSteps auto& statistics) const noexcept {
    return static_cast<std::size_t>(statistics.step) % n_ == 0;
  }

private:
  std::size_t n_; ///< Number of steps from one time to the next.
};

} // namespace ansatz::core
