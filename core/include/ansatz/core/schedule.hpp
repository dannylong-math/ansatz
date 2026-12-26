/// @file
/// Schedules decide when something is due, such as output or the update of a preconditioner.
#pragma once

#include <ansatz/core/error.hpp>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace ansatz::core {

/// A type that decides whether something is due.
///
/// Whoever owns the loop, such as a time stepper or an iterative solver, asks it after each step:
/// `schedule.is_due(statistics)` returns a `bool`. The statistics describe the state of the loop
/// and depend on who owns it, so a schedule may only work with some of them.
///
/// A schedule may keep a state, such as when it was last due. So ask it once per step.
///
/// On several ranks, all of them have to get the same answer, as they act on it together. A
/// schedule that depends on something else than the statistics, such as a clock, has to make sure
/// of that.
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

/// Statistics of a loop that advances in time.
///
/// The member `time` is a floating-point number: the time that was reached.
template <class Statistics>
concept HasTime = requires(const Statistics& statistics) {
  requires std::floating_point<std::remove_cvref_t<decltype(statistics.time)>>;
};

/// A schedule that knows when it wants to be asked next.
///
/// `schedule.next_time(statistics)` returns this time as a `double`, or infinity if there is none.
/// A time stepper shortens its steps so that one of them ends exactly there. It ignores a time that
/// is not after `statistics.time`.
///
/// Call it after `is_due`, with the same statistics.
///
/// @tparam S Type of the schedule.
/// @tparam Statistics Type of the statistics.
template <class S, class Statistics>
concept TimedSchedule = Schedule<S, Statistics> && HasTime<Statistics> &&
                        requires(S& schedule, const Statistics& statistics) {
                          { schedule.next_time(statistics) } -> std::same_as<double>;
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

namespace detail {

// Times that are closer than this are the same, as they differ by rounding only. For example,
// 3 * 0.1 is not 0.3. The size is that of the largest number that the times were computed from.
[[nodiscard]] inline double time_rounding(double size) noexcept {
  return 4 * std::numeric_limits<double>::epsilon() * std::abs(size);
}

} // namespace detail

/// A schedule that is due at given times.
///
/// It is due at the first step that ends at or after one of them. If a step passes several, it is
/// due once. A time stepper ends its steps exactly at these times.
///
/// It is asked first at the start of the loop. The start counts if it is one of the times, and the
/// times before it never do. If the time goes back, a new run starts.
///
/// Times that differ by rounding only are the same: a run that stops at `0.3` has also reached
/// `3 * 0.1`.
class AtTimes {
public:
  /// Sets the times.
  ///
  /// @param times The times, in any order.
  /// @throws FatalError if one of them is not finite.
  AtTimes(std::initializer_list<double> times) : AtTimes(std::vector<double>(times)) {}

  /// Sets the times.
  ///
  /// @param times The times, in any order.
  /// @throws FatalError if one of them is not finite.
  explicit AtTimes(std::vector<double> times) : times_(std::move(times)) {
    if (!std::ranges::all_of(times_, [](double time) { return std::isfinite(time); })) {
      fatal("a schedule cannot be due at a time that is not finite");
    }
    std::ranges::sort(times_);
  }

  /// Whether one of the times was reached since the last question.
  ///
  /// @param statistics Where to find the time.
  /// @return `true` if it is due.
  [[nodiscard]] bool is_due(const HasTime auto& statistics) {
    const auto time = static_cast<double>(statistics.time);
    const bool is_start = !(time > last_time_);
    const double rounding =
        detail::time_rounding(is_start ? time : std::max(std::abs(last_time_), std::abs(time)));
    const auto index = [this](auto place) {
      return static_cast<std::size_t>(place - times_.begin());
    };
    if (is_start) next_ = index(std::ranges::lower_bound(times_, time - rounding));
    const std::size_t first = next_;
    next_ = std::max(first, index(std::ranges::upper_bound(times_, time + rounding)));
    last_time_ = time;
    return next_ != first;
  }

  /// The first of the times that was not reached yet.
  ///
  /// @return The time, or infinity after the last one.
  [[nodiscard]] double next_time(const HasTime auto& /*statistics*/) const noexcept {
    return next_ < times_.size() ? times_[next_] : infinity;
  }

private:
  static constexpr double infinity = std::numeric_limits<double>::infinity(); ///< Never.

  std::vector<double> times_;   ///< In increasing order.
  std::size_t next_ = 0;        ///< The first one that was not reached.
  double last_time_ = infinity; ///< When it was asked last. Infinity before the first question.
};

/// A schedule that is due at regular times: `origin + k * interval` for all integers `k`.
///
/// Otherwise, it works as `AtTimes` does. The times are not sums of many intervals, which would add
/// up their rounding errors.
class EveryInterval {
public:
  /// Sets the times.
  ///
  /// @param interval From one time to the next.
  /// @param origin One of the times. It may lie before or after the start of the loop.
  /// @throws FatalError if the interval is not positive, or if one of them is not finite.
  explicit EveryInterval(double interval, double origin = 0)
      : interval_(interval), origin_(origin) {
    if (!std::isfinite(interval) || interval <= 0 || !std::isfinite(origin)) {
      fatal("the interval of a schedule has to be positive and finite, and its origin finite");
    }
  }

  /// Whether one of the times was reached since the last question.
  ///
  /// @param statistics Where to find the time.
  /// @return `true` if it is due.
  [[nodiscard]] bool is_due(const HasTime auto& statistics) {
    const auto time = static_cast<double>(statistics.time);
    const bool is_start = !(time > last_time_);
    const double rounding = detail::time_rounding(
        std::max({std::abs(origin_), std::abs(time), is_start ? 0 : std::abs(last_time_)}));
    // The division is rounded too, by less than what is added to the time.
    const double reached = std::floor((time + rounding - origin_) / interval_);
    const bool due = is_start ? time_of(reached) >= time - rounding : reached > reached_;
    reached_ = reached;
    last_time_ = time;
    return due;
  }

  /// The first of the times that was not reached yet.
  ///
  /// @return The time.
  [[nodiscard]] double next_time(const HasTime auto& /*statistics*/) const noexcept {
    return time_of(reached_ + 1);
  }

private:
  /// One of the times.
  ///
  /// @param k Its number, an integer.
  /// @return The time.
  [[nodiscard]] double time_of(double k) const noexcept { return origin_ + k * interval_; }

  double interval_;     ///< From one time to the next.
  double origin_;       ///< The time with number 0.
  /// Number of the last time that was reached. An integer, but a `double` has a larger range.
  double reached_ = -1;
  /// When it was asked last. Infinity before the first question.
  double last_time_ = std::numeric_limits<double>::infinity();
};

namespace detail {

// The time that a schedule asks for, or infinity if it does not ask for a time to come.
template <class Statistics, Schedule<Statistics> S>
[[nodiscard]] double requested_time(S& schedule, const Statistics& statistics) {
  if constexpr (TimedSchedule<S, Statistics>) {
    const double time = schedule.next_time(statistics);
    if (time > static_cast<double>(statistics.time)) return time;
  }
  return std::numeric_limits<double>::infinity();
}

} // namespace detail

/// A schedule that is due when at least one of several schedules is.
///
/// ```cpp
/// core::AnyOf(core::EverySteps(100), core::AtTimes{0.5, 2.0})
/// ```
///
/// @tparam S Types of the schedules.
template <class... S>
  requires(sizeof...(S) > 0)
class AnyOf {
public:
  /// Combines schedules.
  ///
  /// @param schedules The schedules, of which copies are kept.
  explicit constexpr AnyOf(S... schedules) : schedules_(std::move(schedules)...) {}

  /// Asks all schedules, as each of them may keep a state.
  ///
  /// @param statistics What the schedules need.
  /// @return `true` if one of them is due.
  template <class Statistics>
    requires(Schedule<S, Statistics> && ...)
  [[nodiscard]] constexpr bool is_due(const Statistics& statistics) {
    bool due = false;
    std::apply([&](S&... schedule) { ((due = schedule.is_due(statistics) || due), ...); },
               schedules_);
    return due;
  }

  /// The first time that one of the schedules asks for.
  ///
  /// @param statistics What the schedules need.
  /// @return The time, or infinity if there is none.
  template <class Statistics>
    requires(TimedSchedule<S, Statistics> || ...)
  [[nodiscard]] double next_time(const Statistics& statistics) {
    return std::apply(
        [&](S&... schedule) {
          return std::min({detail::requested_time(schedule, statistics)...});
        },
        schedules_);
  }

private:
  std::tuple<S...> schedules_; ///< The schedules.
};

/// A schedule that is due when all of several schedules are, at the same step.
///
/// @tparam S Types of the schedules.
template <class... S>
  requires(sizeof...(S) > 0)
class AllOf {
public:
  /// Combines schedules.
  ///
  /// @param schedules The schedules, of which copies are kept.
  explicit constexpr AllOf(S... schedules) : schedules_(std::move(schedules)...) {}

  /// Asks all schedules, as each of them may keep a state.
  ///
  /// @param statistics What the schedules need.
  /// @return `true` if all of them are due.
  template <class Statistics>
    requires(Schedule<S, Statistics> && ...)
  [[nodiscard]] constexpr bool is_due(const Statistics& statistics) {
    bool due = true;
    std::apply([&](S&... schedule) { ((due = schedule.is_due(statistics) && due), ...); },
               schedules_);
    return due;
  }

  /// The first time that one of the schedules asks for.
  ///
  /// They cannot all be due before the last one. But a step that passes the time of one schedule
  /// makes that one due at the end of the step, so the size of the steps would decide.
  ///
  /// @param statistics What the schedules need.
  /// @return The time, or infinity if there is none.
  template <class Statistics>
    requires(TimedSchedule<S, Statistics> || ...)
  [[nodiscard]] double next_time(const Statistics& statistics) {
    return std::apply(
        [&](S&... schedule) {
          return std::min({detail::requested_time(schedule, statistics)...});
        },
        schedules_);
  }

private:
  std::tuple<S...> schedules_; ///< The schedules.
};

/// What a schedule says after a step, see `ask`.
struct ScheduleAnswer {
  bool is_due; ///< Whether it is due.
  /// The next time at which it wants to be asked. Infinity if it does not ask for a time to come.
  double next_time;
};

/// Asks a schedule whether it is due and when it wants to be asked next. For whoever owns a loop.
///
/// @param schedule Any schedule, with a `next_time` or without.
/// @param statistics The state of the loop.
/// @return Both answers.
template <class Statistics, Schedule<Statistics> S>
[[nodiscard]] ScheduleAnswer ask(S& schedule, const Statistics& statistics) {
  const bool is_due = schedule.is_due(statistics);
  return {.is_due = is_due,
          .next_time = detail::requested_time(schedule, statistics)};
}

} // namespace ansatz::core
