/// @file
/// Functions of an application that watch an iteration.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/schedule.hpp>

#include <concepts>
#include <functional>
#include <utility>
#include <vector>

namespace ansatz::core {

/// The functions that an iterative algorithm calls to report its progress.
///
/// The algorithm has one as a member, passes on what the application adds, and calls `notify` once
/// for each step.
///
/// All ranks call them, so a monitor that prints does so on one rank only.
///
/// @tparam Statistics What the algorithm knows about its progress.
template <class Statistics>
class Monitors {
public:
  /// Adds a function that is called whenever a schedule is due.
  ///
  /// @param monitor The function, of which a copy is kept. Capture results by reference.
  /// @param schedule When to call it. Leave it out for every step.
  /// @throws FatalError if the function is an empty `std::function` or a null pointer.
  template <std::copy_constructible F, Schedule<Statistics> S = Always>
    requires std::invocable<F&, const Statistics&> && std::copy_constructible<S>
  void add(F monitor, S schedule = {}) {
    if constexpr (requires { monitor == nullptr; }) {
      if (monitor == nullptr) fatal("the monitor is an empty function");
    }
    monitors_.push_back([monitor = std::move(monitor), schedule = std::move(schedule)](
                            const Statistics& statistics) mutable {
      if (schedule.is_due(statistics)) std::invoke(monitor, statistics);
    });
  }

  /// Calls the functions whose schedule is due, in the order in which they were added.
  ///
  /// @param statistics The progress so far.
  void notify(const Statistics& statistics) {
    for (auto& monitor : monitors_) monitor(statistics);
  }

private:
  std::vector<std::function<void(const Statistics&)>> monitors_; ///< Each with its schedule.
};

} // namespace ansatz::core
