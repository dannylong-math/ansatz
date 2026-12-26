/// @file
/// Integration of a system of equations in time.
///
/// ```cpp
/// ode::TimeStepper stepper({.end_time = 1.0, .time_step = 0.01}, layout);
/// stepper.add_explicit_residual(residual); // u' = residual(t, u)
/// registry.connect(stepper);               // the stepper creates its vectors
/// registry.allocate();
///
/// // Set u to the state at the start time. Afterwards, it is the one at the end time.
/// if (auto result = stepper.solve(u); !result) core::fatal(result.error().message);
/// ```
#pragma once

#include <ansatz/core/agree_on_failure.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/ode/callbacks.hpp>

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ansatz::ode {

/// How a time stepper gets from one time to the next.
enum class Method : std::uint8_t {
  /// The explicit Runge-Kutta method of order 3 with three stages by Shu and Osher. It is strong
  /// stability preserving: what a forward Euler step keeps, such as positive values, it keeps too,
  /// up to the same step size. Needs an explicit residual.
  ssprk3,
};

/// Name of a method, for logs.
///
/// @param method The method to name.
/// @return The name of the enumerator.
[[nodiscard]] constexpr std::string_view to_string(Method method) noexcept {
  switch (method) {
  case Method::ssprk3: return "ssprk3";
  }
  std::unreachable();
}

/// Why a time stepper stopped before the end time.
enum class [[nodiscard]] StepError : std::uint8_t {
  evaluation_failed, ///< A function supplied by the user, such as a residual, failed.
};

/// Name of an error, for logs.
///
/// @param error The error to name.
/// @return The name of the enumerator.
[[nodiscard]] constexpr std::string_view to_string(StepError error) noexcept {
  switch (error) {
  case StepError::evaluation_failed: return "evaluation_failed";
  }
  std::unreachable();
}

/// The options of a time stepper. Times have the unit that the application chooses.
struct TimeStepperSettings {
  double start_time = 0; ///< Where the integration starts.
  /// Where it ends, exactly. Has to be set.
  double end_time = std::numeric_limits<double>::quiet_NaN();
  /// Size of each step. The last one is shorter if necessary. Has to be set.
  double time_step = std::numeric_limits<double>::quiet_NaN();
  Method method = Method::ssprk3; ///< How to get from one time to the next.
};

/// What a time stepper did so far, and where it is.
struct StepStatistics {
  double time = 0; ///< The time of the state.
  double dt = 0;   ///< Size of the last step that was tried, or 0 before the first one.
  std::size_t step = 0;                          ///< Number of steps so far.
  std::size_t explicit_residual_evaluations = 0; ///< How often the explicit residual was called.
};

/// Integrates \f$\dot u = R(t, u)\f$ from a start time to an end time.
///
/// Add the functions that make up the equation, then connect the stepper to the registry.
///
/// The registry refers to the stepper, so it stays at its place in memory: it can be neither
/// copied nor moved. The size of the layout may change between two calls of `solve`.
///
/// @tparam V Type of the vectors. Found from the layout, with values of type `double`.
template <core::DistributedVector V>
class TimeStepper {
public:
  using value_type = typename V::value_type;   ///< Type of the numbers.
  using layout_type = typename V::layout_type; ///< Type of the layout.

  /// Checks the settings.
  ///
  /// @param settings The options.
  /// @param layout Size of the state.
  /// @throws core::FatalError if a time is missing or not finite, if the end is before the start,
  ///   or if the time step is not positive or too small to change the time.
  TimeStepper(const TimeStepperSettings& settings, const layout_type& layout)
      : settings_(settings), layout_(layout) {
    if (!std::isfinite(settings.start_time) || !std::isfinite(settings.end_time) ||
        settings.end_time < settings.start_time) {
      core::fatal("the start and end time have to be finite, and the end not before the start");
    }
    if (!std::isfinite(settings.time_step) || settings.time_step <= 0) {
      core::fatal("the time step has to be positive and finite");
    }
    if (settings.start_time + settings.time_step == settings.start_time ||
        settings.end_time - settings.time_step == settings.end_time) {
      core::fatal("the time step is too small to change the time in double precision");
    }
  }

  TimeStepper(const TimeStepper&) = delete;
  TimeStepper& operator=(const TimeStepper&) = delete;

  /// Sets the function that computes the time derivative.
  ///
  /// @tparam Output Whether the function adds to its output, which is then set to 0 before each
  ///   call, or sets every entry of it.
  /// @param residual The function, of which the stepper keeps a copy. Pass `std::ref(residual)` to
  ///   refer to an object that cannot be copied or whose data is read later.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if there is one already, or if the function is an empty
  ///   `std::function` or a null pointer.
  template <OutputMode Output = Accumulate, ExplicitResidual<V> F>
    requires std::copy_constructible<F>
  TimeStepper& add_explicit_residual(F residual) {
    if (explicit_residual_) core::fatal("the time stepper has an explicit residual already");
    if constexpr (requires { residual == nullptr; }) {
      if (residual == nullptr) core::fatal("the explicit residual is an empty function");
    }
    if constexpr (std::same_as<Output, Accumulate>) {
      explicit_residual_ = [residual = std::move(residual)](double t, const V& u,
                                                            V& u_dot) mutable -> EvaluationResult {
        u_dot.zero();
        return residual(t, u, u_dot);
      };
    } else {
      explicit_residual_ = std::move(residual);
    }
    return *this;
  }

  /// Creates the vectors that the method needs. Programs call `registry.connect(stepper)` instead,
  /// which calls this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry>
  void create_storage([[maybe_unused]] Registry& registry) {
    constexpr std::size_t count = 2; // the state of a stage, and its time derivative
    work_.reserve(count);
    while (work_.size() < count) {
      work_.push_back(layout_.template create_vector<value_type>(core::Lifetime::scratch));
    }
  }

  /// Integrates from the start time to the end time. All ranks call it together.
  ///
  /// Each call starts at the start time, also after a failure, so set `u` again before the next one.
  ///
  /// @param[in,out] u The state at the start time, which becomes that at the end time. After a
  ///   failure, it is the one after the last good step, at `statistics().time`.
  /// @return A failure on all ranks if a function failed on one of them. The first of the ranks
  ///   where it failed returns the message of the function, and all others name that rank.
  /// @throws core::FatalError before the first step, if the method needs a function that was not
  ///   added, or if the stepper was not connected to the registry.
  /// @pre `u` has the layout of the stepper, and `ansatz::core::MemoryRegistry::allocate` was
  ///   called.
  core::Result<void, StepError> solve(V& u) {
    check_ready();
    const double start = settings_.start_time;
    const double end = settings_.end_time;
    statistics_ = {.time = start};
    while (statistics_.time < end) {
      // The times are rounded, so the last step may have to be a little longer than the others.
      constexpr double rounding = 1e-6;
      const double remaining = end - statistics_.time;
      const bool is_last = remaining <= settings_.time_step * (1 + rounding);
      statistics_.dt = is_last ? remaining : settings_.time_step;
      if (auto result = step_ssprk3(u, statistics_.time, statistics_.dt); !result) return result;
      ++statistics_.step;
      // Not a sum of all steps, which would add up their rounding errors.
      statistics_.time =
          is_last ? end : start + static_cast<double>(statistics_.step) * settings_.time_step;
    }
    return core::ok();
  }

  /// What happened since the start of the last call of `solve`.
  ///
  /// @return The statistics, valid as long as this object.
  [[nodiscard]] const StepStatistics& statistics() const noexcept { return statistics_; }

private:
  /// Checks that everything the method needs is there.
  ///
  /// @throws core::FatalError if something is missing.
  void check_ready() const {
    if (!explicit_residual_) {
      core::fatal("the method " + std::string(to_string(settings_.method)) +
                  " needs an explicit residual: call add_explicit_residual before solve");
    }
    if (work_.empty()) {
      core::fatal("the time stepper has no memory: connect it to the registry before solve");
    }
  }

  /// Calls the explicit residual on all ranks, which then agree on whether it failed.
  ///
  /// @param t The time.
  /// @param u The state.
  /// @param u_dot Receives its time derivative.
  /// @return Whether it succeeded on all ranks.
  core::Result<void, StepError> evaluate(double t, const V& u, V& u_dot) {
    ++statistics_.explicit_residual_evaluations;
    auto result =
        explicit_residual_(t, u, u_dot).transform_error([](core::EvaluationError /*error*/) {
          return StepError::evaluation_failed;
        });
    return core::agree_on_failure(layout_.context(), std::move(result));
  }

  /// Takes one step with `Method::ssprk3`.
  ///
  /// @param u The state, which stays as it is after a failure.
  /// @param t The time before the step.
  /// @param dt Size of the step.
  /// @return Whether it succeeded.
  core::Result<void, StepError> step_ssprk3(V& u, double t, double dt) {
    const auto number = [](double x) { return static_cast<value_type>(x); };
    V& stage = work_[0];
    V& u_dot = work_[1];

    if (auto result = evaluate(t, u, u_dot); !result) return result;
    stage = u + number(dt) * u_dot;
    if (auto result = evaluate(t + dt, stage, u_dot); !result) return result;
    stage = number(3.0 / 4) * u + number(1.0 / 4) * stage + number(dt / 4) * u_dot;
    if (auto result = evaluate(t + dt / 2, stage, u_dot); !result) return result;
    u = number(1.0 / 3) * u + number(2.0 / 3) * stage + number(2 * dt / 3) * u_dot;
    return core::ok();
  }

  TimeStepperSettings settings_; ///< The options.
  layout_type layout_;           ///< Size of the state.
  StepStatistics statistics_;    ///< What happened so far.
  /// Computes the time derivative. Empty if it was not added.
  std::function<EvaluationResult(double, const V&, V&)> explicit_residual_;
  std::vector<V> work_; ///< Vectors for the stages. Empty until it is connected.
};

/// Finds the type of the vectors from the layout. Their numbers are of type `double`.
template <class L>
TimeStepper(const TimeStepperSettings&, const L&)
    -> TimeStepper<std::remove_cvref_t<
        decltype(std::declval<const L&>().template create_vector<double>(core::Lifetime::scratch))>>;

} // namespace ansatz::ode
