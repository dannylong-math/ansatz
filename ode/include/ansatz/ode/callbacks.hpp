/// @file
/// The functions that an application gives to a time stepper.
///
/// They all follow the same rules:
///
/// - Inputs come first and are `const`, outputs come last.
/// - Data beyond the arguments belongs to the function object, for example in the captures of a
///   lambda.
/// - They return an `ansatz::ode::EvaluationResult`: `ansatz::core::ok()`, or
///   `ansatz::core::recoverable(...)` if they could not compute the output. For a problem that no
///   smaller step can solve, they call `ansatz::core::fatal`.
///
/// All ranks call them together. A failure on one rank is not known to the others until the stepper
/// tells them, so a function that communicates must do all of its communication also after a
/// failure, and then return the first one. Otherwise the other ranks wait forever.
/// `ansatz::core::Result::and_also` joins two steps in this way.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>

#include <concepts>

namespace ansatz::ode {

/// What a function given to a time stepper returns.
using EvaluationResult = core::Result<void, core::EvaluationError>;

/// Computes the time derivative of the state: \f$\dot u = R(t, u)\f$.
///
/// For a time `t` and vectors `u` and `u_dot`, `residual(t, u, u_dot)` reads `u` and writes
/// `u_dot`. If it needs ghost values of `u`, it refreshes them itself, which works for a `const`
/// vector.
///
/// ```cpp
/// // u' = -k u
/// const auto decay = [k](double, const Vector& u, Vector& u_dot) -> ode::EvaluationResult {
///   u_dot += -k * u; // u_dot is 0 before the call, see ode::Accumulate
///   return core::ok();
/// };
/// ```
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class F, class V, class Time = double>
concept ExplicitResidual =
    core::DistributedVector<V> && requires(F& residual, Time t, const V& u, V& u_dot) {
      { residual(t, u, u_dot) } -> std::same_as<EvaluationResult>;
    };

/// Says that a function adds to its output, which is therefore set to 0 before each call.
///
/// This holds for the entries that a rank owns. Ghost entries are left as they are.
struct Accumulate {};

/// Says that a function sets every entry of its output, which saves setting it to 0 before.
///
/// The output holds arbitrary numbers before the call.
struct Overwrite {};

/// What a function does with its output: `Accumulate` or `Overwrite`.
template <class T>
concept OutputMode = std::same_as<T, Accumulate> || std::same_as<T, Overwrite>;

/// Says how large the next step may be, for example to keep an explicit method stable.
///
/// `limit(t, u, dt_max)` gets the time and the state at the start of the step, and sets `dt_max` to
/// the largest step, a positive number. Before the call, `dt_max` is infinity, which means no
/// limit, so a rank without cells leaves it as it is.
///
/// Each rank looks at its own part of the state only. The stepper takes the smallest limit of all.
///
/// ```cpp
/// const auto limit = [&](double, const Vector& u, double& dt_max) -> ode::EvaluationResult {
///   for (double speed : u.owned_values()) dt_max = std::min(dt_max, dx / std::abs(speed));
///   return core::ok();
/// };
/// ```
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class F, class V, class Time = double>
concept TimeStepLimit =
    core::DistributedVector<V> && requires(F& limit, Time t, const V& u, Time& dt_max) {
      { limit(t, u, dt_max) } -> std::same_as<EvaluationResult>;
    };

/// Works on the state after a stage or a step, and may change it, for example to keep it positive.
///
/// `postprocessor(t, u)` gets the time and the state. A change is only seen by functions that run
/// later. Ghost values are not up to date, neither before nor after a change, so every function
/// refreshes those that it needs.
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class F, class V, class Time = double>
concept StatePostprocessor =
    core::DistributedVector<V> && requires(F& postprocessor, Time t, V& u) {
      { postprocessor(t, u) } -> std::same_as<EvaluationResult>;
    };

/// Reads the state of a run, for output and diagnostics.
///
/// `postprocessor(t, u)` gets the time and the state. A function that could change the state does
/// not satisfy it. Refreshing the ghost values of `u` is allowed.
///
/// ```cpp
/// const auto print_norm = [](double t, const Vector& u) -> ode::EvaluationResult {
///   const double norm = u.norm(); // on all ranks
///   if (u.layout().context().communication().rank() == 0) std::println("{} {}", t, norm);
///   return core::ok();
/// };
/// ```
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class F, class V, class Time = double>
concept Postprocessor =
    core::DistributedVector<V> && requires(F& postprocessor, Time t, const V& u) {
      { postprocessor(t, u) } -> std::same_as<EvaluationResult>;
    };

} // namespace ansatz::ode
