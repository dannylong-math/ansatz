/// @file
/// Solves an equation with one unknown between known bounds, inside a kernel.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/nonlin/point_solve.hpp>

#include <concepts>
#include <type_traits>

namespace ansatz::nonlin {

/// A function of one unknown that also returns its derivative, as a
/// `ansatz::core::ValueAndDerivative`.
///
/// @tparam F Type of the function.
/// @tparam T Type of the unknown.
template <class F, class T>
concept FunctionWithSlope = core::Number<T> && requires(const F& f, const T& x) {
  { f(x) } -> std::same_as<core::ValueAndDerivative<T>>;
};

/// A function of one unknown that `solve_bracketed` accepts.
///
/// It returns a number of type `T`, and Enzyme differentiates it. Or it is a `FunctionWithSlope`.
///
/// @tparam F Type of the function.
/// @tparam T Type of the unknown.
template <class F, class T>
concept ScalarFunction =
    FunctionWithSlope<F, T> || (core::Number<T> && core::PointFunction<F, T> &&
                                std::same_as<core::detail::ValueAt<F, T>, T>);

namespace detail {

template <class T, ScalarFunction<T> F> ANSATZ_FUNCTION T value_at(const F& f, const T& x) {
  if constexpr (FunctionWithSlope<F, T>) {
    return f(x).value;
  } else {
    return f(x);
  }
}

template <class T, ScalarFunction<T> F>
ANSATZ_FUNCTION core::ValueAndDerivative<T> value_and_slope_at(const F& f, const T& x) {
  if constexpr (FunctionWithSlope<F, T>) {
    return f(x);
  } else {
    return core::jvp(f, x, T(1));
  }
}

} // namespace detail

/// Solves \f$f(x) = 0\f$ for one unknown between two bounds.
///
/// It uses Newton's method, and halves the interval where that would leave it or is slow. So `f` is
/// never evaluated outside the bounds, and the solution is found from any guess, also if `f` is
/// flat in places. That takes at most about ten iterations more than halving alone. This finds the
/// temperature that belongs to an energy:
///
/// ```cpp
/// const auto excess = [&](const Real& T) { return energy(rho, T) - e; };
/// Real T = 300; // the guess
/// const auto error = nonlin::solve_bracketed(excess, 200, 5000, T);
/// if (error != nonlin::PointSolveError::none) return core::EvaluationError::inner_solve_failed;
/// ```
///
/// The derivative comes from Enzyme, which needs the CMake target `ansatz::derivatives`. Or `f`
/// returns it with its value, such as `core::ValueAndDerivative<Real>{energy - e, heat_capacity}`.
/// A wrong or undefined derivative makes the solve slower. It makes the solution wrong only if it
/// is far too large, as tiny steps then look like the last ones.
///
/// With `Simd`, each lane has its own equation, bounds and guess. A lane that has finished keeps
/// its solution while the others continue. The solution does not depend on the other lanes. If one
/// lane fails, the solve fails.
///
/// Nothing allocates memory.
///
/// @note Do not differentiate a kernel through the iterations. The result can be wrong, for example
/// 0 where the solution is a bound. State the derivative of the solution instead, see
/// `ansatz::core::WithDerivative`.
///
/// @tparam T Type of the unknown: `float`, `double` or a `Simd` of them.
/// @param f Function of the unknown. It is continuous, and has different signs at the bounds or is
///   0 at one of them. A jump or a pole where the sign changes counts as a solution.
/// @param lower Lower bound. `f` has to be defined there. The difference of the bounds must not
///   overflow.
/// @param upper Upper bound. `f` has to be defined there. It may be infinite at both.
/// @param[in,out] x The guess, and then the solution. If the guess is not between the bounds, the
///   solve starts in the middle. After a failure, the guess is still there.
/// @param settings When to stop.
/// @return `none`, or why the solve failed. If several lanes fail, the reason of one of them.
template <core::Number T, ScalarFunction<T> F>
ANSATZ_FUNCTION PointSolveError
solve_bracketed(const F& f, const std::type_identity_t<T>& lower,
                const std::type_identity_t<T>& upper, T& x,
                const std::type_identity_t<PointSolveSettings<T>>& settings = {}) {
  using Mask = decltype(x == x);
  const T width = upper - lower;
  // The difference is not 0 for infinity and NaN.
  if (!core::all_of(lower <= upper && width - width == 0)) return PointSolveError::invalid_bounds;

  // TODO(benchmarks): these two evaluations are a large part of a solve with a good guess. They
  // could wait until an iteration needs to know the sign at a bound.
  const T at_lower = detail::value_at(f, lower);
  const T at_upper = detail::value_at(f, upper);
  if (core::any_of(at_lower != at_lower || at_upper != at_upper)) {
    return PointSolveError::undefined_value;
  }
  if (core::any_of((at_lower < 0 && at_upper < 0) || (at_lower > 0 && at_upper > 0))) {
    return PointSolveError::no_sign_change;
  }

  // Where f is negative and positive. The solution stays between them while they approach it.
  T negative = core::select(at_lower < 0, lower, upper);
  T positive = core::select(at_lower < 0, upper, lower);

  const Mask in_bounds = x >= lower && x <= upper;
  T at = core::select(in_bounds, x, lower + width / 2);
  at = core::select(at_upper == 0, upper, at);
  at = core::select(at_lower == 0, lower, at);

  Mask active(true);
  T last_step = width;
  T step_before = width;
  Mask newton_before(false);
  T allowed = width;
  for (int i = 0; i < settings.max_iterations && core::any_of(active); ++i) {
    const auto [value, slope] = detail::value_and_slope_at(f, at);
    if (core::any_of(active && value != value)) return PointSolveError::undefined_value;
    negative = core::select(value < 0, at, negative);
    positive = core::select(value > 0, at, positive);
    const T low = core::min(negative, positive);
    const T high = core::max(negative, positive);
    const T half = (high - low) / 2;

    // The step may be NaN, but then all comparisons with it are false. With an infinite slope it
    // is 0, which does not mean that the solution is near.
    const T newton = at - value / slope;
    const T size = core::abs(value / slope);
    const T tolerance = detail::largest_last_step(settings, core::abs(at));
    const Mask finite = slope - slope == 0;
    // A first small step proves nothing: f may only be steep there. The steps have to get smaller.
    const Mask close = finite && size <= tolerance && newton_before && size <= last_step;
    // Bisect also where a step is more than half as long as the one before the last, or where the
    // interval is still too long. After ten iterations, what is allowed halves in each. So the
    // solve needs at most about ten iterations more than bisection.
    if (i >= 10) allowed /= 2;
    const Mask use_newton =
        newton > low && newton < high && 2 * size <= step_before && high - low <= allowed;

    T next = core::select(use_newton, newton, low + half);
    next = core::select(close, core::min(core::max(newton, low), high), next);
    at = core::select(active && value != 0, next, at);
    step_before = last_step;
    last_step = size;
    newton_before = use_newton;
    active = active && value != 0 && !close && half > tolerance;
  }
  if (core::any_of(active)) return PointSolveError::too_many_iterations;
  x = at;
  return PointSolveError::none;
}

} // namespace ansatz::nonlin
