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

// Whether the bounds can be used.
template <class T> ANSATZ_FUNCTION bool are_bounds(const T& lower, const T& upper) {
  const T width = upper - lower;
  // The difference is not 0 for infinity and NaN.
  return core::all_of(lower <= upper && width - width == 0);
}

// The guess, or the middle if it is not between the bounds.
template <class T>
ANSATZ_FUNCTION T start_between(const T& lower, const T& upper, const T& guess) {
  return core::select(guess >= lower && guess <= upper, guess, lower + (upper - lower) / 2);
}

// The iterations of the functions below. The solution is between `negative`, where f is negative
// or 0, and `positive`, and they approach it. If the signs there are only assumed, `checked` is
// false. An end is then evaluated as soon as the steps lead there or bisection would rely on it.
template <class T, ScalarFunction<T> F, class Mask>
ANSATZ_FUNCTION PointSolveError iterate_between(const F& f, T negative, T positive, Mask checked,
                                                T at, T& x, const PointSolveSettings<T>& settings) {
  const T width = core::abs(positive - negative);
  Mask negative_checked = checked;
  Mask positive_checked = checked;
  Mask active(true);
  T last_step = width;
  T step_before = width;
  Mask newton_before(false);
  T allowed = width;
  for (int i = 0; i < settings.max_iterations && core::any_of(active); ++i) {
    const auto [value, slope] = detail::value_and_slope_at(f, at);
    if (core::any_of(active && value != value)) return PointSolveError::undefined_value;
    if (core::any_of(active && ((value > 0 && at == negative) || (value < 0 && at == positive)))) {
      return PointSolveError::no_sign_change;
    }
    negative_checked = negative_checked || value < 0;
    positive_checked = positive_checked || value > 0;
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

    // The solution is on the side of `end`.
    const T end = core::select(value > 0, negative, positive);
    const Mask end_checked = negative_checked && positive_checked;
    // Where a tiny step cannot be used, the solution is probably so near that only rounding errors
    // are left. Go as far as the tolerance then, instead of to the middle of a long interval. If
    // the sign changes on the way, that proves it.
    const T near = core::select(end > at, at + tolerance, at - tolerance);
    const Mask nudge = finite && size <= tolerance && !use_newton && high - low <= allowed &&
                       near > low && near < high;
    // The interval is so short that all of it is the solution. Newton's step may still improve it.
    const Mask enclosed = half <= tolerance && end_checked;
    const Mask last_newton = close || (enclosed && finite && size <= 2 * tolerance);

    T next = core::select(end_checked, low + half, end);
    next = core::select(nudge, near, next);
    next = core::select(use_newton, newton, next);
    next = core::select(last_newton, core::min(core::max(newton, low), high), next);
    at = core::select(active && value != 0, next, at);
    step_before = last_step;
    last_step = size;
    newton_before = use_newton;
    active = active && value != 0 && !close && !enclosed;
  }
  if (core::any_of(active)) return PointSolveError::too_many_iterations;
  x = at;
  return PointSolveError::none;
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
/// Nothing allocates memory. If `f` increases, `ansatz::nonlin::solve_increasing` is faster.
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
  if (!detail::are_bounds<T>(lower, upper)) return PointSolveError::invalid_bounds;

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

  T start = detail::start_between<T>(lower, upper, x);
  start = core::select(at_upper == 0, upper, start);
  start = core::select(at_lower == 0, lower, start);
  const auto rising = at_lower < 0;
  return detail::iterate_between<T>(f, core::select(rising, lower, upper),
                                    core::select(rising, upper, lower), decltype(rising)(true),
                                    start, x, settings);
}

/// Solves \f$f(x) = 0\f$ for one unknown between two bounds, where `f` increases.
///
/// It is like `ansatz::nonlin::solve_bracketed`, but evaluates `f` at a bound only if the steps
/// lead there. That saves up to two evaluations, about half of the work with a good guess. If `f`
/// falls somewhere between the bounds, the solve can fail although there is a solution.
///
/// If the solution is outside the bounds by less than the tolerance, the bound may be returned.
///
/// @tparam T Type of the unknown: `float`, `double` or a `Simd` of them.
/// @param f Function of the unknown, as for `ansatz::nonlin::solve_bracketed`.
/// @param lower Lower bound. The difference of the bounds must not overflow.
/// @param upper Upper bound.
/// @param[in,out] x The guess, and then the solution. If the guess is not between the bounds, the
///   solve starts in the middle. After a failure, the guess is still there.
/// @param settings When to stop.
/// @return `none`, or why the solve failed. It is `no_sign_change` if `f` is positive at the lower
///   bound or negative at the upper one. If several lanes fail, the reason of one of them.
template <core::Number T, ScalarFunction<T> F>
ANSATZ_FUNCTION PointSolveError
solve_increasing(const F& f, const std::type_identity_t<T>& lower,
                 const std::type_identity_t<T>& upper, T& x,
                 const std::type_identity_t<PointSolveSettings<T>>& settings = {}) {
  if (!detail::are_bounds<T>(lower, upper)) return PointSolveError::invalid_bounds;
  return detail::iterate_between<T>(f, lower, upper, decltype(x == x)(false),
                                    detail::start_between<T>(lower, upper, x), x, settings);
}

} // namespace ansatz::nonlin
