/// @file
/// Solves a few equations with as many unknowns, inside a kernel.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_lu.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/nonlin/point_solve.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace ansatz::nonlin {

/// What a function returns that calculates its own Jacobian for `solve_newton`.
///
/// @tparam T Type of the numbers: `float`, `double` or a `Simd` of them.
/// @tparam N Number of equations and unknowns.
template <core::Number T, std::size_t N> struct ValueAndJacobian {
  /// Value \f$f(x)\f$.
  linalg::SmallVector<T, N> value;

  /// Derivatives \f$\partial f_i / \partial x_j\f$, in row \f$i\f$ and column \f$j\f$.
  linalg::SmallMatrix<T, N, N> jacobian;
};

/// A function of a few unknowns that also returns its Jacobian, as a `ValueAndJacobian`.
///
/// @tparam F Type of the function.
/// @tparam T Type of the numbers.
/// @tparam N Number of equations and unknowns.
template <class F, class T, std::size_t N>
concept FunctionWithJacobian =
    core::Number<T> && requires(const F& f, const linalg::SmallVector<T, N>& x) {
      { f(x) } -> std::same_as<ValueAndJacobian<T, N>>;
    };

/// A function of a few unknowns that `solve_newton` accepts.
///
/// It returns a `ansatz::linalg::SmallVector` of the size of its argument, and Enzyme
/// differentiates it. Or it is a `FunctionWithJacobian`.
///
/// @tparam F Type of the function.
/// @tparam T Type of the numbers.
/// @tparam N Number of equations and unknowns.
template <class F, class T, std::size_t N>
concept PointEquations =
    FunctionWithJacobian<F, T, N> ||
    (core::Number<T> && core::PointFunction<F, linalg::SmallVector<T, N>> &&
     std::same_as<core::detail::ValueAt<F, linalg::SmallVector<T, N>>, linalg::SmallVector<T, N>>);

namespace detail {

template <core::Number T, std::size_t N, PointEquations<T, N> F>
ANSATZ_FUNCTION ValueAndJacobian<T, N> value_and_jacobian_at(const F& f,
                                                             const linalg::SmallVector<T, N>& x) {
  if constexpr (FunctionWithJacobian<F, T, N>) {
    return f(x);
  } else {
    // TODO(benchmarks): the derivatives also calculate the value, once for each unknown.
    return {.value = f(x), .jacobian = core::jacobian(f, x)};
  }
}

// The largest absolute value. It can lose a NaN, so check the numbers as well.
template <core::Number T, std::size_t N>
ANSATZ_FUNCTION T largest(const linalg::SmallVector<T, N>& x) {
  T result = core::abs(x[0]);
  for (std::size_t i = 1; i < N; ++i) result = core::max(result, core::abs(x[i]));
  return result;
}

// Whether a step is not larger than the last one, for each unknown on its own. The step of an
// unknown that is far smaller than the others can grow without a change of the norms.
//
// The step before the last one counts too, and tiny steps always pass: at the solution only
// rounding errors are left, which go up and down.
template <core::Number T, std::size_t N>
ANSATZ_FUNCTION auto steps_shrink(const linalg::SmallVector<T, N>& step,
                                  const linalg::SmallVector<T, N>& last,
                                  const linalg::SmallVector<T, N>& before_last,
                                  const linalg::SmallVector<T, N>& at,
                                  const PointSolveSettings<T>& settings) {
  auto shrink = detail::largest(step) <= detail::largest(last);
  if constexpr (N > 1) {
    for (std::size_t i = 0; i < N; ++i) {
      const T earlier = core::max(core::abs(last[i]), core::abs(before_last[i]));
      const T tiny = detail::largest_last_step(settings, core::abs(at[i]));
      shrink = shrink && core::abs(step[i]) <= core::max(earlier, tiny);
    }
  }
  return shrink;
}

} // namespace detail

/// Solves \f$f(x) = 0\f$ for a few unknowns with Newton's method.
///
/// It takes full steps, so the guess has to be near the solution. For one unknown with known
/// bounds, `solve_bracketed` finds the solution from any guess.
///
/// ```cpp
/// using Vector = linalg::SmallVector<Real, 2>;
/// const auto f = [&](const Vector& x) {
///   return Vector{x[0] * x[0] + x[1] * x[1] - a, x[0] * x[1] - b};
/// };
/// Vector x{2, 1}; // the guess
/// if (nonlin::solve_newton(f, x) != nonlin::PointSolveError::none) {
///   return core::EvaluationError::inner_solve_failed;
/// }
/// ```
///
/// The Jacobian comes from Enzyme, which needs the CMake target `ansatz::derivatives`. Or `f`
/// returns a `ValueAndJacobian`.
///
/// The solve stops by the largest number in the step and in the solution, see
/// `PointSolveSettings`. So choose units in which all unknowns have a similar size, or a tolerance
/// that suits the smallest one.
///
/// A success can be wrong where a slope at the guess is finite, but larger by many orders of
/// magnitude than at the solution, as the first steps are then tiny. The solve notices this if the
/// steps of an unknown grow, but not if they are below the absolute tolerance, and in rare cases
/// not at all.
///
/// With `Simd`, each lane has its own equations and guess. A lane that has finished keeps its
/// solution while the others continue. The solution does not depend on the other lanes. If one lane
/// fails, the solve fails.
///
/// Nothing allocates memory.
///
/// @note Do not differentiate a kernel through the iterations. Enzyme often fails to compile that.
/// State the derivative of the solution instead, see `ansatz::core::WithDerivative`.
///
/// @tparam T Type of the numbers: `float`, `double` or a `Simd` of them.
/// @tparam N Number of equations and unknowns.
/// @param f Function of the unknowns, whose results should become 0.
/// @param[in,out] x The guess, and then the solution. After a failure, the guess is still there.
/// @param settings When to stop.
/// @return `none`, or why the solve failed. If several lanes fail, the reason of one of them.
template <core::Number T, std::size_t N, PointEquations<T, N> F>
ANSATZ_FUNCTION PointSolveError
solve_newton(const F& f, linalg::SmallVector<T, N>& x,
             const std::type_identity_t<PointSolveSettings<T>>& settings = {}) {
  using Vector = linalg::SmallVector<T, N>;
  using Mask = decltype(T() == T());
  Vector at = x;
  Mask active(true);
  Vector last_step;
  Vector step_before;
  for (int i = 0; i < settings.max_iterations && core::any_of(active); ++i) {
    const auto [value, jacobian] = detail::value_and_jacobian_at(f, at);
    if (core::any_of(active && !core::is_finite(value))) return PointSolveError::undefined_value;

    linalg::detail::LUFactors<T, N> factors; // faster than a SmallLU, which states its derivative
    const Mask singular = factors.factorize(jacobian);
    Vector step = value;
    factors.solve(step);
    const Vector next = at - step;

    // At a solution the Jacobian may be singular. No step is needed there.
    const Mask solved = detail::largest(value) == 0;
    if (core::any_of(active && !solved && (singular || !core::is_finite(next)))) {
      return PointSolveError::singular_jacobian;
    }
    at = linalg::select(active && !singular, next, at);
    // A first small step proves nothing: f may only be steep there. The steps have to get smaller.
    const T tolerance = detail::largest_last_step(settings, detail::largest(next));
    const Mask close = detail::largest(step) <= tolerance &&
                       detail::steps_shrink(step, last_step, step_before, next, settings);
    active = active && !solved && !close;
    step_before = last_step;
    last_step = step;
  }
  if (core::any_of(active)) return PointSolveError::too_many_iterations;
  x = at;
  return PointSolveError::none;
}

} // namespace ansatz::nonlin
