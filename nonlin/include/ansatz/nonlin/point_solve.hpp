/// @file
/// What the solvers for a few unknowns at one point have in common.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>

#include <concepts>
#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>

namespace ansatz::nonlin {

/// Why a solve at one point failed.
///
/// Kernels return it on its own, as they cannot hold a message. With `Simd`, it stands for all
/// lanes together: one that fails is enough.
enum class [[nodiscard]] PointSolveError : std::uint8_t {
  none,                ///< No failure. Never to be passed to `recoverable`.
  invalid_bounds,      ///< A bound is infinite or NaN, or the lower one is above the upper one.
  no_sign_change,      ///< The function has the same sign at both bounds.
  undefined_value,     ///< The function returned NaN, or in `solve_newton` infinity.
  singular_jacobian,   ///< The Jacobian is singular, or so nearly that the step is infinite.
  too_many_iterations, ///< The solution was not found within the allowed number of iterations.
};

namespace detail {

// Newton's method roughly squares the error in each step, and the last step is made before the
// solver stops. So these are larger than the rounding errors, and solutions still accurate.
template <class T> inline constexpr T default_tolerance = T(1e-10);
template <> inline constexpr float default_tolerance<float> = 1e-5F;
template <class T, int N>
inline constexpr core::Simd<T, N> default_tolerance<core::Simd<T, N>>{default_tolerance<T>};

// Steps smaller than this fraction of the solution are rounding errors.
template <class T> inline constexpr T rounding_error = 4 * std::numeric_limits<T>::epsilon();
template <class T, int N>
inline constexpr core::Simd<T, N> rounding_error<core::Simd<T, N>>{rounding_error<T>};

} // namespace detail

/// When a solve at one point stops.
///
/// It succeeds when a step is at most `relative_tolerance` times the size of the solution plus
/// `absolute_tolerance`, and not larger than the step before. With several unknowns, the step of
/// each of them has to be no larger than one of its last two, or tiny. The error is then usually
/// much smaller, as Newton's method roughly squares it in each step. Where the function is flat at
/// the solution, it can be several times the step.
///
/// @tparam T Type of the unknowns: `float`, `double` or a `Simd` of them.
template <core::Number T> struct PointSolveSettings {
  /// Largest last step, as a fraction of the solution. 1e-10, or 1e-5 for `float`. A few rounding
  /// errors are always allowed as well.
  T relative_tolerance = detail::default_tolerance<T>;

  /// Largest last step in addition to that, in the unit of the solution. Set it if the solution
  /// can be 0.
  T absolute_tolerance = 0;

  /// Number of iterations after which the solve fails.
  int max_iterations = 100;
};

namespace detail {

// The largest last step at a solution of some size.
template <core::Number T>
ANSATZ_FUNCTION T largest_last_step(const PointSolveSettings<T>& settings, const T& solution) {
  return (settings.relative_tolerance + rounding_error<T>) * solution + settings.absolute_tolerance;
}

} // namespace detail

} // namespace ansatz::nonlin
