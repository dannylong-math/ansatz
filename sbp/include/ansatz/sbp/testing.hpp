/// @file
/// A check that an operator really satisfies summation by parts, for use in tests.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/sbp/line_operator.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string_view>
#include <utility>

namespace ansatz::sbp {

/// What is wrong with an operator.
enum class [[nodiscard]] OperatorError : std::uint8_t {
  norm_not_positive,    ///< A weight of the norm is 0, negative, infinite or NaN.
  norm_not_exact,       ///< The weights of the norm do not add up to 1, the length of the interval.
  derivative_not_exact, ///< The derivative of a polynomial of the claimed degree is wrong.
  boundary_not_exact,   ///< The value of such a polynomial at an end of the interval is wrong.
  identity_violated,    ///< Integration by parts does not hold.
};

/// Name of an error, for logs.
///
/// @param error The error to name.
/// @return The name of the enumerator.
[[nodiscard]] constexpr std::string_view to_string(OperatorError error) noexcept {
  switch (error) {
  case OperatorError::norm_not_positive: return "norm_not_positive";
  case OperatorError::norm_not_exact: return "norm_not_exact";
  case OperatorError::derivative_not_exact: return "derivative_not_exact";
  case OperatorError::boundary_not_exact: return "boundary_not_exact";
  case OperatorError::identity_violated: return "identity_violated";
  }
  std::unreachable();
}

namespace detail {

// A sum of products, and the sum of the absolute values of its factors, which its rounding errors
// are proportional to.
struct WeightedSum {
  double value = 0;
  double size = 0;

  void add(double factor, double x) {
    value += factor * x;
    size += std::abs(factor);
  }
  // Also false for NaN.
  [[nodiscard]] bool is_near(double want, double tolerance) const {
    return std::abs(value - want) <= tolerance * size;
  }
};

template <SbpOperator1D Op>
core::Result<void, OperatorError> check_norm(const Op& op) {
  constexpr std::size_t n = Op::node_count;
  const linalg::SmallVector<double, n> h = op.norm();
  for (std::size_t i = 0; i < n; ++i) {
    if (!(h[i] > 0 && std::isfinite(h[i]))) {
      return core::recoverable(OperatorError::norm_not_positive,
                               std::format("the weight of node {} is {}", i, h[i]));
    }
  }
  return core::ok();
}

// With Chebyshev polynomials on the interval from 0 to 1. Powers of x are so similar to each other
// that small errors in the matrix would not show.
template <SbpOperator1D Op>
core::Result<void, OperatorError> check_exactness(const Op& op, double tolerance) {
  constexpr std::size_t n = Op::node_count;
  const linalg::SmallVector<double, n> x = op.nodes();
  const linalg::SmallMatrix<double, n, n> d = op.derivative();
  const linalg::SmallVector<double, n> left = op.left_boundary();
  const linalg::SmallVector<double, n> right = op.right_boundary();

  linalg::SmallVector<double, n> value; // at the nodes, starting with degree 0
  linalg::SmallVector<double, n> slope;
  linalg::SmallVector<double, n> value_before; // of the degree below
  linalg::SmallVector<double, n> slope_before;
  for (std::size_t i = 0; i < n; ++i) {
    value[i] = 1;
    value_before[i] = 2 * x[i] - 1;
    slope_before[i] = 2;
  }

  for (int degree = 0; degree <= Op::degree; ++degree) {
    for (std::size_t i = 0; i < n; ++i) {
      WeightedSum sum;
      for (std::size_t j = 0; j < n; ++j) sum.add(d[i, j], value[j]);
      if (!sum.is_near(slope[i], tolerance)) {
        return core::recoverable(
            OperatorError::derivative_not_exact,
            std::format("the derivative of a polynomial of degree {} at node {} is {} instead of {}",
                        degree, i, sum.value, slope[i]));
      }
    }

    WeightedSum at_left;
    WeightedSum at_right;
    for (std::size_t j = 0; j < n; ++j) {
      at_left.add(left[j], value[j]);
      at_right.add(right[j], value[j]);
    }
    const double want_left = degree % 2 == 0 ? 1 : -1;
    const bool left_is_right = at_left.is_near(want_left, tolerance);
    if (!left_is_right || !at_right.is_near(1, tolerance)) {
      return core::recoverable(
          OperatorError::boundary_not_exact,
          std::format("the value of a polynomial of degree {} at the {} end is {} instead of {}",
                      degree, left_is_right ? "right" : "left",
                      left_is_right ? at_right.value : at_left.value,
                      left_is_right ? 1 : want_left));
    }

    for (std::size_t i = 0; i < n; ++i) {
      const double z = 2 * x[i] - 1;
      const double next_value = 2 * z * value[i] - value_before[i];
      const double next_slope = 4 * value[i] + 2 * z * slope[i] - slope_before[i];
      value_before[i] = std::exchange(value[i], next_value);
      slope_before[i] = std::exchange(slope[i], next_slope);
    }
  }
  return core::ok();
}

template <SbpOperator1D Op>
core::Result<void, OperatorError> check_identity(const Op& op, double tolerance) {
  constexpr std::size_t n = Op::node_count;
  const linalg::SmallMatrix<double, n, n> d = op.derivative();
  const linalg::SmallVector<double, n> h = op.norm();
  const linalg::SmallVector<double, n> left = op.left_boundary();
  const linalg::SmallVector<double, n> right = op.right_boundary();
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i; j < n; ++j) { // both sides are symmetric
      const double got = h[i] * d[i, j] + h[j] * d[j, i];
      const double want = right[i] * right[j] - left[i] * left[j];
      if (!(std::abs(got - want) <= tolerance)) {
        return core::recoverable(
            OperatorError::identity_violated,
            std::format("Q + Q^T is {} instead of {} in row {}, column {}", got, want, i, j));
      }
    }
  }
  return core::ok();
}

// The other checks imply this from degree 1 on. An operator of degree 0 can have a derivative of 0,
// and then the identity holds for every norm.
template <SbpOperator1D Op>
core::Result<void, OperatorError> check_sum_of_weights(const Op& op, double tolerance) {
  const linalg::SmallVector<double, Op::node_count> h = op.norm();
  double sum = 0;
  for (std::size_t i = 0; i < Op::node_count; ++i) sum += h[i];
  if (!(std::abs(sum - 1) <= tolerance)) {
    return core::recoverable(OperatorError::norm_not_exact,
                             std::format("the weights add up to {} instead of 1", sum));
  }
  return core::ok();
}

} // namespace detail

/// Checks for tests, also for those of operators that are not part of this library.
namespace testing {

/// Checks everything that `ansatz::sbp::SbpOperator1D` promises and the compiler cannot see.
///
/// - The weights of the norm are positive and add up to 1.
/// - The derivative and the values at both ends are exact for polynomials up to `Op::degree`.
/// - Integration by parts holds: \f$Q + Q^T = t_R t_R^T - t_L t_L^T\f$ with \f$Q = H D\f$.
///
/// It stops at the first problem.
///
/// @param op The operator.
/// @param tolerance Largest error to accept. For the derivative and the values at the ends it is
///   relative to the sum of the absolute values of the factors. The default leaves room for the
///   rounding errors of an operator with 16 nodes. For values that were rounded to `float`, use
///   1e-6.
/// @return A failure that tells what is wrong and where, if anything is.
template <SbpOperator1D Op>
[[nodiscard]] core::Result<void, OperatorError> check_operator(const Op& op,
                                                               double tolerance = 1e-12) {
  return detail::check_norm(op)
      .and_then([&] { return detail::check_exactness(op, tolerance); })
      .and_then([&] { return detail::check_identity(op, tolerance); })
      .and_then([&] { return detail::check_sum_of_weights(op, tolerance); });
}

} // namespace testing

} // namespace ansatz::sbp
