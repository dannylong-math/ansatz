/// @file
/// Summation-by-parts operators from polynomials.
#pragma once

#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/sbp/lagrange.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include <cstddef>

namespace ansatz::sbp {

/// The derivative of the polynomial through values at the nodes of a quadrature rule.
///
/// It satisfies `ansatz::sbp::SbpOperator1D` with `ansatz::sbp::Lobatto`, `ansatz::sbp::Radau` and
/// `ansatz::sbp::Gauss`. All results are calculated by the compiler, in `double`. Convert them to
/// the type of number of a kernel, also at compile time:
///
/// ```cpp
/// using Operator = sbp::PolynomialOperator<sbp::Lobatto, 4>;
/// constexpr linalg::SmallMatrix<Real, 4, 4> derivative(Operator::derivative());
/// ```
///
/// It can also be used as a basis for fields that are integrated with its own nodes. Then the
/// points of the quadrature are the nodes, and values there need no interpolation.
///
/// @tparam Rule Where the nodes are. Other rules than the three above can be used if their weights are
///   positive and they integrate polynomials up to degree \f$2N - 3\f$ exactly. Integration by parts
///   does not hold otherwise.
/// @tparam N Number of nodes.
template <class Rule, std::size_t N>
  requires QuadratureRule<Rule, N>
class PolynomialOperator {
public:
  static constexpr std::size_t node_count = N;  ///< Number of nodes.
  static constexpr std::size_t point_count = N; ///< Number of points of the quadrature.
  static constexpr int degree = static_cast<int>(N) - 1; ///< Degree of the polynomials.
  static constexpr bool is_collocated = true; ///< The points of the quadrature are the nodes.

  /// Where the nodes are.
  ///
  /// @return A number from 0 to 1 for each node, in increasing order.
  [[nodiscard]] static constexpr const linalg::SmallVector<double, N>& nodes() {
    return quadrature_.nodes;
  }

  /// The matrix that turns values at the nodes into derivatives there.
  ///
  /// @return One row for each node where the derivative is evaluated.
  [[nodiscard]] static constexpr const linalg::SmallMatrix<double, N, N>& derivative() {
    return derivative_;
  }

  /// The matrix that turns values at the nodes into values at the points of the quadrature.
  ///
  /// @return The identity, as these are the same.
  [[nodiscard]] static constexpr const linalg::SmallMatrix<double, N, N>& interpolation() {
    return interpolation_;
  }

  /// The weights of the nodes in an integral, as the norm of the operator.
  ///
  /// @return A positive number for each node. Their sum is 1.
  [[nodiscard]] static constexpr const linalg::SmallVector<double, N>& norm() {
    return quadrature_.weights;
  }

  /// The weights of the points of the quadrature.
  ///
  /// @return The same as `norm()`.
  [[nodiscard]] static constexpr const linalg::SmallVector<double, N>& weights() {
    return quadrature_.weights;
  }

  /// What the value at 0 is made of.
  ///
  /// @return A factor for the value at each node.
  [[nodiscard]] static constexpr const linalg::SmallVector<double, N>& left_boundary() {
    return left_boundary_;
  }

  /// What the value at 1 is made of.
  ///
  /// @return A factor for the value at each node.
  [[nodiscard]] static constexpr const linalg::SmallVector<double, N>& right_boundary() {
    return right_boundary_;
  }

private:
  /// The factors for the value at one place.
  ///
  /// @param x The place.
  /// @return A factor for the value at each node.
  static constexpr linalg::SmallVector<double, N> values_at(double x) {
    const auto row = interpolation_matrix(quadrature_.nodes, linalg::SmallVector<double, 1>{x});
    linalg::SmallVector<double, N> factors;
    for (std::size_t j = 0; j < N; ++j) factors[j] = row[0, j];
    return factors;
  }

  /// The nodes and weights.
  static constexpr Quadrature<N> quadrature_ = Rule::template quadrature<N>();
  /// See `derivative()`.
  static constexpr linalg::SmallMatrix<double, N, N> derivative_ =
      derivative_matrix(quadrature_.nodes, quadrature_.nodes);
  /// See `interpolation()`.
  static constexpr linalg::SmallMatrix<double, N, N> interpolation_ =
      interpolation_matrix(quadrature_.nodes, quadrature_.nodes);
  /// See `left_boundary()`.
  static constexpr linalg::SmallVector<double, N> left_boundary_ = values_at(0);
  /// See `right_boundary()`.
  static constexpr linalg::SmallVector<double, N> right_boundary_ = values_at(1);
};

} // namespace ansatz::sbp
