/// @file
/// What makes a derivative matrix on a line a summation-by-parts operator.
#pragma once

#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace ansatz::sbp {

/// A summation-by-parts operator on the interval from 0 to 1.
///
/// It works on values at nodes. Constants, known at compile time:
///
/// - `node_count` is the number of nodes, at least 1.
/// - `degree` is the highest degree of polynomials for which the operator is exact, at least 0.
///
/// Functions, all of which return a `linalg::SmallVector` or `linalg::SmallMatrix` of `double`:
///
/// - `nodes()` gives where the nodes are, in any order.
/// - `derivative()` gives the matrix \f$D\f$, which turns values at the nodes into derivatives
///   there.
/// - `norm()` gives the weight of each node. The weights are positive and add up to 1. They are the
///   diagonal of the matrix \f$H\f$.
/// - `left_boundary()` and `right_boundary()` give the vectors \f$t_L\f$ and \f$t_R\f$. Their dot
///   products with the values at the nodes are the values at 0 and at 1.
///
/// With \f$Q = H D\f$, the matrices satisfy
///
/// \f[ Q + Q^T = t_R t_R^T - t_L t_L^T, \f]
///
/// which is integration by parts for the sums that replace the integrals. The compiler cannot
/// check that. `ansatz::sbp::testing::check_operator` does, so call it in a test of each operator.
///
/// @tparam Op Type of the operator.
template <class Op>
concept SbpOperator1D = requires(const Op& op) {
  typename std::integral_constant<int, Op::node_count>;
  requires(std::integral_constant<int, Op::node_count>::value >= 1);
  typename std::integral_constant<int, Op::degree>;
  requires(std::integral_constant<int, Op::degree>::value >= 0);
  { op.nodes() } -> std::convertible_to<linalg::SmallVector<double, Op::node_count>>;
  {
    op.derivative()
  } -> std::convertible_to<linalg::SmallMatrix<double, Op::node_count, Op::node_count>>;
  { op.norm() } -> std::convertible_to<linalg::SmallVector<double, Op::node_count>>;
  { op.left_boundary() } -> std::convertible_to<linalg::SmallVector<double, Op::node_count>>;
  { op.right_boundary() } -> std::convertible_to<linalg::SmallVector<double, Op::node_count>>;
};

} // namespace ansatz::sbp
