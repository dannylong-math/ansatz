/// @file
/// What an evaluation in cells needs to know about one direction.
#pragma once

#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/sbp/lagrange.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>

/// Fields in cells whose nodes and quadrature points are the products of those on a line.
namespace ansatz::tensor {

/// Functions on the line from 0 to 1, given by values at nodes, and a quadrature rule there.
///
/// Constants, known at compile time:
///
/// - `node_count` is the number of nodes, at least 1.
/// - `point_count` is the number of points of the quadrature, at least 1.
/// - `is_collocated` says whether these points are the nodes, in the same order. Evaluation then
///   takes values from the nodes and does not use `interpolation()`.
///
/// Functions, which return a `linalg::SmallMatrix` or `linalg::SmallVector` of `double`:
///
/// - `interpolation()` gives the matrix that turns values at the nodes into values at the points.
///   It has one row for each point and one column for each node.
/// - `derivative()` gives the matrix that turns values at the nodes into derivatives at the points,
///   of the same size.
/// - `weights()` gives the weight of each point. They add up to 1.
///
/// All of it is in the type, so a basis has a default constructor. The compiler has to be able to
/// call the functions.
///
/// `ansatz::tensor::LagrangeBasis` and `ansatz::sbp::PolynomialOperator` satisfy it.
///
/// @tparam B Type of the basis.
template <class B>
concept Basis1D = std::default_initializable<B> && requires(const B& basis) {
  typename std::integral_constant<std::size_t, B::node_count>;
  typename std::integral_constant<std::size_t, B::point_count>;
  requires(B::node_count >= 1 && B::point_count >= 1);
  typename std::bool_constant<B::is_collocated>;
  requires(!B::is_collocated || B::node_count == B::point_count);
  {
    basis.interpolation()
  } -> std::convertible_to<linalg::SmallMatrix<double, B::point_count, B::node_count>>;
  {
    basis.derivative()
  } -> std::convertible_to<linalg::SmallMatrix<double, B::point_count, B::node_count>>;
  { basis.weights() } -> std::convertible_to<linalg::SmallVector<double, B::point_count>>;
};

/// A `Basis1D` of polynomials, so that its functions are known everywhere on the line.
///
/// - `nodes()` gives the place of each node, a number from 0 to 1. All of them differ.
///
/// Values at the nodes stand for the polynomial of the lowest degree through them, and
/// `interpolation()` and `derivative()` have to agree with that. The compiler cannot check it.
///
/// `ansatz::tensor::LagrangeBasis` and `ansatz::sbp::PolynomialOperator` satisfy it.
///
/// @tparam B Type of the basis.
template <class B>
concept PolynomialBasis1D = Basis1D<B> && requires(const B& basis) {
  { basis.nodes() } -> std::convertible_to<linalg::SmallVector<double, B::node_count>>;
};

/// The polynomials through values at the nodes of one rule, integrated with another rule.
///
/// ```cpp
/// // Polynomials of degree 3, and a quadrature that is exact up to degree 9.
/// using Basis = tensor::LagrangeBasis<sbp::Lobatto, 4, sbp::Gauss, 5>;
/// ```
///
/// If both rules and both numbers are the same, the points are the nodes.
/// `ansatz::sbp::PolynomialOperator` is then an equal basis with more members.
///
/// @tparam NodeRule Where the nodes are: `ansatz::sbp::Lobatto`, `ansatz::sbp::Radau`,
///   `ansatz::sbp::Gauss` or another rule.
/// @tparam Nodes Number of nodes, one more than the degree of the polynomials.
/// @tparam PointRule The quadrature rule.
/// @tparam Points Number of its points.
template <class NodeRule, std::size_t Nodes, class PointRule, std::size_t Points>
  requires sbp::QuadratureRule<NodeRule, Nodes> && sbp::QuadratureRule<PointRule, Points>
class LagrangeBasis {
public:
  static constexpr std::size_t node_count = Nodes;   ///< Number of nodes.
  static constexpr std::size_t point_count = Points; ///< Number of points of the quadrature.

  /// Whether the points of the quadrature are the nodes.
  static constexpr bool is_collocated = std::same_as<NodeRule, PointRule> && Nodes == Points;

  /// Where the nodes are.
  ///
  /// @return A number from 0 to 1 for each node.
  [[nodiscard]] static constexpr const linalg::SmallVector<double, Nodes>& nodes() {
    return nodes_;
  }

  /// Where the points of the quadrature are.
  ///
  /// @return A number from 0 to 1 for each point.
  [[nodiscard]] static constexpr const linalg::SmallVector<double, Points>& points() {
    return quadrature_.nodes;
  }

  /// The matrix that turns values at the nodes into values at the points.
  ///
  /// @return One row for each point and one column for each node.
  [[nodiscard]] static constexpr const linalg::SmallMatrix<double, Points, Nodes>& interpolation() {
    return interpolation_;
  }

  /// The matrix that turns values at the nodes into derivatives at the points.
  ///
  /// @return One row for each point and one column for each node.
  [[nodiscard]] static constexpr const linalg::SmallMatrix<double, Points, Nodes>& derivative() {
    return derivative_;
  }

  /// The weights of the points.
  ///
  /// @return A number for each point. Their sum is 1.
  [[nodiscard]] static constexpr const linalg::SmallVector<double, Points>& weights() {
    return quadrature_.weights;
  }

private:
  /// See `nodes()`.
  static constexpr linalg::SmallVector<double, Nodes> nodes_ =
      NodeRule::template quadrature<Nodes>().nodes;
  /// The points and weights.
  static constexpr sbp::Quadrature<Points> quadrature_ = PointRule::template quadrature<Points>();
  /// See `interpolation()`.
  static constexpr linalg::SmallMatrix<double, Points, Nodes> interpolation_ =
      sbp::interpolation_matrix(nodes_, quadrature_.nodes);
  /// See `derivative()`.
  static constexpr linalg::SmallMatrix<double, Points, Nodes> derivative_ =
      sbp::derivative_matrix(nodes_, quadrature_.nodes);
};

} // namespace ansatz::tensor
