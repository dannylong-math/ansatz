/// @file
/// Matrices that evaluate the polynomial through values at nodes, and its derivative.
#pragma once

#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include <cassert>
#include <cstddef>

namespace ansatz::sbp {

namespace detail {

// The polynomial that is 1 at node number j and 0 at the others, at x.
template <std::size_t N>
constexpr ValueAndSlope lagrange(const linalg::SmallVector<double, N>& nodes, std::size_t j,
                                 double x) {
  ValueAndSlope p{1, 0};
  for (std::size_t k = 0; k < N; ++k) {
    if (k == j) continue;
    const Precise distance = Precise{nodes[j]} - nodes[k];
    assert(distance != 0);
    // First the slope, which needs the value without this factor.
    const Precise factor = (Precise{x} - nodes[k]) / distance;
    p.slope = p.slope * factor + p.value / distance;
    p.value *= factor;
  }
  return p;
}

} // namespace detail

/// The matrix that turns values at nodes into values at other points.
///
/// Row \f$i\f$ evaluates, at point \f$i\f$, the polynomial of degree \f$N - 1\f$ through the
/// values. So the result is exact if the values are those of such a polynomial.
///
/// It works at compile time, tested with up to 16 nodes and 16 points. Create it there in
/// `double`, and convert it to the type of number of a kernel:
///
/// ```cpp
/// constexpr auto nodes = sbp::Lobatto::quadrature<4>().nodes;
/// constexpr auto points = sbp::Gauss::quadrature<5>().nodes;
/// constexpr linalg::SmallMatrix<Real, 5, 4> to_points(sbp::interpolation_matrix(nodes, points));
/// ```
///
/// @param nodes Where the values are given.
/// @param points Where to evaluate. At a point that is a node, the result is exactly its value.
/// @return One row for each point and one column for each node.
/// @pre All nodes differ.
template <std::size_t Points, std::size_t Nodes>
[[nodiscard]] constexpr linalg::SmallMatrix<double, Points, Nodes>
interpolation_matrix(const linalg::SmallVector<double, Nodes>& nodes,
                     const linalg::SmallVector<double, Points>& points) {
  linalg::SmallMatrix<double, Points, Nodes> result;
  for (std::size_t i = 0; i < Points; ++i) {
    for (std::size_t j = 0; j < Nodes; ++j) {
      result[i, j] = static_cast<double>(detail::lagrange(nodes, j, points[i]).value);
    }
  }
  return result;
}

/// The matrix that turns values at nodes into derivatives at points.
///
/// It is the derivative of what `ansatz::sbp::interpolation_matrix` gives, and is used in the same
/// way. On an interval of length \f$h\f$ instead of 1, divide the result by \f$h\f$.
///
/// @param nodes Where the values are given.
/// @param points Where to evaluate the derivative. These can be the nodes.
/// @return One row for each point and one column for each node.
/// @pre All nodes differ.
template <std::size_t Points, std::size_t Nodes>
[[nodiscard]] constexpr linalg::SmallMatrix<double, Points, Nodes>
derivative_matrix(const linalg::SmallVector<double, Nodes>& nodes,
                  const linalg::SmallVector<double, Points>& points) {
  linalg::SmallMatrix<double, Points, Nodes> result;
  for (std::size_t i = 0; i < Points; ++i) {
    for (std::size_t j = 0; j < Nodes; ++j) {
      result[i, j] = static_cast<double>(detail::lagrange(nodes, j, points[i]).slope);
    }
  }
  return result;
}

} // namespace ansatz::sbp
