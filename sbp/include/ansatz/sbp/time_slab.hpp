/// @file
/// Turns a derivative matrix into an implicit method for differential equations in time.
#pragma once

#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/sbp/line_operator.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include <cstddef>

namespace ansatz::sbp {

/// An implicit method for \f$u' = f(t, u)\f$ that solves for several times at once.
///
/// A slab is the time between \f$t\f$ and \f$t + \Delta t\f$. The unknowns are the solutions
/// \f$U_i\f$ at its nodes, at the times \f$t_i = t + \Delta t\, x_i\f$. The time derivatives there
/// are
///
/// \f[ \dot U_i = \frac{1}{\Delta t} \Big( \sum_j D_{ij} U_j - b_i u_{prev} \Big), \f]
///
/// where \f$u_{prev}\f$ is the solution at the start of the slab, \f$D\f$ is `derivative()` and
/// \f$b\f$ is `initial()`. Solve \f$\dot U_i = f(t_i, U_i)\f$ for all nodes together. The solution
/// at the end of the slab is then \f$\sum_j c_j U_j\f$, where \f$c\f$ is `final()`.
///
/// `TimeSlab<N>()` has Radau nodes, which is the best choice in most cases. Other nodes come from
/// an operator, as in `TimeSlab(PolynomialOperator<Lobatto, 3>())`:
///
/// | Nodes | Order | A node at the end | Also known as |
/// | --- | --- | --- | --- |
/// | `ansatz::sbp::Radau` | \f$2N - 1\f$ | yes | Radau IIA |
/// | `ansatz::sbp::Lobatto` | \f$2N - 2\f$ | yes | Lobatto IIIC |
/// | `ansatz::sbp::Gauss` | \f$2N - 1\f$ | no | |
///
/// All three damp very stiff components, and never amplify an oscillation, however long the slab
/// is. The order is lower for changes that are much faster than the slab, and then the error with
/// Gauss nodes is much larger than with the others. `TimeSlab<1>` is the backward Euler method.
///
/// @tparam N Number of nodes. The compiler finds it from an operator.
template <std::size_t N>
  requires(N > 0)
class TimeSlab {
public:
  static constexpr std::size_t node_count = N; ///< Number of nodes.

  /// The method with Radau nodes.
  constexpr TimeSlab() : TimeSlab(PolynomialOperator<Radau, N>()) {}

  /// The method that belongs to an operator.
  ///
  /// The value at the start of the slab is imposed weakly: with the names of
  /// `ansatz::sbp::SbpOperator1D`, `derivative()` is \f$D + H^{-1} t_L t_L^T\f$ and `initial()` is
  /// \f$H^{-1} t_L\f$.
  ///
  /// @param op The operator. The results are copied, so it is not needed afterwards.
  template <SbpOperator1D Op>
    requires(static_cast<std::size_t>(Op::node_count) == N)
  constexpr explicit TimeSlab(const Op& op)
      : nodes_(op.nodes()), derivative_(op.derivative()), final_(op.right_boundary()) {
    const linalg::SmallVector<double, N> left = op.left_boundary();
    const linalg::SmallVector<double, N> norm = op.norm();
    for (std::size_t i = 0; i < N; ++i) {
      initial_[i] = left[i] / norm[i];
      for (std::size_t j = 0; j < N; ++j) derivative_[i, j] += initial_[i] * left[j];
    }
  }

  /// Where the nodes are, as parts of the slab.
  ///
  /// @return A number from 0 to 1 for each node, in the order of the operator.
  [[nodiscard]] constexpr const linalg::SmallVector<double, N>& nodes() const { return nodes_; }

  /// The matrix \f$D\f$ that couples the nodes. Divide it by the length of the slab.
  ///
  /// For the operators of this library it can be inverted, unlike their own derivative, as it
  /// contains the condition at the start.
  ///
  /// @return One row for each node where the time derivative is evaluated.
  [[nodiscard]] constexpr const linalg::SmallMatrix<double, N, N>& derivative() const {
    return derivative_;
  }

  /// How much of the previous solution to subtract at each node. Divide it by the length of the
  /// slab.
  ///
  /// @return The factor \f$b_i\f$ for each node.
  [[nodiscard]] constexpr const linalg::SmallVector<double, N>& initial() const { return initial_; }

  /// What the solution at the end of the slab is made of.
  ///
  /// @return A factor for the solution at each node. If a node of a `PolynomialOperator` is at the
  ///   end, its factor is exactly 1 and all others are exactly 0.
  [[nodiscard]] constexpr const linalg::SmallVector<double, N>& final() const { return final_; }

private:
  linalg::SmallVector<double, N> nodes_;         ///< See `nodes()`.
  linalg::SmallMatrix<double, N, N> derivative_; ///< See `derivative()`.
  linalg::SmallVector<double, N> initial_;       ///< See `initial()`.
  linalg::SmallVector<double, N> final_;         ///< See `final()`.
};

/// Finds the number of nodes from an operator.
template <SbpOperator1D Op>
TimeSlab(const Op&) -> TimeSlab<static_cast<std::size_t>(Op::node_count)>;

} // namespace ansatz::sbp
