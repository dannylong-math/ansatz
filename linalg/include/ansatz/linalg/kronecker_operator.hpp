/// @file
/// Kronecker products of a small matrix and an operator, such as those of a time slab.
///
/// ```cpp
/// // (D / dt) x M + I x J, for a slab with its matrix D, a mass matrix M and a Jacobian J
/// linalg::KroneckerOperator derivative(1 / dt * slab.derivative(), mass, layout);
/// linalg::SumOperator system(derivative, linalg::KroneckerOperator(identity, jacobian, layout),
///                            linalg::BlockLayout(layout, slab.node_count));
/// registry.connect(derivative);
/// registry.connect(system);
/// // later, for another time step:
/// derivative.set_matrix(1 / dt * slab.derivative());
/// ```
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/operator_parts.hpp>

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace ansatz::linalg {

/// The operator that changes nothing: \f$y = x\f$.
///
/// In a `KroneckerOperator`, it costs nothing.
struct IdentityOperator {
  /// Copies a vector.
  ///
  /// @param x The vector.
  /// @param[out] y The copy.
  /// @return Always a success.
  template <core::Vector V>
  core::Result<void, core::EvaluationError> apply(const V& x, V& y) const {
    y = x;
    return core::ok();
  }
};

/// The Kronecker product \f$T \otimes A\f$ of a small matrix and an operator.
///
/// It maps a block vector to \f$y_i = \sum_j T_{ij} A x_j = A \sum_j T_{ij} x_j\f$. So the matrix
/// combines the blocks, and the operator works on one block at a time. It is applied once for each
/// row of the matrix.
///
/// With an `IdentityOperator` for \f$A\f$, each block of the result is a single loop. This is the
/// time derivative at the nodes of a time slab.
///
/// It needs a work vector with the size of one block, but none with an `IdentityOperator`. Connect
/// it to the registry if it needs one, or if it holds a temporary operator with vectors.
///
/// An operator that has a name is only referred to, has to live longer, and is connected to the
/// registry by itself if it needs memory. A temporary one is moved into this object, which connects
/// it as well. The matrix is copied.
///
/// @tparam T Type of the matrix, such as `SmallMatrix`. It has `T::row_count`, `T::column_count`
///   and `t[i, j]`.
/// @tparam A Type of the operator, or a reference to it if this object does not own it.
/// @tparam V Type of the blocks that it is applied to. Found from the layout, with values of type
///   `double`.
template <class T, class A, core::DistributedVector V> class KroneckerOperator {
public:
  /// Combines a matrix and an operator.
  ///
  /// @param matrix The matrix \f$T\f$. The same on all ranks.
  /// @param a The operator \f$A\f$.
  /// @param block Size of each block of the vector that it is applied to. If \f$A\f$ needs ghost
  ///   values, it is a layout that knows the neighbors.
  KroneckerOperator(const T& matrix, A&& a, const typename V::layout_type& block)
      : matrix_(matrix), a_(std::forward<A>(a)), work_(block) {}

  /// Replaces the matrix, for example after a change of the time step.
  ///
  /// @param matrix The new matrix. The same on all ranks.
  void set_matrix(const T& matrix) { matrix_ = matrix; }

  /// Creates the work vector, and those of the operator if this object owns it. Programs call
  /// `registry.connect(product)` instead, which calls this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry> void create_storage(Registry& registry) {
    detail::create_storage_of<A>(a_, registry);
    if constexpr (!is_identity) work_.create();
  }

  /// Tells the operator that a layout has changed its size. The registry calls it.
  void after_resize()
    requires detail::ResizablePart<A>
  {
    detail::resize_part<A>(a_);
  }

  /// Computes \f$y = (T \otimes A) x\f$. All ranks call it together.
  ///
  /// @param x The vector to apply it to.
  /// @param[out] y The result.
  /// @return Whether the operator succeeded for each block on this rank. It is applied as often
  ///   after a failure, as other ranks may wait for its messages.
  /// @throws core::FatalError if it needs a work vector and was not connected to the registry.
  /// @pre `x` and `y` are different vectors. `x` has as many blocks as the matrix has columns, and
  ///   `y` as many as it has rows.
  template <class Out>
    requires LinearOperator<A, V, Out>
  core::Result<void, core::EvaluationError> apply(const BlockVector<V>& x, BlockVector<Out>& y) {
    assert(x.blocks().size() == T::column_count &&
           "x needs as many blocks as the matrix has columns");
    assert(y.blocks().size() == T::row_count && "y needs as many blocks as the matrix has rows");
    core::Result<void, core::EvaluationError> result = core::ok();
    for (std::size_t i = 0; i < T::row_count; ++i) {
      if constexpr (is_identity) {
        combine(i, x, y[i]);
      } else {
        const std::optional<std::size_t> only = only_block(i);
        V& work = work_.get();
        if (!only) combine(i, x, work);
        const V& input = only ? x[*only] : work;
        result = std::move(result).and_also([&] { return a_.apply(input, y[i]); });
      }
    }
    return result;
  }

private:
  /// Whether the operator changes nothing.
  static constexpr bool is_identity = std::same_as<std::remove_cvref_t<A>, IdentityOperator>;

  /// Computes the sum of the blocks times the numbers in one row of the matrix, in one loop.
  ///
  /// @param row The row.
  /// @param x The blocks.
  /// @param[out] sum The result.
  void combine(std::size_t row, const BlockVector<V>& x, V& sum) const {
    using Number = typename V::value_type;
    std::array<Number, T::column_count> coefficients;
    std::array<const V*, T::column_count> blocks;
    for (std::size_t j = 0; j < T::column_count; ++j) {
      coefficients[j] = static_cast<Number>(matrix_[row, j]);
      blocks[j] = &x[j];
    }
    sum.set_linear_combination(std::span<const Number, T::column_count>(coefficients),
                               std::span<const V* const, T::column_count>(blocks));
  }

  /// Finds rows like those of the unit matrix, for which nothing has to be combined.
  ///
  /// @param row The row.
  /// @return The place of the number 1 if all others are 0, or nothing.
  [[nodiscard]] std::optional<std::size_t> only_block(std::size_t row) const {
    std::optional<std::size_t> place;
    for (std::size_t j = 0; j < T::column_count; ++j) {
      if (matrix_[row, j] == 0) continue;
      if (place || matrix_[row, j] != 1) return std::nullopt;
      place = j;
    }
    return place;
  }

  T matrix_;                   ///< The matrix.
  A a_;                        ///< The operator.
  detail::WorkVector<V> work_; ///< The sum that the operator is applied to.
};

/// Refers to an operator that has a name, and owns a temporary one. The vectors have numbers of
/// type `double`.
template <class T, class A, class L>
KroneckerOperator(const T&, A&&, const L&)
    -> KroneckerOperator<T, A, detail::VectorOver<L, double>>;

} // namespace ansatz::linalg
