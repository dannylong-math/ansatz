/// @file
/// Operators on block vectors that consist of an operator for each pair of blocks.
///
/// ```cpp
/// // | a  b |
/// // | 0  d |
/// linalg::BlockOperator system(blocks, linalg::BlockRow(a, b),
///                                      linalg::BlockRow(linalg::ZeroBlock(), d));
/// registry.connect(system); // creates its work vectors
/// ```
///
/// As in `composed_operators.hpp`, an operator that has a name is only referred to, has to live
/// longer, and is connected to the registry by itself if it needs memory. A temporary one is moved
/// into the new operator, which connects it as well.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/operator_parts.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace ansatz::linalg {

/// Stands for a block of a `BlockOperator` that is 0. Nothing is computed for it.
struct ZeroBlock {};

/// One row of a `BlockOperator`: the operators that together give one block of the result.
///
/// @tparam A Type of the operator for each block of the vector that it is applied to, or a
///   reference to it if this object does not own it. `ZeroBlock` where there is none.
template <class... A>
  requires(sizeof...(A) > 0)
class BlockRow {
public:
  /// Combines the operators of a row.
  ///
  /// @param parts The operators, from left to right.
  explicit BlockRow(A&&... parts) : parts_(std::forward<A>(parts)...) {}

private:
  template <core::DistributedVector, class...>
  friend class BlockOperator;

  /// How many blocks the vector has that it is applied to.
  static constexpr std::size_t column_count = sizeof...(A);

  /// Whether there is an operator at a place, given its type.
  template <class Part>
  static constexpr bool is_operator = !std::same_as<std::remove_cvref_t<Part>, ZeroBlock>;

  /// Whether results have to be added, which takes a work vector.
  static constexpr bool is_sum = (std::size_t{is_operator<A>} + ...) > 1;

  /// Whether each operator maps a block of type `In` to one of type `Out`.
  template <class In, class Out>
  static constexpr bool maps = ((!is_operator<A> || LinearOperator<A, In, Out>) && ...);

  /// Whether one of the operators wants to be told about changes of the size.
  static constexpr bool is_resizable = (detail::ResizablePart<A> || ...);

  /// Creates the vectors of the operators that this object owns.
  ///
  /// @param registry The registry of the layout.
  template <class Registry> void create_storage(Registry& registry) {
    std::apply([&](auto&... part) { (detail::create_storage_of<A>(part, registry), ...); },
               parts_);
  }

  /// Tells the operators that a layout has changed its size.
  void after_resize() {
    std::apply([](auto&... part) { (detail::resize_part<A>(part), ...); }, parts_);
  }

  /// Computes one block of the result.
  ///
  /// @param x The vector to apply the row to.
  /// @param[out] y The block.
  /// @param work A vector like `y`, used if there is a sum.
  /// @return Whether all operators succeeded on this rank. All are applied after a failure.
  template <class In, class Out>
  core::Result<void, core::EvaluationError> apply(const BlockVector<In>& x, Out& y,
                                                  detail::WorkVector<Out>& work) {
    core::Result<void, core::EvaluationError> result = core::ok();
    bool is_first = true;
    const auto apply_part = [&]<class Part>(std::type_identity<Part>, auto& part,
                                            const In& x_j) {
      if constexpr (is_operator<Part>) {
        Out& product = is_first ? y : work.get();
        result = std::move(result).and_also([&] { return part.apply(x_j, product); });
        if (!is_first) y += product;
        is_first = false;
      }
    };
    [&]<std::size_t... J>(std::index_sequence<J...>) {
      (apply_part(std::type_identity<A>(), std::get<J>(parts_), x[J]), ...);
    }(std::index_sequence_for<A...>());
    if (is_first) y.zero();
    return result;
  }

  std::tuple<A...> parts_; ///< The operators.
};

/// Refers to operators that have a name, and owns temporary ones.
template <class... A> BlockRow(A&&...) -> BlockRow<A...>;

/// A grid of operators that maps a block vector to a block vector:
/// \f$y_i = \sum_j A_{ij} x_j\f$.
///
/// It describes systems with several parts, such as domains that are coupled, and preconditioners
/// that treat each block on its own. The numbers of rows and columns can differ.
///
/// A row with more than one operator needs a work vector. Rows whose blocks have the same layout
/// share one.
///
/// @tparam V Type of the blocks of the result. Found from the layout, with values of type `double`.
/// @tparam Rows Type of each `BlockRow`.
template <core::DistributedVector V, class... Rows> class BlockOperator {
public:
  /// Combines the rows of the grid.
  ///
  /// @param layout Size of the result.
  /// @param rows A `BlockRow` for each block of the result. All have the same number of operators.
  /// @throws core::FatalError if the number of rows is not that of the blocks in the layout.
  explicit BlockOperator(const BlockLayout<typename V::layout_type>& layout, Rows... rows)
      : rows_(std::move(rows)...) {
    static_assert(((Rows::column_count == column_count) && ...),
                  "all rows need the same number of blocks");
    const auto blocks = layout.blocks();
    if (blocks.size() != row_count) {
      core::fatal("a block operator needs one row for each block of its result");
    }
    constexpr std::array is_sum{Rows::is_sum...};
    for (std::size_t i = 0; i < row_count; ++i) {
      work_.emplace_back(blocks[i]);
      work_places_[i] = i;
      for (std::size_t k = i; k-- > 0;) {
        if (is_sum[k] && is_same(blocks[k], blocks[i])) work_places_[i] = k;
      }
    }
  }

  /// Creates the work vectors, and those of the operators that this object owns. Programs call
  /// `registry.connect(grid)` instead, which calls this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry> void create_storage(Registry& registry) {
    std::apply([&](auto&... row) { (row.create_storage(registry), ...); }, rows_);
    constexpr std::array is_sum{Rows::is_sum...};
    for (std::size_t i = 0; i < row_count; ++i) {
      if (is_sum[i] && work_places_[i] == i) work_[i].create();
    }
  }

  /// Tells the operators that a layout has changed its size. The registry calls it.
  void after_resize()
    requires(Rows::is_resizable || ...)
  {
    std::apply([](auto&... row) { (row.after_resize(), ...); }, rows_);
  }

  /// Computes \f$y_i = \sum_j A_{ij} x_j\f$. All ranks call it together.
  ///
  /// @param x The vector to apply it to.
  /// @param[out] y The result.
  /// @return Whether all operators succeeded on this rank. After a failure, the others are still
  ///   applied, as other ranks may wait for their messages.
  /// @throws core::FatalError if it needs a work vector and was not connected to the registry.
  /// @pre `x` and `y` are different vectors. `x` has as many blocks as there are columns, and `y`
  ///   as many as there are rows.
  template <class In>
    requires(Rows::template maps<In, V> && ...)
  core::Result<void, core::EvaluationError> apply(const BlockVector<In>& x, BlockVector<V>& y) {
    assert(x.blocks().size() == column_count &&
           "x needs as many blocks as the operator has columns");
    assert(y.blocks().size() == row_count && "y needs as many blocks as the operator has rows");
    core::Result<void, core::EvaluationError> result = core::ok();
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      ((result = std::move(result).and_also(
            [&] { return std::get<I>(rows_).apply(x, y[I], work_[work_places_[I]]); })),
       ...);
    }(std::index_sequence_for<Rows...>());
    return result;
  }

private:
  /// How many blocks the result has.
  static constexpr std::size_t row_count = sizeof...(Rows);
  /// How many blocks the vector has that it is applied to.
  static constexpr std::size_t column_count = std::max({Rows::column_count...});

  /// Whether a vector over one layout can be used for the other one.
  ///
  /// @param a A layout.
  /// @param b Another one.
  /// @return True if they are known to be the same.
  static bool is_same(const typename V::layout_type& a, const typename V::layout_type& b) {
    if constexpr (std::equality_comparable<typename V::layout_type>) return a == b;
    return false;
  }

  std::tuple<Rows...> rows_;                          ///< The operators.
  std::vector<detail::WorkVector<V>> work_;           ///< One for each row. Not all are created.
  std::array<std::size_t, row_count> work_places_{};  ///< Which of them a row uses.
};

/// Finds the type of the blocks of the result from the layout. Their numbers are of type `double`.
template <class L, class... Rows>
BlockOperator(const BlockLayout<L>&, Rows...)
    -> BlockOperator<detail::VectorOver<L, double>, Rows...>;

} // namespace ansatz::linalg
