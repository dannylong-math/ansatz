/// @file
/// Products of a matrix with the lines of a small array.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>

#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>

namespace ansatz::tensor {

/// Applies a matrix along one direction of a small array with several directions.
///
/// The first direction of the array changes fastest. Along the chosen one, each line of `Columns`
/// numbers turns into a line of `Rows` numbers; the other directions stay as they are. A matrix
/// for a cell that is a product of matrices on a line is applied in this way, one direction after
/// the other:
///
/// ```cpp
/// // From 4 x 4 nodes to 5 x 5 points, for a SmallMatrix<double, 5, 4>.
/// apply_along<1, 4>(to_points, std::span(nodes), [&](std::size_t i, Real x) { half[i] = x; });
/// apply_along<5, 1>(to_points, std::span(half), [&](std::size_t i, Real x) { points[i] = x; });
/// ```
///
/// @tparam Before Number of places along all earlier directions together, 1 if there are none.
/// @tparam After Number of places along all later directions together, 1 if there are none.
/// @param matrix The matrix. For an array of `Simd` it has plain numbers of the same precision.
/// @param in The array. Its size must be `Before * Columns * After`.
/// @param store Called as `store(place, number)` for each number of the result, which has
///   `Before * Rows * After` places. It may not change `in`.
// TODO(blas): gemm, one for each of the `After` parts.
// TODO(benchmarks): matrices of symmetric nodes and points need only half of the multiplications.
template <std::size_t Before, std::size_t After, class T, std::size_t Rows, std::size_t Columns,
          class Real, std::size_t Size, class Store>
  requires(Size == Before * Columns * After) && core::Number<std::remove_const_t<Real>> &&
          std::invocable<const Store&, std::size_t, const std::remove_const_t<Real>&>
ANSATZ_FUNCTION constexpr void apply_along(const linalg::SmallMatrix<T, Rows, Columns>& matrix,
                                           std::span<Real, Size> in, const Store& store) {
  for (std::size_t after = 0; after < After; ++after) {
    for (std::size_t row = 0; row < Rows; ++row) {
      for (std::size_t before = 0; before < Before; ++before) {
        const std::size_t line = before + Before * Columns * after;
        std::remove_const_t<Real> sum = matrix[row, 0] * in[line];
        for (std::size_t column = 1; column < Columns; ++column) {
          sum += matrix[row, column] * in[line + Before * column];
        }
        store(before + Before * (row + Rows * after), sum);
      }
    }
  }
}

} // namespace ansatz::tensor
