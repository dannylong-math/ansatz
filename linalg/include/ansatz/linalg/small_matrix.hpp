/// @file
/// Matrices with a few numbers, for use inside kernels.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace ansatz::linalg {

/// A dense matrix with a size known at compile time.
///
/// It lives where it is declared, never allocates memory, and is copied like a number:
///
/// ```cpp
/// linalg::SmallMatrix<Real, 2, 3> a({{1, 2, 3},
///                                    {4, 5, 6}});
/// a[1, 0] = 7;                                // row 1, column 0
/// linalg::SmallVector<Real, 2> y = a * x;
/// ```
///
/// If `T` is a `Simd`, each lane is a separate matrix. The numbers are stored row by row.
///
/// It can be the argument and the result of a function whose derivative
/// `ansatz::core::gradient` or `ansatz::core::jvp` takes.
///
/// @warning With Enzyme 0.0.263, derivatives can be wrong without any error if a matrix is filled
/// with constants and some of them are then replaced. This was seen with 7 rows and more of `Simd`.
/// Use Enzyme 0.0.320 or newer.
///
/// @tparam T Type of the numbers: `float`, `double` or a `Simd` of them.
/// @tparam Rows Number of rows.
/// @tparam Columns Number of columns.
template <core::Number T, std::size_t Rows, std::size_t Columns>
  requires(Rows > 0 && Columns > 0)
class SmallMatrix {
public:
  /// Type of the numbers.
  using value_type = T;

  /// Number of rows, the size of a product with a vector.
  static constexpr std::size_t row_count = Rows;

  /// Number of columns, the size of the vector in a product.
  static constexpr std::size_t column_count = Columns;

  /// All numbers 0.
  constexpr SmallMatrix() = default;

  /// The given numbers.
  ///
  /// @tparam R Number of lists. It is a parameter only so that a missing number does not compile.
  /// @tparam C Size of each list, for the same reason.
  /// @param rows One list of numbers for each row.
  template <std::size_t R, std::size_t C>
    requires(R == Rows && C == Columns)
  ANSATZ_FUNCTION constexpr explicit SmallMatrix(const T (&rows)[R][C]) {
    set([&](std::size_t i, std::size_t j) { return rows[i][j]; });
  }

  /// The numbers of an array of rows, which `ansatz::core::jacobian` returns.
  ///
  /// @tparam Array The type of the array. It is a parameter only so that lists of numbers go to
  ///   the other constructor.
  /// @param rows One array for each row.
  template <std::same_as<std::array<std::array<T, Columns>, Rows>> Array>
  ANSATZ_FUNCTION constexpr SmallMatrix(const Array& rows) {
    set([&](std::size_t i, std::size_t j) { return rows[i][j]; });
  }

  /// The numbers of a matrix with another type of number, rounded if necessary.
  ///
  /// @tparam U Its type of number. Plain numbers can become a `Simd`, but not the reverse.
  /// @param a The matrix to convert.
  template <class U>
    requires(!std::same_as<U, T>) && std::constructible_from<T, U>
  ANSATZ_FUNCTION constexpr explicit SmallMatrix(const SmallMatrix<U, Rows, Columns>& a) {
    set([&](std::size_t i, std::size_t j) { return static_cast<T>(a[i, j]); });
  }

  /// Number of numbers.
  ///
  /// @return `Rows` times `Columns`.
  ANSATZ_FUNCTION static constexpr std::size_t size() { return Rows * Columns; }

  /// One of the numbers.
  ///
  /// @param i Its row.
  /// @param j Its column.
  /// @return The number, to read or change.
  /// @pre `i` is less than `Rows`, and `j` is less than `Columns`.
  ANSATZ_FUNCTION constexpr T& operator[](std::size_t i, std::size_t j) {
    assert(i < Rows && j < Columns);
    return values_[i * Columns + j];
  }

  /// One of the numbers, to read only.
  ///
  /// @param i Its row.
  /// @param j Its column.
  /// @return The number.
  /// @pre `i` is less than `Rows`, and `j` is less than `Columns`.
  ANSATZ_FUNCTION constexpr const T& operator[](std::size_t i, std::size_t j) const {
    assert(i < Rows && j < Columns);
    return values_[i * Columns + j];
  }

  /// The product with a vector.
  ///
  /// @param a The matrix.
  /// @param x The vector.
  /// @return The vector \f$a x\f$.
  // TODO(blas): gemv.
  [[nodiscard]] ANSATZ_FUNCTION friend constexpr SmallVector<T, Rows>
  operator*(const SmallMatrix& a, const SmallVector<T, Columns>& x) {
    SmallVector<T, Rows> product;
    for (std::size_t i = 0; i < Rows; ++i) {
      for (std::size_t j = 0; j < Columns; ++j) product[i] += a[i, j] * x[j];
    }
    return product;
  }

  /// Multiplies a vector by the matrix, as every linear operator does.
  ///
  /// Kernels write `y = a * x` instead, which gives no result to look at.
  ///
  /// @param x The vector.
  /// @param[out] y The product. It may be `x`.
  /// @return Always a success.
  core::Result<void, core::EvaluationError> apply(const SmallVector<T, Columns>& x,
                                                  SmallVector<T, Rows>& y) const {
    y = *this * x;
    return core::ok();
  }

private:
  /// Sets all numbers.
  ///
  /// @param number Called with each row and column. Returns the number for it.
  template <class Function>
  ANSATZ_FUNCTION constexpr void set(const Function& number) {
    // No loop, as Enzyme 0.0.263 can then give wrong derivatives if a number is replaced later.
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      ((values_[I] = number(I / Columns, I % Columns)), ...);
    }(std::make_index_sequence<Rows * Columns>());
  }

  std::array<T, Rows * Columns> values_{}; ///< The numbers, row by row.
};

/// A matrix with the size and the type of the given numbers, such as
/// `SmallMatrix({{1.0, 2.0}, {3.0, 4.0}})`.
template <core::Number T, std::size_t Rows, std::size_t Columns>
SmallMatrix(const T (&)[Rows][Columns]) -> SmallMatrix<T, Rows, Columns>;

/// A matrix with the size and the type of what `ansatz::core::jacobian` returns.
template <core::Number T, std::size_t Rows, std::size_t Columns>
SmallMatrix(const std::array<std::array<T, Columns>, Rows>&) -> SmallMatrix<T, Rows, Columns>;

} // namespace ansatz::linalg
