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
/// a += outer(y, x) - 2 * a;
/// ```
///
/// If `T` is a `Simd`, each lane is a separate matrix. The numbers are stored row by row.
///
/// It can be the argument and the result of a function whose derivative
/// `ansatz::core::gradient` or `ansatz::core::jvp` takes.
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

  /// @name Sums and multiples
  /// The usual operators, number by number. Each returns a matrix.
  /// @{

  /// Adds a matrix.
  ///
  /// @param a The matrix to add.
  /// @return This matrix.
  ANSATZ_FUNCTION constexpr SmallMatrix& operator+=(const SmallMatrix& a) {
    for (std::size_t i = 0; i < size(); ++i) values_[i] += a.values_[i];
    return *this;
  }

  /// Subtracts a matrix.
  ///
  /// @param a The matrix to subtract.
  /// @return This matrix.
  ANSATZ_FUNCTION constexpr SmallMatrix& operator-=(const SmallMatrix& a) {
    for (std::size_t i = 0; i < size(); ++i) values_[i] -= a.values_[i];
    return *this;
  }

  /// Multiplies all numbers by the same factor.
  ///
  /// @param a The factor.
  /// @return This matrix.
  ANSATZ_FUNCTION constexpr SmallMatrix& operator*=(const T& a) {
    const T factor = a; // a copy, as `a` may be one of the numbers
    for (T& value : values_) value *= factor;
    return *this;
  }

  /// The sum of two matrices.
  ///
  /// @param a First matrix.
  /// @param b Second matrix.
  /// @return \f$a + b\f$.
  [[nodiscard]] ANSATZ_FUNCTION friend constexpr SmallMatrix operator+(SmallMatrix a,
                                                                       const SmallMatrix& b) {
    a += b;
    return a;
  }

  /// The difference of two matrices.
  ///
  /// @param a First matrix.
  /// @param b The matrix to subtract.
  /// @return \f$a - b\f$.
  [[nodiscard]] ANSATZ_FUNCTION friend constexpr SmallMatrix operator-(SmallMatrix a,
                                                                       const SmallMatrix& b) {
    a -= b;
    return a;
  }

  /// The matrix with the opposite sign.
  ///
  /// @param a The matrix.
  /// @return \f$-a\f$.
  [[nodiscard]] ANSATZ_FUNCTION friend constexpr SmallMatrix operator-(SmallMatrix a) {
    for (T& value : a.values_) value = -value;
    return a;
  }

  /// A multiple of a matrix.
  ///
  /// @param factor The factor. It comes first, as for a `SmallVector`.
  /// @param a The matrix.
  /// @return The matrix, with each number multiplied by the factor.
  [[nodiscard]] ANSATZ_FUNCTION friend constexpr SmallMatrix operator*(const T& factor,
                                                                       SmallMatrix a) {
    a *= factor;
    return a;
  }

  /// @}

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

/// The outer product of two vectors, such as the flux of what moves with a velocity.
///
/// ```cpp
/// const linalg::SmallMatrix<Real, 2, 3> flux = outer(u, velocity) - diffusivity * gradient;
/// ```
///
/// @param x Vector with one number for each row.
/// @param y Vector with one number for each column.
/// @return The matrix \f$x y^T\f$, with the numbers \f$x_i y_j\f$.
// TODO(blas): ger.
template <core::Number T, std::size_t Rows, std::size_t Columns>
[[nodiscard]] ANSATZ_FUNCTION constexpr SmallMatrix<T, Rows, Columns>
outer(const SmallVector<T, Rows>& x, const SmallVector<T, Columns>& y) {
  SmallMatrix<T, Rows, Columns> product;
  for (std::size_t i = 0; i < Rows; ++i) {
    for (std::size_t j = 0; j < Columns; ++j) product[i, j] = x[i] * y[j];
  }
  return product;
}

} // namespace ansatz::linalg
