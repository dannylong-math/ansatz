/// @file
/// Solves small systems of linear equations inside kernels.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/if_any.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <concepts>
#include <cstddef>

namespace ansatz::linalg {

/// Solves \f$A x = b\f$ for a small matrix, by LU factorization with row exchanges.
///
/// Factorize once, then solve for as many right sides as needed. Nothing allocates memory:
///
/// ```cpp
/// linalg::SmallLU<Real, 3> lu;
/// if (core::any_of(lu.factorize(a))) return core::EvaluationError::inner_solve_failed;
/// lu.solve(b, x);
/// ```
///
/// If `T` is a `Simd`, each lane is a separate system, with row exchanges of its own.
///
/// @tparam T Type of the numbers: `float`, `double` or a `Simd` of them.
/// @tparam N Number of equations.
// TODO(blas): getrf and getrs.
template <core::Number T, std::size_t N>
  requires(N > 0)
class SmallLU {
public:
  /// Type of the numbers.
  using value_type = T;

  /// Type of an answer about the matrix: `bool`, or a `ansatz::core::SimdMask` with one answer
  /// for each lane.
  using mask_type = decltype(T() == T());

  /// Prepares to solve with a matrix, and forgets the one before.
  ///
  /// It tells where the matrix is singular: at some step only zeros are left to divide by. That is
  /// also reported if a number is infinite or NaN, or becomes so in the calculation. A matrix that
  /// is singular except for rounding errors may not be noticed.
  ///
  /// @param a The matrix. It is copied.
  /// @return Whether the matrix is singular, for each lane. Do not use what `solve` calculates in
  ///   such a lane. The other lanes are not affected.
  [[nodiscard]] ANSATZ_FUNCTION mask_type factorize(const SmallMatrix<T, N, N>& a) {
    factors_ = a;
    mask_type singular(false);
    for (std::size_t k = 0; k < N; ++k) {
      T largest = core::abs(factors_[k, k]);
      pivots_[k] = static_cast<T>(k);
      for (std::size_t i = k + 1; i < N; ++i) {
        const T size = core::abs(factors_[i, k]);
        const mask_type larger = size > largest;
        largest = core::select(larger, size, largest);
        pivots_[k] = core::select(larger, static_cast<T>(i), pivots_[k]);
      }
      // The difference is not 0 for infinity and NaN. A NaN below the diagonal is never the
      // largest, but spreads to the last row and is found there.
      singular = singular || !(largest > 0 && largest - largest == 0);

      for_each_exchange(k, [&](std::size_t i, const mask_type& where) {
        for (std::size_t j = 0; j < N; ++j) exchange(where, factors_[k, j], factors_[i, j]);
      });
      for (std::size_t i = k + 1; i < N; ++i) {
        factors_[i, k] /= factors_[k, k];
        for (std::size_t j = k + 1; j < N; ++j) factors_[i, j] -= factors_[i, k] * factors_[k, j];
      }
    }
    return singular;
  }

  /// Solves for one right side.
  ///
  /// @param b The right side.
  /// @param[out] x The solution. It may be `b`.
  /// @pre `factorize` was called.
  ANSATZ_FUNCTION void solve(const SmallVector<T, N>& b, SmallVector<T, N>& x) const {
    SmallVector<T, N> y = b;
    for (std::size_t k = 0; k < N; ++k) {
      for_each_exchange(k, [&](std::size_t i, const mask_type& where) {
        exchange(where, y[k], y[i]);
      });
    }
    for (std::size_t i = 1; i < N; ++i) {
      for (std::size_t j = 0; j < i; ++j) y[i] -= factors_[i, j] * y[j];
    }
    for (std::size_t i = N; i-- > 0;) {
      for (std::size_t j = i + 1; j < N; ++j) y[i] -= factors_[i, j] * y[j];
      y[i] /= factors_[i, i];
    }
    x = y;
  }

private:
  /// Visits the rows that one row is exchanged with: at most one in each lane.
  ///
  /// @param k The row.
  /// @param visit Called with the number of another row, and the lanes that exchange with it.
  template <class Visit>
  ANSATZ_FUNCTION void for_each_exchange(std::size_t k, const Visit& visit) const {
    if constexpr (std::floating_point<T>) {
      // Not the loop below: with it, Enzyme gave wrong gradients for 2 equations (0.0.263 and
      // 0.0.320), and wrong derivatives of matrices with constants (0.0.263).
      const auto i = static_cast<std::size_t>(pivots_[k]);
      if (i != k) visit(i, true);
    } else {
      for (std::size_t i = k + 1; i < N; ++i) {
        const mask_type where = pivots_[k] == static_cast<T>(i);
        core::if_any(where, [&] { visit(i, where); });
      }
    }
  }

  /// Exchanges two numbers in some lanes.
  ///
  /// @param where The lanes.
  /// @param a First number.
  /// @param b Second number.
  ANSATZ_FUNCTION static void exchange(const mask_type& where, T& a, T& b) {
    const T old = a;
    a = core::select(where, b, a);
    b = core::select(where, old, b);
  }

  /// Both factors in one matrix: above and on the diagonal the upper one, below it the lower one,
  /// whose diagonal is 1.
  SmallMatrix<T, N, N> factors_;

  /// The row that was exchanged with each row. A `T`, as it can differ between the lanes.
  std::array<T, N> pivots_{};
};

} // namespace ansatz::linalg
