/// @file
/// Solves small systems of linear equations inside kernels.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/enzyme.hpp>
#include <ansatz/core/if_any.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/with_derivative.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <concepts>
#include <cstddef>

namespace ansatz::linalg {

namespace detail {

// The LU factorization of a matrix. It states no derivative. Differentiating it forward, as in a
// `jvp` of a function that calls `solve_newton`, is right, but `gradient` through it can silently be
// wrong: Enzyme 0.0.320 can take a number for the one that was in its place before.
template <class T, std::size_t N> class LUFactors {
public:
  using mask_type = decltype(T() == T());

  // Returns where the matrix is singular.
  ANSATZ_FUNCTION mask_type factorize(const SmallMatrix<T, N, N>& a) {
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
      // A NaN below the diagonal is never the largest, but spreads to the last row and is found
      // there.
      singular = singular || !(largest > 0 && core::is_finite(largest));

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

  // Replaces b by the x with A x = b.
  ANSATZ_FUNCTION void solve(SmallVector<T, N>& y) const {
    for (std::size_t k = 0; k < N; ++k) exchange_rows(k, y);
    for (std::size_t i = 1; i < N; ++i) {
      for (std::size_t j = 0; j < i; ++j) y[i] -= factors_[i, j] * y[j];
    }
    for (std::size_t i = N; i-- > 0;) {
      for (std::size_t j = i + 1; j < N; ++j) y[i] -= factors_[i, j] * y[j];
      y[i] /= factors_[i, i];
    }
  }

  // Replaces b by the x with A^T x = b.
  ANSATZ_FUNCTION void solve_transposed(SmallVector<T, N>& y) const {
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = 0; j < i; ++j) y[i] -= factors_[j, i] * y[j];
      y[i] /= factors_[i, i];
    }
    for (std::size_t i = N - 1; i-- > 0;) {
      for (std::size_t j = i + 1; j < N; ++j) y[i] -= factors_[j, i] * y[j];
    }
    for (std::size_t k = N; k-- > 0;) exchange_rows(k, y);
  }

private:
  // Visits the rows that row k was exchanged with, at most one in each lane.
  template <class Visit>
  ANSATZ_FUNCTION void for_each_exchange(std::size_t k, const Visit& visit) const {
    if constexpr (std::floating_point<T>) {
      const auto i = static_cast<std::size_t>(pivots_[k]);
      if (i != k) visit(i, true);
    } else {
      for (std::size_t i = k + 1; i < N; ++i) {
        const mask_type where = pivots_[k] == static_cast<T>(i);
        core::if_any(where, [&] { visit(i, where); });
      }
    }
  }

  ANSATZ_FUNCTION void exchange_rows(std::size_t k, SmallVector<T, N>& y) const {
    for_each_exchange(
        k, [&](std::size_t i, const mask_type& where) { exchange(where, y[k], y[i]); });
  }

  ANSATZ_FUNCTION static void exchange(const mask_type& where, T& a, T& b) {
    const T old = a;
    a = core::select(where, b, a);
    b = core::select(where, old, b);
  }

  // Both factors in one matrix: above and on the diagonal the upper one, below it the lower one,
  // whose diagonal is 1.
  SmallMatrix<T, N, N> factors_;

  // The row that was exchanged with each row. A `T`, as it can differ between the lanes.
  std::array<T, N> pivots_{};
};

// Factorizes out of sight of Enzyme: what `SmallSolve` states needs no slopes of the factors.
template <class T, std::size_t N>
ANSATZ_NOT_DIFFERENTIATED [[gnu::noinline]] ANSATZ_FUNCTION typename LUFactors<T, N>::mask_type
factorize_out_of_sight(const SmallMatrix<T, N, N>& a, LUFactors<T, N>& factors) {
  return factors.factorize(a);
}

// The numbers of a matrix, row by row, and of a right side. They are copied as in `WithDerivative`,
// as Enzyme otherwise often cannot tell their type in second derivatives.
template <class T, std::size_t N> using LinearSystem = std::array<T, N * N + N>;

template <class T, std::size_t N>
ANSATZ_FUNCTION LinearSystem<T, N> linear_system(const SmallMatrix<T, N, N>& a,
                                                 const SmallVector<T, N>& b) {
  using Lanes = core::detail::LanesOf<T>;
  LinearSystem<T, N> system;
  auto* const numbers = reinterpret_cast<volatile Lanes*>(system.data());
  core::detail::copy_numbers<SmallMatrix<T, N, N>>(reinterpret_cast<const Lanes*>(&a), numbers);
  core::detail::copy_numbers<SmallVector<T, N>>(reinterpret_cast<const Lanes*>(&b),
                                                numbers + N * N);
  return system;
}

// The x with A x = b, or A^T x = b, as a function of A and b that states its derivative.
//
// It gets A twice: the factors calculate, and the numbers in the argument carry the derivative.
template <class T, std::size_t N, bool Transposed> struct SmallSolve {
  using Vector = SmallVector<T, N>;
  using System = LinearSystem<T, N>;

  LUFactors<T, N> factors;

  ANSATZ_FUNCTION Vector operator()(const System& system) const {
    Vector x;
    for (std::size_t i = 0; i < N; ++i) x[i] = system[N * N + i];
    if constexpr (Transposed) {
      factors.solve_transposed(x);
    } else {
      factors.solve(x);
    }
    return x;
  }

  // dx = A^-1 (db - dA x)
  ANSATZ_FUNCTION Vector derivative(const System& system, const System& change,
                                    const Vector& x) const {
    System right = system;
    for (std::size_t i = 0; i < N; ++i) {
      T sum = change[N * N + i];
      for (std::size_t j = 0; j < N; ++j) sum -= change[number(i, j)] * x[j];
      right[N * N + i] = sum;
    }
    return core::WithDerivative{*this}(right); // for second derivatives
  }

  // With z = A^-T w, the gradient of w . x is z by b and -z x^T by A.
  ANSATZ_FUNCTION System transposed_derivative(const System& system, const Vector& weights,
                                               const Vector& x) const {
    System right = system;
    for (std::size_t i = 0; i < N; ++i) right[N * N + i] = weights[i];
    const Vector z = core::WithDerivative{SmallSolve<T, N, !Transposed>{factors}}(right);
    System slopes{};
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = 0; j < N; ++j) slopes[number(i, j)] = -(z[i] * x[j]);
      slopes[N * N + i] = z[i];
    }
    return slopes;
  }

private:
  // Where a number of the matrix that multiplies x is in the system.
  static constexpr std::size_t number(std::size_t i, std::size_t j) {
    return Transposed ? j * N + i : i * N + j;
  }
};

} // namespace detail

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
/// It states its derivative, \f$dx = A^{-1} (db - dA\, x)\f$, which `ansatz::core::jvp` and
/// `ansatz::core::gradient` use, also for second derivatives. The derivative counts from the matrix
/// that `factorize` got. As with every `ansatz::core::WithDerivative`, `gradient` allocates memory
/// for each solve, so it does not work on a GPU. Second derivatives compile only if the matrix and
/// one right side take less than 8000 bytes: up to 10 equations in `Simd<double, 8>`, and up to 15
/// in `Simd<double, 4>`.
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
    matrix_ = a;
    if constexpr (N == 1) {
      return !(core::abs(a[0, 0]) > 0 && core::is_finite(a[0, 0]));
    } else {
      detail::LUFactors<T, N> factors;
      const mask_type singular = detail::factorize_out_of_sight(a, factors);
      solve_ = core::WithDerivative{detail::SmallSolve<T, N, false>{factors}};
      return singular;
    }
  }

  /// Solves for one right side.
  ///
  /// @param b The right side.
  /// @param[out] x The solution. It may be `b`.
  /// @pre `factorize` was called.
  ANSATZ_FUNCTION void solve(const SmallVector<T, N>& b, SmallVector<T, N>& x) const {
    if constexpr (N == 1) {
      x[0] = b[0] / matrix_[0, 0]; // much faster, and Enzyme gets this one right
    } else {
      x = solve_(detail::linear_system(matrix_, b));
    }
  }

private:
  /// The matrix, which carries the derivative.
  SmallMatrix<T, N, N> matrix_;

  /// Solves with the factors of the matrix. Not used for a single equation.
  core::WithDerivative<detail::SmallSolve<T, N, false>> solve_{detail::SmallSolve<T, N, false>{}};
};

} // namespace ansatz::linalg
