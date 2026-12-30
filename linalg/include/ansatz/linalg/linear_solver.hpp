/// @file
/// What all solvers of linear systems have in common: operators, errors and statistics.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/basis.hpp>

#include <concepts>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

namespace ansatz::linalg {

/// A type that maps a vector to a vector, such as a matrix, the action of a Jacobian or a
/// preconditioner.
///
/// For vectors `x` and `y`, `a.apply(x, y)` sets every entry of `y` that this rank owns to
/// \f$A x\f$, whatever `y` held before. It returns `ansatz::core::ok()`, or
/// `ansatz::core::recoverable(...)` if it could not compute the result. The two vectors are
/// different ones.
///
/// If it needs ghost values of `x`, it refreshes them itself, which works for a `const` vector.
///
/// All ranks call it together. A failure on one rank is not known to the others until the solver
/// tells them, so it must do all of its communication also after a failure, and then return the
/// first one. Otherwise the other ranks wait forever. `ansatz::core::Result::and_also` joins two
/// steps in this way.
///
/// `apply` may change the operator, as many have work vectors.
///
/// ```cpp
/// // Multiplies by a number.
/// struct Scaling {
///   double factor;
///   core::Result<void, core::EvaluationError> apply(const Vector& x, Vector& y) const {
///     y = factor * x;
///     return core::ok();
///   }
/// };
/// ```
///
/// @tparam A Type of the operator.
/// @tparam In Type of the vector that it is applied to.
/// @tparam Out Type of the result, which can have another precision.
template <class A, class In, class Out = In>
concept LinearOperator = requires(A& a, const In& x, Out& y) {
  { a.apply(x, y) } -> std::same_as<core::Result<void, core::EvaluationError>>;
};

/// A vector of which Krylov methods can store many in one block.
///
/// It is an `ansatz::core::DistributedVector`, and for its layout and an integer `count`:
///
/// - `layout.create_basis<T>(count)` creates a basis of `count` vectors with numbers of type `T`.
/// - `basis.set(j, a, x)` sets vector `j` to `a * x`, and `basis[j]` is that vector, to read only.
/// - `basis.local_multi_dot(x, products)` computes what this rank adds to the dot products of `x`
///   with the first vectors, one for each number in `products`, which is a `std::span<double>`.
/// - `y.add_scaled_basis(coefficients, basis)` adds a multiple of each of the first vectors.
/// - `y.set_random(seed)` sets each entry to a random number between -1 and 1, for methods that need
///   a vector with nothing special about it. The seed is a `std::uint64_t`. The same seed gives the
///   same numbers in every run on the same ranks.
///
/// `Vector` is such a type, with its `Basis`.
///
/// @tparam V Type of the vector.
/// @tparam T Type of the numbers in the basis.
template <class V, class T = typename V::value_type>
concept KrylovVector =
    core::DistributedVector<V> && core::RealNumber<T> &&
    requires(const typename V::layout_type& layout,
             decltype(std::declval<const typename V::layout_type&>().template create_basis<T>(
                 1))& basis,
             const V& x, V& y, std::span<double> products, std::span<const double> coefficients) {
      requires std::movable<std::remove_cvref_t<decltype(basis)>>;
      basis.set(0, 1.0, x);
      y.copy(std::as_const(basis)[0]);
      std::as_const(basis).local_multi_dot(x, products);
      y.add_scaled_basis(coefficients, std::as_const(basis));
      y.set_random(std::uint64_t{1});
    };

/// Why a linear system was not solved to its tolerance.
enum class [[nodiscard]] LinearSolveError : std::uint8_t {
  max_iterations,    ///< The largest number of iterations was not enough.
  /// The method cannot continue. The operator is singular, or too close to it for the precision of
  /// the solver, or a number is not finite. `ConjugateGradient` also ends like this if the operator
  /// or the preconditioner is not positive definite, and `Idr` if the residual grows without a limit.
  breakdown,
  /// The method gave up, as a whole cycle of iterations reduced the residual by less than 0.1
  /// percent.
  stagnation,
  evaluation_failed, ///< The operator or the preconditioner reported a failure.
};

/// Name of an error, for logs.
///
/// @param error The error to name.
/// @return The name of the enumerator.
[[nodiscard]] constexpr std::string_view to_string(LinearSolveError error) noexcept {
  switch (error) {
  case LinearSolveError::max_iterations: return "max_iterations";
  case LinearSolveError::breakdown: return "breakdown";
  case LinearSolveError::stagnation: return "stagnation";
  case LinearSolveError::evaluation_failed: return "evaluation_failed";
  }
  std::unreachable();
}

/// What a linear solver did in one solve.
struct LinearSolveStatistics {
  int step = 0;                        ///< Number of iterations so far.
  int restarts = 0;                    ///< How often the method started again from its last result.
  int operator_applications = 0;       ///< How often the operator was applied.
  int preconditioner_applications = 0; ///< How often the preconditioner was applied.
  double initial_residual_norm = 0;    ///< Norm of the residual of the initial guess.
  /// Norm of the residual. During the iterations it is what the method expects. After the solve, it
  /// was computed from the returned solution.
  double residual_norm = 0;
};

namespace detail {

// Stands for the preconditioner in a solve without one.
struct NoPreconditioner {};

template <class P>
inline constexpr bool is_preconditioner = !std::same_as<std::remove_cvref_t<P>, NoPreconditioner>;

} // namespace detail
} // namespace ansatz::linalg
