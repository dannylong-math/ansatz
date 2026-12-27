/// @file
/// What solvers for large systems of nonlinear equations work with: equations, linear solvers,
/// errors and statistics.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/core/vector.hpp>

#include <concepts>
#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>

namespace ansatz::nonlin {

/// A system of equations \f$G(u) = 0\f$ that also offers a preconditioner for its Jacobian.
///
/// For vectors `r` and `z`, `equation.precondition(r, z)` sets `z` to a rough solution of
/// \f$G'(u) z = r\f$, where `u` is the state of the last `jvp_setup`, or that of the last
/// `precondition_setup` if it is a `PreconditionerSetup`. It follows the rules of
/// `NonlinearEquation`.
///
/// @tparam E Type of the equation.
/// @tparam V Type of the vectors.
template <class E, class V>
concept PreconditionedEquation = requires(E& equation, const V& r, V& z) {
  { equation.precondition(r, z) } -> std::same_as<core::Result<void, core::EvaluationError>>;
};

/// A `PreconditionedEquation` whose preconditioner is expensive to set up, so that this should not
/// happen in every step.
///
/// `equation.precondition_setup(u)` prepares `precondition` for the state `u`. The solver calls it
/// only from time to time, as an old preconditioner often still works. It comes after `jvp_setup` at
/// the same state, and can use its results. It follows the rules of `NonlinearEquation`.
///
/// Without this function, a preconditioner counts as set up by each `jvp_setup`.
///
/// @tparam E Type of the equation.
/// @tparam V Type of the vectors.
template <class E, class V>
concept PreconditionerSetup =
    PreconditionedEquation<E, V> && requires(E& equation, const V& u) {
      { equation.precondition_setup(u) } -> std::same_as<core::Result<void, core::EvaluationError>>;
    };

/// A system of equations \f$G(u) = 0\f$ with as many unknowns.
///
/// For vectors `u`, `v` and `out`:
///
/// - `equation.residual(u, out)` sets `out` to \f$G(u)\f$.
/// - `equation.jvp_setup(u)` prepares for products with the Jacobian at `u`, for example by storing
///   what all of them need. It can do nothing.
/// - `equation.jvp(u, v, out)` sets `out` to \f$G'(u) v\f$, the derivative of the residual in the
///   direction `v`. It is called with the state of the last `jvp_setup`.
/// - `equation.precondition(r, z)` can be left out, see `PreconditionedEquation`.
/// - `equation.precondition_setup(u)` can be left out as well, see `PreconditionerSetup`.
///
/// Each sets every entry of its output that this rank owns, whatever it held before. It returns
/// `ansatz::core::ok()`, or `ansatz::core::recoverable(...)` if it could not compute the result, for
/// example because a density is negative.
///
/// If they need ghost values of an input, they refresh them themselves, which works for a `const`
/// vector.
///
/// All ranks call them together. A failure on one rank is not known to the others until the solver
/// tells them, so a function must do all of its communication also after a failure, and then return
/// the first one. Otherwise the other ranks wait forever. `ansatz::core::Result::and_also` joins two
/// steps in this way.
///
/// ```cpp
/// // u^3 = b, for each entry
/// struct CubeRoots {
///   const Vector& b;
///   Vector slope; // 3 u^2
///
///   using Evaluation = core::Result<void, core::EvaluationError>;
///   Evaluation residual(const Vector& u, Vector& out) {
///     out.set_product(u, u);
///     out.set_product(out, u);
///     out -= b;
///     return core::ok();
///   }
///   Evaluation jvp_setup(const Vector& u) {
///     slope.set_product(u, u);
///     slope *= 3;
///     return core::ok();
///   }
///   Evaluation jvp(const Vector&, const Vector& v, Vector& out) {
///     out.set_product(slope, v);
///     return core::ok();
///   }
/// };
/// ```
///
/// @tparam E Type of the equation.
/// @tparam V Type of the vectors.
template <class E, class V>
concept NonlinearEquation =
    requires(E& equation, const V& u, const V& v, V& out) {
      { equation.residual(u, out) } -> std::same_as<core::Result<void, core::EvaluationError>>;
      { equation.jvp_setup(u) } -> std::same_as<core::Result<void, core::EvaluationError>>;
      { equation.jvp(u, v, out) } -> std::same_as<core::Result<void, core::EvaluationError>>;
    } &&
    // One with a wrong type is a mistake, and not the same as none.
    (PreconditionedEquation<E, V> ||
     !requires(E& equation, const V& r, V& z) { equation.precondition(r, z); }) &&
    (PreconditionerSetup<E, V> ||
     !requires(E& equation, const V& u) { equation.precondition_setup(u); });

/// A solver for the linear systems \f$A x = b\f$ in Newton's method, such as
/// `ansatz::linalg::Gmres`.
///
/// - `solver.solve(a, b, x, tolerance, scale)` starts from `x` and improves it, until the norm of
///   \f$b - A x\f$ is at most `tolerance`, which is a `double`. Each entry is multiplied by that of
///   `*scale` before the norm is taken, unless `scale` is null.
/// - `solver.solve(a, p, b, x, tolerance, scale)` does the same with a preconditioner `p`.
/// - Both return a `ansatz::core::Result<void, EC>` with an error code of the solver. All ranks call
///   them together, and either all succeed or all fail, also if `a` or `p` failed on only one rank.
/// - `solver.last_statistics()` describes the last solve, also if it failed. `step` is the number of
///   iterations. `initial_residual_norm` and `residual_norm` are the scaled norms of \f$b - A x\f$
///   for the `x` it started from and for the one it returned. They tell whether a solve that missed
///   its tolerance still made progress.
///
/// @tparam S Type of the solver.
/// @tparam A Type of the operator, an `ansatz::linalg::LinearOperator`.
/// @tparam P Type of the preconditioner, also a `ansatz::linalg::LinearOperator`.
/// @tparam V Type of the vectors.
template <class S, class A, class P, class V>
concept LinearSolver =
    requires(S& solver, A& a, P& p, const V& b, V& x, double tolerance, const V* scale) {
      { solver.solve(a, b, x, tolerance, scale) } -> core::detail::Status;
      { solver.solve(a, p, b, x, tolerance, scale) } -> core::detail::Status;
      { solver.last_statistics() } -> core::CountsSteps;
      { solver.last_statistics().initial_residual_norm } -> std::convertible_to<double>;
      { solver.last_statistics().residual_norm } -> std::convertible_to<double>;
    };

/// Why a system of nonlinear equations was not solved.
enum class [[nodiscard]] SolveError : std::uint8_t {
  max_iterations, ///< The largest number of iterations was not enough.
  /// No step was good. The residual could not be computed after it, or did not fall, however short
  /// the step was. Or the settings allow no more steps of the largest length, or of those that a
  /// line search left too short.
  line_search_failed,
  /// The last step was tiny and hardly made the residual smaller, which is still too large. The
  /// iteration makes no progress.
  step_too_small,
  /// The linear solver did not reduce the linear residual at all, or missed its tolerance although
  /// the settings require it.
  linear_solve_failed,
  /// A function of the equation reported a failure at the state that the solver has reached, or at
  /// the guess, or the residual of the guess is not finite.
  evaluation_failed,
};

/// Name of an error, for logs.
///
/// @param error The error to name.
/// @return The name of the enumerator.
[[nodiscard]] constexpr std::string_view to_string(SolveError error) noexcept {
  switch (error) {
  case SolveError::max_iterations: return "max_iterations";
  case SolveError::line_search_failed: return "line_search_failed";
  case SolveError::step_too_small: return "step_too_small";
  case SolveError::linear_solve_failed: return "linear_solve_failed";
  case SolveError::evaluation_failed: return "evaluation_failed";
  }
  std::unreachable();
}

/// What a nonlinear solver did in one solve. Norms are those of scaled vectors.
///
/// Those of the residual are NaN until it could be computed. So they stay NaN if this fails for the
/// guess.
struct NonlinearSolveStatistics {
  int step = 0;                 ///< Number of Newton steps so far.
  int linear_iterations = 0;    ///< Number of iterations of the linear solver, over all steps.
  int residual_evaluations = 0; ///< How often the residual was computed.
  int jvp_evaluations = 0;      ///< How often the Jacobian was applied to a vector.
  /// How often the preconditioner was set up. Stays 0 for one without a setup of its own.
  int preconditioner_setups = 0;
  /// Number of steps since the last setup of the preconditioner, which may have been in an earlier
  /// solve.
  int preconditioner_age = 0;
  /// Largest entry of the residual, which decides about success.
  double residual_max = std::numeric_limits<double>::quiet_NaN();
  double residual_norm = std::numeric_limits<double>::quiet_NaN(); ///< 2-norm of the residual.
  double step_norm = 0;         ///< 2-norm of the last step, or 0 before the first one.
  /// Largest entry of the last step relative to the unknown \f$u_i\f$ after it: that of
  /// \f$\lvert \Delta u_i \rvert / (1 / d_i + \lvert u_i \rvert)\f$, where \f$d_i\f$ is the scale of the
  /// unknown. 0 before the first step.
  double relative_step = 0;
};

} // namespace ansatz::nonlin
