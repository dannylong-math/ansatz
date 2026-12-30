/// @file
/// A solver of linear systems used as an operator, for example to precondition another solver.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/operator_parts.hpp>

#include <cmath>
#include <type_traits>
#include <utility>

namespace ansatz::linalg {

/// The options of `InnerSolve`.
struct InnerSolveSettings {
  /// Largest norm of the residual that counts as solved, divided by the norm of the vector that the
  /// operator is applied to. At least 0 and less than 1. A preconditioner needs little accuracy.
  double relative_tolerance = 0.1;
  /// Whether a solve that ends before it reaches the tolerance is a success, if it has reduced the
  /// residual at all. This helps a solver in `float`, whose rounding errors can keep it from the
  /// tolerance: the result is still good enough for a preconditioner. A failure of the operator
  /// stays a failure.
  bool accept_any_progress = false;
};

/// The approximate inverse of an operator, computed by an iterative solver: \f$A^{-1}\f$.
///
/// ```cpp
/// linalg::Gmres outer({}, layout);
/// linalg::Gmres inner({.start_from_zero = true}, layout);
/// registry.connect(outer);
/// registry.connect(inner);
/// linalg::InnerSolve preconditioner({.relative_tolerance = 0.01}, inner, simpler);
/// auto result = outer.solve(a, preconditioner, b, x, tolerance);
/// ```
///
/// Such an operator is a slightly different one in each application, so an outer solver has to allow
/// that, as `Gmres` does with `GmresSettings::flexible`, `ConjugateGradient` by default, and `Idr`
/// always. The inner solver is another object than the outer one. If both are of type `Idr`, they
/// need different values of `IdrSettings::seed`.
///
/// Each application sends one message for a norm, in addition to those of the solver.
///
/// A solver, operator or preconditioner that has a name is only referred to, has to live longer, and
/// is connected to the registry by itself. A temporary one is moved into this object. Connect this
/// object if it holds one that needs memory.
///
/// @tparam S Type of the solver, such as `Gmres`, or a reference to it if this object does not own it.
/// @tparam A Type of the operator, or a reference to it.
/// @tparam P Type of the preconditioner of the inner solver, or a reference to it. Left out if there
///   is none.
///
/// The solver has `solve(a, r, z, tolerance)`, or with a preconditioner `solve(a, p, r, z, tolerance)`,
/// and `last_statistics()`, whose norms of the residual are also valid after a solve that failed.
template <class S, class A, class P = detail::NoPreconditioner> class InnerSolve {
public:
  /// Combines a solver and an operator.
  ///
  /// @param settings The options.
  /// @param solver The solver. It ignores its initial guess, which is always 0, faster if it has a
  ///   setting for that, such as `GmresSettings::start_from_zero`.
  /// @param a The operator \f$A\f$.
  /// @throws core::FatalError if the tolerance is not at least 0 and less than 1.
  InnerSolve(const InnerSolveSettings& settings, S&& solver, A&& a)
    requires(!detail::is_preconditioner<P>)
      : settings_(checked(settings)), solver_(std::forward<S>(solver)), a_(std::forward<A>(a)) {}

  /// Combines a solver, an operator and a preconditioner for the solver.
  ///
  /// @param settings The options.
  /// @param solver The solver.
  /// @param a The operator \f$A\f$.
  /// @param p The preconditioner.
  /// @throws core::FatalError if the tolerance is not at least 0 and less than 1.
  InnerSolve(const InnerSolveSettings& settings, S&& solver, A&& a, P&& p)
    requires detail::is_preconditioner<P>
      : settings_(checked(settings)), solver_(std::forward<S>(solver)), a_(std::forward<A>(a)),
        p_(std::forward<P>(p)) {}

  /// Creates the vectors of the parts that this object owns. Programs call
  /// `registry.connect(inverse)` instead, which calls this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry> void create_storage(Registry& registry) {
    detail::create_storage_of<S>(solver_, registry);
    detail::create_storage_of<A>(a_, registry);
    detail::create_storage_of<P>(p_, registry);
  }

  /// Tells the parts that a layout has changed its size. The registry calls it.
  void after_resize()
    requires(detail::ResizablePart<S> || detail::ResizablePart<A> || detail::ResizablePart<P>)
  {
    detail::resize_part<S>(solver_);
    detail::resize_part<A>(a_);
    detail::resize_part<P>(p_);
  }

  /// Solves \f$A z = r\f$ for \f$z\f$. All ranks call it together.
  ///
  /// @param r The vector to apply the inverse to.
  /// @param[out] z The result. What it held before is not used.
  /// @return Whether the system was solved. Otherwise the code is
  ///   `ansatz::core::EvaluationError::inner_solve_failed` on all ranks, and the message says why. A
  ///   vector `r` that is not finite is such a failure as well.
  /// @pre `r` and `z` are different vectors.
  template <core::DistributedVector V>
    requires LinearOperator<A, V>
  core::Result<void, core::EvaluationError> apply(const V& r, V& z) {
    z.zero();
    // The same on all ranks, so they return together.
    const auto norm = static_cast<double>(r.norm());
    if (!std::isfinite(norm)) {
      return core::recoverable(core::EvaluationError::inner_solve_failed,
                               "the norm of the right-hand side of an inner solve is not finite");
    }
    core::Result<void, LinearSolveError> result = solve(r, z, settings_.relative_tolerance * norm);
    if (!result && settings_.accept_any_progress &&
        result.error().error_code != LinearSolveError::evaluation_failed) {
      // Without any progress, as after a NaN in the first iterations, z would be 0.
      const auto& statistics = std::as_const(solver_).last_statistics();
      if (statistics.residual_norm < statistics.initial_residual_norm) return core::ok();
    }
    return std::move(result).transform_error([](LinearSolveError /*error*/) {
      return core::EvaluationError::inner_solve_failed;
    });
  }

private:
  /// Checks the settings.
  ///
  /// @param settings The options.
  /// @return The same options.
  static InnerSolveSettings checked(const InnerSolveSettings& settings) {
    if (!(settings.relative_tolerance >= 0 && settings.relative_tolerance < 1)) {
      core::fatal("the relative tolerance of an inner solve has to be at least 0 and less than 1");
    }
    return settings;
  }

  /// Calls the solver with or without a preconditioner.
  ///
  /// @param r The right-hand side.
  /// @param z The initial guess, and the solution.
  /// @param tolerance Largest norm of the residual.
  /// @return What the solver returned.
  template <class V>
  core::Result<void, LinearSolveError> solve(const V& r, V& z, double tolerance) {
    if constexpr (detail::is_preconditioner<P>) {
      return solver_.solve(a_, p_, r, z, tolerance);
    } else {
      return solver_.solve(a_, r, z, tolerance);
    }
  }

  InnerSolveSettings settings_;   ///< The options.
  S solver_;                      ///< The solver.
  A a_;                           ///< The operator.
  [[no_unique_address]] P p_;     ///< The preconditioner, or `detail::NoPreconditioner`.
};

/// Refers to parts that have a name, and owns temporary ones.
template <class S, class A>
InnerSolve(const InnerSolveSettings&, S&&, A&&) -> InnerSolve<S, A>;

/// Refers to parts that have a name, and owns temporary ones.
template <class S, class A, class P>
InnerSolve(const InnerSolveSettings&, S&&, A&&, P&&) -> InnerSolve<S, A, P>;

} // namespace ansatz::linalg
