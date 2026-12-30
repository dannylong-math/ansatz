/// @file
/// The method of conjugate gradients, for linear systems with a symmetric positive definite matrix.
///
/// ```cpp
/// linalg::ConjugateGradient solver({.max_iterations = 500}, layout);
/// registry.connect(solver); // the solver creates its vectors
/// registry.allocate();
///
/// auto result = solver.solve(a, b, x, 1e-8 * b.norm()); // a x = b
/// ```
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/iterative_solve.hpp>
#include <ansatz/linalg/linear_solver.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

namespace ansatz::linalg {

/// The options of `ConjugateGradient`.
struct ConjugateGradientSettings {
  /// Most iterations in one solve. The residual can grow for a while, so a small number can end a
  /// solve before it gets below that of the guess. Then `x` stays the guess.
  int max_iterations = 1000;
  /// Whether `x` is set to 0 first. Otherwise it is the initial guess, whose residual takes one
  /// more application of the operator.
  bool start_from_zero = false;
};

/// Solves \f$A x = b\f$ for a symmetric positive definite \f$A\f$ with the method of conjugate
/// gradients (CG).
///
/// Such matrices come from diffusion, for example. In each iteration, the error
/// \f$e = x - A^{-1} b\f$ becomes smaller, measured by \f$e^T A e\f$. The residual can grow for a
/// while. Compared to `Gmres`, the method needs only a few vectors, however many iterations it
/// takes.
///
/// It cannot check that the matrix is symmetric. If the matrix turns out not to be positive
/// definite, the solve ends with `LinearSolveError::breakdown`, unless the residual gets small
/// enough before that shows. With a singular matrix, it works if the system has a solution. In
/// every case, a success means that the residual is small.
///
/// A solve ends with `LinearSolveError::stagnation` if rounding errors keep the residual above the
/// tolerance.
///
/// Apart from those of the operator, each iteration sends two messages. The solver has four vectors.
///
/// Norms are sums of squares. One below about 1e-162 counts as 0, and one above 1e154 as infinite.
///
/// Create it, then connect it to the registry. It can solve any number of systems over its layout.
///
/// @tparam V Type of the vectors. Found from the layout, with values of type `double`.
template <core::DistributedVector V>
class ConjugateGradient {
public:
  using vector_type = V;                       ///< Type of the vectors.
  using layout_type = typename V::layout_type; ///< Type of the layout.

  /// Checks the settings.
  ///
  /// @param settings The options.
  /// @param layout Size of the vectors.
  /// @throws core::FatalError if the number of iterations is not positive.
  ConjugateGradient(const ConjugateGradientSettings& settings, const layout_type& layout)
      : settings_(settings), layout_(layout), solve_("CG", settings.max_iterations, layout) {
    if (settings.max_iterations < 1) core::fatal("CG needs at least one iteration");
  }

  /// Adds a function that is called with the statistics at the start and after each iteration.
  ///
  /// @param monitor The function, of which the solver keeps a copy. All ranks call it.
  /// @param schedule When to call it, such as `core::EverySteps(10)`. Leave it out for every
  ///   iteration.
  /// @return This solver, to add more.
  /// @throws core::FatalError if the function is an empty `std::function` or a null pointer.
  template <class F, core::Schedule<LinearSolveStatistics> S = core::Always>
    requires std::invocable<F&, const LinearSolveStatistics&>
  ConjugateGradient& add_monitor(F monitor, S schedule = {}) {
    solve_.monitors.add(std::move(monitor), std::move(schedule));
    return *this;
  }

  /// Creates the vectors that the method needs. Programs call `registry.connect(solver)` instead,
  /// which calls this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry> void create_storage([[maybe_unused]] Registry& registry) {
    const auto create = [this] {
      return layout_.template create_vector<typename V::value_type>(core::Lifetime::scratch);
    };
    storage_ = std::make_unique<Storage>(Storage{.residual = create(),
                                                 .direction = create(),
                                                 .product = create(),
                                                 .correction = create()});
  }

  /// Solves \f$A x = b\f$. All ranks call it together.
  ///
  /// @param a The operator \f$A\f$.
  /// @param b The right-hand side.
  /// @param[in,out] x The initial guess, which becomes the solution. After a failure, it is the
  ///   last solution whose residual was computed, or the guess if that one is better.
  ///   `last_statistics()` has its residual.
  /// @param tolerance Largest norm of the residual \f$b - A x\f$ that counts as solved. It is
  ///   absolute, so multiply by the norm of `b` for a relative one. The same on all ranks.
  /// @param scale What each entry of the residual is multiplied by before its norm is taken, or
  ///   null. It decides when the solve ends, and changes nothing else.
  /// @return A success if the residual of `x` is within the tolerance. It is computed from `x`, not
  ///   only estimated. All ranks return the same error code.
  /// @throws core::FatalError if the tolerance is negative or NaN, or if the solver was not
  ///   connected to the registry.
  /// @pre `b` and `x` are different vectors with the layout of the solver, which `scale` has as
  ///   well, and it has no entry that is 0. `ansatz::core::MemoryRegistry::allocate` was called.
  template <LinearOperator<V> A>
  core::Result<void, LinearSolveError> solve(A&& a, const V& b, V& x, double tolerance,
                                             const V* scale = nullptr) {
    return run(Problem<A>{a, b, scale}, x, tolerance);
  }

  /// What happened in the last solve, also if it failed.
  ///
  /// @return The statistics, valid as long as this object.
  [[nodiscard]] const LinearSolveStatistics& last_statistics() const noexcept {
    return solve_.statistics;
  }

private:
  using Evaluation = core::Result<void, core::EvaluationError>; ///< What operators return.

  /// What to solve.
  template <class A> struct Problem {
    std::remove_reference_t<A>& a; ///< The operator.
    const V& b;                    ///< The right-hand side.
    const V* scale;                ///< What the residual is multiplied by for its norm, or null.
  };

  /// Vectors to work with.
  struct Storage {
    V residual;       ///< The residual, computed at the start of a cycle, then updated.
    V direction;      ///< Where the next step goes.
    V product;        ///< The operator applied to the direction.
    V correction;     ///< The sum of the steps. After a cycle, the new solution.
  };

  /// Precision of the vectors.
  static constexpr double epsilon = std::numeric_limits<typename V::value_type>::epsilon();
  /// Part of a number that can be a rounding error. The factor leaves room for sums of many.
  static constexpr double rounding = 100 * epsilon;

  /// Solves the system.
  ///
  /// @param problem The operator, the right-hand side and the scale.
  /// @param x The initial guess, and the solution.
  /// @param tolerance Largest norm of the residual.
  /// @return Whether it was reached.
  template <class A>
  core::Result<void, LinearSolveError> run(const Problem<A>& problem, V& x, double tolerance) {
    if (!storage_) core::fatal("CG has no memory: connect it to the registry before solve");
    largest_curvature_ = 0;
    const auto start = [&] {
      if (!settings_.start_from_zero) return residual(problem, x);
      x.zero();
      storage_->residual = problem.b;
      return solve_.norm_of_residual(local_squares(problem.scale), core::ok());
    };
    const auto cycle = [&](double norm) { return run_cycle(problem, norm, tolerance); };
    const auto finish = [&] {
      storage_->correction += x;
      return residual(problem, storage_->correction);
    };
    return solve_.run(x, storage_->correction, tolerance, start, cycle, finish);
  }

  /// Iterates until the residual should be within the tolerance.
  ///
  /// @param problem The operator, the right-hand side and the scale.
  /// @param norm Norm of the residual, which is in `storage_->residual`.
  /// @param tolerance Largest norm of the residual.
  /// @return How it ended, with the sum of all steps in `storage_->correction`.
  template <class A>
  core::Result<detail::CycleEnd, LinearSolveError> run_cycle(const Problem<A>& problem,
                                                             double norm, double tolerance) {
    auto& [r, p, q, correction] = *storage_;
    correction.zero();
    // Rounding errors of the first residual are about this large, so less means nothing.
    const double target = std::max(tolerance, epsilon * norm);
    // The residual is at right angles to the direction before.
    double last_rr = 0;        // of the residual before
    double length_squares = 0; // of the direction

    for (bool is_first = true;; is_first = false) {
      const bool is_last = solve_.statistics.step + (is_first ? 0 : 1) == settings_.max_iterations;
      std::array sums{r.local_norm().numbers[0], 0.0};
      auto& [rr, norm_squares] = sums;
      norm_squares = problem.scale == nullptr ? rr : local_squares(problem.scale);
      solve_.sum_over_ranks(sums);
      if (!std::isfinite(norm_squares + rr)) return solve_.not_finite();
      if (!is_first) {
        solve_.finish_step(std::sqrt(norm_squares));
        if (std::sqrt(norm_squares) <= target) return detail::CycleEnd{};
      }
      if (is_last) return detail::CycleEnd{.obstacle = {}, .is_cut_short = true};

      const double beta = is_first ? 0 : rr / last_rr;
      set_sum(p, r, beta);
      length_squares = rr + beta * beta * length_squares;

      Evaluation multiplied = apply(problem, p, q);
      std::array products{p.local_dot(q).numbers[0], multiplied ? 0.0 : 1.0};
      solve_.sum_over_ranks(products);
      if (products[1] > 0) return solve_.failed(std::move(multiplied));
      const double pq = products[0];
      if (!std::isfinite(pq)) return solve_.not_finite();

      const detail::CycleEnd end = check_curvature(pq / length_squares);
      if (!end.obstacle.empty()) return end;

      const double alpha = rr / pq;
      correction += number(alpha) * p;
      r -= number(alpha) * q;
      last_rr = rr;
    }
  }

  /// Finds out from a direction whether the operator is positive definite.
  ///
  /// @param curvature The product of the direction with the operator applied to it, divided by the
  ///   square of its length. If the operator is positive definite, it lies between the smallest and
  ///   the largest eigenvalue.
  /// @return The end of the cycle, or no obstacle if the step can be made.
  detail::CycleEnd check_curvature(double curvature) {
    largest_curvature_ = std::max(largest_curvature_, std::abs(curvature));
    if (std::abs(curvature) <= rounding * largest_curvature_) {
      return {.obstacle = "cannot continue, as the operator seems to be singular, or too close to "
                          "it for the precision of the vectors"};
    }
    if (curvature < 0) {
      return {.obstacle = "cannot continue, as the operator is not positive definite",
              .is_final = true};
    }
    return {};
  }

  /// Applies the operator.
  ///
  /// @param problem The operator, the right-hand side and the scale.
  /// @param x The vector to apply it to.
  /// @param[out] y The result.
  /// @return Whether it succeeded on this rank.
  template <class A>
  Evaluation apply(const Problem<A>& problem, const V& x, V& y) {
    ++solve_.statistics.operator_applications;
    return problem.a.apply(x, y);
  }

  /// Sets \f$y = x + \beta y\f$. If \f$\beta\f$ is 0, what `y` holds does not matter.
  ///
  /// @param y The vector to change.
  /// @param x The vector to add.
  /// @param beta The factor of the old values.
  static void set_sum(V& y, const V& x, double beta) {
    if (beta == 0) {
      y = x;
    } else {
      y = x + number(beta) * y;
    }
  }

  /// Computes the residual \f$b - A x\f$, in `storage_->residual`.
  ///
  /// @param problem The operator, the right-hand side and the scale.
  /// @param x The solution.
  /// @return The norm, multiplied by the scale.
  template <class A>
  core::Result<double, LinearSolveError> residual(const Problem<A>& problem, const V& x) {
    V& r = storage_->residual;
    Evaluation evaluated = apply(problem, x, r);
    r = problem.b - r;
    return solve_.norm_of_residual(local_squares(problem.scale), std::move(evaluated));
  }

  /// The part of this rank in the square of the norm of the residual.
  ///
  /// @param scale What the residual is multiplied by, or null.
  /// @return The sum of the squares.
  double local_squares(const V* scale) const {
    const V& r = storage_->residual;
    return scale == nullptr ? r.local_norm().numbers[0] : r.local_wrms_norm(*scale).numbers[0];
  }

  /// Converts a factor to the precision of the vectors.
  ///
  /// @param factor The factor.
  /// @return The same number, rounded.
  static typename V::value_type number(double factor) {
    return static_cast<typename V::value_type>(factor);
  }

  ConjugateGradientSettings settings_; ///< The options.
  layout_type layout_;                 ///< Size of the vectors.
  detail::IterativeSolve<V> solve_;    ///< Decides when a solve ends.
  double largest_curvature_ = 0;       ///< In this solve, close to the largest eigenvalue.
  std::unique_ptr<Storage> storage_;   ///< The vectors. Null until it is connected.
};

/// Finds the type of the vectors from the layout. Their numbers are of type `double`.
template <class L>
ConjugateGradient(const ConjugateGradientSettings&, const L&)
    -> ConjugateGradient<std::remove_cvref_t<
        decltype(std::declval<const L&>().template create_vector<double>(
            core::Lifetime::scratch))>>;

} // namespace ansatz::linalg
