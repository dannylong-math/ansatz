/// @file
/// IDR(s), for linear systems with any matrix, with a small and fixed number of vectors.
///
/// ```cpp
/// linalg::Idr solver({.s = 4}, layout);
/// registry.connect(solver); // the solver creates its vectors
/// registry.allocate();
///
/// auto result = solver.solve(a, b, x, 1e-8 * b.norm());                // a x = b
/// result = solver.solve(a, preconditioner, b, x, 1e-8 * b.norm());
/// ```
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/basis.hpp>
#include <ansatz/linalg/iterative_solve.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/random.hpp>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ansatz::linalg {

/// The options of `Idr`.
struct IdrSettings {
  /// How many random vectors the method uses. More of them take fewer iterations for hard systems,
  /// but each needs three vectors of memory, and more work in every iteration. With 1, the method
  /// is about the same as BiCGSTAB. More than 8 rarely pays off.
  int s = 4;
  int max_iterations = 1000; ///< Most iterations in one solve.
  /// Whether `x` is set to 0 first. Otherwise it is the initial guess, whose residual takes one
  /// more application of the operator.
  bool start_from_zero = false;
  /// Where the random vectors start. If one `Idr` is the preconditioner of another one, give them
  /// different seeds. The residuals of a solver are orthogonal to its own random vectors, so with
  /// the same ones, the inner solver can end with `LinearSolveError::breakdown`.
  std::uint64_t seed = 0;
};

/// Solves \f$A x = b\f$ with the method of induced dimension reduction, IDR(s).
///
/// The matrix can be any, also one that is not symmetric. Only its action on a vector is needed,
/// once in each iteration. Compared to `Gmres`, the method needs only \f$3 s + 4\f$ vectors,
/// however many iterations it takes, and it never has to forget what it has found. In return, it
/// takes a few more iterations than GMRES without a restart, and its residual can grow for a while.
///
/// In exact arithmetic, a system of \f$n\f$ equations takes at most \f$n + n / s\f$ iterations.
///
/// It is not made for matrices that are close to skew-symmetric, \f$A^T = -A\f$, such as those of
/// transport without any diffusion. The residual then grows, until the solve ends with
/// `LinearSolveError::breakdown`. A large \f$s\f$ can help, or `Gmres`. A singular matrix also ends
/// with a breakdown, unless the system has a solution that is found before.
///
/// A *preconditioner* \f$P^{-1}\f$ is an operator that roughly solves \f$P z = r\f$ for a \f$P\f$
/// close to \f$A\f$. It is applied from the right, once in each iteration, so the residual stays
/// that of the system itself. It can be a different one each time, for example another iterative
/// method. Unlike for `Gmres`, this needs no setting, as it takes no more memory. But the more the
/// preconditioner changes, the more iterations it takes, often many more than with `Gmres`. So
/// solve such an inner system to a tolerance of about 0.01.
///
/// The random vectors are the same in each solve and in each run on the same ranks, see
/// `Vector::set_random`, and so is the result. If the entries are divided among the ranks in
/// another way, the number of iterations can change a little.
///
/// Apart from those of the operator and the preconditioner, each iteration sends one message. It
/// also carries the norm of the residual before the iteration, so the solver finds out one
/// iteration late that it is done. To save that one, an iteration sends a second message with its
/// own norm if the last known one is within 100 times the tolerance.
///
/// This is the variant with biorthogonal vectors of van Gijzen and Sonneveld, "Algorithm 913: An
/// elegant IDR(s) variant that efficiently exploits biorthogonality properties", 2011.
///
/// Norms are sums of squares. One below about 1e-162 counts as 0, and one above 1e154 as infinite.
///
/// Create it, then connect it to the registry. It can solve any number of systems over its layout.
///
/// @tparam V Type of the vectors. Found from the layout, with values of type `double`.
template <class V>
  requires KrylovVector<V>
class Idr {
public:
  using vector_type = V;                       ///< Type of the vectors.
  using layout_type = typename V::layout_type; ///< Type of the layout.

  /// Checks the settings.
  ///
  /// @param settings The options.
  /// @param layout Size of the vectors.
  /// @throws core::FatalError if \f$s\f$ or the number of iterations is not positive.
  Idr(const IdrSettings& settings, const layout_type& layout)
      : settings_(checked(settings)), layout_(layout),
        solve_("IDR(s)", settings.max_iterations, layout),
        s_(static_cast<std::size_t>(settings.s)), sums_(2 * s_ + 4), matrix_(s_ * s_),
        projections_(s_), coefficients_(s_) {}

  /// Adds a function that is called with the statistics at the start and after each iteration.
  ///
  /// @param monitor The function, of which the solver keeps a copy. All ranks call it.
  /// @param schedule When to call it, such as `core::EverySteps(10)`. Leave it out for every
  ///   iteration.
  /// @return This solver, to add more.
  /// @throws core::FatalError if the function is an empty `std::function` or a null pointer.
  template <class F, core::Schedule<LinearSolveStatistics> S = core::Always>
    requires std::invocable<F&, const LinearSolveStatistics&>
  Idr& add_monitor(F monitor, S schedule = {}) {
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
    const auto create_basis = [this] {
      return layout_.template create_basis<typename V::value_type>(settings_.s);
    };
    storage_ = std::make_unique<Storage>(Storage{.shadows = create_basis(),
                                                 .directions = create_basis(),
                                                 .images = create_basis(),
                                                 .residual = create(),
                                                 .direction = create(),
                                                 .image = create(),
                                                 .correction = create()});
  }

  /// Solves \f$A x = b\f$ without a preconditioner. All ranks call it together.
  ///
  /// @param a The operator \f$A\f$.
  /// @param b The right-hand side.
  /// @param[in,out] x The initial guess, which becomes the solution. After a failure, it is the
  ///   last solution whose residual was computed, or the guess if that one is better.
  ///   `last_statistics()` has its residual.
  /// @param tolerance Largest norm of the residual \f$b - A x\f$ that counts as solved. It is
  ///   absolute, so multiply by the norm of `b` for a relative one. The same on all ranks.
  /// @param scale What each entry of the residual is multiplied by before its norm is taken, or
  ///   null. The method then works with the scaled residual. Use it if the equations have
  ///   different units.
  /// @return A success if the residual of `x` is within the tolerance. It is computed from `x`, not
  ///   only estimated. All ranks return the same error code.
  /// @throws core::FatalError if the tolerance is negative or NaN, or if the solver was not
  ///   connected to the registry.
  /// @pre `b` and `x` are different vectors with the layout of the solver, which `scale` has as
  ///   well, and it has no entry that is 0. `ansatz::core::MemoryRegistry::allocate` was called.
  template <LinearOperator<V> A>
  core::Result<void, LinearSolveError> solve(A&& a, const V& b, V& x, double tolerance,
                                             const V* scale = nullptr) {
    detail::NoPreconditioner none;
    return run(Problem<A, detail::NoPreconditioner>{a, none, b, scale}, x, tolerance);
  }

  /// Solves \f$A x = b\f$ with a preconditioner. All ranks call it together.
  ///
  /// @param a The operator \f$A\f$.
  /// @param p The preconditioner. `p.apply(r, z)` sets `z` to \f$P^{-1} r\f$.
  /// @param b The right-hand side.
  /// @param[in,out] x The initial guess, which becomes the solution, or after a failure the last
  ///   one whose residual was computed, if it is better than the guess.
  /// @param tolerance Largest norm of the residual \f$b - A x\f$ that counts as solved. The
  ///   preconditioner does not change this norm.
  /// @param scale What each entry of the residual is multiplied by before its norm is taken, or
  ///   null. The preconditioner gets vectors without this scale.
  /// @return A success if the residual of `x` is within the tolerance.
  /// @throws core::FatalError if the tolerance is negative or NaN, or if the solver was not
  ///   connected to the registry.
  /// @pre `b` and `x` are different vectors with the layout of the solver, which `scale` has as
  ///   well, and it has no entry that is 0. `ansatz::core::MemoryRegistry::allocate` was called.
  template <LinearOperator<V> A, LinearOperator<V> P>
  core::Result<void, LinearSolveError> solve(A&& a, P&& p, const V& b, V& x, double tolerance,
                                             const V* scale = nullptr) {
    return run(Problem<A, P>{a, p, b, scale}, x, tolerance);
  }

  /// What happened in the last solve, also if it failed.
  ///
  /// @return The statistics, valid as long as this object.
  [[nodiscard]] const LinearSolveStatistics& last_statistics() const noexcept {
    return solve_.statistics;
  }

private:
  using Evaluation = core::Result<void, core::EvaluationError>; ///< What operators return.
  using End = core::Result<detail::CycleEnd, LinearSolveError>; ///< How a cycle ended.
  /// Type of a basis.
  using Basis = decltype(std::declval<const layout_type&>()
                             .template create_basis<typename V::value_type>(1));

  /// What to solve.
  template <class A, class P> struct Problem {
    std::remove_reference_t<A>& a; ///< The operator.
    std::remove_reference_t<P>& p; ///< The preconditioner, or `detail::NoPreconditioner`.
    const V& b;                    ///< The right-hand side.
    const V* scale;                ///< What each entry of the residual is multiplied by, or null.
  };

  /// Vectors to work with.
  struct Storage {
    Basis shadows;    ///< Random vectors. In each round, the residual becomes orthogonal to them.
    Basis directions; ///< The last steps, up to their lengths. These are not scaled.
    /// The operator applied to each direction, and scaled. Vector `k` is orthogonal to the first
    /// `k` shadows.
    Basis images;
    V residual;   ///< The scaled residual, computed at the start of a cycle, then updated.
    V direction;  ///< Where the next step goes.
    V image;      ///< The operator applied to it, and scaled.
    V correction; ///< The sum of the steps. After a cycle, the new solution.
  };

  /// How large the residual was in a cycle.
  struct Progress {
    double tolerance; ///< What the residual should reach.
    double first;     ///< The norm at the start.
    double largest;   ///< The largest norm so far.
    double norm;      ///< The last known norm.
  };

  /// Precision of the vectors.
  static constexpr double epsilon = std::numeric_limits<typename V::value_type>::epsilon();
  /// Part of a number that can be a rounding error. The factor leaves room for sums of many.
  static constexpr double rounding = 10 * epsilon;

  /// Checks the settings before anything is created with them.
  ///
  /// @param settings The options.
  /// @return The same options.
  static IdrSettings checked(const IdrSettings& settings) {
    if (settings.s < 1) core::fatal("IDR(s) needs an s of at least 1");
    if (settings.max_iterations < 1) core::fatal("IDR(s) needs at least one iteration");
    return settings;
  }

  /// Solves the system.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @param x The initial guess, and the solution.
  /// @param tolerance Largest norm of the residual.
  /// @return Whether it was reached.
  template <class A, class P>
  core::Result<void, LinearSolveError> run(const Problem<A, P>& problem, V& x, double tolerance) {
    if (!storage_) core::fatal("IDR(s) has no memory: connect it to the registry before solve");
    const auto start = [&] {
      if (!settings_.start_from_zero) return residual(problem, x);
      x.zero();
      storage_->residual = problem.b;
      return norm_of_residual(problem, core::ok());
    };
    const auto cycle = [&](double norm) {
      create_shadows();
      return run_cycle(problem, norm, tolerance);
    };
    const auto finish = [&] {
      storage_->correction += x;
      return residual(problem, storage_->correction);
    };
    return solve_.run(x, storage_->correction, tolerance, start, cycle, finish);
  }

  /// Sets the random vectors at the start of a cycle.
  ///
  /// They are different ones in each cycle, as the residual that a cycle leaves is orthogonal to
  /// its own. All of them together take less time than the vector operations of one iteration, and
  /// nothing has to be done after a change of the size.
  void create_shadows() {
    V& work = storage_->direction;
    const std::uint64_t first = static_cast<std::uint64_t>(solve_.statistics.restarts) * s_;
    for (std::size_t j = 0; j < s_; ++j) {
      work.set_random(detail::random_seed(settings_.seed, first + j));
      storage_->shadows.set(static_cast<int>(j), 1, work);
    }
  }

  /// Iterates until the residual should be within the tolerance.
  ///
  /// The iterations form rounds of \f$s + 1\f$. The first \f$s\f$ of a round make the residual
  /// orthogonal to one more random vector each. The last one makes it smaller, which leads to the
  /// next of a sequence of spaces that lose \f$s\f$ dimensions in each round.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @param norm Norm of the residual, which is in `storage_->residual`.
  /// @param tolerance Largest norm of the residual.
  /// @return How it ended, with the sum of all steps in `storage_->correction`.
  template <class A, class P>
  End run_cycle(const Problem<A, P>& problem, double norm, double tolerance) {
    auto& [shadows, directions, images, r, v, w, correction] = *storage_;
    correction.zero();
    Progress progress{.tolerance = tolerance, .first = norm, .largest = norm, .norm = norm};
    double omega = 1;
    bool is_norm_known = true; // or it comes with the next message
    const std::span products = std::span(sums_).first(s_);
    const std::span residual_products = std::span(sums_).subspan(s_, s_);
    double& image_squares = sums_[2 * s_];
    double& image_residual = sums_[2 * s_ + 1];
    double& residual_squares = sums_[2 * s_ + 2];
    double& failures = sums_[2 * s_ + 3];

    for (std::size_t i = 0;; ++i) {
      const std::size_t k = i % (s_ + 1);
      const bool is_last_of_round = k == s_;
      // The first round has no vectors of the one before.
      const std::size_t oldest = is_last_of_round || i < s_ ? s_ : k;
      Evaluation evaluated = set_direction(problem, is_last_of_round ? 1 : omega, oldest);
      // Also after a failure, as the other ranks do not know of it yet.
      evaluated = std::move(evaluated).and_also([&] { return apply(problem, v, w); });
      if (problem.scale != nullptr) w.set_product(*problem.scale, w);

      std::ranges::fill(sums_, 0.0);
      shadows.local_multi_dot(w, products);
      // Later in the round, these are known. New ones also keep rounding errors from adding up.
      if (i == 0 || is_last_of_round) shadows.local_multi_dot(r, residual_products);
      if (is_last_of_round) {
        image_squares = local_squares(w);
        image_residual = w.local_dot(r).numbers[0];
      }
      if (!is_norm_known) residual_squares = local_squares(r);
      failures = evaluated ? 0 : 1;
      solve_.sum_over_ranks(sums_);

      if (!is_norm_known) {
        if (auto end = finish_step(progress, residual_squares)) {
          evaluated.ignore(); // this step is not needed
          return *std::move(end);
        }
      }
      if (failures > 0) return solve_.failed(std::move(evaluated));
      if (!std::ranges::all_of(sums_, [](double sum) { return std::isfinite(sum); })) {
        return solve_.not_finite();
      }

      if (is_last_of_round) {
        if (image_squares == 0) return singular();
        omega = length_of_step(image_squares, image_residual, progress.norm);
        take_step(omega);
        for (std::size_t j = 0; j < s_; ++j) {
          projections_[j] = residual_products[j] - omega * products[j];
        }
      } else {
        if (i == 0) std::ranges::copy(residual_products, projections_.begin());
        if (!make_biorthogonal(k, products)) return singular();
        const double beta = projections_[k] / products[k];
        take_step(beta);
        for (std::size_t j = k + 1; j < s_; ++j) projections_[j] -= beta * products[j];
      }

      const bool is_last = solve_.statistics.step + 1 == settings_.max_iterations;
      is_norm_known = is_last || progress.norm <= 100 * target(progress);
      if (is_norm_known) {
        double squares = local_squares(r);
        solve_.sum_over_ranks(std::span(&squares, 1));
        if (auto end = finish_step(progress, squares)) return *std::move(end);
        if (is_last) return detail::CycleEnd{.obstacle = {}, .is_cut_short = true};
      }
    }
  }

  /// The end of a cycle that found that the operator maps a direction to 0, or to a combination of
  /// other vectors.
  ///
  /// @return The end.
  static detail::CycleEnd singular() {
    return {.obstacle = "cannot continue, as the operator seems to be singular, or the tolerance "
                        "is too small for the precision of the vectors"};
  }

  /// What the norm of the residual has to reach. Rounding errors are about as large as those of the
  /// largest residual, so less than that means nothing.
  ///
  /// @param progress The norms so far.
  /// @return The tolerance, or a larger number.
  static double target(const Progress& progress) {
    return std::max(progress.tolerance, epsilon * progress.largest);
  }

  /// Counts an iteration, and decides whether another one makes sense.
  ///
  /// @param progress The norms so far, to which this one is added.
  /// @param squares The square of the norm of the residual after the iteration.
  /// @return How the cycle ended, or nothing if it goes on.
  std::optional<End> finish_step(Progress& progress, double squares) {
    if (!std::isfinite(squares)) return solve_.not_finite();
    progress.norm = std::sqrt(squares);
    progress.largest = std::max(progress.largest, progress.norm);
    solve_.finish_step(progress.norm);
    if (progress.norm <= target(progress)) return detail::CycleEnd{};
    if (epsilon * progress.largest >= progress.first) {
      return detail::CycleEnd{
          .obstacle = "cannot continue, as the residual grew until its rounding errors were as "
                      "large as the first one, so the operator may be singular or nearly "
                      "skew-symmetric"};
    }
    return std::nullopt;
  }

  /// Sets `storage_->direction` to the vector that the operator is applied to.
  ///
  /// It is the preconditioned residual. If there are vectors of the round before, they are used to
  /// make the residual orthogonal to all random vectors first.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @param omega What the preconditioned residual is multiplied by.
  /// @param k The first of the older vectors to use, or \f$s\f$ to use none.
  /// @return Whether the preconditioner succeeded on this rank.
  template <class A, class P>
  Evaluation set_direction(const Problem<A, P>& problem, double omega, std::size_t k) {
    auto& [shadows, directions, images, r, v, w, correction] = *storage_;
    w = r;
    if (k < s_) {
      // Only the numbers of the matrix on and below its diagonal are not 0.
      // TODO(blas): trsv.
      std::ranges::fill(coefficients_, 0.0);
      for (std::size_t i = k; i < s_; ++i) {
        double sum = projections_[i];
        for (std::size_t j = k; j < i; ++j) sum += entry(i, j) * coefficients_[j];
        coefficients_[i] = -sum / entry(i, i);
      }
      w.add_scaled_basis(coefficients_, images);
    }
    if (problem.scale != nullptr) w.set_quotient(w, *problem.scale);
    Evaluation evaluated = precondition(problem);
    v *= number(omega);
    if (k < s_) {
      for (double& coefficient : coefficients_) coefficient = -coefficient;
      v.add_scaled_basis(coefficients_, directions);
    }
    return evaluated;
  }

  /// Applies the preconditioner to `storage_->image`. Without one, this is a copy.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @return Whether it succeeded on this rank, with the result in `storage_->direction`.
  template <class A, class P> Evaluation precondition(const Problem<A, P>& problem) {
    if constexpr (detail::is_preconditioner<P>) {
      ++solve_.statistics.preconditioner_applications;
      return problem.p.apply(std::as_const(storage_->image), storage_->direction);
    } else {
      storage_->direction = storage_->image;
      return core::ok();
    }
  }

  /// Makes the new image orthogonal to the first `k` random vectors, changes the direction in the
  /// same way, and stores both as number `k`.
  ///
  /// @param k Place in the round.
  /// @param products Those of the random vectors with the image, before and after.
  /// @return Whether more than rounding errors is left of product `k`.
  bool make_biorthogonal(std::size_t k, std::span<double> products) {
    auto& [shadows, directions, images, r, v, w, correction] = *storage_;
    double largest = std::abs(products[k]);
    for (std::size_t i = 0; i < k; ++i) {
      const double alpha = products[i] / entry(i, i);
      coefficients_[i] = -alpha;
      for (std::size_t j = i + 1; j < s_; ++j) products[j] -= alpha * entry(j, i);
      largest = std::max(largest, std::abs(alpha * entry(k, i)));
    }
    if (!(std::abs(products[k]) > rounding * largest)) return false;

    const auto coefficients = std::span<const double>(coefficients_).first(k);
    v.add_scaled_basis(coefficients, directions);
    w.add_scaled_basis(coefficients, images);
    directions.set(static_cast<int>(k), 1, v);
    images.set(static_cast<int>(k), 1, w);
    for (std::size_t j = k; j < s_; ++j) entry(j, k) = products[j];
    return true;
  }

  /// Computes how far to go in the direction of the residual.
  ///
  /// The length with the smallest residual can be close to 0. The next spaces would then hardly
  /// differ, and the method would lose its accuracy. So a longer step is taken if the angle between
  /// residual and image is large, as Sleijpen and van der Vorst propose in "Maintaining convergence
  /// properties of BiCGstab methods in finite precision arithmetic", 1995.
  ///
  /// @param image_squares Square of the norm of the image. Not 0.
  /// @param image_residual Product of the image and the residual.
  /// @param norm Norm of the residual.
  /// @return The length. Not 0.
  static double length_of_step(double image_squares, double image_residual, double norm) {
    constexpr double smallest_cosine = 0.7;
    const double best = std::abs(image_residual) / image_squares;
    return std::copysign(std::max(best, smallest_cosine * norm / std::sqrt(image_squares)),
                         image_residual);
  }

  /// Goes in the direction, and updates the residual.
  ///
  /// @param length How far.
  void take_step(double length) {
    storage_->correction += number(length) * storage_->direction;
    storage_->residual -= number(length) * storage_->image;
  }

  /// One of the products of a random vector and an image. It is 0 if `i < j`.
  ///
  /// @param i Place of the random vector.
  /// @param j Place of the image.
  /// @return The number.
  double& entry(std::size_t i, std::size_t j) { return matrix_[i * s_ + j]; }

  /// Applies the operator.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @param x The vector to apply it to.
  /// @param[out] y The result.
  /// @return Whether it succeeded on this rank.
  template <class A, class P>
  Evaluation apply(const Problem<A, P>& problem, const V& x, V& y) {
    ++solve_.statistics.operator_applications;
    return problem.a.apply(x, y);
  }

  /// Computes the scaled residual \f$b - A x\f$, in `storage_->residual`.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @param x The solution.
  /// @return The norm.
  template <class A, class P>
  core::Result<double, LinearSolveError> residual(const Problem<A, P>& problem, const V& x) {
    V& r = storage_->residual;
    Evaluation evaluated = apply(problem, x, r);
    r = problem.b - r;
    return norm_of_residual(problem, std::move(evaluated));
  }

  /// Multiplies the residual by the scale, and computes its norm.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @param evaluated Whether this rank could compute the residual.
  /// @return The norm, or why there is none.
  template <class A, class P>
  core::Result<double, LinearSolveError> norm_of_residual(const Problem<A, P>& problem,
                                                          Evaluation evaluated) {
    V& r = storage_->residual;
    if (problem.scale != nullptr) r.set_product(*problem.scale, r);
    return solve_.norm_of_residual(local_squares(r), std::move(evaluated));
  }

  /// The part of this rank in the square of a norm.
  ///
  /// @param x The vector.
  /// @return The sum of the squares.
  static double local_squares(const V& x) { return x.local_norm().numbers[0]; }

  /// Converts a factor to the precision of the vectors.
  ///
  /// @param factor The factor.
  /// @return The same number, rounded.
  static typename V::value_type number(double factor) {
    return static_cast<typename V::value_type>(factor);
  }

  IdrSettings settings_;             ///< The options.
  layout_type layout_;               ///< Size of the vectors.
  detail::IterativeSolve<V> solve_;  ///< Decides when a solve ends.
  std::size_t s_;                    ///< The same as in the settings.
  std::vector<double> sums_;         ///< What one message carries.
  std::vector<double> matrix_;       ///< Products of the random vectors and the images, by rows.
  std::vector<double> projections_;  ///< Products of the random vectors and the residual.
  std::vector<double> coefficients_; ///< Factors of the older vectors.
  std::unique_ptr<Storage> storage_; ///< The vectors. Null until it is connected.
};

/// Finds the type of the vectors from the layout. Their numbers are of type `double`.
template <class L>
Idr(const IdrSettings&, const L&) -> Idr<std::remove_cvref_t<
    decltype(std::declval<const L&>().template create_vector<double>(core::Lifetime::scratch))>>;

} // namespace ansatz::linalg
