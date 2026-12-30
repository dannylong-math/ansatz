/// @file
/// GMRES, for linear systems of which only the action on a vector is known.
///
/// ```cpp
/// linalg::Gmres solver({.restart = 20}, layout);
/// registry.connect(solver); // the solver creates its vectors
/// registry.allocate();
///
/// auto result = solver.solve(a, b, x, 1e-8 * b.norm());                // a x = b
/// result = solver.solve(a, preconditioner, b, x, 1e-8 * b.norm());
/// ```
#pragma once

#include <ansatz/core/agree_on_failure.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/monitors.hpp>
#include <ansatz/core/ranks_in_step.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/basis.hpp>
#include <ansatz/linalg/hessenberg.hpp>
#include <ansatz/linalg/linear_solver.hpp>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ansatz::linalg {

/// How `Gmres` makes a new vector orthogonal to those in its basis.
///
/// Both forms use the classical Gram-Schmidt method, and apply it twice to each vector. Once is
/// not enough, as the rounding errors would grow from one iteration to the next.
enum class Orthogonalization : std::uint8_t {
  /// Twice in a row. Each iteration sends two messages.
  repeated,
  /// The second time together with the first time for the next vector. Each iteration sends one
  /// message, and each cycle one more at its end. This saves time on many ranks. It needs one more
  /// vector, and a little more work for each iteration.
  delayed,
};

/// The options of `Gmres`.
struct GmresSettings {
  /// Most iterations before the method starts again from what it has reached. The memory grows with
  /// it, as one vector is stored for each, and so does the work for one iteration. The solver gives
  /// up with `LinearSolveError::stagnation` if this many reduce the residual by less than 0.1
  /// percent. So a small number also ends solves that would reach the tolerance very slowly.
  int restart = 30;
  int max_iterations = 1000; ///< Most iterations in one solve, over all restarts.
  /// Whether `x` is set to 0 first. Otherwise it is the initial guess, whose residual takes one
  /// more application of the operator.
  bool start_from_zero = false;
  /// Whether the preconditioner may change from one iteration to the next, as it does if it is an
  /// iterative method itself. It takes one more vector for each iteration before a restart, but the
  /// preconditioner is applied once less in each cycle.
  bool flexible = true;
  /// How new vectors for the basis are made, which decides how many messages are sent.
  Orthogonalization orthogonalization = Orthogonalization::repeated;
};

/// Solves \f$A x = b\f$ with the generalized minimal residual method (GMRES).
///
/// The matrix can be any, also one that is not symmetric. Only its action on a vector is needed. In
/// each iteration, the method finds the solution with the smallest residual \f$\|b - A x\|\f$ among
/// all combinations of the vectors that it has so far.
///
/// A *preconditioner* \f$P^{-1}\f$ is an operator that roughly solves \f$P z = r\f$ for a \f$P\f$
/// close to \f$A\f$. It is applied from the right, so the residual stays that of the system itself.
/// By default, it can be a different one in each iteration, for example another iterative method.
/// This form is called *flexible* GMRES. Set `GmresSettings::flexible` to `false` to save memory if
/// the preconditioner is always the same linear operator.
///
/// Apart from those of the operator and the preconditioner, each iteration sends two messages,
/// whatever the number of vectors, or only one with `Orthogonalization::delayed`.
///
/// Norms are sums of squares. One below about 1e-162 counts as 0, and one above 1e154 as infinite.
///
/// Create it, then connect it to the registry. It can solve any number of systems over its layout.
///
/// @tparam V Type of the vectors. Found from the layout, with values of type `double`.
/// @tparam T Type of the numbers in the basis. With `float` for vectors of `double`, the basis
///   takes half of the memory. Up to a condition number of about 1e5, the solution is as accurate,
///   but may need more iterations. Beyond it, a solve can end with `LinearSolveError::breakdown`.
///   With a preconditioner, units of the unknowns that differ by 1e38 or more do not fit into it.
template <class V, core::RealNumber T = typename V::value_type>
  requires KrylovVector<V, T>
class Gmres {
public:
  using vector_type = V;                       ///< Type of the vectors.
  using layout_type = typename V::layout_type; ///< Type of the layout.

  /// Checks the settings.
  ///
  /// @param settings The options.
  /// @param layout Size of the vectors.
  /// @throws core::FatalError if a number of iterations is not positive.
  Gmres(const GmresSettings& settings, const layout_type& layout)
      : settings_(checked(settings)), layout_(layout), least_squares_(settings.restart),
        numbers_(2 * static_cast<std::size_t>(settings.restart) + 4),
        columns_(static_cast<std::size_t>(settings.restart) *
                 (static_cast<std::size_t>(settings.restart) + 1)) {}

  /// Adds a function that is called with the statistics at the start and after each iteration.
  ///
  /// ```cpp
  /// solver.add_monitor([](const linalg::LinearSolveStatistics& statistics) {
  ///   std::printf("%d: %g\n", statistics.step, statistics.residual_norm);
  /// }, core::EverySteps(10));
  /// ```
  ///
  /// @param monitor The function, of which the solver keeps a copy. All ranks call it.
  /// @param schedule When to call it. Leave it out for every iteration.
  /// @return This solver, to add more.
  /// @throws core::FatalError if the function is an empty `std::function` or a null pointer.
  template <class F, core::Schedule<LinearSolveStatistics> S = core::Always>
    requires std::invocable<F&, const LinearSolveStatistics&>
  Gmres& add_monitor(F monitor, S schedule = {}) {
    monitors_.add(std::move(monitor), std::move(schedule));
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
    storage_ = std::make_unique<Storage>(
        Storage{.basis = layout_.template create_basis<T>(settings_.restart + 1),
                .directions = create_directions(),
                .w = create(),
                .input = create(),
                .correction = create(),
                .product = nullptr});
    if (settings_.orthogonalization == Orthogonalization::delayed) {
      storage_->product = std::make_unique<V>(create());
    }
  }

  /// Solves \f$A x = b\f$ without a preconditioner. All ranks call it together.
  ///
  /// @param a The operator \f$A\f$.
  /// @param b The right-hand side.
  /// @param[in,out] x The initial guess, which becomes the solution. After a failure, it is the
  ///   best one that was found, with the residual in `last_statistics()`. It is never worse than
  ///   the guess.
  /// @param tolerance Largest norm of the residual \f$b - A x\f$ that counts as solved. It is
  ///   absolute, so multiply by the norm of `b` for a relative one. The same on all ranks.
  /// @param scale What each entry of the residual is multiplied by before its norm is taken, or
  ///   null. The method then minimizes and tests this scaled norm. Use it if the equations have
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
  /// @param[in,out] x The initial guess, which becomes the solution, or after a failure the best
  ///   one that was found.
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
    return statistics_;
  }

private:
  using Evaluation = core::Result<void, core::EvaluationError>; ///< What operators return.
  /// Type of the basis.
  using Basis = decltype(std::declval<const layout_type&>().template create_basis<T>(1));

  /// What to solve.
  template <class A, class P> struct Problem {
    std::remove_reference_t<A>& a; ///< The operator.
    std::remove_reference_t<P>& p; ///< The preconditioner, or `detail::NoPreconditioner`.
    const V& b;                    ///< The right-hand side.
    const V* scale;                ///< What each entry of the residual is multiplied by, or null.
  };

  /// Vectors to work with.
  struct Storage {
    Basis basis; ///< Orthogonal vectors of length 1, in the scale of the residual.
    /// What the preconditioner made of each, if it may change. These are not scaled.
    std::unique_ptr<Basis> directions;
    V w;          ///< The residual at the start of a cycle, then the next vector for the basis.
    V input;      ///< What the preconditioner is applied to.
    V correction; ///< What the operator is applied to. After a cycle, the new solution.
    std::unique_ptr<V> product; ///< What the operator returns, if `w` is still needed.
  };

  /// How far the iterations up to a restart are.
  enum class CycleState : std::uint8_t {
    running,   ///< The next iteration can start.
    done,      ///< The method expects to be done, or needs a restart.
    breakdown, ///< The operator gives nothing new, and maps a combination of the basis to 0.
  };

  /// Part of a number that can be a rounding error. The factor leaves room for sums of many.
  static constexpr double rounding =
      100 * std::max<double>(std::numeric_limits<T>::epsilon(),
                             std::numeric_limits<typename V::value_type>::epsilon());

  /// Creates the vectors that only a changing preconditioner needs.
  ///
  /// @return The vectors, or null.
  [[nodiscard]] std::unique_ptr<Basis> create_directions() const {
    if (!settings_.flexible) return nullptr;
    return std::make_unique<Basis>(layout_.template create_basis<T>(settings_.restart));
  }

  /// Checks the settings before anything is created with them.
  ///
  /// @param settings The options.
  /// @return The same options.
  static GmresSettings checked(const GmresSettings& settings) {
    if (settings.restart < 1 || settings.max_iterations < 1) {
      core::fatal("GMRES needs at least one iteration, also before a restart");
    }
    return settings;
  }

  /// Solves the system with or without a preconditioner.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @param x The initial guess, and the solution.
  /// @param tolerance Largest norm of the residual.
  /// @return Whether it was reached.
  template <class A, class P>
  core::Result<void, LinearSolveError> run(const Problem<A, P>& problem, V& x, double tolerance) {
    if (!storage_) core::fatal("GMRES has no memory: connect it to the registry before solve");
    if (!(tolerance >= 0)) core::fatal("the tolerance of GMRES has to be 0 or positive");
    statistics_ = {};
    if (settings_.start_from_zero) x.zero();
    auto first = settings_.start_from_zero ? residual_of_zero(problem) : residual(problem, x);
    if (!first) return std::move(first).error();
    double norm = first.value();
    statistics_.initial_residual_norm = norm;
    statistics_.residual_norm = norm;
    monitors_.notify(statistics_);

    while (norm > tolerance) {
      // In each cycle, the residual of x is in storage_->w at the start.
      const auto cycle = settings_.orthogonalization == Orthogonalization::delayed
                             ? run_delayed_cycle(problem, norm, tolerance)
                             : run_cycle(problem, norm, tolerance);
      statistics_.residual_norm = norm; // that of x, which has not changed yet
      if (!cycle) return core::Failure(cycle.error());
      V& next = storage_->correction;
      Evaluation corrected = compute_correction(problem);
      next += x;
      const auto next_norm = residual(problem, next, std::move(corrected));
      if (!next_norm) return core::Failure(next_norm.error());

      // Less than this in a whole cycle would take forever. It may also be only rounding.
      constexpr double least_progress = 1e-3;
      const bool has_progress = next_norm.value() < (1 - least_progress) * norm;
      if (next_norm.value() < norm) {
        x = next;
        norm = next_norm.value();
        statistics_.residual_norm = norm;
      }
      if (norm <= tolerance) break;
      const bool is_out_of_iterations = statistics_.step == settings_.max_iterations;
      if (!has_progress && cycle.value() == CycleState::breakdown) {
        return failure(LinearSolveError::breakdown,
                       "cannot continue, as the operator seems to be singular, or too close to it "
                       "for the precision of the basis", tolerance);
      }
      if (!has_progress && !(is_out_of_iterations && is_cut_short_)) {
        return failure(LinearSolveError::stagnation, "makes no progress", tolerance);
      }
      if (is_out_of_iterations) {
        return failure(LinearSolveError::max_iterations, "used all iterations", tolerance);
      }
      ++statistics_.restarts;
    }
    return core::ok();
  }

  /// Iterates until the tolerance is reached or the basis is full.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @param norm Norm of the residual, which is in `storage_->w`.
  /// @param tolerance Largest norm of the residual.
  /// @return How it ended.
  template <class A, class P>
  core::Result<CycleState, LinearSolveError> run_cycle(const Problem<A, P>& problem, double norm,
                                                     double tolerance) {
    V& w = storage_->w;
    Basis& basis = storage_->basis;
    basis.set(0, 1 / norm, w);
    least_squares_.start(norm);
    const int remaining = settings_.max_iterations - statistics_.step;
    is_cut_short_ = remaining < settings_.restart;
    const auto columns = static_cast<std::size_t>(std::min(settings_.restart, remaining));
    for (std::size_t k = 0; k < columns; ++k) {
      Evaluation evaluated = apply(problem, k, std::as_const(basis)[static_cast<int>(k)], w);
      const auto length = orthogonalize(k + 1, std::move(evaluated));
      if (!length) return core::Failure(length.error());
      const CycleState state = finish_step(k, tolerance);
      if (state != CycleState::running) return state;
      basis.set(static_cast<int>(k) + 1, 1 / length.value(), w);
    }
    return CycleState::done;
  }

  /// Does the same as `run_cycle` with one message for each iteration.
  ///
  /// The operator is applied to a vector that was made orthogonal once, the candidate. The message
  /// with the products of the result also carries those for the second time of the candidate. The
  /// operator is linear, so what the second time changes can be corrected in its result as well.
  ///
  /// This is the method DCGS2 of Bielich, Langou, Thomas, Swirydowicz, Yamazaki and Boman,
  /// "Low-synch Gram-Schmidt with delayed reorthogonalization for Krylov solvers", 2022.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @param norm Norm of the residual, which is in `storage_->w`.
  /// @param tolerance Largest norm of the residual.
  /// @return How it ended.
  template <class A, class P>
  core::Result<CycleState, LinearSolveError>
  run_delayed_cycle(const Problem<A, P>& problem, double norm, double tolerance) {
    V& w = storage_->w; // the candidate, with a length of about 1
    V& product = *storage_->product;
    Basis& basis = storage_->basis;
    w.scale(static_cast<typename V::value_type>(1 / norm));
    least_squares_.start(norm);
    const int remaining = settings_.max_iterations - statistics_.step;
    is_cut_short_ = remaining < settings_.restart;
    const auto columns = static_cast<std::size_t>(std::min(settings_.restart, remaining));
    bool is_step_open = false; // whether the last column still lacks what the second time finds
    double product_length = 0; // of the operator applied to the last vector

    for (std::size_t k = 0; k < columns; ++k) {
      // Products of the first k vectors with w and with the result, then those of these two.
      Evaluation evaluated = apply(problem, k, std::as_const(w), product);
      const std::span shares = std::span(numbers_).first(k);
      basis.local_multi_dot(w, shares);
      basis.local_multi_dot(product, std::span(numbers_).subspan(k, k));
      numbers_[2 * k] = w.local_dot(product).numbers[0];
      numbers_[2 * k + 1] = w.local_norm().numbers[0];
      numbers_[2 * k + 2] = product.local_norm().numbers[0];
      if (sum_over_ranks(2 * k + 3, evaluated ? 0 : 1) > 0) return failed(std::move(evaluated));
      const double product_squares = numbers_[2 * k + 2];
      if (!std::isfinite(product_squares + numbers_[2 * k + 1])) return not_finite();

      // The second time for the candidate, which becomes vector k.
      const double length = remaining_length(shares, numbers_[2 * k + 1]);
      if (is_step_open) {
        close_step(k - 1, shares, length, product_length);
        const CycleState state = finish_step(k - 1, tolerance);
        if (state != CycleState::running) return state;
      }
      const std::span products = std::span(numbers_).subspan(k, k + 1);
      for (std::size_t j = 0; j < k; ++j) products[k] -= shares[j] * products[j];
      products[k] /= length;
      const std::span next = column(k);
      for (std::size_t i = 0; i <= k; ++i) {
        double sum = products[i];
        for (std::size_t j = i == 0 ? 0 : i - 1; j < k; ++j) sum -= column(j)[i] * shares[j];
        next[i] = sum / length;
      }
      for (double& share : shares) share = -share;
      w.add_scaled_basis(shares, basis);
      basis.set(static_cast<int>(k), 1 / length, w);
      if (detail::is_preconditioner<P> && settings_.flexible) {
        V& direction = storage_->correction;
        direction.add_scaled_basis(shares, *storage_->directions);
        storage_->directions->set(static_cast<int>(k), 1 / length, direction);
      }

      // The first time for the result, which becomes the next candidate. Its length follows from
      // Pythagoras. If little is left, that is too inexact, but any similar number will do.
      double rest = product_squares;
      for (double& number : products) {
        rest -= number * number;
        number = -number;
      }
      product.add_scaled_basis(products, basis);
      const bool is_little = rest <= rounding * product_squares;
      const double candidate_length = std::sqrt(is_little ? rounding * product_squares : rest);
      next[k + 1] = candidate_length / length;
      product_length = std::sqrt(product_squares) / length;
      w = static_cast<typename V::value_type>(
              candidate_length > 0 ? 1 / candidate_length : 0.0) * product;
      is_step_open = true;

      // At what seems to be the end, the second time does not wait for another result.
      const bool is_last = k + 1 == columns || is_little ||
                           least_squares_.residual_norm_with(next) <= tolerance;
      if (!is_last) continue;
      const std::span last_shares = std::span(numbers_).first(k + 1);
      basis.local_multi_dot(w, last_shares);
      const double squares = sum_over_ranks(k + 1, w.local_norm().numbers[0]);
      close_step(k, last_shares, remaining_length(last_shares, squares), product_length);
      is_step_open = false;
      const CycleState state = finish_step(k, tolerance);
      if (state != CycleState::running) return state;
    }
    return CycleState::done;
  }

  /// The length of a vector without its shares in the basis.
  ///
  /// @param shares Its products with the vectors of the basis.
  /// @param squares The square of its length.
  /// @return The length that is left, by Pythagoras.
  static double remaining_length(std::span<const double> shares, double squares) {
    for (const double share : shares) squares -= share * share;
    return std::sqrt(std::max(squares, 0.0));
  }

  /// Adds to a column what the second time found.
  ///
  /// @param k The number of the column. Its last number is what the candidate was divided by.
  /// @param shares The products of the candidate with the vectors of the basis.
  /// @param length What is left of the candidate.
  /// @param product_length Length of what the operator returned for this column.
  void close_step(std::size_t k, std::span<const double> shares, double length,
                  double product_length) {
    const std::span numbers = column(k);
    const double factor = numbers[k + 1];
    for (std::size_t j = 0; j <= k; ++j) numbers[j] += factor * shares[j];
    const double rest = factor * length;
    numbers[k + 1] = rest <= rounding * product_length ? 0 : rest;
  }

  /// Uses a column that is complete.
  ///
  /// @param k The number of the column.
  /// @param tolerance Largest norm of the residual.
  /// @return Whether to go on.
  CycleState finish_step(std::size_t k, double tolerance) {
    const bool is_useful = least_squares_.add_column(column(k), rounding);
    ++statistics_.step;
    statistics_.residual_norm = least_squares_.residual_norm();
    monitors_.notify(statistics_);
    if (!is_useful) return CycleState::breakdown;
    // Without a new vector, the method expects to have the exact solution.
    const bool is_done = column(k)[k + 1] == 0 || statistics_.residual_norm <= tolerance;
    return is_done ? CycleState::done : CycleState::running;
  }

  /// What the operator made of a vector of the basis, as a combination of these vectors.
  ///
  /// @param k The number of the vector.
  /// @return The factors of the first `k + 2` vectors.
  std::span<double> column(std::size_t k) {
    const std::size_t rows = static_cast<std::size_t>(settings_.restart) + 1;
    return std::span(columns_).subspan(k * rows, k + 2);
  }

  /// Computes \f$S A P^{-1} S^{-1} v\f$, where \f$S\f$ stands for the scale.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @param k The number of the direction to store, if the preconditioner may change.
  /// @param v The vector, which may have the precision of the basis.
  /// @param[out] w The result.
  /// @return Whether the operator and the preconditioner succeeded on this rank.
  template <class A, class P>
  Evaluation apply(const Problem<A, P>& problem, std::size_t k, const auto& v, V& w) {
    V& direction = storage_->correction;
    const V& input = *without_scale(&v, problem.scale);
    const auto apply_operator = [&](const V& to) {
      ++statistics_.operator_applications;
      Evaluation evaluated = problem.a.apply(to, w);
      if (problem.scale != nullptr) w.set_product(*problem.scale, w);
      return evaluated;
    };
    if constexpr (detail::is_preconditioner<P>) {
      ++statistics_.preconditioner_applications;
      Evaluation evaluated = problem.p.apply(input, direction);
      if (settings_.flexible) storage_->directions->set(static_cast<int>(k), 1, direction);
      return std::move(evaluated).and_also([&] { return apply_operator(direction); });
    } else {
      return apply_operator(input);
    }
  }

  /// Computes \f$S^{-1} v\f$, where \f$S\f$ stands for the scale.
  ///
  /// @param v A vector, which may have the precision of the basis.
  /// @param scale The scale, or null.
  /// @return The result, in `storage_->input` if it differs from `v`.
  const V* without_scale(const auto* v, const V* scale) {
    if constexpr (std::same_as<decltype(v), const V*>) {
      if (scale == nullptr) return v;
    }
    V& input = storage_->input;
    input.copy(*v);
    if (scale != nullptr) input.set_quotient(input, *scale);
    return &input;
  }

  /// Subtracts from `storage_->w` what it has in common with the first vectors of the basis.
  ///
  /// It does so twice, as rounding errors of the first time would add up over the iterations. This
  /// is the classical Gram-Schmidt method, with one message each time.
  ///
  /// @param count How many vectors there are.
  /// @param evaluated Whether this rank could compute `storage_->w`.
  /// @return The norm of what is left, or 0 if that is only a rounding error. It is also the last
  ///   number of the column, after the products with each vector.
  core::Result<double, LinearSolveError> orthogonalize(std::size_t count, Evaluation evaluated) {
    V& w = storage_->w;
    const Basis& basis = storage_->basis;
    const std::span products = std::span(numbers_).first(count);
    const std::span column = this->column(count - 1);

    basis.local_multi_dot(w, products);
    if (sum_over_ranks(count, evaluated ? 0 : 1) > 0) return failed(std::move(evaluated));
    double squares = 0; // of the length of w before
    for (std::size_t j = 0; j < count; ++j) {
      column[j] = products[j];
      squares += products[j] * products[j];
      products[j] = -products[j];
    }
    w.add_scaled_basis(products, basis);

    basis.local_multi_dot(w, products);
    double rest = sum_over_ranks(count, w.local_norm().numbers[0]);
    squares += rest;
    if (!std::isfinite(squares)) return not_finite();
    for (std::size_t j = 0; j < count; ++j) {
      column[j] += products[j];
      rest -= products[j] * products[j]; // by Pythagoras, as w is about to lose this part
      products[j] = -products[j];
    }
    w.add_scaled_basis(products, basis);

    const double length = std::sqrt(std::max(rest, 0.0));
    column[count] = length <= rounding * std::sqrt(squares) ? 0 : length;
    return double{column[count]};
  }

  /// Computes what the last cycle adds to the solution, in `storage_->correction`.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @return Whether it succeeded on this rank.
  template <class A, class P> Evaluation compute_correction(const Problem<A, P>& problem) {
    const std::span factors = std::span(numbers_).first(least_squares_.size());
    least_squares_.solve(factors);
    V& correction = storage_->correction;
    correction.zero();
    if constexpr (detail::is_preconditioner<P>) {
      if (settings_.flexible) {
        correction.add_scaled_basis(factors, std::as_const(*storage_->directions));
        return core::ok();
      }
      V& input = storage_->input;
      input.zero();
      input.add_scaled_basis(factors, std::as_const(storage_->basis));
      if (problem.scale != nullptr) input.set_quotient(input, *problem.scale);
      ++statistics_.preconditioner_applications;
      return problem.p.apply(std::as_const(input), correction);
    } else {
      correction.add_scaled_basis(factors, std::as_const(storage_->basis));
      if (problem.scale != nullptr) correction.set_quotient(correction, *problem.scale);
      return core::ok();
    }
  }

  /// Computes the scaled residual \f$S (b - A x)\f$, in `storage_->w`.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @param x The solution.
  /// @param before Whether this rank could compute `x`.
  /// @return The norm of the scaled residual.
  template <class A, class P>
  core::Result<double, LinearSolveError> residual(const Problem<A, P>& problem, const V& x,
                                                  Evaluation before = core::ok()) {
    ++statistics_.operator_applications;
    V& w = storage_->w;
    Evaluation evaluated = std::move(before).and_also([&] { return problem.a.apply(x, w); });
    w = problem.b - w;
    if (problem.scale != nullptr) w.set_product(*problem.scale, w);
    return norm_of_residual(std::move(evaluated));
  }

  /// Computes the scaled residual for \f$x = 0\f$, in `storage_->w`.
  ///
  /// @param problem The operator, the preconditioner, the right-hand side and the scale.
  /// @return The norm of the scaled residual.
  template <class A, class P>
  core::Result<double, LinearSolveError> residual_of_zero(const Problem<A, P>& problem) {
    V& w = storage_->w;
    w = problem.b;
    if (problem.scale != nullptr) w.set_product(*problem.scale, w);
    return norm_of_residual(core::ok());
  }

  /// Computes the norm of `storage_->w`.
  ///
  /// @param evaluated Whether this rank could compute it.
  /// @return The norm, which is finite, or a failure.
  core::Result<double, LinearSolveError> norm_of_residual(Evaluation evaluated) {
    numbers_[0] = storage_->w.local_norm().numbers[0];
    const double failures = sum_over_ranks(1, evaluated ? 0 : 1);
    if (failures > 0) return failed(std::move(evaluated));
    if (!std::isfinite(numbers_[0])) return not_finite();
    return std::sqrt(numbers_[0]);
  }

  /// Adds numbers of all ranks, with one message.
  ///
  /// @param count How many of `numbers_` to add.
  /// @param last One more number, such as the number of failures.
  /// @return The sum of the last number.
  double sum_over_ranks(std::size_t count, double last) {
    numbers_[count] = last;
    const auto& communication = layout_.context().communication();
    core::detail::check_in_step(communication, core::detail::Step::sum);
    communication.sum(std::span(numbers_).first(count + 1));
    return numbers_[count];
  }

  /// Tells all ranks why an operator failed on one of them.
  ///
  /// @param evaluated What happened on this rank.
  /// @return The failure for all ranks.
  core::Failure<LinearSolveError> failed(Evaluation evaluated) const {
    auto agreed = core::agree_on_failure(layout_.context(), std::move(evaluated));
    return std::move(agreed)
        .transform_error([](core::EvaluationError /*error*/) {
          return LinearSolveError::evaluation_failed;
        })
        .error();
  }

  /// Says that the numbers became useless.
  ///
  /// @return The failure.
  static core::Failure<LinearSolveError> not_finite() {
    return core::recoverable(LinearSolveError::breakdown,
                             "a vector in GMRES has a norm that is not finite");
  }

  /// Describes why the tolerance was not reached.
  ///
  /// @param error The error code.
  /// @param reason What happened, as the end of a sentence about the method.
  /// @param tolerance The tolerance.
  /// @return The failure.
  [[nodiscard]] core::Failure<LinearSolveError> failure(LinearSolveError error,
                                                        std::string_view reason,
                                                        double tolerance) const {
    std::ostringstream message;
    message << "GMRES " << reason << ": after " << statistics_.step
            << " iterations, the norm of the residual is " << statistics_.residual_norm
            << ", and the tolerance " << tolerance;
    return core::recoverable(error, message.str());
  }

  GmresSettings settings_;                       ///< The options.
  layout_type layout_;                           ///< Size of the vectors.
  LinearSolveStatistics statistics_;             ///< What happened in the last solve.
  core::Monitors<LinearSolveStatistics> monitors_; ///< Told about each iteration.
  detail::HessenbergLeastSquares least_squares_; ///< Finds the factors of the basis vectors.
  std::vector<double> numbers_;                  ///< For messages, and for factors of the basis.
  std::vector<double> columns_;                  ///< See `column`.
  bool is_cut_short_ = false;        ///< Whether the last cycle could not use the whole basis.
  std::unique_ptr<Storage> storage_; ///< The vectors. Null until it is connected.
};

/// Finds the type of the vectors from the layout. Their numbers are of type `double`.
template <class L>
Gmres(const GmresSettings&, const L&)
    -> Gmres<std::remove_cvref_t<
        decltype(std::declval<const L&>().template create_vector<double>(
            core::Lifetime::scratch))>>;

} // namespace ansatz::linalg
