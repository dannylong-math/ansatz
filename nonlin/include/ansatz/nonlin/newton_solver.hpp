/// @file
/// Newton's method for large systems of nonlinear equations.
///
/// ```cpp
/// linalg::Gmres gmres({.start_from_zero = true}, layout); // solves the linear systems
/// nonlin::NewtonSolver solver({.residual_tolerance = 1e-8}, layout);
/// solver.add_linear_solver(gmres);
/// registry.connect(gmres);
/// registry.connect(solver);
/// registry.allocate();
///
/// // Set u to a guess. Afterwards, it is the solution.
/// auto result = solver.solve(equation, u);
/// ```
#pragma once

#include <ansatz/core/agree_on_failure.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/monitors.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/core/sum_over_ranks.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/nonlin/line_search.hpp>
#include <ansatz/nonlin/newton_settings.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace ansatz::nonlin {

/// What makes the entries of vectors comparable if they have different units.
///
/// Each entry is multiplied by that of its scale before a norm is taken, so a scale is about 1 / (a
/// typical size of the entry). No entry of a scale is 0.
///
/// @tparam V Type of the vectors.
template <class V> struct Scales {
  const V* unknowns = nullptr; ///< For the unknowns and the steps, or null for 1 everywhere.
  const V* residual = nullptr; ///< For the residual, or null for 1 everywhere.
  /// Longest step if `NewtonSettings::max_step_length` is 0, or 0 for the default there. That one
  /// suits 1 / (typical size). With 1 / (acceptable error) for the unknowns, any useful step is long,
  /// so set infinity.
  double max_step_length = 0;
};

namespace detail {

// A function of the equation in the form of a linear operator. All equations give the same type,
// so that a solver can be chosen before the equation is known.
template <class V> struct EquationOperator {
  using Evaluation = core::Result<void, core::EvaluationError>;

  std::function<Evaluation(const V&, V&)> function;
  int applications = 0;
  bool has_failed = false; // on this rank

  Evaluation apply(const V& x, V& y) {
    ++applications;
    Evaluation evaluated = function(x, y);
    if (!evaluated) has_failed = true;
    return evaluated;
  }
};

// The system of one Newton step.
template <class V> struct LinearSystem {
  EquationOperator<V>& jacobian;
  EquationOperator<V>* preconditioner; // or null
  const V& b;
  V& x;
  double tolerance;
  const V* scale;
  // Set by the solver.
  int iterations = 0;
  bool has_progress = false; // whether x is better than 0
};

// What a step promises: the residual G - s J d of the linear system after a part s of it.
struct LinearModel {
  double length = 0;        // |d|, with the scale of the unknowns
  double squares = 0;       // |J d|^2
  double product = 0;       // G . J d
  double residual_norm = 0; // |G|

  // The norm of that residual, relative to |G|.
  [[nodiscard]] double ratio_after(double part) const {
    const double left = residual_norm * residual_norm - 2 * part * product + part * part * squares;
    return std::sqrt(std::max(left, 0.0)) / residual_norm;
  }

  // Replaces d by a part of it.
  void shorten(double part) {
    length *= part;
    squares *= part * part;
    product *= part;
  }
};

} // namespace detail

/// Solves \f$G(u) = 0\f$ for a large vector \f$u\f$ with Newton's method.
///
/// Each step solves the linear system \f$G'(u) d = G(u)\f$ and replaces \f$u\f$ by \f$u - d\f$. The
/// Jacobian \f$G'\f$ is never stored, only its action on a vector is needed. A linear solver, such
/// as `ansatz::linalg::Gmres`, solves the systems, and not more accurately than useful, as set by
/// `NewtonSettings::forcing`.
///
/// `NewtonSettings::strategy` says how far to go along \f$-d\f$. By default it is always the full step,
/// so the guess has to be close enough to the solution. A line search works from more guesses.
///
/// If the equation is a `PreconditionerSetup`, its preconditioner is not set up for each step. By
/// default, `RefreshIfOutdated` decides. In addition, if there is no good step with an old
/// preconditioner, or only a tiny one, the solver sets it up and tries again before it gives up.
/// It does not if the last state that it tried has no residual, after too many steps, or after five
/// of the longest ones. Then `refresh_preconditioner` and another solve may help.
///
/// Success means that the residual is small: the largest entry decides, and not an average. A small
/// step alone is a failure, as the iteration may have stalled.
///
/// Norms are sums of squares, so a residual with a norm above 1e154 counts as not finite.
///
/// Apart from those of the equation and the linear solver, each step sends five messages. A line
/// search that does not take the full step sends another one, and each further state that is tried
/// one more, or a few if it has no residual.
///
/// Create it, add a linear solver, and connect both to the registry. It can solve any number of
/// equations over its layout.
///
/// @tparam V Type of the vectors. Found from the layout, with values of type `double`.
template <core::DistributedVector V>
class NewtonSolver {
public:
  using vector_type = V;                       ///< Type of the vectors.
  using layout_type = typename V::layout_type; ///< Type of the layout.

  /// Checks the settings.
  ///
  /// @param settings The options.
  /// @param layout Size of the vectors.
  /// @throws core::FatalError if an option is outside of the range in its description.
  NewtonSolver(const NewtonSettings& settings, const layout_type& layout)
      : settings_(detail::checked(settings)), layout_(layout) {}

  /// Sets what solves the linear system of each step.
  ///
  /// @param solver The linear solver. This object refers to it, so it has to stay at its place in
  ///   memory. Connect it to the registry as well. As each solve starts from 0, set
  ///   `ansatz::linalg::GmresSettings::start_from_zero` to save an application of the Jacobian.
  /// @return This solver, to add more.
  /// @throws core::FatalError if there is one already.
  template <LinearSolver<detail::EquationOperator<V>, detail::EquationOperator<V>, V> S>
  NewtonSolver& add_linear_solver(S& solver) {
    if (solve_linear_) core::fatal("Newton's method has a linear solver already");
    solve_linear_ = [&solver](detail::LinearSystem<V>& system) {
      auto result = system.preconditioner == nullptr
                        ? solver.solve(system.jacobian, system.b, system.x, system.tolerance,
                                       system.scale)
                        : solver.solve(system.jacobian, *system.preconditioner, system.b, system.x,
                                       system.tolerance, system.scale);
      const auto& statistics = solver.last_statistics();
      system.iterations = static_cast<int>(statistics.step);
      system.has_progress = statistics.residual_norm < statistics.initial_residual_norm;
      return std::move(result).transform_error(
          [](auto /*error*/) { return SolveError::linear_solve_failed; });
    };
    return *this;
  }

  /// Adds a function that is called with the statistics at the start and after each step.
  ///
  /// @param monitor The function, of which the solver keeps a copy. All ranks call it.
  /// @param schedule When to call it. Leave it out for every step.
  /// @return This solver, to add more.
  /// @throws core::FatalError if the function is an empty `std::function` or a null pointer.
  template <class F, core::Schedule<NonlinearSolveStatistics> S = core::Always>
    requires std::invocable<F&, const NonlinearSolveStatistics&>
  NewtonSolver& add_monitor(F monitor, S schedule = {}) {
    monitors_.add(std::move(monitor), std::move(schedule));
    return *this;
  }

  /// Sets when the preconditioner of a `PreconditionerSetup` is set up, instead of
  /// `RefreshIfOutdated` with its defaults.
  ///
  /// The solver asks before each step, on all ranks, which have to get the same answer. Whatever the
  /// answer, it sets up a preconditioner that it never did before, or after a failure that an old
  /// one may have caused.
  ///
  /// @param schedule The schedule, of which the solver keeps a copy.
  /// @return This solver, to add more.
  template <core::Schedule<NonlinearSolveStatistics> S>
  NewtonSolver& set_refresh_schedule(S schedule) {
    is_refresh_due_ = [schedule = std::move(schedule)](
                          const NonlinearSolveStatistics& statistics) mutable {
      return schedule.is_due(statistics);
    };
    return *this;
  }

  /// Asks for a setup of the preconditioner before the next step, whatever the schedule says. All
  /// ranks call it.
  ///
  /// Call it between solves if the equation has changed, and the schedule does not start each solve
  /// with a setup.
  void refresh_preconditioner() noexcept { must_refresh_ = true; }

  /// Asks for a new preconditioner, as the old one has another size. The registry calls this after a
  /// resize.
  void after_resize() noexcept { refresh_preconditioner(); }

  /// Creates the vectors that the method needs. Programs call `registry.connect(solver)` instead,
  /// which calls this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry> void create_storage([[maybe_unused]] Registry& registry) {
    const auto create = [this] {
      return layout_.template create_vector<typename V::value_type>(core::Lifetime::scratch);
    };
    storage_ = std::make_unique<Storage>(
        Storage{.residual = create(), .step = create(), .trial = create()});
  }

  /// Solves \f$G(u) = 0\f$. All ranks call it together.
  ///
  /// @param equation The equation \f$G\f$. If it is a `PreconditionedEquation`, the linear solver
  ///   gets its preconditioner.
  /// @param[in,out] u The guess, which becomes the solution. After a failure, it is the last state
  ///   that a step led to, to which the norms in `last_statistics()` belong. If the residual of the
  ///   guess could not be computed, it is the guess, and the norms are NaN.
  /// @param scales What makes the entries of the unknowns and of the residual comparable. Leave
  ///   them out if they are so already.
  /// @return A success if the largest entry of the scaled residual is within the tolerance. All
  ///   ranks return the same error code.
  /// @throws core::FatalError if there is no linear solver, or if this solver was not connected to
  ///   the registry.
  /// @pre `u` and the scales have the layout of the solver, and
  ///   `ansatz::core::MemoryRegistry::allocate` was called.
  template <NonlinearEquation<V> E>
  core::Result<void, SolveError> solve(E&& equation, V& u, const Scales<V>& scales = {}) {
    if (!solve_linear_) {
      core::fatal("Newton's method needs a linear solver: call add_linear_solver before solve");
    }
    if (!storage_) {
      core::fatal("Newton's method has no memory: connect it to the registry before solve");
    }
    const int age = statistics_.preconditioner_age;
    statistics_ = {};
    statistics_.preconditioner_age = age;
    const auto guess_norm = evaluate(equation, u, scales.residual);
    if (!guess_norm) return core::Failure(guess_norm.error());
    accept(guess_norm.value(), scales.residual);
    monitors_.notify(statistics_);

    double forcing_term = detail::first_forcing_term(settings_);
    double tolerance = settings_.guess_tolerance * settings_.residual_tolerance;
    if (statistics_.residual_max <= tolerance) return core::ok();
    const double max_length = largest_length(u, scales);
    int longest_steps = 0; // in a row
    int short_steps = 0;
    // Whether the last step made the residual a lot smaller. If it is almost solved, such steps can be
    // tiny, and the next one may reach the tolerance. Unlike KINSOL, which gives up.
    bool is_successful = false;
    bool is_current = true; // whether a new preconditioner would be no different
    while (!(statistics_.residual_max <= tolerance)) {
      tolerance = settings_.residual_tolerance;
      if (short_steps > settings_.max_short_steps) {
        return failure(SolveError::line_search_failed, "took too many steps that are too short");
      }
      if (statistics_.step > 0 && !is_successful &&
          statistics_.relative_step <= settings_.step_tolerance) {
        if (is_current) return failure(SolveError::step_too_small, "makes no progress");
        must_refresh_ = true;
      }
      if (statistics_.step == settings_.max_iterations) {
        return failure(SolveError::max_iterations, "used all iterations");
      }
      if (longest_steps == 5) {
        return failure(SolveError::line_search_failed, "took five of the longest steps in a row");
      }
      if (auto prepared = agree(equation.jvp_setup(u)); !prepared) return prepared;
      is_current = !PreconditionerSetup<E, V>;
      if constexpr (PreconditionerSetup<E, V>) {
        if (is_refresh_due_(statistics_) || must_refresh_) {
          if (auto prepared = refresh(equation, u); !prepared) return prepared;
          is_current = true;
        }
      }
      detail::LinearModel model;
      auto taken = find_step(equation, u, scales, forcing_term, max_length, model);
      if constexpr (PreconditionerSetup<E, V>) {
        if (!taken && !is_current && has_residual_) {
          // As in KINSOL, the right-hand side is now the residual of the last state that was tried,
          // which is almost the same as that of u.
          if (auto prepared = refresh(equation, u); !prepared) return prepared;
          is_current = true;
          taken = find_step(equation, u, scales, forcing_term, max_length, model);
        }
      }
      if (!taken) return core::Failure(taken.error());
      const auto [part, norm, is_short] = taken.value();
      is_successful = norm <= 0.5 * model.residual_norm;

      // What the state really changes by, which is 0 for a step that is lost to rounding.
      storage_->step = u - storage_->trial;
      u = storage_->trial;
      forcing_term = detail::next_forcing_term(settings_, forcing_term, norm / model.residual_norm,
                                               model.ratio_after(part));
      ++statistics_.step;
      ++statistics_.preconditioner_age;
      statistics_.step_norm = part * model.length;
      accept(norm, scales.residual);
      statistics_.relative_step = relative_size(storage_->step, u, scales.unknowns);
      longest_steps = statistics_.step_norm > 0.99 * max_length ? longest_steps + 1 : 0;
      if (is_short) ++short_steps;
      monitors_.notify(statistics_);
    }
    return core::ok();
  }

  /// What happened in the last solve, also if it failed.
  ///
  /// @return The statistics, valid as long as this object.
  [[nodiscard]] const NonlinearSolveStatistics& last_statistics() const noexcept {
    return statistics_;
  }

private:
  using Evaluation = core::Result<void, core::EvaluationError>; ///< What equations return.

  /// Vectors to work with.
  struct Storage {
    V residual; ///< \f$G\f$ at the last state that was tried.
    V step;     ///< What a step subtracts from the state.
    V trial;    ///< The state after the step. Work space at other times.
  };

  /// How far a step went.
  struct TakenStep {
    double part;   ///< Which part of the step was taken.
    double norm;   ///< Norm of the residual after it.
    bool is_short; ///< Whether a longer step should have been better, but none was found.
  };

  /// Sets up the preconditioner.
  ///
  /// @param equation The equation.
  /// @param u The state.
  /// @return Whether it succeeded, the same on all ranks.
  core::Result<void, SolveError> refresh(auto& equation, const V& u) {
    must_refresh_ = true; // until it succeeds
    if (auto prepared = agree(equation.precondition_setup(u)); !prepared) return prepared;
    must_refresh_ = false;
    ++statistics_.preconditioner_setups;
    statistics_.preconditioner_age = 0;
    return core::ok();
  }

  /// Computes the residual at a state, in `storage_->residual`.
  ///
  /// @param equation The equation.
  /// @param u The state.
  /// @param scale Scale of the residual, or null.
  /// @return The norm of the residual, or why there is none. The same on all ranks.
  core::Result<double, SolveError> evaluate(auto& equation, const V& u, const V* scale) {
    ++statistics_.residual_evaluations;
    has_residual_ = false;
    Evaluation evaluated = equation.residual(u, storage_->residual);
    const auto [norm, failures] =
        core::sum_over_ranks(layout_.context(), local_norm(storage_->residual, scale),
                             core::local_count(!evaluated));
    if (failures > 0) return core::Failure(agree(std::move(evaluated)).error());
    if (!std::isfinite(norm)) {
      return core::recoverable(SolveError::evaluation_failed,
                               "the residual has a norm that is not finite");
    }
    has_residual_ = true;
    return double{norm};
  }

  /// Puts the residual in `storage_->residual` into the statistics.
  ///
  /// @param norm Its 2-norm.
  /// @param scale Scale of the residual, or null.
  void accept(double norm, const V* scale) {
    const V& residual = storage_->residual;
    statistics_.residual_norm = norm;
    statistics_.residual_max = static_cast<double>(
        scale == nullptr ? residual.max_norm() : residual.weighted_max_norm(*scale));
  }

  /// Finds out how long a step can be.
  ///
  /// @param guess The guess.
  /// @param scales Scales for the norms.
  /// @return The largest 2-norm of a scaled step.
  double largest_length(const V& guess, const Scales<V>& scales) const {
    if (settings_.max_step_length > 0) return settings_.max_step_length;
    if (scales.max_step_length > 0) return scales.max_step_length;
    const auto [size] = core::sum_over_ranks(layout_.context(), local_norm(guess, scales.unknowns));
    return std::max(1000 * size, 1.0);
  }

  /// Replaces the step in `storage_->step` by a part of it.
  ///
  /// @param model What the step promises, which changes as well.
  /// @param part The part.
  void shorten_step(detail::LinearModel& model, double part) {
    storage_->step.scale(static_cast<typename V::value_type>(part));
    model.shorten(part);
  }

  /// Solves the linear system for a step, and finds out how far to go.
  ///
  /// @param equation The equation, after `jvp_setup`.
  /// @param u The state.
  /// @param scales Scales for the norms.
  /// @param forcing_term Largest norm of the linear residual, relative to that of the residual.
  /// @param max_length Largest 2-norm of a scaled step.
  /// @param[out] model What the step promises.
  /// @return How far it went, or why there is no step. The same on all ranks.
  core::Result<TakenStep, SolveError> find_step(auto& equation, const V& u, const Scales<V>& scales,
                                                double forcing_term, double max_length,
                                                detail::LinearModel& model) {
    const auto computed = compute_step(equation, u, scales, forcing_term);
    if (!computed) return core::Failure(computed.error());
    model = computed.value();
    return take_step(equation, u, scales, model, max_length);
  }

  /// Finds the next state, in `storage_->trial`, and computes its residual.
  ///
  /// @param equation The equation.
  /// @param u The state before the step.
  /// @param scales Scales for the norms.
  /// @param model What the step promises. If the step is shortened first, so is the model.
  /// @param max_length Largest 2-norm of a scaled step.
  /// @return How far it went, or a failure if no step is good. The same on all ranks.
  core::Result<TakenStep, SolveError> take_step(auto& equation, const V& u, const Scales<V>& scales,
                                                detail::LinearModel& model, double max_length) {
    double max_part = max_length / model.length;
    if (model.length > max_length) {
      shorten_step(model, max_part);
      max_part = 1;
    }
    const auto norm_after = [&](double part) {
      storage_->trial = u - static_cast<typename V::value_type>(part) * storage_->step;
      return evaluate(equation, storage_->trial, scales.residual);
    };
    constexpr int max_attempts = 5;
    auto first = norm_after(1);
    for (int attempt = 1; !first; ++attempt) {
      if (attempt == max_attempts) return no_step(std::move(first).error().message);
      shorten_step(model, 0.5);
      max_part = 1;
      first = norm_after(1);
    }
    double norm = first.value();
    const auto half_of_square = [](double x) { return 0.5 * x * x; };
    detail::LineSearch search{.start = half_of_square(model.residual_norm),
                              .slope = -model.product,
                              .decrease = settings_.sufficient_decrease,
                              .curvature = settings_.curvature,
                              .max_part = max_part};
    if (settings_.strategy == Strategy::full_step || search.accepts(half_of_square(norm))) {
      return TakenStep{.part = 1, .norm = norm, .is_short = false};
    }

    search.min_part =
        settings_.step_tolerance / relative_size(storage_->step, u, scales.unknowns);
    std::string reason; // why the last state has no residual
    const auto found = search.run(half_of_square(norm), [&](double part) {
      auto next = norm_after(part);
      if (!next) {
        reason = std::move(next).error().message;
        return std::numeric_limits<double>::infinity();
      }
      reason.clear();
      norm = next.value();
      return half_of_square(norm);
    });
    if (!found.is_found) {
      return no_step(reason.empty() ? "the residual does not get smaller" : reason);
    }
    return TakenStep{.part = found.part, .norm = norm, .is_short = found.is_short};
  }

  /// Describes why there is no step.
  ///
  /// @param reason What is wrong with all of them.
  /// @return The failure.
  [[nodiscard]] core::Failure<SolveError> no_step(const std::string& reason) const {
    return failure(SolveError::line_search_failed, "found no good step, as " + reason);
  }

  /// Solves the linear system for the next step, in `storage_->step`.
  ///
  /// @param equation The equation, after `jvp_setup`.
  /// @param u The state, whose residual is in `storage_->residual`.
  /// @param scales Scales for the norms.
  /// @param forcing_term Largest norm of the linear residual, relative to that of the residual.
  /// @return What the step promises, or the reason why there is none. The same on all ranks.
  template <class E>
  core::Result<detail::LinearModel, SolveError>
  compute_step(E& equation, const V& u, const Scales<V>& scales, double forcing_term) {
    using Operator = detail::EquationOperator<V>;
    Operator jacobian{.function = [&equation, &u](const V& v, V& out) {
      return equation.jvp(u, v, out);
    }};
    Operator preconditioner;
    if constexpr (PreconditionedEquation<E, V>) {
      preconditioner.function = [&equation](const V& r, V& z) {
        return equation.precondition(r, z);
      };
    }
    storage_->step.zero();
    constexpr double rounding = std::numeric_limits<double>::epsilon();
    detail::LinearSystem<V> system{
        .jacobian = jacobian,
        .preconditioner = preconditioner.function ? &preconditioner : nullptr,
        .b = storage_->residual,
        .x = storage_->step,
        .tolerance = std::max((forcing_term + rounding) * statistics_.residual_norm,
                              settings_.min_linear_tolerance * settings_.residual_tolerance),
        .scale = scales.residual};
    core::Result<void, SolveError> solved = solve_linear_(system);
    statistics_.linear_iterations += system.iterations;
    statistics_.jvp_evaluations += jacobian.applications;
    if (!solved) {
      // Only the rank on which the equation failed knows that this was the reason.
      const auto [failures] = core::sum_over_ranks(
          layout_.context(), core::local_count(jacobian.has_failed || preconditioner.has_failed));
      const bool is_good_enough =
          failures == 0 && system.has_progress && !settings_.require_linear_tolerance;
      if (!is_good_enough) {
        core::Failure<SolveError> failure = std::move(solved).error();
        failure.message = "the linear system of step " + std::to_string(statistics_.step + 1) +
                          " of Newton's method was not solved: " + failure.message;
        if (failures > 0) failure.error_code = SolveError::evaluation_failed;
        return failure;
      }
    }
    return model_step(jacobian, scales);
  }

  /// Finds out what the step in `storage_->step` promises. It uses `storage_->trial`.
  ///
  /// @param jacobian The Jacobian.
  /// @param scales Scales for the norms.
  /// @return The linear model, or a failure of the Jacobian. The same on all ranks.
  core::Result<detail::LinearModel, SolveError>
  model_step(detail::EquationOperator<V>& jacobian, const Scales<V>& scales) {
    const double norm = statistics_.residual_norm;
    const core::LocalNorm<double> local_length = local_norm(storage_->step, scales.unknowns);
    // Without the product, the linear system counts as solved: J d = G.
    if (settings_.forcing != Forcing::choice_1) {
      const auto [length] = core::sum_over_ranks(layout_.context(), local_length);
      return detail::LinearModel{
          .length = length, .squares = norm * norm, .product = norm * norm, .residual_norm = norm};
    }
    // TODO: GMRES computes the same product to check its solution.
    V& change = storage_->trial;
    ++statistics_.jvp_evaluations;
    Evaluation evaluated = jacobian.apply(storage_->step, change);
    const core::LocalNorm<double> local_change = local_norm(change, scales.residual);
    if (scales.residual != nullptr) {
      change.set_product(*scales.residual, change);
      change.set_product(*scales.residual, change);
    }
    const auto [length, change_norm, product, failures] = core::sum_over_ranks(
        layout_.context(), local_length, local_change,
        core::LocalSum<double>{{storage_->residual.local_dot(change).numbers[0]}},
        core::local_count(!evaluated));
    if (failures > 0) return core::Failure(agree(std::move(evaluated)).error());
    return detail::LinearModel{.length = length,
                               .squares = change_norm * change_norm,
                               .product = product,
                               .residual_norm = norm};
  }

  /// The largest entry of a step relative to that of the state. It uses `storage_->trial`.
  ///
  /// @param step The step.
  /// @param u The state.
  /// @param scale Scale of the unknowns, or null.
  /// @return The largest \f$\lvert s_i \rvert / (1 / d_i + \lvert u_i \rvert)\f$ for the scale \f$d\f$.
  double relative_size(const V& step, const V& u, const V* scale) {
    V& weights = storage_->trial;
    if (scale == nullptr) {
      weights.set_error_weights(u, 1, 1);
    } else {
      weights.set_product(*scale, u);
      weights.set_error_weights(weights, 1, 1);
      weights.set_product(*scale, weights);
    }
    return static_cast<double>(step.weighted_max_norm(weights));
  }

  /// What this rank adds to the 2-norm of a scaled vector.
  ///
  /// @param x The vector.
  /// @param scale What each entry is multiplied by, or null.
  /// @return The part, to share a message with others.
  static core::LocalNorm<double> local_norm(const V& x, const V* scale) {
    return {{scale == nullptr ? x.local_norm().numbers[0]
                              : x.local_wrms_norm(*scale).numbers[0]}};
  }

  /// Tells all ranks whether a function of the equation failed on one of them.
  ///
  /// @param evaluated What happened on this rank.
  /// @return What happened, the same on all ranks.
  core::Result<void, SolveError> agree(Evaluation evaluated) const {
    return core::agree_on_failure(layout_.context(), std::move(evaluated))
        .transform_error([](core::EvaluationError /*error*/) {
          return SolveError::evaluation_failed;
        });
  }

  /// Describes why the method gave up.
  ///
  /// @param error The error code.
  /// @param reason What happened, as the end of a sentence about the method.
  /// @return The failure.
  [[nodiscard]] core::Failure<SolveError> failure(SolveError error,
                                                  std::string_view reason) const {
    std::ostringstream message;
    message << "Newton's method " << reason << ": after " << statistics_.step
            << " steps, the largest entry of the residual is " << statistics_.residual_max
            << ", and the tolerance " << settings_.residual_tolerance
            << ". Relative to the unknowns, the last step was " << statistics_.relative_step;
    return core::recoverable(error, message.str());
  }

  NewtonSettings settings_;             ///< The options.
  layout_type layout_;                  ///< Size of the vectors.
  NonlinearSolveStatistics statistics_; ///< What happened in the last solve.
  core::Monitors<NonlinearSolveStatistics> monitors_; ///< Told about each step.
  /// Calls the linear solver. Empty if none was added.
  std::function<core::Result<void, SolveError>(detail::LinearSystem<V>&)> solve_linear_;
  /// Asks the schedule for the preconditioner.
  std::function<bool(const NonlinearSolveStatistics&)> is_refresh_due_ =
      [](const NonlinearSolveStatistics& statistics) {
        return RefreshIfOutdated{}.is_due(statistics);
      };
  bool must_refresh_ = true;  ///< Whether to set up the preconditioner whatever the schedule says.
  bool has_residual_ = false; ///< Whether there is a residual in `storage_->residual`.
  std::unique_ptr<Storage> storage_; ///< The vectors. Null until it is connected.
};

/// Finds the type of the vectors from the layout. Their numbers are of type `double`.
template <class L>
NewtonSolver(const NewtonSettings&, const L&)
    -> NewtonSolver<std::remove_cvref_t<
        decltype(std::declval<const L&>().template create_vector<double>(core::Lifetime::scratch))>>;

} // namespace ansatz::nonlin
