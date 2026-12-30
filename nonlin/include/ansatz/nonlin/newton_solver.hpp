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
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include <cmath>
#include <concepts>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace ansatz::nonlin {

/// The options of `NewtonSolver`. The defaults of both tolerances are meant for `double`, so set
/// larger ones for vectors of `float`.
struct NewtonSettings {
  /// Largest entry of the scaled residual that counts as solved. The default is the cube root of
  /// the rounding error of `double`.
  double residual_tolerance = 6.055454452393343e-06;
  /// Largest step after which the solver gives up with `SolveError::step_too_small`, unless the
  /// residual is small. The default is the square of the other one.
  ///
  /// It is compared with `NonlinearSolveStatistics::relative_step`, so 1e-10 means that no unknown
  /// changed by more than that fraction of its size, or of its typical size if it is close to 0.
  double step_tolerance = 3.666852862501022e-11;
  int max_iterations = 200; ///< Most steps in one solve.
  /// How accurately the linear system of each step is solved: the largest norm of its residual, as
  /// a fraction of the norm of the residual of the equation. Both norms are scaled 2-norms.
  double forcing_constant = 0.1;
};

/// What makes the entries of vectors comparable if they have different units.
///
/// Each entry is multiplied by that of its scale before a norm is taken, so a scale is about 1 / (a
/// typical size of the entry). No entry of a scale is 0.
///
/// @tparam V Type of the vectors.
template <class V> struct Scales {
  const V* unknowns = nullptr; ///< For the unknowns and the steps, or null for 1 everywhere.
  const V* residual = nullptr; ///< For the residual, or null for 1 everywhere.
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
  int iterations = 0; // set by the solver
};

} // namespace detail

/// Solves \f$G(u) = 0\f$ for a large vector \f$u\f$ with Newton's method.
///
/// Each step solves the linear system \f$G'(u) d = G(u)\f$ and replaces \f$u\f$ by \f$u - d\f$. The
/// Jacobian \f$G'\f$ is never stored, only its action on a vector is needed. A linear solver, such
/// as `ansatz::linalg::Gmres`, solves the systems, and not more accurately than useful, as set by
/// `NewtonSettings::forcing_constant`.
///
/// Steps are always taken as they are, so the guess has to be close enough to the solution.
///
/// Success means that the residual is small: the largest entry decides, and not an average. A small
/// step alone is a failure, as the iteration may have stalled.
///
/// Norms are sums of squares, so a residual with a norm above 1e154 counts as not finite.
///
/// Apart from those of the equation and the linear solver, each step sends four messages.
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
  /// @throws core::FatalError if a tolerance is negative or NaN, if the number of iterations is not
  ///   positive, or if the forcing constant is not between 0 and 1.
  NewtonSolver(const NewtonSettings& settings, const layout_type& layout)
      : settings_(settings), layout_(layout) {
    if (!(settings.residual_tolerance >= 0) || !(settings.step_tolerance >= 0)) {
      core::fatal("the tolerances of Newton's method have to be 0 or positive");
    }
    if (settings.max_iterations < 1) core::fatal("Newton's method needs at least one iteration");
    if (!(settings.forcing_constant > 0 && settings.forcing_constant < 1)) {
      core::fatal("the forcing constant of Newton's method has to be between 0 and 1");
    }
  }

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
      system.iterations = static_cast<int>(solver.last_statistics().step);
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
  ///   whose residual could be computed, to which the norms in `last_statistics()` belong. If that
  ///   of the guess could not be computed, it is the guess, and the norms are NaN.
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
    statistics_ = {};
    storage_->step.zero();
    if (auto evaluated = evaluate(equation, u, scales); !evaluated) return evaluated;
    monitors_.notify(statistics_);

    while (!(statistics_.residual_max <= settings_.residual_tolerance)) {
      if (statistics_.step > 0 && statistics_.relative_step <= settings_.step_tolerance) {
        return failure(SolveError::step_too_small, "makes no progress");
      }
      if (statistics_.step == settings_.max_iterations) {
        return failure(SolveError::max_iterations, "used all iterations");
      }
      if (auto solved = compute_step(equation, u, scales.residual); !solved) return solved;
      // TODO: shorten steps that do not reduce the residual, or lead to a state without one.
      V& trial = storage_->trial;
      trial = u - storage_->step;
      if (auto evaluated = evaluate(equation, trial, scales); !evaluated) return evaluated;
      u = trial;
      statistics_.relative_step = relative_size(storage_->step, u, scales.unknowns);
      ++statistics_.step;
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

  /// Computes the residual at a state, in `storage_->residual`, and the norms.
  ///
  /// @param equation The equation.
  /// @param u The state after `storage_->step`.
  /// @param scales Scales for the norms.
  /// @return Whether it succeeded on all ranks. If not, the norms in the statistics stay the same.
  core::Result<void, SolveError> evaluate(auto& equation, const V& u, const Scales<V>& scales) {
    const V& residual = storage_->residual;
    ++statistics_.residual_evaluations;
    Evaluation evaluated = equation.residual(u, storage_->residual);
    const auto [residual_norm, step_norm, failures] = core::sum_over_ranks(
        layout_.context(), local_norm(residual, scales.residual),
        local_norm(storage_->step, scales.unknowns), core::local_count(!evaluated));
    if (failures > 0) return agree(std::move(evaluated));
    if (!std::isfinite(residual_norm)) {
      return core::recoverable(SolveError::evaluation_failed,
                               "the residual has a norm that is not finite");
    }
    statistics_.residual_norm = residual_norm;
    statistics_.step_norm = step_norm;
    statistics_.residual_max = static_cast<double>(
        scales.residual == nullptr ? residual.max_norm()
                                   : residual.weighted_max_norm(*scales.residual));
    return core::ok();
  }

  /// Solves the linear system for the next step, in `storage_->step`.
  ///
  /// @param equation The equation.
  /// @param u The state, whose residual is in `storage_->residual`.
  /// @param scale Scale of the residual, or null.
  /// @return Whether it succeeded, the same on all ranks.
  template <class E>
  core::Result<void, SolveError> compute_step(E& equation, const V& u, const V* scale) {
    if (auto prepared = agree(equation.jvp_setup(u)); !prepared) return prepared;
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
    detail::LinearSystem<V> system{
        .jacobian = jacobian,
        .preconditioner = preconditioner.function ? &preconditioner : nullptr,
        .b = storage_->residual,
        .x = storage_->step,
        .tolerance = settings_.forcing_constant * statistics_.residual_norm,
        .scale = scale};
    core::Result<void, SolveError> solved = solve_linear_(system);
    statistics_.linear_iterations += system.iterations;
    statistics_.jvp_evaluations += jacobian.applications;
    if (solved) return solved;

    // Only the rank on which the equation failed knows that this was the reason.
    const auto [failures] = core::sum_over_ranks(
        layout_.context(), core::local_count(jacobian.has_failed || preconditioner.has_failed));
    core::Failure<SolveError> failure = std::move(solved).error();
    failure.message = "the linear system of step " + std::to_string(statistics_.step + 1) +
                      " of Newton's method was not solved: " + failure.message;
    if (failures > 0) failure.error_code = SolveError::evaluation_failed;
    return failure;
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
  std::unique_ptr<Storage> storage_; ///< The vectors. Null until it is connected.
};

/// Finds the type of the vectors from the layout. Their numbers are of type `double`.
template <class L>
NewtonSolver(const NewtonSettings&, const L&)
    -> NewtonSolver<std::remove_cvref_t<
        decltype(std::declval<const L&>().template create_vector<double>(core::Lifetime::scratch))>>;

} // namespace ansatz::nonlin
