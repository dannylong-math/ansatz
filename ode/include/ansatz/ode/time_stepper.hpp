/// @file
/// Integration of a system of equations in time.
///
/// ```cpp
/// ode::TimeStepper stepper({.end_time = 1.0, .time_step = 0.01}, layout);
/// stepper.add_explicit_residual(residual); // u' = residual(t, u)
/// registry.connect(stepper);               // the stepper creates its vectors
/// registry.allocate();
///
/// // Set u to the state at the start time. Afterwards, it is the one at the end time.
/// if (auto result = stepper.solve(u); !result) core::fatal(result.error().message);
/// ```
///
/// An implicit method needs other functions, and a solver for the equation of each step:
///
/// ```cpp
/// linalg::Gmres gmres({.start_from_zero = true}, layout);
/// nonlin::NewtonSolver newton({}, layout);
/// newton.add_linear_solver(gmres);
///
/// ode::TimeStepper stepper(
///     {.end_time = 1.0, .time_step = 0.1, .method = ode::Method::backward_euler}, layout);
/// stepper.add_implicit_residual(residual) // residual(t, u, u') = 0
///     .add_jvp(jvp)                       // its derivative
///     .add_nonlinear_solver(newton);
/// registry.connect(gmres);
/// registry.connect(newton);
/// registry.connect(stepper);
/// registry.allocate();
/// ```
///
/// `Method::radau_slab` is more accurate, and solves for the states at several times of a step
/// together. The solvers then work with one vector for each of these times. Such solvers work for
/// each implicit method, so a program can leave the choice to its settings:
///
/// ```cpp
/// ode::TimeStepper stepper({.end_time = 1.0,
///                           .time_step = 0.1,
///                           .method = ode::Method::radau_slab,
///                           .slab_nodes = 3},
///                          layout);
/// linalg::Gmres gmres({.start_from_zero = true}, stepper.slab_layout()); // see block_basis.hpp
/// nonlin::NewtonSolver newton({}, stepper.slab_layout());
/// // The rest is as before, with the same functions.
/// ```
#pragma once

#include <ansatz/core/agree_on_failure.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/ranks_in_step.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/nonlinear_solver.hpp>
#include <ansatz/ode/step_equation.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace ansatz::ode {

/// How a time stepper gets from one time to the next.
enum class Method : std::uint8_t {
  /// The explicit Runge-Kutta method of order 3 with three stages by Shu and Osher. It is strong
  /// stability preserving: what a forward Euler step keeps, such as positive values, it keeps too,
  /// up to the same step size. Needs an explicit residual.
  ssprk3,
  /// The implicit method of order 1 that takes the time derivative at the end of the step. It damps
  /// what changes much faster than the step, so stability does not limit the step. Needs an
  /// implicit residual, the products with its Jacobian, and a nonlinear solver.
  backward_euler,
  /// The implicit method Radau IIA, of order \f$2n - 1\f$, where \f$n\f$ is
  /// `TimeStepperSettings::slab_nodes`. It solves for the states at \f$n\f$ times of the step
  /// together, of which the last one is the end. Like the backward Euler method, it damps what
  /// changes much faster than the step. For unknowns that depend on such a fast part of the
  /// equation, the order can be lower, down to about \f$n\f$. Needs the same functions, and a
  /// solver for `TimeStepper::slab_layout`.
  radau_slab,
};

/// Name of a method, for logs.
///
/// @param method The method to name.
/// @return The name of the enumerator.
[[nodiscard]] constexpr std::string_view to_string(Method method) noexcept {
  switch (method) {
  case Method::ssprk3: return "ssprk3";
  case Method::backward_euler: return "backward_euler";
  case Method::radau_slab: return "radau_slab";
  }
  std::unreachable();
}

/// Why a time stepper stopped before the end time, or tried a smaller step.
enum class [[nodiscard]] StepError : std::uint8_t {
  evaluation_failed, ///< A function supplied by the user, such as a residual, failed.
  /// The time step limit, or what failed steps have left of the size, is so small that the time
  /// would not change in double precision.
  time_step_too_small,
  /// The nonlinear solver did not solve the equation of an implicit step, for whatever reason. That
  /// can also be a failure of a function that it called. A smaller step may help, so
  /// `TimeStepper::solve` never returns this: the smallest step ends with a `core::FatalError`.
  nonlinear_solve_failed,
};

/// Name of an error, for logs.
///
/// @param error The error to name.
/// @return The name of the enumerator.
[[nodiscard]] constexpr std::string_view to_string(StepError error) noexcept {
  switch (error) {
  case StepError::evaluation_failed: return "evaluation_failed";
  case StepError::time_step_too_small: return "time_step_too_small";
  case StepError::nonlinear_solve_failed: return "nonlinear_solve_failed";
  }
  std::unreachable();
}

/// The options of a time stepper. Times have the unit that the application chooses.
struct TimeStepperSettings {
  double start_time = 0; ///< Where the integration starts.
  /// Where it ends, exactly. Has to be set.
  double end_time = std::numeric_limits<double>::quiet_NaN();
  /// Size of each step, unless `TimeStepper::add_time_step_limit` asks for a smaller one. Has to be
  /// set.
  ///
  /// The steps before the end time, or before a time that a schedule asks for, are shorter if
  /// necessary: the last one, or the last two if that avoids one of less than half the size. A step
  /// can also be longer by a millionth, which is for rounding.
  ///
  /// After a failure, steps are smaller for a while, see `failed_step_factor`.
  double time_step = std::numeric_limits<double>::quiet_NaN();
  /// Smallest step that is tried after a failure. If it fails too, the run ends with a
  /// `core::FatalError`. 0 stands for a millionth of the size that the step would have without any
  /// failure. With the value of `time_step`, no failed step is repeated.
  ///
  /// Steps that end at a given time, or that `TimeStepper::add_time_step_limit` asks for, can be
  /// smaller.
  double min_time_step = 0;
  /// A step that fails is repeated with this fraction of its size, which is at most 0.9. The
  /// default is that of ARKODE, a part of SUNDIALS.
  double failed_step_factor = 0.25;
  /// After a failure, each step may be larger than the one before by this factor, until `time_step`
  /// is reached. 1 keeps the smaller steps until the end of the run.
  double step_growth = 1.2;
  Method method = Method::ssprk3; ///< How to get from one time to the next.
  /// Number of times in a step at which `Method::radau_slab` solves for the state, from 1 to 5.
  /// Other methods do not use it. The stepper keeps five vectors for each node, and all vectors of
  /// the solvers have a block for each.
  int slab_nodes = 2;
  /// Error of an unknown that is acceptable, as a fraction of its size. Together with
  /// `absolute_tolerance`, it tells the nonlinear solver of an implicit method how much each
  /// unknown matters. It does not change the time step, and explicit methods do not use it.
  double relative_tolerance = 1e-3;
  /// Acceptable error of an unknown in addition, which matters for values close to 0. It has the
  /// unit of the unknowns.
  double absolute_tolerance = 1e-6;
};

/// What a time stepper did so far, and where it is.
struct StepStatistics {
  double time = 0; ///< The time of the state.
  double dt = 0;   ///< Size of the last step that was tried, or 0 before the first one.
  std::size_t step = 0;                          ///< Number of steps so far.
  /// How often a step was tried and failed, also if it was then repeated with the same size.
  std::size_t rejected_steps = 0;
  std::size_t explicit_residual_evaluations = 0; ///< How often the explicit residual was called.
  std::size_t time_step_limit_evaluations = 0;   ///< How often the time step limit was called.
  /// How often the implicit residual was called, for one node or for all nodes of a slab.
  std::size_t implicit_residual_evaluations = 0;
  std::size_t jvp_setup_evaluations = 0; ///< How often the setup for products was called, likewise.
  std::size_t jvp_evaluations = 0; ///< How often the function for products was called, likewise.
  std::size_t nonlinear_iterations = 0; ///< Iterations of the nonlinear solver in all steps.
  std::size_t linear_iterations = 0;    ///< Iterations of its linear solver in all steps.
  /// Iterations of the nonlinear solver in its last solve. At the start of a step, that is the one
  /// of the step before.
  std::size_t nonlinear_iterations_last_step = 0;
  /// Iterations of its linear solver in the last solve.
  std::size_t linear_iterations_last_step = 0;
  std::size_t state_updates = 0; ///< How often `update_state` of the preconditioner was called.
  std::size_t shift_updates = 0; ///< How often `update_shift` of the preconditioner was called.
  /// Number of steps since the last `update_state` of the preconditioner, or since the start.
  std::size_t steps_since_state_update = 0;
  /// The shift of the step, which is proportional to 1 / `dt`, as a fraction of the one at the last
  /// update of the preconditioner. 1 before the first update.
  double shift_ratio_since_update = 1;
  /// What an old state of the preconditioner costs: the linear iterations in all steps since the
  /// last `update_state`, without those that would have been enough at the rate of the first solve
  /// after it. The rate is the number of linear iterations for each nonlinear one. Solves that fail
  /// do not count. Can be negative. An iteration for a slab counts as one, but costs a product and a
  /// use of the preconditioner for each node.
  double extra_linear_iterations = 0;
};

/// The default schedule for `update_state` of a preconditioner: the state is updated when its data
/// have a certain age, or when they have cost too many linear iterations. See
/// `TimeStepper::add_preconditioner`.
struct UpdateStateIfOutdated {
  /// Largest number of steps with the same data. The default is that of SUNDIALS.
  std::size_t max_age = 51;
  /// Largest number of linear iterations that old data may cost before an update, see
  /// `StepStatistics::extra_linear_iterations`. An update should take about as long as this many
  /// iterations, so choose more if it is expensive, and less for slabs with many nodes.
  // TODO(benchmarks): measure with real preconditioners, and whether the default should depend on the
  // number of nodes.
  double max_extra_iterations = 50;

  /// Whether the data are too old for the next step, or too expensive to keep.
  ///
  /// @param statistics The progress of the time stepper.
  /// @return Whether an update is due.
  [[nodiscard]] bool is_due(const StepStatistics& statistics) const {
    return statistics.steps_since_state_update >= max_age ||
           statistics.extra_linear_iterations >= max_extra_iterations;
  }
};

/// The default schedule for `update_shift` of a preconditioner: the shift is updated when it
/// differs too much. See `TimeStepper::add_preconditioner`.
struct UpdateShiftIfOutdated {
  /// Largest change of the shift since the last update, as a fraction of the shift then. The
  /// default is that of ARKODE, a part of SUNDIALS, which compares the sizes of the steps. Here it
  /// lets them change by a factor between 0.83 and 1.25.
  double tolerance = 0.2;

  /// Whether the shift of the next step differs too much.
  ///
  /// @param statistics The progress of the time stepper.
  /// @return Whether an update is due.
  [[nodiscard]] bool is_due(const StepStatistics& statistics) const {
    return std::abs(statistics.shift_ratio_since_update - 1) > tolerance;
  }
};

/// Integrates \f$\dot u = R(t, u)\f$ or \f$F(t, u, \dot u) = 0\f$ from a start time to an end time.
///
/// The first form is for explicit methods, the second for implicit ones. Add the
/// functions that make up the equation, then connect the stepper to the registry.
///
/// If a step fails, for example because a density gets negative or the nonlinear solver does not
/// converge, the stepper goes back to the state before it and takes a smaller step. The next steps
/// grow back slowly. So the functions of a step can be called again for an earlier time than
/// before. All counters in `statistics()` include failed tries.
///
/// The registry refers to the stepper, so it stays at its place in memory: it can be neither
/// copied nor moved. If it ends before the last change of a size, call
/// `registry.disconnect(stepper)` first.
///
/// The size of the layout may change between two calls of `solve`, and between two steps in a
/// function of `add_resize_event`. No other function changes it, as the vectors of a step would
/// lose their values.
///
/// @tparam V Type of the vectors. Found from the layout, with values of type `double`.
template <core::DistributedVector V>
class TimeStepper {
public:
  using value_type = typename V::value_type;   ///< Type of the numbers.
  using layout_type = typename V::layout_type; ///< Type of the layout.
  /// Type of the unknowns of an implicit step, over `slab_layout`.
  using slab_type = linalg::BlockVector<V>;

  /// Checks the settings.
  ///
  /// @param settings The options.
  /// @param layout Size of the state.
  /// @throws core::FatalError if a time is missing or not finite, if the end is before the start,
  ///   or if the time step is not positive or too small to change the time, or
  ///   if a tolerance is negative or not finite, or the absolute one 0, or if the smallest step,
  ///   the factor after a failure, the growth or the number of nodes is outside of its range.
  TimeStepper(const TimeStepperSettings& settings, const layout_type& layout)
      : settings_(settings), layout_(layout),
        scheme_(detail::radau_scheme(
            settings.method == Method::radau_slab ? settings.slab_nodes : 1)),
        slab_layout_(layout, std::max(static_cast<int>(scheme_.nodes.size()), 1)) {
    if (!std::isfinite(settings.start_time) || !std::isfinite(settings.end_time) ||
        settings.end_time < settings.start_time) {
      core::fatal("the start and end time have to be finite, and the end not before the start");
    }
    if (!std::isfinite(settings.time_step) || settings.time_step <= 0) {
      core::fatal("the time step has to be positive and finite");
    }
    if (settings.start_time + settings.time_step == settings.start_time ||
        settings.end_time - settings.time_step == settings.end_time) {
      core::fatal("the time step is too small to change the time in double precision");
    }
    if (!std::isfinite(settings.relative_tolerance) || settings.relative_tolerance < 0 ||
        !std::isfinite(settings.absolute_tolerance) || settings.absolute_tolerance <= 0) {
      core::fatal("the tolerances have to be finite, the relative one not negative, and the "
                  "absolute one positive");
    }
    if (!(settings.min_time_step >= 0 && settings.min_time_step <= settings.time_step)) {
      core::fatal("the smallest time step has to be between 0 and the time step");
    }
    if (!(settings.failed_step_factor > 0 && settings.failed_step_factor <= 0.9)) {
      core::fatal("the factor for a failed step has to be positive and at most 0.9");
    }
    if (!(settings.step_growth >= 1 && std::isfinite(settings.step_growth))) {
      core::fatal("the growth of the steps has to be at least 1, and finite");
    }
    if (scheme_.nodes.empty()) {
      core::fatal(std::format("a slab has to have between 1 and {} nodes", detail::max_slab_nodes));
    }
  }

  TimeStepper(const TimeStepper&) = delete;
  TimeStepper& operator=(const TimeStepper&) = delete;

  /// The unknowns of an implicit step: one block for each time at which the method solves for the
  /// state. That is a single one, except for `Method::radau_slab`.
  ///
  /// @return The layout to create the nonlinear and the linear solver with.
  [[nodiscard]] const linalg::BlockLayout<layout_type>& slab_layout() const noexcept {
    return slab_layout_;
  }

  /// Sets the function that computes the time derivative.
  ///
  /// @tparam Output Whether the function adds to its output, which is then set to 0 before each
  ///   call, or sets every entry of it.
  /// @param residual The function, of which the stepper keeps a copy. Pass `std::ref(residual)` to
  ///   refer to an object that cannot be copied or whose data is read later.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if there is one already, or if the function is an empty
  ///   `std::function` or a null pointer.
  template <OutputMode Output = Accumulate, ExplicitResidual<V> F>
    requires std::copy_constructible<F>
  TimeStepper& add_explicit_residual(F residual) {
    if (explicit_residual_) core::fatal("the time stepper has an explicit residual already");
    reject_empty(residual, "explicit residual");
    explicit_residual_ = with_output<Output>(std::move(residual));
    return *this;
  }

  /// Sets the function that computes the residual of the equation for an implicit method.
  ///
  /// If it is also a `SlabImplicitResidual`, a slab gets all its nodes in one call.
  ///
  /// If it has a member function `residual_scale()` that returns a `ResidualScale`, that is the
  /// scale of the residual, also through `std::ref`, unless `add_residual_scale` sets another. A
  /// lambda that calls such an object hides the member.
  ///
  /// Without either, the residual has to be of the form \f$\dot u - R(t, u)\f$. Otherwise a step can
  /// end too early, with a wrong state and no error.
  ///
  /// @tparam Output Whether the function adds to its output, which is then set to 0 before each
  ///   call, or sets every entry of it.
  /// @param residual The function, of which the stepper keeps a copy.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if there is one already, or if the function is an empty
  ///   `std::function` or a null pointer.
  template <OutputMode Output = Accumulate, ImplicitResidual<V> F>
    requires std::copy_constructible<F>
  TimeStepper& add_implicit_residual(F residual) {
    if (implicit_.residual) core::fatal("the time stepper has an implicit residual already");
    reject_empty(residual, "implicit residual");
    add_slab_form<Output>(implicit_.slab_residual, residual, []<std::size_t Extent> {
      return SlabImplicitResidual<F, V, double, Extent>;
    });
    if constexpr (requires(std::unwrap_reference_t<F>& object) { object.residual_scale(); }) {
      static_assert(requires(std::unwrap_reference_t<F>& object) {
        { object.residual_scale() } -> ResidualScale<V>;
      }, "residual_scale() of an implicit residual has to return a ResidualScale");
      // Asked again for each step, as the scale can refer to the object that it is from.
      own_residual_scale_ = with_output<Accumulate>(
          [residual](double dt, const V& u, const V& weights, V& scale) mutable {
            std::unwrap_reference_t<F>& object = residual;
            return object.residual_scale()(dt, u, weights, scale);
          });
    }
    implicit_.residual = with_output<Output>(std::move(residual));
    return *this;
  }

  /// Sets the function that computes products of a vector with the Jacobian of the implicit
  /// residual.
  ///
  /// If it is also a `SlabJacobianVectorProduct`, a slab gets all its nodes in one call.
  ///
  /// @tparam Output Whether the function adds to its output, which is then set to 0 before each
  ///   call, or sets every entry of it.
  /// @param jvp The function, of which the stepper keeps a copy.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if there is one already, or if the function is an empty
  ///   `std::function` or a null pointer.
  template <OutputMode Output = Accumulate, JacobianVectorProduct<V> F>
    requires std::copy_constructible<F>
  TimeStepper& add_jvp(F jvp) {
    if (implicit_.jvp) core::fatal("the time stepper has a Jacobian-vector product already");
    reject_empty(jvp, "Jacobian-vector product");
    add_slab_form<Output>(implicit_.slab_jvp, jvp, []<std::size_t Extent> {
      return SlabJacobianVectorProduct<F, V, double, Extent>;
    });
    implicit_.jvp = with_output<Output>(std::move(jvp));
    return *this;
  }

  /// Sets a function that prepares for the products with the Jacobian at a new state. It can be
  /// left out.
  ///
  /// The form for one node can keep data for one state only. A slab with several nodes has as many
  /// states, so it is then called again before each product, which hardly ever saves time. For slabs,
  /// leave the setup out and compute everything in the products. Or give both functions the form for
  /// all nodes, see `SlabJacobianVectorProduct`, which needs one setup for all products at a state.
  ///
  /// A product can follow also if the setup failed, and must not read data that were not written.
  ///
  /// @param setup The function, of which the stepper keeps a copy. To share data with the function
  ///   for the products, let both refer to the same object.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if there is one already, or if the function is an empty
  ///   `std::function` or a null pointer.
  template <JacobianVectorProductSetup<V> F>
    requires std::copy_constructible<F>
  TimeStepper& add_jvp_setup(F setup) {
    if (implicit_.jvp_setup) {
      core::fatal("the time stepper has a setup for Jacobian-vector products already");
    }
    reject_empty(setup, "setup for Jacobian-vector products");
    add_slab_form<Overwrite>(implicit_.slab_jvp_setup, setup, []<std::size_t Extent> {
      return SlabJacobianVectorProductSetup<F, V, double, Extent>;
    });
    implicit_.jvp_setup = std::move(setup);
    return *this;
  }

  /// Sets the function that says how much an error in each unknown matters, for the nonlinear
  /// solver of an implicit method. It replaces the tolerances in the settings.
  ///
  /// It is called at the start of each step.
  ///
  /// @tparam Output Whether the function adds to its output, which is then set to 0 before each
  ///   call, or sets every entry of it.
  /// @param error_weights The function, of which the stepper keeps a copy.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if there is one already, or if the function is an empty
  ///   `std::function` or a null pointer.
  template <OutputMode Output = Accumulate, ErrorWeights<V> F>
    requires std::copy_constructible<F>
  TimeStepper& add_error_weights(F error_weights) {
    if (error_weights_) core::fatal("the time stepper has error weights already");
    reject_empty(error_weights, "function for the error weights");
    error_weights_ = with_output<Output>(std::move(error_weights));
    return *this;
  }

  /// Sets the function that says what makes the entries of the implicit residual comparable, for
  /// example if it contains a mass matrix or an equation without a time derivative.
  ///
  /// It replaces the scale of a residual that has one itself, see `add_implicit_residual`.
  ///
  /// It is called at the start of each step, and costs one more message there. Without any, each
  /// entry is multiplied by its error weight times the size of the step. That is right for
  /// \f$\dot u - R(t, u)\f$ only: if the entries of another residual are much smaller, for example
  /// as they are integrals over small cells, the solver takes the state at the start of the step
  /// for a solution, and `solve` returns a wrong state without an error.
  ///
  /// @tparam Output Whether the function adds to its output, which is then set to 0 before each
  ///   call, or sets every entry of it.
  /// @param residual_scale The function, of which the stepper keeps a copy.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if there is one already, or if the function is an empty
  ///   `std::function` or a null pointer.
  template <OutputMode Output = Accumulate, ResidualScale<V> F>
    requires std::copy_constructible<F>
  TimeStepper& add_residual_scale(F residual_scale) {
    if (residual_scale_) core::fatal("the time stepper has a scale of the residual already");
    reject_empty(residual_scale, "scale of the residual");
    residual_scale_ = with_output<Output>(std::move(residual_scale));
    return *this;
  }

  /// Sets what solves the equation of each implicit step.
  ///
  /// The unknowns are multiplied by the error weights before the solver takes a norm,
  /// 1 / (relative tolerance * size + absolute tolerance) for the state at the start of the step,
  /// and the residual by the error weights times the size of the step. This suits a residual of the
  /// form \f$\dot u - R(t, u)\f$. `add_error_weights` and `add_residual_scale` replace them, and so
  /// does a residual that has a scale. So the tolerances of the solver are fractions of the
  /// acceptable errors. The guess is the state at the start of the step, at each node of a slab.
  ///
  /// A solver for vectors of type `V` works only for a single node, as in `Method::backward_euler`.
  /// One that was created with `slab_layout` works for each implicit method.
  ///
  /// @param solver The solver. This object refers to it, so it has to stay at its place in memory.
  ///   Connect it to the registry as well.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if there is one already.
  template <class S>
    requires detail::StepSolver<S, V, V> || detail::StepSolver<S, V, slab_type>
  TimeStepper& add_nonlinear_solver(S& solver) {
    if (solve_nonlinear_) core::fatal("the time stepper has a nonlinear solver already");
    solves_slabs_ = detail::StepSolver<S, V, slab_type>;
    solve_nonlinear_ = [&solver](detail::NodeEquations<V>& equations, ImplicitStorage& storage,
                                 StepStatistics& statistics) {
      const auto solve = [&]<class U>(U& u, const U& weights, const U& residual_scale) {
        const auto run = [&](auto equation) -> core::Result<void, StepError> {
          return solver
              .solve(equation, u,
                     {.unknowns = &weights,
                      .residual = &residual_scale,
                      .max_step_length = std::numeric_limits<double>::infinity()})
              .transform_error([](auto /*error*/) { return StepError::nonlinear_solve_failed; });
        };
        const detail::StepEquation<V, U> equation{equations};
        if (!equations.functions.precondition) return run(equation);
        return run(detail::PreconditionedStepEquation<V, U>{equation});
      };
      auto result = [&] {
        if constexpr (detail::StepSolver<S, V, slab_type>) {
          return solve(storage.next, storage.weights, storage.residual_scale);
        } else {
          return solve(storage.next[0], storage.weights[0], storage.residual_scale[0]);
        }
      }();
      const auto& last = solver.last_statistics();
      statistics.nonlinear_iterations_last_step = static_cast<std::size_t>(last.step);
      statistics.linear_iterations_last_step = static_cast<std::size_t>(last.linear_iterations);
      statistics.nonlinear_iterations += statistics.nonlinear_iterations_last_step;
      statistics.linear_iterations += statistics.linear_iterations_last_step;
      return result;
    };
    return *this;
  }

  /// Sets a preconditioner for the linear systems of an implicit method. The nonlinear solver hands
  /// it to its linear solver.
  ///
  /// The stepper updates it before a solve, for the state at the start of the step with a time
  /// derivative of 0, from which the solver starts. It does so in the first step, in the first one
  /// after a change of a size, and when a schedule is due. In addition, if the solver fails with a
  /// preconditioner for an earlier state, another time or another shift, the stepper updates it,
  /// and solves again with the same size of the step. Only if this fails too, it takes a smaller
  /// step, with an update before each try.
  ///
  /// A slab uses the same preconditioner for each node, one after the other. So it is an
  /// approximation there, even if it is the exact inverse for backward Euler.
  ///
  /// The solver has no part in this, so a schedule of its own, such as that of
  /// `ansatz::nonlin::NewtonSolver::set_refresh_schedule`, does not matter here.
  ///
  /// By default, a state is kept until it has cost about 50 linear iterations more than a new one,
  /// see `UpdateStateIfOutdated`. If an update takes much longer than that, or much less, change
  /// this.
  ///
  /// The schedules get the statistics with the size of the step to come. All ranks have to get the
  /// same answers.
  ///
  /// ```cpp
  /// stepper.add_preconditioner(diagonal);
  /// stepper.add_preconditioner(diagonal, core::EverySteps(10), core::Always()); // or this
  ///
  /// // Or a schedule that reacts to slow solves
  /// struct AfterHardSteps {
  ///   bool is_due(const ode::StepStatistics& statistics) const {
  ///     return statistics.linear_iterations_last_step > 100;
  ///   }
  /// };
  /// ```
  ///
  /// @param preconditioner The preconditioner. This object refers to it, so it has to stay at its
  ///   place in memory. If it has vectors, connect it to the registry as well.
  /// @param state_schedule When to call its `update_state`, which includes `update_shift`. It is
  ///   asked once for each step. The stepper keeps a copy.
  /// @param shift_schedule When to call only its `update_shift`. It is asked again if a failed step
  ///   is repeated with another size. The stepper keeps a copy.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if there is one already.
  template <Preconditioner<V> P,
            core::Schedule<StepStatistics> StateSchedule = UpdateStateIfOutdated,
            core::Schedule<StepStatistics> ShiftSchedule = UpdateShiftIfOutdated>
    requires std::copy_constructible<StateSchedule> && std::copy_constructible<ShiftSchedule>
  TimeStepper& add_preconditioner(P& preconditioner, StateSchedule state_schedule = {},
                                  ShiftSchedule shift_schedule = {}) {
    if (implicit_.precondition) core::fatal("the time stepper has a preconditioner already");
    implicit_.precondition = [&preconditioner](const V& r, V& z) {
      return preconditioner.apply(r, z);
    };
    if constexpr (HasStateUpdate<P, V>) {
      updates_.state = [&preconditioner](double t, const V& u, const V& u_dot) {
        return preconditioner.update_state(t, u, u_dot);
      };
    }
    if constexpr (HasShiftUpdate<P>) {
      updates_.shift = [&preconditioner](double shift) {
        return preconditioner.update_shift(shift);
      };
    }
    updates_.is_state_due = [schedule = std::move(state_schedule)](
                                const StepStatistics& statistics) mutable {
      return schedule.is_due(statistics);
    };
    updates_.is_shift_due = [schedule = std::move(shift_schedule)](
                                const StepStatistics& statistics) mutable {
      return schedule.is_due(statistics);
    };
    return *this;
  }

  /// Sets the function that limits the size of each step, for example to keep the method stable.
  ///
  /// It is called once for each step, on all ranks, which then all take the smallest of their
  /// limits if that is less than `TimeStepperSettings::time_step`. A limit that is not a positive
  /// number is a failure. This needs no message in addition to that for the first stage. If the
  /// residual fails for the same state, the limit is still called.
  ///
  /// @param limit The function, of which the stepper keeps a copy.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if there is one already, or if the function is an empty
  ///   `std::function` or a null pointer.
  template <TimeStepLimit<V> F>
    requires std::copy_constructible<F>
  TimeStepper& add_time_step_limit(F limit) {
    if (time_step_limit_) core::fatal("the time stepper has a time step limit already");
    reject_empty(limit, "time step limit");
    time_step_limit_ = std::move(limit);
    return *this;
  }

  /// Adds a function that runs after every stage of a step, and may change the state of the stage.
  ///
  /// Limiters that keep the state positive go here.
  ///
  /// The time is that of the stage. `Method::radau_slab` calls them for the state at the end of the
  /// step only, as the solver finds all states of a step together. If there are several functions,
  /// they run in the order in which they were added, all of them also after a failure of one, and
  /// before the next evaluation.
  ///
  /// With such functions, or those of `add_step_postprocessor`, a step copies the state once more.
  ///
  /// @param postprocessor The function, of which the stepper keeps a copy.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if the function is an empty `std::function` or a null pointer.
  template <StatePostprocessor<V> F>
    requires std::copy_constructible<F>
  TimeStepper& add_stage_postprocessor(F postprocessor) {
    reject_empty(postprocessor, "stage postprocessor");
    stage_postprocessors_.push_back(std::move(postprocessor));
    return *this;
  }

  /// Adds a function that runs after every step, and may change the new state.
  ///
  /// It runs after the functions for the last stage. If it fails, the step does not count, and a
  /// smaller one is tried from the state before it. `statistics()` does not count the step yet when
  /// it runs.
  ///
  /// If there are several functions, they run in the order in which they were added, all of them
  /// also after a failure of one.
  ///
  /// @param postprocessor The function, of which the stepper keeps a copy.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if the function is an empty `std::function` or a null pointer.
  template <StatePostprocessor<V> F>
    requires std::copy_constructible<F>
  TimeStepper& add_step_postprocessor(F postprocessor) {
    reject_empty(postprocessor, "step postprocessor");
    step_postprocessors_.push_back(std::move(postprocessor));
    return *this;
  }

  /// Adds a function that reads the state whenever a schedule is due, for output and diagnostics.
  ///
  /// The schedule is asked at the start, where the number of steps is 0, and after each step. The
  /// function then gets the state after all changes, and `statistics()` counts the step.
  ///
  /// If the schedule is a `core::TimedSchedule`, such as `core::AtTimes`, steps end exactly at the
  /// times it asks for. Times that differ by rounding only, such as `0.3` and `3 * 0.1`, take one
  /// step, which ends at one of them. Times after the end time are ignored.
  ///
  /// If several functions are due, they run in the order in which they were added, all of them also
  /// after a failure of one. A failure ends the run after the step. The step is not repeated, as
  /// the functions have already seen the new state, and may have written it to a file.
  ///
  /// ```cpp
  /// stepper.add_postprocessor(write_file, core::EverySteps(100));
  /// ```
  ///
  /// @param postprocessor The function, of which the stepper keeps a copy.
  /// @param schedule When to call it. Leave it out for the start and every step. The stepper keeps
  ///   a copy.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if the function is an empty `std::function` or a null pointer.
  template <Postprocessor<V> F, core::Schedule<StepStatistics> S = core::Always>
    requires std::copy_constructible<F> && std::copy_constructible<S>
  TimeStepper& add_postprocessor(F postprocessor, S schedule = {}) {
    reject_empty(postprocessor, "postprocessor");
    scheduled_postprocessors_.push_back(
        {.run = std::move(postprocessor),
         .ask = [schedule = std::move(schedule)](const StepStatistics& statistics) mutable {
           return core::ask(schedule, statistics);
         }});
    return *this;
  }

  /// Adds a function that changes the number of unknowns whenever a schedule is due, for example as
  /// the mesh changes.
  ///
  /// The function calls `ansatz::core::MemoryRegistry::resize`. This converts all persistent vectors
  /// over the layout: the state, and those of other objects, which the function does not have to
  /// know. A preconditioner is updated before the next step, whatever its schedules say.
  ///
  /// The size of the steps stays the same, unless a function of `add_time_step_limit` asks for a
  /// smaller one. It sees the new state. Explicit steps on a finer mesh need such a limit, as they
  /// can become unstable without a failure.
  ///
  /// The schedule is asked at the start, where the number of steps is 0, and after each step. The
  /// functions of `add_step_postprocessor` have changed the state before that. Those of
  /// `add_postprocessor` run afterwards, so output has the new size. Steps end exactly at the times
  /// that a `core::TimedSchedule` asks for.
  ///
  /// ```cpp
  /// stepper.add_resize_event(refine, core::EverySteps(10));
  /// ```
  ///
  /// If several events are due, they run in the order in which they were added. A failure ends the
  /// run after the step, and later events and postprocessors do not run. The state is then what the
  /// function left.
  ///
  /// All ranks change the size together, also those whose own part stays the same. A rank with a
  /// problem still calls `resize`, and returns the failure afterwards, as the others may wait for
  /// it. If it has no new size for that, let the ranks agree first, with `core::agree_on_failure`.
  ///
  /// @param event The function, of which the stepper keeps a copy.
  /// @param schedule When to call it. The stepper keeps a copy.
  /// @return This stepper, to add more.
  /// @throws core::FatalError if the function is an empty `std::function` or a null pointer.
  /// @pre The state given to `solve` is a persistent vector, as others lose their values.
  template <ResizeEvent<V> F, core::Schedule<StepStatistics> S>
    requires std::copy_constructible<F> && std::copy_constructible<S>
  TimeStepper& add_resize_event(F event, S schedule) {
    reject_empty(event, "resize event");
    resize_events_.push_back(
        {.run = std::move(event),
         .ask = [schedule = std::move(schedule)](const StepStatistics& statistics) mutable {
           return core::ask(schedule, statistics);
         }});
    return *this;
  }

  /// Creates the vectors that the method needs. Programs call `registry.connect(stepper)` instead,
  /// which calls this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry>
  void create_storage([[maybe_unused]] Registry& registry) {
    if (settings_.method != Method::ssprk3) {
      if (implicit_storage_) return;
      const auto create = [this] {
        return slab_layout_.template create_vector<value_type>(core::Lifetime::scratch);
      };
      implicit_storage_ = std::make_unique<ImplicitStorage>(ImplicitStorage{
          .next = create(),
          .weights = create(),
          .residual_scale = create(),
          .u_dot = create(),
          .work = create()});
      return;
    }
    const std::size_t count = 2; // the state of a stage and its time derivative
    work_.reserve(count);
    while (work_.size() < count) {
      work_.push_back(layout_.template create_vector<value_type>(core::Lifetime::scratch));
    }
  }

  /// Marks the preconditioner as old, so that it is updated before the next step. The registry calls
  /// this after each change of a size.
  void after_resize() noexcept { updates_.is_missing = true; }

  /// Integrates from the start time to the end time. All ranks call it together.
  ///
  /// Each call starts at the start time, also after a failure, so set `u` again before the next one.
  ///
  /// A step that fails is repeated with a smaller size. This does not help if a function fails for
  /// a state that was already accepted: the first stage of an explicit method, the error weights,
  /// the time step limit, or a function of `add_postprocessor` or `add_resize_event`. Then the run
  /// ends at once. To find a bad state while the step can still be repeated, check it in
  /// `add_step_postprocessor`.
  ///
  /// @param[in,out] u The state at the start time, which becomes that at the end time. After a
  ///   failure or a fatal error in a step, it is the one after the last good step, at
  ///   `statistics().time`. A resize event can have changed it before it failed.
  /// @return A failure on all ranks if a function failed on one of them for an accepted state. The
  ///   first of the ranks where it failed returns the message of the function, and all others name
  ///   that rank. Also a failure if the time step limit is too small for the time to advance.
  /// @throws core::FatalError on all ranks, if a step also fails with the smallest size, with the
  ///   message of the last failure. Before the first step, if the method needs a function that was
  ///   not added, or if the stepper was not connected to the registry.
  /// @pre `u` has the layout of the stepper, and `ansatz::core::MemoryRegistry::allocate` was
  ///   called.
  core::Result<void, StepError> solve(V& u) {
    check_ready();
    statistics_ = {.time = settings_.start_time};
    time_rest_ = 0;
    reduced_step_ = std::numeric_limits<double>::infinity();
    updates_.is_missing = true;
    if (auto result = run_scheduled(u); !result) return result;
    while (statistics_.time < settings_.end_time) {
      PlannedStep planned{};
      if (auto result = step(u, planned); !result) return result;
      ++statistics_.step;
      ++statistics_.steps_since_state_update;
      statistics_.time = planned.time;
      time_rest_ = planned.time_rest;
      if (auto result = run_scheduled(u); !result) return result;
    }
    return core::ok();
  }

  /// What happened since the start of the last call of `solve`.
  ///
  /// @return The statistics, valid as long as this object.
  [[nodiscard]] const StepStatistics& statistics() const noexcept { return statistics_; }

private:
  /// The vectors of an implicit method.
  struct ImplicitStorage {
    slab_type next;           ///< The unknown states, of which the last is at the end of the step.
    slab_type weights;        ///< 1 / (acceptable error) of the unknowns.
    slab_type residual_scale; ///< 1 / (acceptable size) of the residuals.
    slab_type u_dot;          ///< The time derivatives, for the products with the Jacobian.
    slab_type work;           ///< Other time derivatives.
  };

  /// Functions that may change the state.
  using StatePostprocessors = std::vector<std::function<EvaluationResult(double, V&)>>;

  /// A function that runs between two steps, and when it does.
  ///
  /// @tparam State `V`, or `const V` if the function only reads the state.
  template <class State> struct Scheduled {
    std::function<EvaluationResult(double, State&)> run; ///< The function.
    /// Asks its schedule.
    std::function<core::ScheduleAnswer(const StepStatistics&)> ask;
  };

  /// How much longer than allowed a step may be, as a fraction of its size.
  static constexpr double rounding = 1e-6;

  /// How and when the preconditioner is updated.
  struct PreconditionerUpdates {
    /// Updates what depends on the state. Empty if there is nothing.
    std::function<EvaluationResult(double, const V&, const V&)> state;
    std::function<EvaluationResult(double)> shift; ///< Updates the shift. Empty as well.
    std::function<bool(const StepStatistics&)> is_state_due; ///< Asks the schedule for the state.
    std::function<bool(const StepStatistics&)> is_shift_due; ///< Asks the schedule for the shift.
    bool is_missing = true; ///< Whether both are due, whatever the schedules say.
    double last_shift = 0;  ///< The shift of the last update.
    double last_time = 0;   ///< The time of the last update of the state.
    /// Linear iterations for each nonlinear one in the first solve after the last update of the
    /// state. Empty before it.
    std::optional<double> new_rate;
    /// Whether a solve of this step failed with an old preconditioner.
    bool is_suspect = false;
  };

  /// Where the next step ends.
  struct PlannedStep {
    double dt;        ///< Its size.
    double time;      ///< The time after it.
    double time_rest; ///< What this time lost to rounding.
  };

  /// Checks a function that the application adds.
  ///
  /// @param function The function.
  /// @param name What it is, for the message.
  /// @throws core::FatalError if it is an empty `std::function` or a null pointer.
  template <class F>
  static void reject_empty([[maybe_unused]] const F& function,
                           [[maybe_unused]] std::string_view name) {
    if constexpr (requires { function == nullptr; }) {
      if (function == nullptr) {
        core::fatal("the " + std::string(name) + " is an empty function");
      }
    }
  }

  /// Sets the entries of an output that this rank owns to 0.
  ///
  /// @param out A vector, or one for each node of a slab.
  static void set_to_zero(auto& out) {
    if constexpr (requires { out.zero(); }) {
      out.zero();
    } else {
      for (V& node : out) node.zero();
    }
  }

  /// Stores the form of a function that takes all nodes of a slab, if there is one for as many
  /// nodes as the slabs have. A single node has nothing to share, so it does not count.
  ///
  /// @tparam Output What the function does with its output.
  /// @param[out] target Receives it.
  /// @param function The function.
  /// @param takes Tells whether the function takes spans with an extent, its template argument.
  template <class Output, class Target, class F, class Takes>
  void add_slab_form(Target& target, const F& function, [[maybe_unused]] Takes takes) const {
    const std::size_t nodes = scheme_.nodes.size();
    if (nodes < 2) return;
    const auto add = [&]<std::size_t Extent> {
      if constexpr (Takes().template operator()<Extent>()) {
        target = with_output<Output>([function](auto... spans) mutable -> EvaluationResult {
          return function(spans.template first<Extent>()...);
        });
      }
    };
    if constexpr (Takes().template operator()<std::dynamic_extent>()) {
      target = with_output<Output>(function);
    } else {
      [&]<std::size_t... I>(std::index_sequence<I...>) {
        ((nodes == I + 1 ? add.template operator()<I + 1>() : void()), ...);
      }(std::make_index_sequence<detail::max_slab_nodes>());
    }
  }

  /// Prepares a function for storage.
  ///
  /// @tparam Output What it does with its output, which is its last argument.
  /// @param function The function.
  /// @return A function that sets every entry of its output.
  template <class Output, class F> static auto with_output(F function) {
    if constexpr (std::same_as<Output, Overwrite>) {
      return function;
    } else {
      return [function = std::move(function)](auto&&... arguments) mutable -> EvaluationResult {
        set_to_zero(std::get<sizeof...(arguments) - 1>(std::tie(arguments...)));
        return function(arguments...);
      };
    }
  }

  /// Checks that something the method needs was added.
  ///
  /// @param is_there Whether it was.
  /// @param name What it is, with its article.
  /// @param add The function that adds it.
  /// @throws core::FatalError if it is missing.
  void require(bool is_there, std::string_view name, std::string_view add) const {
    if (is_there) return;
    core::fatal(std::format("the method {} needs {}: call {} before solve",
                            to_string(settings_.method), name, add));
  }

  /// Checks that everything the method needs is there.
  ///
  /// @throws core::FatalError if something is missing.
  void check_ready() const {
    switch (settings_.method) {
    case Method::ssprk3:
      require(bool(explicit_residual_), "an explicit residual", "add_explicit_residual");
      break;
    case Method::backward_euler:
    case Method::radau_slab:
      require(bool(implicit_.residual), "an implicit residual", "add_implicit_residual");
      require(bool(implicit_.jvp), "a Jacobian-vector product", "add_jvp");
      require(bool(solve_nonlinear_), "a nonlinear solver", "add_nonlinear_solver");
      require(solves_slabs_ || scheme_.nodes.size() == 1, "a solver for all nodes of a slab",
              "add_nonlinear_solver with one that was created with slab_layout()");
      break;
    }
    if (work_.empty() && !implicit_storage_) {
      core::fatal("the time stepper has no memory: connect it to the registry before solve");
    }
  }

  /// Decides on the size of the next step, which ends exactly at the next requested time if it can.
  ///
  /// It uses only numbers that are the same on all ranks.
  ///
  /// @param largest The largest step that is allowed.
  /// @return Its size and the time after it.
  [[nodiscard]] PlannedStep plan_step(double largest) const {
    const double time = statistics_.time;
    const double end = settings_.end_time;
    // A time that differs from the end by rounding is the end. If that is 0, the rounding is the one
    // of the times before.
    const double latest = end - core::detail::time_rounding(std::max(
                                    {std::abs(settings_.start_time), std::abs(time), std::abs(end)}));
    const double target = requested_time_ < latest ? requested_time_ : end;
    const double remaining = (target - time) - time_rest_;
    // The times are rounded, so the step may have to be a little longer than the others.
    if (remaining <= largest * (1 + rounding)) {
      return {.dt = remaining, .time = target, .time_rest = 0};
    }
    // Two equal steps rather than a full one and one of less than half its size.
    const double dt = remaining < 1.5 * largest ? remaining / 2 : largest;

    // A sum of many steps would add up their rounding errors. This one keeps what is lost, by the
    // algorithm TwoSum of Knuth.
    const double added = dt + time_rest_;
    const double sum = time + added;
    const double added_part = sum - time;
    return {.dt = dt,
            .time = sum,
            .time_rest = (time - (sum - added_part)) + (added - added_part)};
  }

  /// Lets all ranks agree on whether functions of the application failed on one of them.
  ///
  /// @param result What happened on this rank.
  /// @return Whether they succeeded on all ranks.
  core::Result<void, StepError> agree(EvaluationResult result) const {
    return core::agree_on_failure(
        layout_.context(), std::move(result).transform_error([](core::EvaluationError /*error*/) {
          return StepError::evaluation_failed;
        }));
  }

  /// Calls the explicit residual on all ranks, which then agree on whether it failed.
  ///
  /// @param t The time.
  /// @param u The state.
  /// @param u_dot Receives its time derivative.
  /// @return Whether it succeeded on all ranks.
  core::Result<void, StepError> evaluate(double t, const V& u, V& u_dot) {
    return agree(evaluate_here(t, u, u_dot));
  }

  /// Calls the explicit residual, without a message about failures.
  ///
  /// @param t The time.
  /// @param u The state.
  /// @param u_dot Receives its time derivative.
  /// @return Whether it succeeded on this rank.
  EvaluationResult evaluate_here(double t, const V& u, V& u_dot) {
    ++statistics_.explicit_residual_evaluations;
    return explicit_residual_(t, u, u_dot);
  }

  /// Computes what the method needs from the state at the start of a step, whatever its size.
  ///
  /// @param u The state.
  /// @return Whether it succeeded on this rank.
  EvaluationResult evaluate_start(const V& u) {
    switch (settings_.method) {
    case Method::ssprk3: return evaluate_here(statistics_.time, u, work_[1]);
    case Method::backward_euler:
    case Method::radau_slab: return weigh(u, implicit_storage_->weights);
    }
    std::unreachable();
  }

  /// Starts a step: evaluates what the method needs from the state, and the time step limit, which
  /// share their message.
  ///
  /// @param u The state.
  /// @param[in,out] largest The largest step that is allowed, which the limit may reduce.
  /// @return Whether all succeeded on all ranks.
  core::Result<void, StepError> start_step(const V& u, double& largest) {
    EvaluationResult evaluated = evaluate_start(u);
    if (!time_step_limit_) return agree(std::move(evaluated));
    ++statistics_.time_step_limit_evaluations;
    double limit = std::numeric_limits<double>::infinity();
    auto result = std::move(evaluated).and_also([&] { return limit_step(u, limit); });
    const bool failed = !result;
    // The largest of the negative limits, and whether there is a failure on any rank.
    std::array numbers{failed ? 0.0 : -limit, failed ? 1.0 : 0.0};
    const auto& communication = layout_.context().communication();
    core::detail::check_in_step(communication, core::detail::Step::maximum);
    communication.max(numbers);
    if (numbers[1] > 0) return agree(std::move(result));
    largest = std::min(largest, -numbers[0]);
    return core::ok();
  }

  /// Calls the time step limit on this rank, and checks what it says.
  ///
  /// @param u The state.
  /// @param[in,out] limit The largest step so far, which it may reduce.
  /// @return A failure if the function failed, or if its limit is not a positive number.
  EvaluationResult limit_step(const V& u, double& limit) {
    return time_step_limit_(statistics_.time, u, limit).and_then([&]() -> EvaluationResult {
      if (limit > 0) return core::ok();
      return core::recoverable(core::EvaluationError::invalid_state,
                               std::format("the time step limit is not positive: {}", limit));
    });
  }

  /// Runs the functions for a stage or a step, and lets the ranks agree on whether one failed.
  ///
  /// @param postprocessors The functions. If there are none, no message is sent.
  /// @param t The time.
  /// @param u The state.
  /// @return Whether all succeeded on all ranks.
  core::Result<void, StepError> postprocess(StatePostprocessors& postprocessors, double t, V& u) {
    if (postprocessors.empty()) return core::ok();
    EvaluationResult result = core::ok();
    for (auto& postprocessor : postprocessors) {
      result = std::move(result).and_also([&] { return postprocessor(t, u); });
    }
    return agree(std::move(result));
  }

  /// Runs what is due between two steps: the resize events, and then what reads the state. Also
  /// finds the next requested time.
  ///
  /// @param u The state at the time of the statistics.
  /// @return Whether all succeeded on all ranks.
  core::Result<void, StepError> run_scheduled(V& u) {
    requested_time_ = std::numeric_limits<double>::infinity();
    if (auto result = run_resize_events(u); !result) return result;
    return run_postprocessors(u);
  }

  /// Asks the schedule of each resize event once, and runs those that are due.
  ///
  /// The ranks agree after each of them, so that the next one starts from the same sizes.
  ///
  /// @param u The state.
  /// @return Whether all succeeded on all ranks. After a failure, the later ones do not run.
  core::Result<void, StepError> run_resize_events(V& u) {
    for (auto& event : resize_events_) {
      const core::ScheduleAnswer answer = event.ask(statistics_);
      requested_time_ = std::min(requested_time_, answer.next_time);
      if (!answer.is_due) continue;
      if (auto result = agree(event.run(statistics_.time, u)); !result) return result;
    }
    return core::ok();
  }

  /// Asks the schedule of each postprocessor once, and runs those that are due.
  ///
  /// The ranks get the same answers, so they agree only if a function ran.
  ///
  /// @param u The state at the time of the statistics.
  /// @return Whether all succeeded on all ranks.
  core::Result<void, StepError> run_postprocessors(const V& u) {
    bool any_due = false;
    EvaluationResult result = core::ok();
    for (auto& postprocessor : scheduled_postprocessors_) {
      const core::ScheduleAnswer answer = postprocessor.ask(statistics_);
      requested_time_ = std::min(requested_time_, answer.next_time);
      if (!answer.is_due) continue;
      any_due = true;
      result = std::move(result).and_also([&] { return postprocessor.run(statistics_.time, u); });
    }
    if (any_due) return agree(std::move(result));
    result.ignore();
    return core::ok();
  }

  /// Changes and accepts a new state, by the functions for the last stage and for the step.
  ///
  /// @param t The time after the step.
  /// @param next The new state.
  /// @param u Receives it, unless a function fails.
  /// @return Whether all succeeded on all ranks.
  core::Result<void, StepError> finish_step(double t, V& next, V& u) {
    if (auto result = postprocess(stage_postprocessors_, t, next); !result) return result;
    if (auto result = postprocess(step_postprocessors_, t, next); !result) return result;
    u = next;
    return core::ok();
  }

  /// Takes one step, and tries smaller ones after a failure.
  ///
  /// The ranks know the same numbers and agree on each failure, so all of them decide the same.
  ///
  /// @param u The state, which stays as it is after a failure.
  /// @param planned Receives the size of the step, and the time after it.
  /// @return A failure if no smaller step can help.
  /// @throws core::FatalError if the smallest step fails.
  core::Result<void, StepError> step(V& u, PlannedStep& planned) {
    double largest = settings_.time_step;
    if (auto result = start_step(u, largest); !result) return result;
    // Relative to the step without failures, so that a run cannot creep on with ever smaller ones.
    const double smallest =
        settings_.min_time_step > 0 ? settings_.min_time_step : 1e-6 * plan_step(largest).dt;
    planned = plan_step(std::min(largest, reduced_step_));
    statistics_.dt = planned.dt;
    if (!(planned.time > statistics_.time)) {
      return core::recoverable(StepError::time_step_too_small,
                               std::format("a step of {} does not change the time {}", planned.dt,
                                           statistics_.time));
    }
    ask_for_state_update(planned);
    for (bool is_repeated = false;; is_repeated = true) {
      auto result = try_step(u, planned, is_repeated);
      if (result) break;
      ++statistics_.rejected_steps;
      if (planned.dt <= smallest * (1 + rounding)) give_up(result.error());
      reduced_step_ = std::max(settings_.failed_step_factor * planned.dt, smallest);
      planned = plan_step(std::min(largest, reduced_step_));
      if (!(planned.time > statistics_.time)) give_up(result.error());
      statistics_.dt = planned.dt;
    }
    // Also after a step that was short for another reason. Otherwise, steps that are halved to end
    // at requested times would stay so.
    reduced_step_ *= settings_.step_growth;
    return core::ok();
  }

  /// Ends the run, as a step failed and there is no smaller one to try.
  ///
  /// @param failure What happened in the last try, whose size is in the statistics.
  /// @throws core::FatalError Always.
  [[noreturn]] void give_up(const core::Failure<StepError>& failure) const {
    core::fatal(std::format("the step from the time {} failed, also with the smallest size {}: {}",
                            statistics_.time, statistics_.dt, failure.message),
                failure.where);
  }

  /// Tries a step of a given size, after `start_step`.
  ///
  /// @param u The state, which stays as it is after a failure.
  /// @param planned The size of the step, and the time after it.
  /// @param is_repeated Whether another size was tried from the same state.
  /// @return Whether it succeeded on all ranks.
  core::Result<void, StepError> try_step(V& u, const PlannedStep& planned, bool is_repeated) {
    switch (settings_.method) {
    case Method::ssprk3: return try_ssprk3(u, planned, is_repeated);
    case Method::backward_euler:
    case Method::radau_slab: return try_implicit(u, planned);
    }
    std::unreachable();
  }

  /// Finds how much an error in each unknown matters.
  ///
  /// @param u The state.
  /// @param weights Receives 1 / (acceptable error), the same for each node.
  /// @return Whether it succeeded on this rank.
  EvaluationResult weigh(const V& u, slab_type& weights) {
    V& first = weights[0];
    const auto compute = [&]() -> EvaluationResult {
      if (error_weights_) return error_weights_(u, first);
      first.set_error_weights(u, settings_.relative_tolerance, settings_.absolute_tolerance);
      return core::ok();
    };
    EvaluationResult result = compute();
    repeat_for_nodes(weights);
    return result;
  }

  /// Copies the vector of the first node to all others.
  ///
  /// @param slab One vector for each node.
  // TODO: the scales are the same for each node, but take memory for each.
  static void repeat_for_nodes(slab_type& slab) {
    for (V& node : slab.blocks().subspan(1)) node = slab[0];
  }

  /// The shift for the preconditioner, which is the same for each node.
  ///
  /// @param planned The size of the step, and the time after it.
  /// @return How the time derivative at the last node depends on the state there.
  // TODO: one shift for each node, or a preconditioner for all nodes together, which knows how they
  // depend on each other.
  [[nodiscard]] double shift_of(const PlannedStep& planned) const {
    return scheme_.derivative.back() / planned.dt;
  }

  /// Tells the schedules of the preconditioner how much the shift would change.
  ///
  /// @param planned The size of the step, and the time after it.
  void compare_shift(const PlannedStep& planned) {
    if (updates_.is_missing) return;
    statistics_.shift_ratio_since_update = shift_of(planned) / updates_.last_shift;
  }

  /// Asks the schedule for the state of the preconditioner, once for each step. An update that is
  /// due stays so if a try fails before it.
  ///
  /// @param planned The size of the first try, and the time after it.
  void ask_for_state_update(const PlannedStep& planned) {
    if (!implicit_.precondition) return;
    updates_.is_suspect = false;
    compare_shift(planned);
    if (updates_.is_state_due(statistics_) && updates_.state) updates_.is_missing = true;
  }

  /// Tells whether the preconditioner was updated for another try than this one.
  ///
  /// @param planned The size of the step, and the time after it.
  /// @return Whether an update can change it.
  [[nodiscard]] bool is_preconditioner_old(const PlannedStep& planned) const {
    // The same time is not enough: a failed step may have ended where this one does.
    const bool is_state_old =
        updates_.state &&
        (statistics_.steps_since_state_update > 0 || updates_.last_time != planned.time);
    return is_state_old || (updates_.shift && updates_.last_shift != shift_of(planned));
  }

  /// Calls the updates of the preconditioner that are due before a try.
  ///
  /// @param u The state at the start of the step.
  /// @param planned The size of the step, and the time after it.
  /// @return Whether it succeeded on all ranks.
  core::Result<void, StepError> update_preconditioner_if_due(const V& u,
                                                             const PlannedStep& planned) {
    if (!implicit_.precondition) return core::ok();
    compare_shift(planned);
    const bool is_shift_due = updates_.is_shift_due(statistics_);
    if (updates_.is_suspect && is_preconditioner_old(planned)) updates_.is_missing = true;
    if (updates_.is_missing) return update_preconditioner(u, planned, true);
    if (is_shift_due) return update_preconditioner(u, planned, false);
    return core::ok();
  }

  /// Updates the preconditioner for a step. It uses the time derivatives.
  ///
  /// @param u The state at the start of the step.
  /// @param planned The size of the step, and the time after it.
  /// @param with_state Whether to update what depends on the state, and not only the shift.
  /// @return Whether it succeeded on all ranks.
  core::Result<void, StepError> update_preconditioner(const V& u, const PlannedStep& planned,
                                                      bool with_state) {
    const bool updates_state = with_state && updates_.state;
    const double shift = shift_of(planned);
    EvaluationResult result = core::ok();
    if (updates_state) {
      V& u_dot = implicit_storage_->u_dot[0];
      u_dot.zero(); // The solver starts from u.
      ++statistics_.state_updates;
      result = std::move(result).and_also([&] { return updates_.state(planned.time, u, u_dot); });
    }
    if (updates_.shift) {
      ++statistics_.shift_updates;
      result = std::move(result).and_also([&] { return updates_.shift(shift); });
    }
    updates_.is_missing = true; // until all ranks have succeeded
    if (updates_state || updates_.shift) {
      if (auto agreed = agree(std::move(result)); !agreed) return agreed;
    } else {
      result.ignore();
    }
    updates_.is_missing = false;
    updates_.last_shift = shift;
    if (updates_state) updates_.last_time = planned.time;
    statistics_.shift_ratio_since_update = 1;
    if (updates_state) {
      statistics_.steps_since_state_update = 0;
      statistics_.extra_linear_iterations = 0;
      updates_.new_rate.reset();
    }
    return core::ok();
  }

  /// Adds up what the last solve, which succeeded, took longer than one with a new preconditioner.
  void count_extra_iterations() {
    const auto nonlinear = static_cast<double>(statistics_.nonlinear_iterations_last_step);
    const auto linear = static_cast<double>(statistics_.linear_iterations_last_step);
    if (!updates_.state || nonlinear == 0) return;
    if (!updates_.new_rate) updates_.new_rate = linear / nonlinear;
    statistics_.extra_linear_iterations += linear - *updates_.new_rate * nonlinear;
  }

  /// Tries a step with an implicit method.
  ///
  /// @param u The state, which stays as it is after a failure.
  /// @param planned The size of the step, and the time after it.
  /// @return Whether it succeeded on all ranks.
  core::Result<void, StepError> try_implicit(V& u, const PlannedStep& planned) {
    slab_type& weights = implicit_storage_->weights; // from evaluate_start
    slab_type& residual_scale = implicit_storage_->residual_scale;
    // TODO: notice a scale that does not fit, once in each solve: a product of the Jacobian with the
    // acceptable errors, times the scale, should have an entry of about 1 or more.
    if (const auto& scale_of = residual_scale_ ? residual_scale_ : own_residual_scale_) {
      auto scaled = agree(scale_of(planned.dt, u, weights[0], residual_scale[0]));
      if (!scaled) return scaled;
      repeat_for_nodes(residual_scale);
    } else {
      residual_scale = static_cast<value_type>(planned.dt) * weights;
    }

    auto updated = update_preconditioner_if_due(u, planned);
    if (!updated) return updated;

    auto solved = solve_step(u, planned);
    if (!solved && implicit_.precondition && is_preconditioner_old(planned)) {
      // The preconditioner may be the reason. Smaller steps get a new one at once, so only one try
      // in each step takes two solves.
      updates_.is_suspect = true;
      ++statistics_.rejected_steps;
      updated = update_preconditioner(u, planned, true);
      if (!updated) return updated;
      solved = solve_step(u, planned);
    }
    if (!solved) return solved;
    count_extra_iterations();
    return finish_step(planned.time, implicit_storage_->next.blocks().back(), u);
  }

  /// Solves the equations of an implicit step, with the scales in `implicit_storage_`.
  ///
  /// @param u The state at the start of the step, which is the guess for each node.
  /// @param planned The size of the step, and the time after it.
  /// @return Whether it succeeded on all ranks. The solution is in `implicit_storage_->next`.
  core::Result<void, StepError> solve_step(const V& u, const PlannedStep& planned) {
    // After a failure, the solver leaves any state behind, so it does not work on that of the user.
    for (V& node : implicit_storage_->next.blocks()) node = u;
    detail::NodeEquations<V> equations{.functions = implicit_,
                                       .scheme = scheme_,
                                       .end = planned.time,
                                       .dt = planned.dt,
                                       .start = u,
                                       .u_dot = implicit_storage_->u_dot.blocks(),
                                       .work = implicit_storage_->work.blocks()};
    auto solved = solve_nonlinear_(equations, *implicit_storage_, statistics_);
    statistics_.implicit_residual_evaluations += equations.counts.residual;
    statistics_.jvp_setup_evaluations += equations.counts.jvp_setup;
    statistics_.jvp_evaluations += equations.counts.jvp;
    return solved;
  }

  /// Tries a step with `Method::ssprk3`.
  ///
  /// @param u The state, which stays as it is after a failure.
  /// @param planned The size of the step, and the time after it.
  /// @param is_repeated Whether another size was tried from the same state.
  /// @return Whether it succeeded on all ranks.
  core::Result<void, StepError> try_ssprk3(V& u, const PlannedStep& planned, bool is_repeated) {
    const auto number = [](double x) { return static_cast<value_type>(x); };
    V& stage = work_[0];
    V& u_dot = work_[1]; // that of u, from evaluate_start

    const double t = statistics_.time;
    if (is_repeated) { // u_dot may be that of a later stage
      if (auto result = evaluate(t, u, u_dot); !result) return result;
    }
    const double dt = planned.dt;
    stage = u + number(dt) * u_dot;
    if (auto result = postprocess(stage_postprocessors_, planned.time, stage); !result) {
      return result;
    }
    if (auto result = evaluate(planned.time, stage, u_dot); !result) return result;
    stage = number(3.0 / 4) * u + number(1.0 / 4) * stage + number(dt / 4) * u_dot;
    if (auto result = postprocess(stage_postprocessors_, t + dt / 2, stage); !result) return result;
    if (auto result = evaluate(t + dt / 2, stage, u_dot); !result) return result;

    // A function that changes the new state can fail, so it works on a copy.
    const bool is_changed = !stage_postprocessors_.empty() || !step_postprocessors_.empty();
    V& next = is_changed ? stage : u;
    next = number(1.0 / 3) * u + number(2.0 / 3) * stage + number(2 * dt / 3) * u_dot;
    return is_changed ? finish_step(planned.time, stage, u) : core::ok();
  }

  TimeStepperSettings settings_; ///< The options.
  layout_type layout_;           ///< Size of the state.
  detail::ImplicitScheme scheme_; ///< The implicit method. Unused by an explicit one.
  linalg::BlockLayout<layout_type> slab_layout_; ///< Size of the unknowns of an implicit step.
  StepStatistics statistics_;    ///< What happened so far.
  /// What the time in the statistics lost to rounding: the exact sum of all steps is
  /// `statistics_.time + time_rest_`.
  double time_rest_ = 0;
  /// The largest step that is allowed after a failure. It grows back with each step, beyond the
  /// time step in the settings. Infinity if nothing failed so far.
  double reduced_step_ = std::numeric_limits<double>::infinity();
  /// The first time that a schedule asks for, or infinity.
  double requested_time_ = std::numeric_limits<double>::infinity();
  /// Computes the time derivative. Empty if it was not added.
  std::function<EvaluationResult(double, const V&, V&)> explicit_residual_;
  detail::ImplicitFunctions<V> implicit_; ///< The residual of implicit methods. Empty until added.
  PreconditionerUpdates updates_;         ///< Those of the preconditioner. Unused without one.
  /// Computes the error weights. Empty if they follow from the settings.
  std::function<EvaluationResult(const V&, V&)> error_weights_;
  /// Computes the scale of the residual. Empty if none was added.
  std::function<EvaluationResult(double, const V&, const V&, V&)> residual_scale_;
  /// The same, from the implicit residual itself. If both are empty, the scale is that for
  /// \f$\dot u - R(t, u)\f$.
  std::function<EvaluationResult(double, const V&, const V&, V&)> own_residual_scale_;
  /// Calls the nonlinear solver with the scales of the unknowns and the residual, and counts its
  /// iterations. Empty if none was added.
  std::function<core::Result<void, StepError>(detail::NodeEquations<V>&, ImplicitStorage&,
                                              StepStatistics&)>
      solve_nonlinear_;
  bool solves_slabs_ = false; ///< Whether that solver takes several nodes.
  /// Limits the size of a step. Empty if it was not added.
  std::function<EvaluationResult(double, const V&, double&)> time_step_limit_;
  StatePostprocessors stage_postprocessors_; ///< Run after every stage.
  StatePostprocessors step_postprocessors_;  ///< Run after every step, before it counts.
  std::vector<Scheduled<V>> resize_events_; ///< Change the size when due.
  std::vector<Scheduled<const V>> scheduled_postprocessors_; ///< Read the state when due.
  /// Vectors of an explicit method. Empty until it is connected.
  std::vector<V> work_;
  /// Vectors of an implicit method. Null until it is connected.
  std::unique_ptr<ImplicitStorage> implicit_storage_;
};

/// Finds the type of the vectors from the layout. Their numbers are of type `double`.
template <class L>
TimeStepper(const TimeStepperSettings&, const L&)
    -> TimeStepper<std::remove_cvref_t<
        decltype(std::declval<const L&>().template create_vector<double>(core::Lifetime::scratch))>>;

} // namespace ansatz::ode
