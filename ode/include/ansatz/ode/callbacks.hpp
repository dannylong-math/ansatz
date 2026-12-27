/// @file
/// The functions that an application gives to a time stepper.
///
/// They all follow the same rules:
///
/// - Inputs come first and are `const`, outputs come last.
/// - Data beyond the arguments belongs to the function object, for example in the captures of a
///   lambda.
/// - They return an `ansatz::ode::EvaluationResult`: `ansatz::core::ok()`, or
///   `ansatz::core::recoverable(...)` if they could not compute the output. For a problem that no
///   smaller step can solve, they call `ansatz::core::fatal`.
///
/// All ranks call them together. A failure on one rank is not known to the others until the stepper
/// tells them, so a function that communicates must do all of its communication also after a
/// failure, and then return the first one. Otherwise the other ranks wait forever.
/// `ansatz::core::Result::and_also` joins two steps in this way.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>

#include <concepts>
#include <cstddef>
#include <span>

namespace ansatz::ode {

namespace detail {

// Stands for all arguments of a function, to find those that take anything. Such a generic function
// is written for one node, although its declaration also accepts the spans of a slab.
struct AnyArgument {};

} // namespace detail

/// What a function given to a time stepper returns.
using EvaluationResult = core::Result<void, core::EvaluationError>;

/// Computes the time derivative of the state: \f$\dot u = R(t, u)\f$.
///
/// For a time `t` and vectors `u` and `u_dot`, `residual(t, u, u_dot)` reads `u` and writes
/// `u_dot`. If it needs ghost values of `u`, it refreshes them itself, which works for a `const`
/// vector.
///
/// ```cpp
/// // u' = -k u
/// const auto decay = [k](double, const Vector& u, Vector& u_dot) -> ode::EvaluationResult {
///   u_dot += -k * u; // u_dot is 0 before the call, see ode::Accumulate
///   return core::ok();
/// };
/// ```
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class F, class V, class Time = double>
concept ExplicitResidual =
    core::DistributedVector<V> && requires(F& residual, Time t, const V& u, V& u_dot) {
      { residual(t, u, u_dot) } -> std::same_as<EvaluationResult>;
    };

/// Computes the residual of an equation in the general form \f$F(t, u, \dot u) = 0\f$.
///
/// For a time `t` and vectors `u`, `u_dot` and `out`, `residual(t, u, u_dot, out)` reads the state
/// `u` and its time derivative `u_dot`, and writes \f$F\f$ to `out`. All terms are computed in one
/// function, so those that need the same intermediate results can share them.
///
/// The time stepper decides what `u_dot` is. The function does not depend on the method.
///
/// Ghost values of `u` and `u_dot` are not up to date. The function refreshes those that it needs.
///
/// ```cpp
/// // u' = -k u^2, one number per entry
/// const auto residual = [k](double, const Vector& u, const Vector& u_dot,
///                           Vector& out) -> ode::EvaluationResult {
///   for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
///     const double x = u.owned_values()[i];
///     out.owned_values()[i] += u_dot.owned_values()[i] + k * x * x;
///   }
///   return core::ok();
/// };
/// ```
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class F, class V, class Time = double>
concept ImplicitResidual =
    core::DistributedVector<V> &&
    requires(F& residual, Time t, const V& u, const V& u_dot, V& out) {
      { residual(t, u, u_dot, out) } -> std::same_as<EvaluationResult>;
    };

/// Prepares for several products with the Jacobian of an `ImplicitResidual` at one state.
///
/// `setup(t, u, u_dot)` can compute and keep what all products for this state need. The function
/// for the products is called with the same `t`, `u` and `u_dot` until the next setup.
///
/// For a slab with several nodes, there is a setup before each product, unless both take all nodes in
/// one call, see `SlabJacobianVectorProductSetup`.
///
/// A product can follow also if the setup failed, as other ranks may wait for its messages. Its
/// result is then not used, but it must not read data that the setup did not write.
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class F, class V, class Time = double>
concept JacobianVectorProductSetup =
    core::DistributedVector<V> && requires(F& setup, Time t, const V& u, const V& u_dot) {
      { setup(t, u, u_dot) } -> std::same_as<EvaluationResult>;
    };

/// Computes how an `ImplicitResidual` changes with the state and its time derivative.
///
/// `jvp(t, u, u_dot, v, v_dot, out)` writes
///
/// \f[ \frac{\partial F}{\partial u} v + \frac{\partial F}{\partial \dot u} \dot v \f]
///
/// to `out`, for the state `u` and time derivative `u_dot` of the last
/// `JacobianVectorProductSetup`. The time stepper knows how `v_dot` follows from `v`. So there is no factor that depends on the
/// size of the step, and the function does not depend on the method.
///
/// Ghost values of the four inputs are not up to date.
///
/// ```cpp
/// // For the example at ImplicitResidual: F = u_dot + k u^2
/// const auto jvp = [k](double, const Vector& u, const Vector&, const Vector& v,
///                      const Vector& v_dot, Vector& out) -> ode::EvaluationResult {
///   for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
///     out.owned_values()[i] +=
///         v_dot.owned_values()[i] + 2 * k * u.owned_values()[i] * v.owned_values()[i];
///   }
///   return core::ok();
/// };
/// ```
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class F, class V, class Time = double>
concept JacobianVectorProduct =
    core::DistributedVector<V> &&
    requires(F& jvp, Time t, const V& u, const V& u_dot, const V& v, const V& v_dot, V& out) {
      { jvp(t, u, u_dot, v, v_dot, out) } -> std::same_as<EvaluationResult>;
    };

/// An `ImplicitResidual` that can also compute the residuals at all nodes of a time slab in one call.
///
/// `residual(t, u, u_dot, out)` gets spans with one time or vector for each node, and means the same
/// as a call for each of them. So the function can compute once what the nodes share, or work on all
/// of them in one loop over the cells. It is optional: a function object has it as a second
/// `operator()`, and the time stepper uses it for each slab with more than one node.
///
/// ```cpp
/// struct Decay { // u' = -k u
///   ode::EvaluationResult operator()(double, const Vector& u, const Vector& u_dot,
///                                    Vector& out) const {
///     out += u_dot + k * u;
///     return core::ok();
///   }
///   ode::EvaluationResult operator()(std::span<const double> t, std::span<const Vector> u,
///                                    std::span<const Vector> u_dot, std::span<Vector> out) const {
///     for (std::size_t node = 0; node < t.size(); ++node) out[node] += u_dot[node] + k * u[node];
///     return core::ok();
///   }
///   double k;
/// };
/// ```
///
/// The spans and the numbers in their vectors are valid until the function returns.
///
/// A function that communicates finishes all nodes also after a failure of one.
///
/// If the parameters or the result of the second form have other types, it is not used, and nothing
/// reports that. To check it, write
/// `static_assert(ansatz::ode::SlabImplicitResidual<Decay, Vector>)`, or compare the number of calls
/// in `StepStatistics`. A generic function whose parameters are all `auto` does not count as having
/// this form, and gets one node at a time. Such a function has to state its result type.
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
/// @tparam Extent Number of nodes if the spans have it in their type. A function for a fixed number
///   is used for slabs with as many nodes only.
template <class F, class V, class Time = double, std::size_t Extent = std::dynamic_extent>
concept SlabImplicitResidual =
    ImplicitResidual<F, V, Time> &&
    requires(F& residual, std::span<const Time, Extent> t, std::span<const V, Extent> u,
             std::span<V, Extent> out) {
      { residual(t, u, u, out) } -> std::same_as<EvaluationResult>;
    } && !requires(F& residual, detail::AnyArgument any) { residual(any, any, any, any); };

/// A `JacobianVectorProductSetup` that can also prepare for all nodes of a time slab in one call.
///
/// `setup(t, u, u_dot)` gets spans as `SlabImplicitResidual` does, which also says how to check that
/// this form is found. It is used only together with a `SlabJacobianVectorProduct`, which then finds
/// the data of all nodes.
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
/// @tparam Extent Number of nodes if the spans have it in their type.
template <class F, class V, class Time = double, std::size_t Extent = std::dynamic_extent>
concept SlabJacobianVectorProductSetup =
    JacobianVectorProductSetup<F, V, Time> &&
    requires(F& setup, std::span<const Time, Extent> t, std::span<const V, Extent> u) {
      { setup(t, u, u) } -> std::same_as<EvaluationResult>;
    } && !requires(F& setup, detail::AnyArgument any) { setup(any, any, any); };

/// A `JacobianVectorProduct` that can also compute the products at all nodes of a time slab in one
/// call.
///
/// `jvp(t, u, u_dot, v, v_dot, out)` gets spans as `SlabImplicitResidual` does, which also says how
/// to check that this form is found. If there is a setup too, but not as a
/// `SlabJacobianVectorProductSetup`, only the form for one node is used, with a setup before each
/// product.
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
/// @tparam Extent Number of nodes if the spans have it in their type.
template <class F, class V, class Time = double, std::size_t Extent = std::dynamic_extent>
concept SlabJacobianVectorProduct =
    JacobianVectorProduct<F, V, Time> &&
    requires(F& jvp, std::span<const Time, Extent> t, std::span<const V, Extent> u,
             std::span<V, Extent> out) {
      { jvp(t, u, u, u, u, out) } -> std::same_as<EvaluationResult>;
    } && !requires(F& jvp, detail::AnyArgument any) { jvp(any, any, any, any, any, any); };

/// A `Preconditioner` that has data for one state, which are expensive to compute.
///
/// `p.update_state(t, u, u_dot)` computes them for the time, the state and its time derivative at
/// which the solver starts. The derivatives of an `ImplicitResidual` with respect to `u` and
/// `u_dot` at this state go here.
///
/// @tparam P Type of the preconditioner.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class P, class V, class Time = double>
concept HasStateUpdate = requires(P& p, Time t, const V& u, const V& u_dot) {
  { p.update_state(t, u, u_dot) } -> std::same_as<EvaluationResult>;
};

/// A `Preconditioner` that depends on the size of the step.
///
/// `p.update_shift(shift)` sets the factor \f$\sigma\f$ in the definition of `Preconditioner`.
/// After `update_state`, it is always called too, even with the same shift.
///
/// @tparam P Type of the preconditioner.
/// @tparam Time Type of the shift, which is 1 / time.
template <class P, class Time = double>
concept HasShiftUpdate = requires(P& p, Time shift) {
  { p.update_shift(shift) } -> std::same_as<EvaluationResult>;
};

/// An object that roughly solves linear systems with the Jacobian of an implicit step, so that the
/// linear solver needs fewer iterations.
///
/// `p.apply(r, z)` sets every entry of `z` that this rank owns to a rough solution of
///
/// \f[
///   \left(\frac{\partial F}{\partial u} + \sigma \frac{\partial F}{\partial \dot u}\right) z = r
/// \f]
///
/// for an `ImplicitResidual` \f$F\f$. The shift \f$\sigma\f$ says how the time derivative follows
/// from the state. For the backward Euler method, it is 1 / (size of the step), and for a slab, a
/// larger number that takes the place of the different ones at its nodes.
///
/// Two functions are optional: `update_state`, see `HasStateUpdate`, and `update_shift`, see
/// `HasShiftUpdate`. They are separate because the size of the step changes often, and the part of
/// a preconditioner that depends on the state only is usually the expensive one. The time stepper
/// calls them only from time to time, as an old preconditioner often still works.
///
/// ```cpp
/// // u' = -k u^2 for each number on its own, for which this is exact
/// struct Diagonal {
///   ode::EvaluationResult update_state(double, const Vector& u, const Vector&) {
///     slope = 2 * k * u;
///     return core::ok();
///   }
///   ode::EvaluationResult update_shift(double new_shift) {
///     shift = new_shift;
///     return core::ok();
///   }
///   ode::EvaluationResult apply(const Vector& r, Vector& z) {
///     for (std::size_t i = 0; i < r.owned_values().size(); ++i) {
///       z.owned_values()[i] = r.owned_values()[i] / (slope.owned_values()[i] + shift);
///     }
///     return core::ok();
///   }
///   double k;
///   Vector slope;
///   double shift = 0;
/// };
/// ```
///
/// @tparam P Type of the preconditioner.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class P, class V, class Time = double>
concept Preconditioner =
    core::DistributedVector<V> &&
    requires(P& p, const V& r, V& z) {
      { p.apply(r, z) } -> std::same_as<EvaluationResult>;
    } &&
    // An update with a wrong type is a mistake, and not the same as none. The second line of each
    // finds other parameters, but not in templates and overloaded functions.
    (HasStateUpdate<P, V, Time> ||
     !(requires { &P::update_state; } ||
       requires(P& p, Time t, const V& u, const V& u_dot) { p.update_state(t, u, u_dot); })) &&
    (HasShiftUpdate<P, Time> ||
     !(requires { &P::update_shift; } || requires(P& p, Time shift) { p.update_shift(shift); }));

/// Says how much an error in each unknown matters, in place of the tolerances in the settings.
///
/// `error_weights(u, weights)` sets each entry of `weights` to 1 / (acceptable error of that entry
/// of the state `u`), which is positive and finite. An entry that is left at 0 is not checked at
/// all, which nothing reports. Use it if the unknowns have different units:
///
/// ```cpp
/// // Pairs of a density, in kg/m^3, and an energy, in J/m^3
/// const auto weights = [](const Vector& u, Vector& weights) -> ode::EvaluationResult {
///   for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
///     const double absolute = i % 2 == 0 ? 1e-6 : 0.1;
///     weights.owned_values()[i] += 1 / (1e-3 * std::abs(u.owned_values()[i]) + absolute);
///   }
///   return core::ok();
/// };
/// ```
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
template <class F, class V>
concept ErrorWeights =
    core::DistributedVector<V> && requires(F& error_weights, const V& u, V& weights) {
      { error_weights(u, weights) } -> std::same_as<EvaluationResult>;
    };

/// Says what makes the entries of an `ImplicitResidual` comparable, if that is not the error
/// weights times the size of the step.
///
/// `residual_scale(dt, u, weights, scale)` gets the size of the step, the state at its start and
/// the error weights. It sets each entry of `scale` to about 1 / (acceptable size of that entry of
/// the residual), which is positive and finite. An entry that is left at 0 is not checked at all,
/// which nothing reports.
///
/// - For a residual \f$M \dot u - R(t, u)\f$ with a diagonal mass matrix, that is `dt * weights`
///   divided by its diagonal. An integral over a cell has such a matrix, with the volume in it.
/// - For an equation without a time derivative, such as \f$0 = z - g(t)\f$, it is `weights`
///   divided by the derivative of the equation with respect to its unknown, without `dt`.
///
/// The object of a residual can have it as the result of a member function `residual_scale()`. Then
/// `TimeStepper::add_implicit_residual` finds it.
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the size of the step.
template <class F, class V, class Time = double>
concept ResidualScale =
    core::DistributedVector<V> &&
    requires(F& residual_scale, Time dt, const V& u, const V& weights, V& scale) {
      { residual_scale(dt, u, weights, scale) } -> std::same_as<EvaluationResult>;
    };

/// Says that a function adds to its output, which is therefore set to 0 before each call.
///
/// This holds for the entries that a rank owns. Ghost entries are left as they are.
struct Accumulate {};

/// Says that a function sets every entry of its output, which saves setting it to 0 before.
///
/// The output holds arbitrary numbers before the call.
struct Overwrite {};

/// What a function does with its output: `Accumulate` or `Overwrite`.
template <class T>
concept OutputMode = std::same_as<T, Accumulate> || std::same_as<T, Overwrite>;

/// Says how large the next step may be, for example to keep an explicit method stable.
///
/// `limit(t, u, dt_max)` gets the time and the state at the start of the step, and sets `dt_max` to
/// the largest step, a positive number. Before the call, `dt_max` is infinity, which means no
/// limit, so a rank without cells leaves it as it is.
///
/// Each rank looks at its own part of the state only. The stepper takes the smallest limit of all.
///
/// ```cpp
/// const auto limit = [&](double, const Vector& u, double& dt_max) -> ode::EvaluationResult {
///   for (double speed : u.owned_values()) dt_max = std::min(dt_max, dx / std::abs(speed));
///   return core::ok();
/// };
/// ```
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class F, class V, class Time = double>
concept TimeStepLimit =
    core::DistributedVector<V> && requires(F& limit, Time t, const V& u, Time& dt_max) {
      { limit(t, u, dt_max) } -> std::same_as<EvaluationResult>;
    };

/// Works on the state after a stage or a step, and may change it, for example to keep it positive.
///
/// `postprocessor(t, u)` gets the time and the state. A change is only seen by functions that run
/// later. Ghost values are not up to date, neither before nor after a change, so every function
/// refreshes those that it needs.
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class F, class V, class Time = double>
concept StatePostprocessor =
    core::DistributedVector<V> && requires(F& postprocessor, Time t, V& u) {
      { postprocessor(t, u) } -> std::same_as<EvaluationResult>;
    };

/// Changes the number of unknowns between two steps, for example to refine a mesh where the state
/// needs it.
///
/// `event(t, u)` gets the time and the state, decides on the new size, and calls
/// `ansatz::core::MemoryRegistry::resize` for each layout that changes. This also converts `u`,
/// which stays the same object. Ghost values of `u` are not up to date.
///
/// ```cpp
/// const auto refine = [&](double, Vector& u) -> ode::EvaluationResult {
///   const core::Shape shape = choose_size(u);
///   registry.resize(layout, shape, transfer); // transfer(from, to) converts one vector
///   layout.replace_neighbors(find_neighbors()); // only if there are ghost values
///   return core::ok();
/// };
/// ```
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class F, class V, class Time = double>
concept ResizeEvent = core::DistributedVector<V> && requires(F& event, Time t, V& u) {
  { event(t, u) } -> std::same_as<EvaluationResult>;
};

/// Reads the state of a run, for output and diagnostics.
///
/// `postprocessor(t, u)` gets the time and the state. A function that could change the state does
/// not satisfy it. Refreshing the ghost values of `u` is allowed.
///
/// ```cpp
/// const auto print_norm = [](double t, const Vector& u) -> ode::EvaluationResult {
///   const double norm = u.norm(); // on all ranks
///   if (u.layout().context().communication().rank() == 0) std::println("{} {}", t, norm);
///   return core::ok();
/// };
/// ```
///
/// @tparam F Type of the function.
/// @tparam V Type of the vectors.
/// @tparam Time Type of the time.
template <class F, class V, class Time = double>
concept Postprocessor =
    core::DistributedVector<V> && requires(F& postprocessor, Time t, const V& u) {
      { postprocessor(t, u) } -> std::same_as<EvaluationResult>;
    };

} // namespace ansatz::ode
