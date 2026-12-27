/// @file
/// What a time stepper needs from a solver for nonlinear equations.
#pragma once

#include <ansatz/core/result.hpp>

#include <concepts>
#include <cstddef>

namespace ansatz::ode {

/// A solver for the nonlinear equations \f$G(u) = 0\f$ of implicit methods, such as
/// `ansatz::nonlin::NewtonSolver`.
///
/// - `solver.solve(equation, u, {.unknowns = d, .residual = s, .max_step_length = l})` starts from the guess `u` and
///   improves it. The equation has the functions of `ansatz::nonlin::NonlinearEquation`. If the
///   stepper has a preconditioner, it is also an `ansatz::nonlin::PreconditionedEquation`. `d` and
///   `s` point to vectors: the solver multiplies each entry of the unknowns, and each one of the
///   residual, by that of its vector before it takes a norm.
///   `l` is the longest step if the options of the solver set none. The stepper passes infinity, as
///   `d` is 1 / (acceptable error), and a useful step is much longer than that.
/// - It returns a `ansatz::core::Result<void, EC>` with an error code of the solver. All ranks call
///   it together, and either all succeed or all fail. After a failure, `u` may be any state.
/// - `solver.last_statistics()` describes the last solve, also if it failed. `step` is the number
///   of iterations, and `linear_iterations` that of the linear solver over all of them.
///
/// @tparam S Type of the solver.
/// @tparam E Type of the equation.
/// @tparam V Type of the vectors.
template <class S, class E, class V>
concept NonlinearSolver = requires(S& solver, E& equation, V& u, const V* scale) {
  {
    solver.solve(equation, u, {.unknowns = scale, .residual = scale, .max_step_length = 1.0})
  } -> core::detail::Status;
  { solver.last_statistics().step } -> std::convertible_to<std::size_t>;
  { solver.last_statistics().linear_iterations } -> std::convertible_to<std::size_t>;
};

} // namespace ansatz::ode
