/// @file
/// The nonlinear equation that an implicit method solves in each step.
#pragma once

#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/ode/callbacks.hpp>

#include <cstddef>
#include <functional>

namespace ansatz::ode::detail {

// The functions of an equation F(t, u, u_dot) = 0. All of them set every entry of their output.
template <core::DistributedVector V> struct ImplicitFunctions {
  std::function<EvaluationResult(double, const V&, const V&, V&)> residual;
  std::function<EvaluationResult(double, const V&, const V&)> jvp_setup; // or empty
  std::function<EvaluationResult(double, const V&, const V&, const V&, const V&, V&)> jvp;
  std::function<EvaluationResult(const V&, V&)> precondition; // or empty
};

// How often each of them was called.
struct ImplicitCounts {
  std::size_t residual = 0;
  std::size_t jvp_setup = 0;
  std::size_t jvp = 0;
};

// The equation F(t, u, (u - start) / dt) = 0 of a step with the backward Euler method. It is an
// ansatz::nonlin::NonlinearEquation.
//
// TODO: several nodes in time, which depend on each other through the time derivatives.
template <core::DistributedVector V> struct StepEquation {
  using Number = typename V::value_type;

  EvaluationResult residual(const V& u, V& out) {
    ++counts.residual;
    differentiate(u, work);
    return functions.residual(time, u, work, out);
  }
  EvaluationResult jvp_setup(const V& u) {
    differentiate(u, u_dot);
    if (!functions.jvp_setup) return core::ok();
    ++counts.jvp_setup;
    return functions.jvp_setup(time, u, u_dot);
  }
  EvaluationResult jvp(const V& u, const V& v, V& out) {
    ++counts.jvp;
    work = static_cast<Number>(1 / dt) * v;
    return functions.jvp(time, u, u_dot, v, work, out);
  }
  void differentiate(const V& u, V& derivative) const {
    const auto shift = static_cast<Number>(1 / dt);
    derivative = shift * u - shift * start;
  }

  ImplicitFunctions<V>& functions;
  double time; // at the end of the step
  double dt;
  const V& start; // the state at the start of the step
  V& u_dot;       // belongs to the state of the last jvp_setup, whatever else is called after it
  V& work;
  ImplicitCounts counts{};
};

// The same with a preconditioner, as an ansatz::nonlin::PreconditionedEquation. The stepper updates
// it before the solve, and not the solver. So it is no ansatz::nonlin::PreconditionerSetup, and the
// schedule of a solver does not apply to it.
template <core::DistributedVector V> struct PreconditionedStepEquation : StepEquation<V> {
  EvaluationResult precondition(const V& r, V& z) { return this->functions.precondition(r, z); }
};

} // namespace ansatz::ode::detail
