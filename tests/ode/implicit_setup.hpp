// What the tests of implicit time stepping share.
#pragma once

#include <ansatz/core/result.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "stepper_setup.hpp"

#include <cstddef>

// Two numbers with everything that an implicit stepper needs.
template <class T>
struct ImplicitSetup : Setup<T> {
  using Vector = ansatz::linalg::Vector<T>;

  explicit ImplicitSetup(const ansatz::nonlin::NewtonSettings& settings = {})
      : newton(settings, this->layout) {
    newton.add_linear_solver(gmres);
  }

  // Adds the solver, allocates, and sets both numbers.
  void connect_and_start(ansatz::ode::TimeStepper<Vector>& stepper, T first, T second) {
    stepper.add_nonlinear_solver(newton);
    this->registry.connect(gmres);
    this->registry.connect(newton);
    Setup<T>::start_from(stepper, first, second);
  }

  ansatz::linalg::Gmres<Vector> gmres{{.start_from_zero = true}, this->layout};
  ansatz::nonlin::NewtonSolver<Vector> newton;
};

// The residual f(t, u, u') for each number on its own.
template <class T, class F>
auto implicit_entrywise(F f) {
  using Vector = ansatz::linalg::Vector<T>;
  return [f](double t, const Vector& u, const Vector& u_dot, Vector& out) -> ansatz::ode::EvaluationResult {
    for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
      out.owned_values()[i] += static_cast<T>(f(t, u.owned_values()[i], u_dot.owned_values()[i]));
    }
    return ansatz::core::ok();
  };
}

// The Jacobian action f(t, u, v, v') for each number on its own.
template <class T, class F>
auto jvp_entrywise(F f) {
  using Vector = ansatz::linalg::Vector<T>;
  return [f](double t, const Vector& u, const Vector& /*u_dot*/, const Vector& v, const Vector& v_dot,
             Vector& out) -> ansatz::ode::EvaluationResult {
    for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
      out.owned_values()[i] += static_cast<T>(
          f(t, u.owned_values()[i], v.owned_values()[i], v_dot.owned_values()[i]));
    }
    return ansatz::core::ok();
  };
}
