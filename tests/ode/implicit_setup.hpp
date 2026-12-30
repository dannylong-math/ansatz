// What the tests of implicit time stepping share.
#pragma once

#include <ansatz/core/result.hpp>
#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "stepper_setup.hpp"

#include <cstddef>
#include <functional>
#include <vector>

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

// Two numbers with a stepper for any implicit method, whose solver takes all nodes of a slab at once.
template <class T>
struct SlabSetup : Setup<T> {
  using Vector = ansatz::linalg::Vector<T>;
  using Slab = ansatz::linalg::BlockVector<Vector>;

  explicit SlabSetup(const ansatz::ode::TimeStepperSettings& settings,
                     const ansatz::nonlin::NewtonSettings& newton_settings = {})
      : stepper(settings, this->layout), newton(newton_settings, stepper.slab_layout()) {
    newton.add_linear_solver(gmres);
    stepper.add_nonlinear_solver(newton);
  }

  // Allocates, and sets both numbers.
  void connect_and_start(T first, T second) {
    this->registry.connect(gmres);
    this->registry.connect(newton);
    Setup<T>::start_from(stepper, first, second);
  }

  ansatz::ode::TimeStepper<Vector> stepper;
  ansatz::linalg::Gmres<Slab> gmres{{.start_from_zero = true}, stepper.slab_layout()};
  ansatz::nonlin::NewtonSolver<Slab> newton;
};

// Solves nothing: each solve keeps the guess or fails, as `succeeds` says, which may set the
// statistics.
struct ScriptedSolver {
  using Vector = ansatz::linalg::Vector<double>;
  struct Scales {
    const Vector* unknowns;
    const Vector* residual;
    double max_step_length;
  };
  template <class E>
  ansatz::core::Result<void, ansatz::nonlin::SolveError> solve(E&, Vector& u, const Scales& given) {
    guesses.push_back(u.owned_values()[0]);
    scales.push_back(given.residual->owned_values()[0]);
    if (succeeds()) { return ansatz::core::ok(); }
    u.owned_values()[0] = 99;
    return ansatz::core::recoverable(ansatz::nonlin::SolveError::max_iterations, "no solution");
  }
  [[nodiscard]] const ansatz::nonlin::NonlinearSolveStatistics& last_statistics() const {
    return statistics;
  }

  std::function<bool()> succeeds = [] { return true; };
  ansatz::nonlin::NonlinearSolveStatistics statistics{};
  std::vector<double> guesses{};
  std::vector<double> scales{};  // of the residual, for the first number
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
