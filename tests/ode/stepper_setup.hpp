// What the tests of the time stepper share.
#pragma once

#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include <cstddef>
#include <string>

// A vector of two numbers with everything that a stepper needs.
template <class T>
struct Setup {
  using Vector = ansatz::linalg::Vector<T>;

  ansatz::core::Context<> context;
  ansatz::core::MemoryRegistry<> registry{context};
  ansatz::linalg::Layout<> layout{registry.create_layout({.owned = 2})};
  Vector u = layout.create_vector<T>(ansatz::core::Lifetime::persistent);

  // Allocates, and sets both numbers.
  void start_from(ansatz::ode::TimeStepper<Vector>& stepper, T first, T second) {
    registry.connect(stepper);
    registry.allocate();
    u.owned_values()[0] = first;
    u.owned_values()[1] = second;
  }
};

// The message of the fatal error that a function ends with, or nothing.
template <class F>
std::string fatal_message(F f) {
  try {
    f();
  } catch (const ansatz::core::FatalError& error) { return std::string(error.message()); }
  return "";
}

// How a run failed: with a result, or with a fatal error if no smaller step was left.
struct FailedRun {
  std::string message;
  bool is_fatal;
};
template <class V>
FailedRun failed_run(ansatz::ode::TimeStepper<V>& stepper, V& u) {
  std::string returned;
  const std::string thrown = fatal_message([&] {
    if (const auto result = stepper.solve(u); !result) { returned = result.error().message; }
  });
  return thrown.empty() ? FailedRun{.message = returned, .is_fatal = false}
                        : FailedRun{.message = thrown, .is_fatal = true};
}

// The residual u' = f(t, u) for each number on its own.
template <class T, class F>
auto entrywise(F f) {
  return [f](double t, const ansatz::linalg::Vector<T>& u, ansatz::linalg::Vector<T>& u_dot) -> ansatz::ode::EvaluationResult {
    for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
      u_dot.owned_values()[i] = static_cast<T>(f(t, static_cast<double>(u.owned_values()[i])));
    }
    return ansatz::core::ok();
  };
}
