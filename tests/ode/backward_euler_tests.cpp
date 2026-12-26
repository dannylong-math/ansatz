#include <boost/ut.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "implicit_setup.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;
using Vector = linalg::Vector<double>;

constexpr auto backward_euler = ode::Method::backward_euler;

// u' = -4 u
const auto decay = implicit_entrywise<double>([](double, double u, double u_dot) { return u_dot + 4 * u; });
const auto decay_jvp =
    jvp_entrywise<double>([](double, double, double v, double v_dot) { return v_dot + 4 * v; });

// The first number at t = 1, after a start from (first, 1).
double solve_to_one(int steps, double first, auto residual, auto jvp) {
  ImplicitSetup<double> s;
  ode::TimeStepper stepper({.end_time = 1, .time_step = 1.0 / steps, .method = backward_euler}, s.layout);
  stepper.add_implicit_residual(residual).add_jvp(jvp);
  s.connect_and_start(stepper, first, 1);
  expect(static_cast<bool>(stepper.solve(s.u))) << "steps=" << steps << fatal;
  return s.u.owned_values()[0];
}

// Halving the step has to halve the error.
void check_order(double first, double exact, auto residual, auto jvp) {
  double error = std::abs(solve_to_one(32, first, residual, jvp) - exact);
  for (const int steps : {64, 128}) {
    const double next = std::abs(solve_to_one(steps, first, residual, jvp) - exact);
    expect(that % next > 1e-7) << "the tolerance of the solver would matter";
    constexpr double tolerance = 0.06;
    expect(approx(std::log2(error / next), 1.0, tolerance)) << "steps=" << steps;
    error = next;
  }
}

const suite<"backward Euler"> backward_euler_suite = [] {
  // For u' = a u, a step divides by 1 - a dt.
  tag("fn:ansatz::ode::TimeStepper::solve") / "takes a step of a linear equation"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper({.end_time = 0.25, .time_step = 0.25, .method = backward_euler}, s.layout);
    stepper.add_implicit_residual(decay).add_jvp(decay_jvp);
    s.connect_and_start(stepper, 3.0, -8.0);
    expect(static_cast<bool>(stepper.solve(s.u))) << fatal;
    constexpr double tolerance = 1e-7;
    expect(approx(s.u.owned_values()[0], 1.5, tolerance));
    expect(approx(s.u.owned_values()[1], -4.0, tolerance));
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "backward Euler has order 1"_test = [] {
    // u' = u cos(3 t)
    check_order(1, std::exp(std::sin(3.0) / 3),
                implicit_entrywise<double>([](double t, double u, double u_dot) { return u_dot - u * std::cos(3 * t); }),
                jvp_entrywise<double>([](double t, double, double v, double v_dot) { return v_dot - v * std::cos(3 * t); }));
    // u' = -4 u^2
    check_order(1, 1.0 / 5,
                implicit_entrywise<double>([](double, double u, double u_dot) { return u_dot + 4 * u * u; }),
                jvp_entrywise<double>([](double, double u, double v, double v_dot) { return v_dot + 8 * u * v; }));
  };

  // The first number follows the second one within 1e-5, and starts far away from it. An explicit
  // method would need steps of that size. Its exact value is k / (k - 1) exp(-t) after the start.
  tag("fn:ansatz::ode::TimeStepper::solve") / "backward Euler has order 1 for a stiff system"_test = [] {
    constexpr double k = 1e5;
    const auto apply = [](const Vector& u, const Vector& u_dot, Vector& out) -> ode::EvaluationResult {
      const auto x = u.owned_values();
      const auto x_dot = u_dot.owned_values();
      out.owned_values()[0] += x_dot[0] + k * (x[0] - x[1]);
      out.owned_values()[1] += x_dot[1] + x[1];
      return core::ok();
    };
    check_order(
        3, k / (k - 1) * std::exp(-1.0),
        [=](double, const Vector& u, const Vector& u_dot, Vector& out) { return apply(u, u_dot, out); },
        [=](double, const Vector&, const Vector&, const Vector& v, const Vector& v_dot, Vector& out) {
          return apply(v, v_dot, out);
        });
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "evaluates at the end of each step"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper(
        {.start_time = 1, .end_time = 2, .time_step = 0.5, .method = backward_euler}, s.layout);
    // u' = 2 t: the steps add 0.5 * 3 and 0.5 * 4.
    stepper
        .add_implicit_residual(implicit_entrywise<double>([](double t, double, double u_dot) { return u_dot - 2 * t; }))
        .add_jvp(jvp_entrywise<double>([](double t, double, double, double v_dot) {
          expect(t == 1.5 or t == 2.0) << "t=" << t;
          return v_dot;
        }));
    s.connect_and_start(stepper, 0, 10);
    expect(static_cast<bool>(stepper.solve(s.u)));
    constexpr double tolerance = 1e-7;
    expect(approx(s.u.owned_values()[0], 3.5, tolerance));
    expect(approx(s.u.owned_values()[1], 13.5, tolerance));
    expect(that % stepper.statistics().time == 2.0);
    expect(that % stepper.statistics().step == 2U);
  };

  tag("fn:ansatz::ode::TimeStepper::add_implicit_residual") / tag("fn:ansatz::ode::TimeStepper::add_jvp") /
      "gives the functions a state with its time derivative, and a pair of tangents"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper({.end_time = 0.25, .time_step = 0.25, .method = backward_euler}, s.layout);
    int calls = 0;
    stepper
        .add_implicit_residual(implicit_entrywise<double>([&](double, double u, double u_dot) {
          expect(that % u_dot == (u - 1) / 0.25);
          return u_dot + 4 * u * u;
        }))
        .add_jvp([&](double, const Vector& u, const Vector& u_dot, const Vector& v, const Vector& v_dot,
                     Vector& out) -> ode::EvaluationResult {
          ++calls;
          for (std::size_t i = 0; i < 2; ++i) {
            const double x = u.owned_values()[i];
            expect(that % u_dot.owned_values()[i] == (x - 1) / 0.25);
            expect(that % v_dot.owned_values()[i] == v.owned_values()[i] / 0.25);
            out.owned_values()[i] += v_dot.owned_values()[i] + 8 * x * v.owned_values()[i];
          }
          return core::ok();
        });
    s.connect_and_start(stepper, 1, 1);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % calls > 2) << "several states";
    // u + u^2 = 1
    expect(approx(s.u.owned_values()[0], (std::sqrt(5.0) - 1) / 2, 1e-7));
  };

  tag("fn:ansatz::ode::TimeStepper::add_jvp_setup") / "is called before the products at each state"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 0.5, .method = backward_euler}, s.layout);
    double slope = 0;  // for the state of the last setup, in the first number
    double prepared_rate = 0;
    double prepared_time = 0;
    stepper
        .add_implicit_residual(implicit_entrywise<double>([](double, double u, double u_dot) { return u_dot + 4 * u * u; }))
        .add_jvp_setup([&](double t, const Vector& u, const Vector& u_dot) -> ode::EvaluationResult {
          slope = 8 * u.owned_values()[0];
          prepared_rate = u_dot.owned_values()[0];
          prepared_time = t;
          return core::ok();
        })
        .add_jvp([&](double t, const Vector& u, const Vector& u_dot, const Vector& v, const Vector& v_dot,
                     Vector& out) -> ode::EvaluationResult {
          expect(that % prepared_time == t);
          expect(that % slope == 8 * u.owned_values()[0]);
          expect(that % prepared_rate == u_dot.owned_values()[0]);
          out += v_dot + slope * v;
          return core::ok();
        });
    s.connect_and_start(stepper, 1, 1);
    expect(static_cast<bool>(stepper.solve(s.u)));
    const ode::StepStatistics& statistics = stepper.statistics();
    expect(that % statistics.jvp_setup_evaluations > 2U);
    expect(that % statistics.jvp_setup_evaluations == statistics.nonlinear_iterations);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "a missing part is an error before the first step"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 1, .method = backward_euler}, s.layout);
    s.registry.connect(stepper);
    s.registry.allocate();
    const auto message = [&] { return fatal_message([&] { stepper.solve(s.u).ignore(); }); };
    expect(that % message() ==
           "the method backward_euler needs an implicit residual: call add_implicit_residual before solve"sv);
    stepper.add_implicit_residual(decay);
    expect(that % message() ==
           "the method backward_euler needs a Jacobian-vector product: call add_jvp before solve"sv);
    stepper.add_jvp(decay_jvp);
    expect(that % message() ==
           "the method backward_euler needs a nonlinear solver: call add_nonlinear_solver before solve"sv);
  };
};
}  // namespace
