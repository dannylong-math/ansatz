#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "implicit_setup.hpp"

#include <cstddef>
#include <tuple>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;
using Vector = linalg::Vector<double>;
using Pair = linalg::SmallVector<double, 2>;

// The state (x, y) and its time derivative.
using Point = linalg::SmallVector<double, 4>;

Pair pair_of(const Vector& vector) { return {vector.owned_values()[0], vector.owned_values()[1]}; }
Point point_of(const Vector& u, const Vector& u_dot) {
  return {u.owned_values()[0], u.owned_values()[1], u_dot.owned_values()[0], u_dot.owned_values()[1]};
}
void add(Vector& out, const Pair& numbers) {
  for (std::size_t i = 0; i < 2; ++i) { out.owned_values()[i] += numbers[i]; }
}

// e^x x' + 100 (x - y^2) = 0 and (1 + x^2) y' + (1 + t) x y = 0. The first one is stiff, and the
// factors of the time derivatives depend on the state.
Pair residual_at(double t, const Point& p) {
  const auto [x, y, x_dot, y_dot] = std::tuple(p[0], p[1], p[2], p[3]);
  return {core::exp(x) * x_dot + 100 * (x - y * y), (1 + x * x) * y_dot + (1 + t) * x * y};
}

const auto residual = [](double t, const Vector& u, const Vector& u_dot, Vector& out) -> ode::EvaluationResult {
  add(out, residual_at(t, point_of(u, u_dot)));
  return core::ok();
};
const auto enzyme_jvp = [](double t, const Vector& u, const Vector& u_dot, const Vector& v,
                           const Vector& v_dot, Vector& out) -> ode::EvaluationResult {
  const auto at_time = [t](const Point& p) { return residual_at(t, p); };
  add(out, core::jvp(at_time, point_of(u, u_dot), point_of(v, v_dot)).derivative);
  return core::ok();
};
const auto written_jvp = [](double t, const Vector& u, const Vector& u_dot, const Vector& v,
                            const Vector& v_dot, Vector& out) -> ode::EvaluationResult {
  const Pair s = pair_of(u);
  const Pair s_dot = pair_of(u_dot);
  const Pair d = pair_of(v);
  const Pair d_dot = pair_of(v_dot);
  add(out, {core::exp(s[0]) * (d_dot[0] + s_dot[0] * d[0]) + 100 * (d[0] - 2 * s[1] * d[1]),
            (1 + s[0] * s[0]) * d_dot[1] + 2 * s[0] * d[0] * s_dot[1] +
                (1 + t) * (d[0] * s[1] + s[0] * d[1])});
  return core::ok();
};

struct Run {
  explicit Run(auto jvp) {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper(
        {.end_time = 1, .time_step = 0.0625, .method = ode::Method::backward_euler}, s.layout);
    stepper.add_implicit_residual(residual).add_jvp(jvp);
    s.connect_and_start(stepper, 0.25, 1);
    expect(static_cast<bool>(stepper.solve(s.u))) << fatal;
    statistics = stepper.statistics();
    end = pair_of(s.u);
  }
  ode::StepStatistics statistics;
  Pair end;
};

const suite<"implicit steps with Enzyme"> implicit_steps_enzyme_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::add_jvp") / tag("fn:ansatz::core::jvp") /
      "a derivative from Enzyme and one by hand give the same run"_test = [] {
    const Run enzyme(enzyme_jvp);
    const Run written(written_jvp);
    expect(that % enzyme.statistics.step == 16U);
    expect(that % enzyme.statistics.nonlinear_iterations > 16U);
    expect(that % enzyme.statistics.nonlinear_iterations == written.statistics.nonlinear_iterations);
    expect(that % enzyme.statistics.linear_iterations == written.statistics.linear_iterations);
    constexpr double tolerance = 1e-13;
    expect(approx(enzyme.end[0], written.end[0], tolerance));
    expect(approx(enzyme.end[1], written.end[1], tolerance));
    expect(that % enzyme.end[1] < 0.9) << "the state changed";
  };
};
}  // namespace
