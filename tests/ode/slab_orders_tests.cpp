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
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;
using Vector = linalg::Vector<double>;
using Pair = std::array<double, 2>;

constexpr auto backward_euler = ode::Method::backward_euler;
constexpr auto radau_slab = ode::Method::radau_slab;

// A step is solved to about 1e-12, as Newton's method multiplies the tolerances by 6e-6.
constexpr ode::TimeStepperSettings accurate{
    .end_time = 1, .relative_tolerance = 1e-7, .absolute_tolerance = 1e-7};

// A problem with functions that know nothing of the method, and its solution at t = 1.
template <class Residual, class Jvp>
struct Problem {
  std::string_view name;
  Pair start;
  Pair end;
  Residual residual;
  Jvp jvp;
};

// u' = u cos(3 t)
const Problem non_autonomous{
    .name = "non-autonomous",
    .start = {1, -2},
    .end = {std::exp(std::sin(3.0) / 3), -2 * std::exp(std::sin(3.0) / 3)},
    .residual = implicit_entrywise<double>(
        [](double t, double u, double u_dot) { return u_dot - u * std::cos(3 * t); }),
    .jvp = jvp_entrywise<double>(
        [](double t, double, double v, double v_dot) { return v_dot - v * std::cos(3 * t); })};

// u' = -2 u^3. For u' = u^2, the order would be higher.
const Problem nonlinear{
    .name = "nonlinear",
    .start = {1, 0.5},
    .end = {1 / std::sqrt(5.0), 1 / std::sqrt(8.0)},
    .residual = implicit_entrywise<double>(
        [](double, double u, double u_dot) { return u_dot + 2 * u * u * u; }),
    .jvp = jvp_entrywise<double>(
        [](double, double u, double v, double v_dot) { return v_dot + 6 * u * u * v; })};

// x' = -y (x^2 + y^2) and y' = x (x^2 + y^2) turn (x, y) by an angle of 1.
const Problem coupled{
    .name = "coupled",
    .start = {1, 0},
    .end = {std::cos(1.0), std::sin(1.0)},
    .residual = [](double, const Vector& u, const Vector& u_dot, Vector& out) -> ode::EvaluationResult {
      const auto [x, y] = Pair{u.owned_values()[0], u.owned_values()[1]};
      out.owned_values()[0] += u_dot.owned_values()[0] + y * (x * x + y * y);
      out.owned_values()[1] += u_dot.owned_values()[1] - x * (x * x + y * y);
      return core::ok();
    },
    .jvp = [](double, const Vector& u, const Vector&, const Vector& v, const Vector& v_dot,
              Vector& out) -> ode::EvaluationResult {
      const auto [x, y] = Pair{u.owned_values()[0], u.owned_values()[1]};
      const auto [dx, dy] = Pair{v.owned_values()[0], v.owned_values()[1]};
      out.owned_values()[0] += v_dot.owned_values()[0] + 2 * x * y * dx + (x * x + 3 * y * y) * dy;
      out.owned_values()[1] += v_dot.owned_values()[1] - (3 * x * x + y * y) * dx - 2 * x * y * dy;
      return core::ok();
    }};

// x' = k (cos t - x) - sin t, which is cos t for each k, and y' = -y.
constexpr double fast = 1e6;
const Problem stiff{
    .name = "stiff",
    .start = {1, 1},
    .end = {std::cos(1.0), std::exp(-1.0)},
    .residual = [](double t, const Vector& u, const Vector& u_dot, Vector& out) -> ode::EvaluationResult {
      out.owned_values()[0] +=
          u_dot.owned_values()[0] + fast * (u.owned_values()[0] - std::cos(t)) + std::sin(t);
      out.owned_values()[1] += u_dot.owned_values()[1] + u.owned_values()[1];
      return core::ok();
    },
    .jvp = [](double, const Vector&, const Vector&, const Vector& v, const Vector& v_dot,
              Vector& out) -> ode::EvaluationResult {
      out.owned_values()[0] += v_dot.owned_values()[0] + fast * v.owned_values()[0];
      out.owned_values()[1] += v_dot.owned_values()[1] + v.owned_values()[1];
      return core::ok();
    }};

// The errors at t = 1.
Pair errors(ode::TimeStepperSettings settings, int steps, const auto& problem) {
  settings.time_step = 1.0 / steps;
  SlabSetup<double> s(settings);
  s.stepper.add_implicit_residual(problem.residual).add_jvp(problem.jvp);
  s.connect_and_start(problem.start[0], problem.start[1]);
  expect(static_cast<bool>(s.stepper.solve(s.u))) << problem.name << "steps=" << steps << fatal;
  expect(that % s.stepper.statistics().step == static_cast<std::size_t>(steps));
  return {std::abs(s.u.owned_values()[0] - problem.end[0]),
          std::abs(s.u.owned_values()[1] - problem.end[1])};
}

// The order that each number shows if the steps are halved.
Pair orders(const ode::TimeStepperSettings& settings, int steps, const auto& problem) {
  const Pair coarse = errors(settings, steps, problem);
  const Pair fine = errors(settings, 2 * steps, problem);
  for (const double error : fine) {
    expect(that % error > 1e-11) << problem.name << "the tolerance of the solver would matter";
  }
  return {std::log2(coarse[0] / fine[0]), std::log2(coarse[1] / fine[1])};
}

struct Case {
  ode::Method method;
  int nodes;  // of a slab
  double order;
  int steps;
};
constexpr std::array cases{Case{.method = backward_euler, .nodes = 2, .order = 1, .steps = 64},
                           Case{.method = radau_slab, .nodes = 1, .order = 1, .steps = 64},
                           Case{.method = radau_slab, .nodes = 2, .order = 3, .steps = 16},
                           Case{.method = radau_slab, .nodes = 3, .order = 5, .steps = 8}};
ode::TimeStepperSettings settings_of(const Case& c) {
  ode::TimeStepperSettings settings = accurate;
  settings.method = c.method;
  settings.slab_nodes = c.nodes;
  return settings;
}

const suite<"order of slabs"> slab_orders_suite = [] {
  // The same functions and the same program for each case, only the settings differ.
  tag("fn:ansatz::ode::TimeStepper::solve") / tag("fn:ansatz::ode::TimeStepper::slab_layout") /
      "the settings choose the order"_test = [] {
    for (const Case& c : cases) {
      const auto check = [&](const auto& problem) {
        constexpr double tolerance = 0.25;
        for (const double order : orders(settings_of(c), c.steps, problem)) {
          expect(approx(order, c.order, tolerance)) << problem.name << "nodes=" << c.nodes;
        }
      };
      check(non_autonomous);
      check(nonlinear);
      check(coupled);
    }
  };

  // An explicit method would need steps of 1e-6. For the fast number, the order is that of the
  // interpolation between the nodes.
  tag("fn:ansatz::ode::TimeStepper::solve") / "keeps its order for the slow part of a stiff system"_test = [] {
    for (const int nodes : {2, 3}) {
      const Case c{.method = radau_slab, .nodes = nodes, .order = 2.0 * nodes - 1, .steps = nodes == 2 ? 16 : 2};
      ode::TimeStepperSettings settings = settings_of(c);
      settings.relative_tolerance = settings.absolute_tolerance = 1e-4;  // the residual has large terms
      constexpr double tolerance = 0.25;
      const auto [fast_coarse, slow_coarse] = errors(settings, c.steps, stiff);
      const auto [fast_fine, slow_fine] = errors(settings, 2 * c.steps, stiff);
      expect(approx(std::log2(slow_coarse / slow_fine), c.order, tolerance)) << "nodes=" << nodes;
      expect(that % slow_fine > 2e-8) << "the tolerance of the solver would matter";
      expect(that % fast_coarse < 1e-8) << "nodes=" << nodes;
      expect(that % fast_fine < 1e-8) << "nodes=" << nodes;
    }
  };

  // The nodes of Radau IIA are at 1/3 and 1, and at (4 -+ sqrt(6)) / 10 and 1.
  tag("fn:ansatz::ode::TimeStepper::solve") / "calls the functions for one node after the other"_test = [] {
    ode::TimeStepperSettings settings{.start_time = 2, .end_time = 3, .time_step = 0.5, .method = radau_slab};
    for (const std::vector<double>& nodes :
         {std::vector{1.0 / 3, 1.0}, std::vector{(4 - std::sqrt(6.0)) / 10, (4 + std::sqrt(6.0)) / 10, 1.0}}) {
      settings.slab_nodes = static_cast<int>(nodes.size());
      SlabSetup<double> s(settings);
      std::vector<double> times;
      // u' = 2 t
      s.stepper
          .add_implicit_residual(implicit_entrywise<double>([](double t, double, double u_dot) { return u_dot - 2 * t; }))
          .add_jvp([&](double t, const Vector& u, const Vector& u_dot, const Vector&, const Vector& v_dot,
                       Vector& out) -> ode::EvaluationResult {
            times.push_back(t);
            expect(approx(u.owned_values()[1] - u.owned_values()[0], 1, 1e-13)) << "the guess";
            expect(approx(u_dot.owned_values()[0], 0, 1e-13)) << "of a state that is constant";
            out += v_dot;
            return core::ok();
          });
      s.connect_and_start(4, 5);
      expect(static_cast<bool>(s.stepper.solve(s.u)));
      expect(approx(s.u.owned_values()[0], 9, 1e-9));
      const ode::StepStatistics& statistics = s.stepper.statistics();
      expect(that % statistics.jvp_evaluations == times.size());
      expect(that % times.size() >= 2 * nodes.size()) << fatal;
      for (std::size_t i = 0; i < times.size(); ++i) {
        const double start = i < times.size() / 2 ? 2.0 : 2.5;
        expect(approx(times[i], start + 0.5 * nodes[i % nodes.size()], 1e-14)) << "i=" << i;
      }
      expect(that % times.back() == 3.0);
    }
  };

  // The nodes integrate u' = (2n - 1) t^(2n - 2) exactly, which no other n times do.
  tag("fn:ansatz::ode::TimeStepper::solve") / "one slab integrates a polynomial"_test = [](int nodes) {
    ode::TimeStepperSettings settings = accurate;
    settings.time_step = 1;
    settings.method = radau_slab;
    settings.slab_nodes = nodes;
    SlabSetup<double> s(settings);
    const int power = 2 * nodes - 1;
    s.stepper
        .add_implicit_residual(implicit_entrywise<double>(
            [power](double t, double, double u_dot) { return u_dot - power * std::pow(t, power - 1); }))
        .add_jvp(jvp_entrywise<double>([](double, double, double, double v_dot) { return v_dot; }));
    s.connect_and_start(0, 1);
    expect(static_cast<bool>(s.stepper.solve(s.u))) << fatal;
    expect(approx(s.u.owned_values()[0], 1, 1e-11));
    expect(approx(s.u.owned_values()[1], 2, 1e-11));
  } | std::vector{1, 2, 3, 4, 5};

  // Data for one state, as for backward Euler, although a slab has several.
  tag("fn:ansatz::ode::TimeStepper::add_jvp_setup") / "the setup belongs to the products that follow"_test = [] {
    for (const Case& c : cases) {
      ode::TimeStepperSettings settings = settings_of(c);
      settings.time_step = 0.5;
      SlabSetup<double> s(settings);
      Pair prepared{};
      double prepared_time = 0;
      s.stepper.add_implicit_residual(nonlinear.residual)
          .add_jvp_setup([&](double t, const Vector& u, const Vector&) -> ode::EvaluationResult {
            prepared = {u.owned_values()[0], u.owned_values()[1]};
            prepared_time = t;
            return core::ok();
          })
          .add_jvp([&](double t, const Vector& u, const Vector&, const Vector& v, const Vector& v_dot,
                       Vector& out) -> ode::EvaluationResult {
            expect(that % prepared_time == t);
            for (std::size_t i = 0; i < 2; ++i) {
              expect(that % prepared[i] == u.owned_values()[i]);
              out.owned_values()[i] += v_dot.owned_values()[i] + 6 * prepared[i] * prepared[i] * v.owned_values()[i];
            }
            return core::ok();
          });
      s.connect_and_start(1, 0.5);
      expect(static_cast<bool>(s.stepper.solve(s.u)));
      const ode::StepStatistics& statistics = s.stepper.statistics();
      const bool is_single = c.method == backward_euler or c.nodes == 1;
      expect(that % statistics.jvp_setup_evaluations ==
             (is_single ? statistics.nonlinear_iterations : statistics.jvp_evaluations));
    }
  };

  tag("fn:ansatz::ode::TimeStepper::add_nonlinear_solver") /
      "backward Euler takes a solver for a state or for a slab"_test = [] {
    const auto run = [](auto& s, ode::TimeStepper<Vector>& stepper, auto connect) {
      stepper.add_implicit_residual(nonlinear.residual).add_jvp(nonlinear.jvp);
      connect();
      expect(static_cast<bool>(stepper.solve(s.u)));
      return Pair{s.u.owned_values()[0], s.u.owned_values()[1]};
    };
    ode::TimeStepperSettings settings = accurate;
    settings.method = backward_euler;
    settings.time_step = 0.1;
    ImplicitSetup<double> single;
    ode::TimeStepper stepper(settings, single.layout);
    SlabSetup<double> slab(settings);
    const Pair a = run(single, stepper, [&] { single.connect_and_start(stepper, 1, 0.5); });
    const Pair b = run(slab, slab.stepper, [&] { slab.connect_and_start(1, 0.5); });
    expect(that % a[0] == b[0]);
    expect(that % a[1] == b[1]);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "works in single precision"_test = [] {
    SlabSetup<float> s({.end_time = 1, .time_step = 0.125, .method = radau_slab, .slab_nodes = 3},
                       {.residual_tolerance = 1e-2});
    s.stepper
        .add_implicit_residual(implicit_entrywise<float>([](double, double u, double u_dot) { return u_dot + 2 * u * u; }))
        .add_jvp(jvp_entrywise<float>([](double, double u, double v, double v_dot) { return v_dot + 4 * u * v; }));
    s.connect_and_start(1, 0.5);
    expect(static_cast<bool>(s.stepper.solve(s.u))) << fatal;
    expect(approx(static_cast<double>(s.u.owned_values()[0]), 1.0 / 3, 1e-5));
    expect(approx(static_cast<double>(s.u.owned_values()[1]), 0.25, 1e-5));
  };
};
}  // namespace
