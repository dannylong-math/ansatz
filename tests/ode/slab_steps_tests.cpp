#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "implicit_setup.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;
using Vector = linalg::Vector<double>;

constexpr auto radau_slab = ode::Method::radau_slab;
constexpr double tolerance = 1e-7;

// Entry i follows u' = -k u^2 with its own rate k = 2^i.
double rate(std::size_t i) { return std::ldexp(1.0, static_cast<int>(i)); }

ode::EvaluationResult residual(double, const Vector& u, const Vector& u_dot, Vector& out) {
  for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
    const double x = u.owned_values()[i];
    out.owned_values()[i] += u_dot.owned_values()[i] + rate(i) * x * x;
  }
  return core::ok();
}
ode::EvaluationResult jvp(double, const Vector& u, const Vector&, const Vector& v, const Vector& v_dot,
                          Vector& out) {
  for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
    out.owned_values()[i] +=
        v_dot.owned_values()[i] + 2 * rate(i) * u.owned_values()[i] * v.owned_values()[i];
  }
  return core::ok();
}

// The exact inverse for a single node, with the shift times a factor. It notes its updates.
struct Inverse {
  ode::EvaluationResult update_state(double t, const Vector& u, const Vector& u_dot) {
    times.push_back(t);
    expect(that % u_dot.max_norm() == 0.0) << "the guess does not change";
    slopes.clear();
    for (const double x : u.owned_values()) { slopes.push_back(2 * rate(slopes.size()) * x); }
    return core::ok();
  }
  ode::EvaluationResult update_shift(double new_shift) {
    shifts.push_back(new_shift);
    return core::ok();
  }
  ode::EvaluationResult apply(const Vector& r, Vector& z) const {
    for (std::size_t i = 0; i < slopes.size(); ++i) {
      z.owned_values()[i] = r.owned_values()[i] / (factor * shifts.back() + slopes[i]);
    }
    return core::ok();
  }

  double factor = 1;
  std::vector<double> slopes{};
  std::vector<double> times{};
  std::vector<double> shifts{};
};

const suite<"steps with slabs"> slab_steps_suite = [] {
  // The time derivative at the last node depends on the state there by 5/2 / dt, or 5 / dt.
  tag("fn:ansatz::ode::TimeStepper::add_preconditioner") /
      "gives a preconditioner the shift of the last node"_test = [] {
    for (const int nodes : {1, 2, 3}) {
      SlabSetup<double> s({.end_time = 0.5, .time_step = 0.25, .method = radau_slab, .slab_nodes = nodes});
      Inverse inverse;
      s.stepper.add_implicit_residual(residual).add_jvp(jvp).add_preconditioner(inverse, core::Always());
      s.connect_and_start(1, 1);
      expect(static_cast<bool>(s.stepper.solve(s.u)));
      expect(that % inverse.times == std::vector{0.25, 0.5}) << "the end of each step";
      expect(that % inverse.slopes[1] < 4.0) << "of the state after the first step";
      const double factor = std::array{1.0, 2.5, 5.0}[static_cast<std::size_t>(nodes) - 1];
      expect(that % inverse.shifts.size() == 2U) << fatal;
      for (const double shift : inverse.shifts) { expect(approx(shift, factor / 0.25, 1e-12)) << "nodes=" << nodes; }
    }
  };

  tag("fn:ansatz::ode::UpdateShiftIfOutdated") / "steps of the same size keep the shift"_test = [] {
    SlabSetup<double> s({.end_time = 1, .time_step = 0.25, .method = radau_slab});
    Inverse inverse;
    s.stepper.add_implicit_residual(residual).add_jvp(jvp).add_preconditioner(inverse);
    s.connect_and_start(1, 1);
    expect(static_cast<bool>(s.stepper.solve(s.u)));
    expect(that % inverse.shifts.size() == 1U);
    expect(that % s.stepper.statistics().shift_ratio_since_update == 1.0);
  };

  // u' = -2 k u for 20 rates k. A slab couples its nodes, so no factor makes this exact.
  tag("fn:ansatz::ode::TimeStepper::add_preconditioner") / "this shift saves iterations"_test = [] {
    const auto iterations = [](int nodes, auto... inverse) {
      SlabSetup<double> s({.end_time = 0x1p-8, .time_step = 0x1p-8, .method = radau_slab, .slab_nodes = nodes});
      s.registry.resize(s.layout, {.owned = 20}, []<class T>(std::span<const T>, std::span<T>) {});
      const auto apply = [](const Vector& v, const Vector& v_dot, Vector& out) -> ode::EvaluationResult {
        for (std::size_t i = 0; i < v.owned_values().size(); ++i) {
          out.owned_values()[i] += v_dot.owned_values()[i] + 2 * rate(i) * v.owned_values()[i];
        }
        return core::ok();
      };
      s.stepper
          .add_implicit_residual([=](double, const Vector& u, const Vector& u_dot, Vector& out) {
            return apply(u, u_dot, out);
          })
          .add_jvp([=](double, const Vector&, const Vector&, const Vector& v, const Vector& v_dot,
                       Vector& out) { return apply(v, v_dot, out); });
      (s.stepper.add_preconditioner(inverse, core::Always()), ...);
      s.connect_and_start(1, 1);
      std::ranges::fill(s.u.owned_values(), 1.0);
      expect(static_cast<bool>(s.stepper.solve(s.u))) << fatal;
      return s.stepper.statistics().linear_iterations;
    };
    for (const int nodes : {2, 3}) {
      const std::size_t with = iterations(nodes, Inverse{});
      expect(that % (2 * with) < iterations(nodes)) << "nodes=" << nodes;
      expect(that % with < iterations(nodes, Inverse{.factor = 0.2})) << "nodes=" << nodes;
      expect(that % with < iterations(nodes, Inverse{.factor = 5})) << "nodes=" << nodes;
    }
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "repeats a slab that failed at one node"_test = [] {
    SlabSetup<double> s({.end_time = 0.25, .time_step = 0.25, .method = radau_slab});
    Inverse inverse;
    std::vector<double> tried;
    s.stepper
        .add_implicit_residual([&](double t, const Vector& u, const Vector& u_dot, Vector& out) {
          const ode::StepStatistics& now = s.stepper.statistics();
          const bool is_first_node = t < now.time + now.dt;
          if (is_first_node) { tried.push_back(now.dt); }
          return residual(t, u, u_dot, out).and_also([&]() -> ode::EvaluationResult {
            if (not is_first_node or now.dt < 0.1) { return core::ok(); }
            return core::recoverable(core::EvaluationError::invalid_state, "negative density");
          });
        })
        .add_jvp(jvp)
        .add_preconditioner(inverse);
    s.connect_and_start(1, 1);
    expect(static_cast<bool>(s.stepper.solve(s.u)));
    expect(that % tried.front() == 0.25);
    expect(that % std::ranges::count(tried, 0.25) == 1) << "the first preconditioner was new";
    expect(that % std::ranges::count(tried, 0.0625) > 1);
    expect(that % inverse.shifts.size() >= 2U) << fatal;
    expect(approx(inverse.shifts[0], 10, 1e-12));
    expect(approx(inverse.shifts[1], 40, 1e-12));
    expect(that % s.stepper.statistics().rejected_steps >= 1U);
    expect(that % s.stepper.statistics().time == 0.25);
    expect(approx(s.u.owned_values()[0], 0.8, 1e-5)) << "1 / (1 + t)";
  };

  // x' = -x^2 y and y' = y cos t + x, which fail in the first step until it is tiny. With small steps
  // and tolerances, Newton's method takes tiny steps too.
  tag("fn:ansatz::ode::TimeStepper::solve") / "slabs grow again after a tiny step"_test = [](int nodes) {
    SlabSetup<double> s({.end_time = 1, .time_step = 0.1, .method = radau_slab, .slab_nodes = nodes,
                         .relative_tolerance = 1e-6, .absolute_tolerance = 1e-6});
    s.stepper
        .add_implicit_residual([&](double t, const Vector& u, const Vector& u_dot, Vector& out) -> ode::EvaluationResult {
          const std::span x = u.owned_values();
          out.owned_values()[0] += u_dot.owned_values()[0] + x[0] * x[0] * x[1];
          out.owned_values()[1] += u_dot.owned_values()[1] - x[1] * std::cos(t) - x[0];
          const ode::StepStatistics& now = s.stepper.statistics();
          if (now.step > 0 or now.dt < 1e-5) { return core::ok(); }
          return core::recoverable(core::EvaluationError::invalid_state, "negative density");
        })
        .add_jvp([](double t, const Vector& u, const Vector&, const Vector& v, const Vector& v_dot,
                    Vector& out) -> ode::EvaluationResult {
          const std::span x = u.owned_values();
          const std::span d = v.owned_values();
          out.owned_values()[0] += v_dot.owned_values()[0] + 2 * x[0] * x[1] * d[0] + x[0] * x[0] * d[1];
          out.owned_values()[1] += v_dot.owned_values()[1] - d[1] * std::cos(t) - d[0];
          return core::ok();
        })
        .add_step_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
          if (s.stepper.statistics().step > 100) { core::fatal("too many steps"); }
          return core::ok();
        });
    s.connect_and_start(1.3, 0.7);
    expect(that % fatal_message([&] { expect(static_cast<bool>(s.stepper.solve(s.u))); }) == std::string());
    expect(that % s.stepper.statistics().time == 1.0);
    expect(that % s.stepper.statistics().rejected_steps < 10U) << "all in the first step";
  } | std::vector{2, 3};

  // The first product of each try fails, until the step is short enough.
  tag("fn:ansatz::ode::TimeStepper::statistics") / "counts the calls of tries that fail"_test = [](ode::Method method) {
    SlabSetup<double> s({.end_time = 0.25, .time_step = 0.25, .method = method});
    std::size_t residuals = 0;
    std::size_t setups = 0;
    std::size_t products = 0;
    std::size_t setups_of_failed = 0;
    s.stepper
        .add_implicit_residual([&](double t, const Vector& u, const Vector& u_dot, Vector& out) {
          ++residuals;
          return residual(t, u, u_dot, out);
        })
        .add_jvp_setup([&](double, const Vector&, const Vector&) -> ode::EvaluationResult {
          ++setups;
          return core::ok();
        })
        .add_jvp([&](double t, const Vector& u, const Vector& u_dot, const Vector& v, const Vector& v_dot,
                     Vector& out) -> ode::EvaluationResult {
          ++products;
          if (s.stepper.statistics().dt < 0.1) { return jvp(t, u, u_dot, v, v_dot, out); }
          setups_of_failed = setups;
          return core::recoverable(core::EvaluationError::invalid_state, "negative density");
        });
    s.connect_and_start(1, 1);
    expect(static_cast<bool>(s.stepper.solve(s.u)));
    const ode::StepStatistics& statistics = s.stepper.statistics();
    expect(that % statistics.rejected_steps > 0U);
    expect(that % setups_of_failed > 0U);
    expect(that % statistics.implicit_residual_evaluations == residuals);
    expect(that % statistics.jvp_setup_evaluations == setups);
    expect(that % statistics.jvp_evaluations == products);
  } | std::vector{ode::Method::backward_euler, radau_slab};

  tag("fn:ansatz::ode::TimeStepper::solve") / "a slab that always fails leaves the last good state"_test = [] {
    SlabSetup<double> s({.end_time = 1, .time_step = 0.25, .min_time_step = 0.25, .method = radau_slab});
    s.stepper.add_implicit_residual([](double t, const Vector& u, const Vector& u_dot, Vector& out) {
      return residual(t, u, u_dot, out).and_also([&]() -> ode::EvaluationResult {
        if (t < 0.55) { return core::ok(); }
        return core::recoverable(core::EvaluationError::invalid_state, "negative density");
      });
    }).add_jvp(jvp);
    s.connect_and_start(1, 1);
    const std::string message = fatal_message([&] { s.stepper.solve(s.u).ignore(); });
    expect(message.contains("negative density")) << message;
    expect(that % s.stepper.statistics().time == 0.5);
    expect(approx(s.u.owned_values()[0], 2.0 / 3, 1e-3)) << "1 / (1 + t)";
  };

  // u' = t, which a slab with two nodes solves exactly.
  tag("fn:ansatz::ode::TimeStepper::add_postprocessor") / tag("fn:ansatz::ode::TimeStepper::add_time_step_limit") /
      tag("fn:ansatz::ode::TimeStepper::add_stage_postprocessor") /
      "slabs end at requested times and keep to a limit"_test = [] {
    SlabSetup<double> s({.end_time = 1, .time_step = 1, .method = radau_slab});
    std::vector<double> requested;
    std::vector<double> ends;
    s.stepper
        .add_implicit_residual(implicit_entrywise<double>([](double t, double, double u_dot) { return u_dot - t; }))
        .add_jvp(jvp_entrywise<double>([](double, double, double, double v_dot) { return v_dot; }))
        .add_time_step_limit([](double t, const Vector&, double& dt_max) -> ode::EvaluationResult {
          dt_max = t < 0.5 ? 0.25 : 1;
          return core::ok();
        })
        .add_postprocessor(
            [&](double t, const Vector& u) -> ode::EvaluationResult {
              requested.push_back(t);
              expect(approx(u.owned_values()[0], t * t / 2, tolerance));
              return core::ok();
            },
            core::AtTimes{0.375, 0.875})
        .add_stage_postprocessor([&](double t, Vector& u) -> ode::EvaluationResult {
          ends.push_back(t);
          expect(approx(u.owned_values()[0], t * t / 2, tolerance));
          return core::ok();
        })
        .add_step_postprocessor([](double, Vector& u) -> ode::EvaluationResult {
          u.owned_values()[1] = 7;
          return core::ok();
        });
    s.connect_and_start(0, 0);
    expect(static_cast<bool>(s.stepper.solve(s.u)));
    expect(that % requested == std::vector{0.375, 0.875});
    expect(that % ends == std::vector{0.25, 0.375, 0.625, 0.875, 1.0}) << "once for each step";
    expect(approx(s.u.owned_values()[0], 0.5, tolerance));
    expect(that % s.u.owned_values()[1] == 7.0);
  };

  // m (u' + 4 u) = 0 with a small m. With a wrong scale at any node, the guess seems to be right.
  tag("fn:ansatz::ode::TimeStepper::add_residual_scale") / tag("fn:ansatz::ode::TimeStepper::add_error_weights") /
      "the scales hold for each node"_test = [] {
    constexpr double mass = 1e-9;
    SlabSetup<double> s({.end_time = 0.5, .time_step = 0.25, .method = radau_slab});
    int weights_calls = 0;
    int scale_calls = 0;
    s.stepper
        .add_implicit_residual(implicit_entrywise<double>(
            [](double, double u, double u_dot) { return mass * (u_dot + 4 * u); }))
        .add_jvp(jvp_entrywise<double>(
            [](double, double, double v, double v_dot) { return mass * (v_dot + 4 * v); }))
        .add_error_weights([&](const Vector& u, Vector& weights) -> ode::EvaluationResult {
          ++weights_calls;
          weights.set_error_weights(u, 1e-3, 1e-15);
          return core::ok();
        })
        .add_residual_scale([&](double dt, const Vector&, const Vector& weights, Vector& scale) -> ode::EvaluationResult {
          ++scale_calls;
          scale += dt / mass * weights;
          return core::ok();
        });
    s.connect_and_start(1, 1e-9);
    expect(static_cast<bool>(s.stepper.solve(s.u)));
    // Radau IIA for z = -1: (1 - 1/3) / (1 + 2/3 + 1/6) = 4/11, twice.
    constexpr double exact = 16.0 / 121;
    expect(approx(s.u.owned_values()[0], exact, 1e-8));
    expect(approx(s.u.owned_values()[1] * 1e9, exact, 1e-8)) << "small, but it matters as much";
    expect(that % weights_calls == 2) << "once for each step";
    expect(that % scale_calls == 2);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "solves slabs after a change of the size"_test = [] {
    SlabSetup<double> s({.end_time = 0.25, .time_step = 0.25, .method = radau_slab});
    s.stepper.add_implicit_residual(implicit_entrywise<double>([](double, double u, double u_dot) { return u_dot + 4 * u; }))
        .add_jvp(jvp_entrywise<double>([](double, double, double v, double v_dot) { return v_dot + 4 * v; }));
    s.connect_and_start(11, 11);
    expect(static_cast<bool>(s.stepper.solve(s.u)));
    s.registry.resize(s.layout, {.owned = 100},
                      []<class T>(std::span<const T>, std::span<T> to) { std::ranges::fill(to, T(11)); });
    expect(static_cast<bool>(s.stepper.solve(s.u)));
    expect(that % s.u.owned_values().size() == 100U) << fatal;
    expect(approx(s.u.owned_values()[99], 4.0, 1e-6));
  };
};
}  // namespace
