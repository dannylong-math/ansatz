#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "implicit_setup.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <string_view>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;
using Vector = linalg::Vector<double>;
using Stepper = ode::TimeStepper<Vector>;

constexpr auto backward_euler = ode::Method::backward_euler;

// u' = -k u^2 with a slow and a fast number.
constexpr std::array rates{1.0, 1000.0};

ode::EvaluationResult residual(double, const Vector& u, const Vector& u_dot, Vector& out) {
  for (std::size_t i = 0; i < 2; ++i) {
    out.owned_values()[i] +=
        u_dot.owned_values()[i] + rates[i] * u.owned_values()[i] * u.owned_values()[i];
  }
  return core::ok();
}
ode::EvaluationResult jvp(double, const Vector& u, const Vector&, const Vector& v,
                          const Vector& v_dot, Vector& out) {
  for (std::size_t i = 0; i < 2; ++i) {
    out.owned_values()[i] +=
        v_dot.owned_values()[i] + 2 * rates[i] * u.owned_values()[i] * v.owned_values()[i];
  }
  return core::ok();
}

// The exact inverse of the Jacobian for the last updates, which it notes. It cannot be copied.
struct Inverse {
  Inverse() = default;
  Inverse(const Inverse&) = delete;

  ode::EvaluationResult update_state(double t, const Vector& u, const Vector& u_dot) {
    times.push_back(t);
    starts.push_back(u.owned_values()[0]);
    expect(that % u_dot.owned_values()[0] == 0.0) << "the guess does not change";
    for (std::size_t i = 0; i < 2; ++i) { slopes[i] = 2 * rates[i] * u.owned_values()[i]; }
    return core::ok();
  }
  ode::EvaluationResult update_shift(double new_shift) {
    shift = new_shift;
    shifts.push_back(new_shift);
    return core::ok();
  }
  ode::EvaluationResult apply(const Vector& r, Vector& z) const {
    expect(that % shift > 0.0) << "or it was never updated";
    for (std::size_t i = 0; i < 2; ++i) {
      z.owned_values()[i] = r.owned_values()[i] / (shift + slopes[i]);
    }
    return core::ok();
  }

  std::array<double, 2> slopes{};
  double shift = 0;
  std::vector<double> times;
  std::vector<double> starts;
  std::vector<double> shifts;
};

struct Never {
  static bool is_due(const ode::StepStatistics&) { return false; }
};

// A run from (1, 1) with functions that `add(stepper)` adds.
struct Run {
  Run(const ode::TimeStepperSettings& settings, auto add) : stepper(settings, s.layout) {
    stepper.add_implicit_residual(residual).add_jvp(jvp);
    add(stepper);
    s.connect_and_start(stepper, 1, 1);
    expect(static_cast<bool>(stepper.solve(s.u)));
  }
  // With accurate linear solves, GMRES needs two iterations on its own.
  ImplicitSetup<double> s{{.forcing = ansatz::nonlin::Forcing::constant, .forcing_constant = 1e-6}};
  Stepper stepper;
};

constexpr ode::TimeStepperSettings one_step{
    .end_time = 0.25, .time_step = 0.25, .method = backward_euler};

// 120 steps of the same size.
constexpr ode::TimeStepperSettings long_run{
    .end_time = 120 * 0x1p-7, .time_step = 0x1p-7, .method = backward_euler};

const suite<"preconditioner"> preconditioner_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::add_preconditioner") /
      "gives the solver a preconditioner for the step"_test = [] {
    Inverse inverse;
    const Run with(one_step, [&](Stepper& stepper) { stepper.add_preconditioner(inverse); });
    expect(that % inverse.times == std::vector{0.25}) << "the end of the step";
    expect(that % inverse.starts == std::vector{1.0});
    expect(that % inverse.shifts == std::vector{4.0});
    expect(that % with.stepper.statistics().state_updates == 1U);
    expect(that % with.stepper.statistics().shift_updates == 1U);

    // The state changes slowly after the first steps, so the exact inverse is almost right.
    Inverse always_new;
    const Run preconditioned(long_run, [&](Stepper& stepper) {
      stepper.add_preconditioner(always_new, core::Always());
    });
    const Run plain(long_run, [](Stepper&) {});
    expect(that % plain.stepper.statistics().state_updates == 0U);
    const std::size_t iterations = plain.stepper.statistics().linear_iterations;
    expect(that % (4 * preconditioned.stepper.statistics().linear_iterations) < 3 * iterations);
    constexpr double tolerance = 1e-6;
    expect(approx(preconditioned.s.u.owned_values()[0], plain.s.u.owned_values()[0], tolerance));
  };

  tag("fn:ansatz::ode::UpdateStateIfOutdated") /
      "updates the state every 51 steps by default"_test = [] {
    Inverse inverse;
    const Run run(long_run, [&](Stepper& stepper) { stepper.add_preconditioner(inverse); });
    expect(that % run.stepper.statistics().step == 120U);
    expect(that % inverse.times == std::vector{0x1p-7, 52 * 0x1p-7, 103 * 0x1p-7});
    expect(that % inverse.shifts == std::vector{128.0, 128.0, 128.0}) << "only with the state";
    expect(that % run.stepper.statistics().state_updates == 3U);
    expect(that % run.stepper.statistics().shift_updates == 3U);
    expect(that % run.stepper.statistics().steps_since_state_update == 120U - 102U);
  };

  tag("fn:ansatz::ode::UpdateShiftIfOutdated") /
      "updates the shift if it changed by a fifth"_test = [] {
    // Relative to the last update, the shift changes by 1.11, 1.19, 1.25, 1.14, 1.21, 0.825,
    // 0.815 and 0.776.
    const std::vector<double> sizes{1.0, 0.9, 0.84, 0.8, 0.7, 0.66, 0.8, 0.81, 0.85};
    std::vector<double> ratios;
    Inverse inverse;
    const Run run({.end_time = 10, .time_step = 1, .method = backward_euler}, [&](Stepper&
                                                                                      stepper) {
      stepper.add_preconditioner(inverse)
          .add_time_step_limit([&](double, const Vector&, double& dt_max) -> ode::EvaluationResult {
            const std::size_t step = stepper.statistics().step;
            if (step < sizes.size()) { dt_max = sizes[step]; }
            return core::ok();
          })
          .add_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
            ratios.push_back(stepper.statistics().shift_ratio_since_update);
            return core::ok();
          });
    });
    expect(that % inverse.shifts.size() >= 4U) << fatal;
    inverse.shifts.resize(4);
    expect(that % inverse.shifts == std::vector{1.0, 1 / 0.8, 1 / 0.66, 1 / 0.85});
    expect(that % inverse.times.size() == 1U);
    constexpr double tolerance = 1e-12;
    expect(approx(ratios[2], 1 / 0.9, tolerance));
    expect(that % ratios[4] == 1.0) << "after an update";
    expect(approx(ratios[7], 0.66 / 0.8, tolerance));
  };

  tag("fn:ansatz::ode::TimeStepper::add_preconditioner") / "takes other schedules"_test = [] {
    Inverse inverse;
    const Run run(long_run, [&](Stepper& stepper) {
      stepper.add_preconditioner(inverse, core::EverySteps(50), core::EverySteps(25));
    });
    expect(that % inverse.times == std::vector{0x1p-7, 51 * 0x1p-7, 101 * 0x1p-7});
    expect(that % inverse.shifts.size() == 5U) << "after 0, 25, 50, 75 and 100 steps";

    Inverse only_once;
    Run second(long_run,
               [&](Stepper& stepper) { stepper.add_preconditioner(only_once, Never(), Never()); });
    expect(that % only_once.times.size() == 1U) << "the first step always updates";
    expect(that % only_once.shifts.size() == 1U);
    expect(static_cast<bool>(second.stepper.solve(second.s.u)));
    expect(that % only_once.times.size() == 2U) << "and so does the first one of another run";
  };

  tag("fn:ansatz::ode::TimeStepper::add_preconditioner") /
      "tells schedules about the last solve"_test = [] {
    struct Counts {
      std::vector<std::size_t>* nonlinear;
      std::vector<std::size_t>* linear;
      [[nodiscard]] bool is_due(const ode::StepStatistics& statistics) const {
        nonlinear->push_back(statistics.nonlinear_iterations_last_step);
        linear->push_back(statistics.linear_iterations_last_step);
        return false;
      }
    };
    std::vector<std::size_t> nonlinear;
    std::vector<std::size_t> linear;
    Inverse inverse;
    const Run run(long_run, [&](Stepper& stepper) {
      stepper.add_preconditioner(inverse, Counts{.nonlinear = &nonlinear, .linear = &linear});
    });
    const ode::StepStatistics& statistics = run.stepper.statistics();
    expect(that % nonlinear.size() == 120U) << "once for each step";
    expect(that % nonlinear.front() == 0U);
    const auto sum = [](const std::vector<std::size_t>& counts, std::size_t last) {
      return std::ranges::fold_left(counts, last, std::plus());
    };
    expect(that % sum(nonlinear, statistics.nonlinear_iterations_last_step) ==
           statistics.nonlinear_iterations);
    expect(that % sum(linear, statistics.linear_iterations_last_step) ==
           statistics.linear_iterations);
  };

  tag("fn:ansatz::ode::TimeStepper::add_preconditioner") / "rejects a second one"_test = [] {
    ImplicitSetup<double> s;
    Stepper stepper(one_step, s.layout);
    Inverse inverse;
    stepper.add_preconditioner(inverse);
    expect(that % fatal_message([&] { stepper.add_preconditioner(inverse); }) ==
           "the time stepper has a preconditioner already"sv);
  };
};
}  // namespace
