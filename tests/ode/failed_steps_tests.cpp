#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "implicit_setup.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <string>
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

constexpr double tolerance = 1e-12;
constexpr auto backward_euler = ode::Method::backward_euler;

// u' = 1, so the state is the time, if it starts at the start time.
const auto clock_residual = entrywise<double>([](double, double) { return 1.0; });

// Fails for steps that are longer than a limit, in the form of any function of the stepper.
auto fails_above(const Stepper& stepper, double limit) {
  return [&stepper, limit](auto&&...) -> ode::EvaluationResult {
    if (stepper.statistics().dt <= limit * (1 + 1e-6)) { return core::ok(); }
    return core::recoverable(core::EvaluationError::invalid_state, "negative density");
  };
}

// Notes the size of each step.
auto record_dt(const Stepper& stepper, std::vector<double>& sizes) {
  return [&](double, const Vector&) -> ode::EvaluationResult {
    if (stepper.statistics().step > 0) { sizes.push_back(stepper.statistics().dt); }
    return core::ok();
  };
}

void expect_sizes(const std::vector<double>& sizes, const std::vector<double>& first) {
  expect(that % sizes.size() >= first.size()) << fatal;
  for (std::size_t i = 0; i < first.size(); ++i) {
    expect(approx(sizes[i], first[i], tolerance)) << "step" << i + 1;
  }
}

const suite<"failed steps"> failed_steps_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::solve") /
      "repeats a failed step with a quarter of it, which then grows"_test = [] {
    Setup<double> s;
    Stepper stepper({.end_time = 8, .time_step = 1}, s.layout);
    bool fails = true;
    std::vector<double> sizes;
    stepper.add_explicit_residual(clock_residual)
        .add_step_postprocessor([&](double, Vector& u) -> ode::EvaluationResult {
          if (not fails) { return core::ok(); }
          fails = false;
          u.zero();
          return core::recoverable(core::EvaluationError::invalid_state, "negative density");
        })
        .add_postprocessor(record_dt(stepper, sizes));
    s.start_from(stepper, 0, 1);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect_sizes(sizes, {0.25, 0.3, 0.36, 0.432, 0.5184, 0.62208, 0.746496, 0.8957952, 1, 1});
    expect(that % stepper.statistics().rejected_steps == 1U);
    expect(that % stepper.statistics().time == 8.0);
    expect(approx(s.u.owned_values()[0], 8.0, tolerance));
    expect(approx(s.u.owned_values()[1], 9.0, tolerance));

    s.u.zero();
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % stepper.statistics().step == 8U) << "a new run starts with full steps";
    expect(that % stepper.statistics().rejected_steps == 0U);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") /
      "takes the factor and the growth from the settings"_test = [] {
    Setup<double> s;
    Stepper stepper({.end_time = 4, .time_step = 1, .failed_step_factor = 0.5, .step_growth = 1},
                    s.layout);
    std::vector<double> sizes;
    stepper.add_explicit_residual(clock_residual)
        .add_step_postprocessor(fails_above(stepper, 0.3))
        .add_postprocessor(record_dt(stepper, sizes));
    s.start_from(stepper, 0, 0);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % sizes == std::vector<double>(16, 0.25));
    expect(that % stepper.statistics().rejected_steps == 2U);
  };

  // u' = -3 u. The first stage is u (1 - 3 dt), which is negative for a step above 1 / 3.
  tag("fn:ansatz::ode::TimeStepper::solve") /
      "an explicit method keeps a state positive"_test = [] {
    Setup<double> s;
    Stepper stepper({.end_time = 3, .time_step = 1}, s.layout);
    std::size_t evaluations = 0;
    std::vector<double> sizes;
    std::vector<double> states;
    stepper
        .add_explicit_residual(
            [&](double, const Vector& u, Vector& u_dot) -> ode::EvaluationResult {
              ++evaluations;
              u_dot = -3 * u;
              if (u.owned_values()[0] >= 0) { return core::ok(); }
              return core::recoverable(core::EvaluationError::invalid_state, "negative density");
            })
        .add_postprocessor([&](double, const Vector& u) -> ode::EvaluationResult {
          sizes.push_back(stepper.statistics().dt);
          states.push_back(u.owned_values()[0]);
          return core::ok();
        });
    s.start_from(stepper, 1, 2);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % stepper.statistics().rejected_steps >= 2U)
        << "it tries larger steps from time to time";
    expect(that % stepper.statistics().explicit_residual_evaluations == evaluations);
    for (std::size_t i = 1; i != sizes.size(); ++i) {
      const double z = -3 * sizes[i];
      expect(that % sizes[i] < 0.3334);
      expect(approx(states[i], states[i - 1] * (1 + z + z * z / 2 + z * z * z / 6), tolerance))
          << "i=" << i;
    }
  };

  // u' = u^2 from 1. A step solves dt u^2 - u + start = 0, which has no real solution if
  // 4 dt start > 1.
  tag("fn:ansatz::ode::TimeStepper::solve") /
      "an implicit method repeats steps without a solution"_test = [] {
    ImplicitSetup<double> s({.max_iterations = 20});
    Stepper stepper({.end_time = 0.5, .time_step = 0.5, .method = backward_euler}, s.layout);
    std::vector<double> sizes;
    std::vector<double> states;
    std::size_t residuals = 0;
    std::size_t jvps = 0;
    const auto residual =
        implicit_entrywise<double>([](double, double u, double u_dot) { return u_dot - u * u; });
    stepper
        .add_implicit_residual([&](double t, const Vector& u, const Vector& u_dot, Vector& out) {
          ++residuals;
          return residual(t, u, u_dot, out);
        })
        .add_jvp([&](double, const Vector& u, const Vector&, const Vector& v, const Vector& v_dot,
                     Vector& out) -> ode::EvaluationResult {
          ++jvps;
          for (std::size_t i = 0; i < 2; ++i) {
            out.owned_values()[i] +=
                v_dot.owned_values()[i] - 2 * u.owned_values()[i] * v.owned_values()[i];
          }
          return core::ok();
        })
        .add_postprocessor([&](double, const Vector& u) -> ode::EvaluationResult {
          sizes.push_back(stepper.statistics().dt);
          states.push_back(u.owned_values()[0]);
          return core::ok();
        });
    s.connect_and_start(stepper, 1, 1);
    expect(static_cast<bool>(stepper.solve(s.u)));
    const ode::StepStatistics& statistics = stepper.statistics();
    expect(that % statistics.time == 0.5);
    expect(that % statistics.rejected_steps >= 1U);
    expect(that % statistics.implicit_residual_evaluations == residuals)
        << "also those of failed steps";
    expect(that % statistics.jvp_evaluations == jvps);
    expect(approx(sizes[1], 0.125, tolerance));
    for (std::size_t i = 1; i != sizes.size(); ++i) {
      constexpr double solver_tolerance = 1e-6;
      expect(approx(states[i] - sizes[i] * states[i] * states[i], states[i - 1], solver_tolerance))
          << "i=" << i;
    }
  };

  tag("fn:ansatz::ode::TimeStepper::solve") /
      "repeats a step after a failure of any function in it"_test = [] {
    const auto explicit_run = [](auto add) {
      Setup<double> s;
      Stepper stepper({.end_time = 1, .time_step = 0.5}, s.layout);
      add(stepper);
      s.start_from(stepper, 0, 0);
      const auto result = stepper.solve(s.u);
      expect(static_cast<bool>(result));
      expect(that % stepper.statistics().rejected_steps == 1U);
      expect(approx(s.u.owned_values()[0], 1.0, tolerance));
    };
    explicit_run([](Stepper& stepper) {
      stepper.add_explicit_residual(clock_residual)
          .add_stage_postprocessor(fails_above(stepper, 0.4));
    });
    explicit_run([](Stepper& stepper) {
      stepper.add_explicit_residual(clock_residual)
          .add_step_postprocessor(fails_above(stepper, 0.4));
    });

    enum class Bad { residual, jvp_setup, jvp, residual_scale, step };
    for (const Bad bad :
         {Bad::residual, Bad::jvp_setup, Bad::jvp, Bad::residual_scale, Bad::step}) {
      ImplicitSetup<double> s;
      Stepper stepper({.end_time = 1, .time_step = 0.5, .method = backward_euler}, s.layout);
      const auto check = [&stepper, bad](Bad here) {
        return fails_above(stepper, bad == here ? 0.4 : 1)();
      };
      stepper
          .add_implicit_residual([&](double, const Vector&, const Vector& u_dot, Vector& out) {
            for (std::size_t i = 0; i < 2; ++i) {
              out.owned_values()[i] += u_dot.owned_values()[i] - 1;
            }
            return check(Bad::residual);
          })
          .add_jvp_setup(
              [&](double, const Vector&, const Vector&) { return check(Bad::jvp_setup); })
          .add_jvp([&](double, const Vector&, const Vector&, const Vector&, const Vector& v_dot,
                       Vector& out) {
            out += v_dot;
            return check(Bad::jvp);
          })
          .add_residual_scale([&](double dt, const Vector&, const Vector& weights, Vector& scale) {
            scale += dt * weights;
            return check(Bad::residual_scale);
          })
          .add_step_postprocessor([&](double, Vector&) { return check(Bad::step); });
      s.connect_and_start(stepper, 0, 0);
      expect(static_cast<bool>(stepper.solve(s.u))) << "function" << static_cast<int>(bad);
      expect(that % stepper.statistics().rejected_steps == 1U)
          << "function" << static_cast<int>(bad);
      expect(approx(s.u.owned_values()[0], 1.0, 1e-7)) << "function" << static_cast<int>(bad);
    }
  };

  tag("fn:ansatz::ode::TimeStepper::solve") /
      "starts a failed solve anew, with the scale of the new size"_test = [] {
    ImplicitSetup<double> s;
    Stepper stepper({.end_time = 1, .time_step = 1, .method = backward_euler}, s.layout);
    ScriptedSolver solver{.succeeds = [&] { return stepper.statistics().dt < 1; }};
    stepper
        .add_implicit_residual(
            implicit_entrywise<double>([](double, double, double u_dot) { return u_dot; }))
        .add_jvp(jvp_entrywise<double>([](double, double, double, double v_dot) { return v_dot; }))
        .add_nonlinear_solver(solver);
    s.start_from(stepper, 3, 3);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % solver.guesses.size() >= 2U) << fatal;
    expect(that % solver.guesses[0] == 3.0);
    expect(that % solver.guesses[1] == 3.0) << "and not what the failed solve left behind";
    expect(approx(solver.scales[1], 0.25 * solver.scales[0], tolerance * solver.scales[0]));
  };

  // The limit, or a requested time, asks for a step much smaller than `time_step`.
  tag("fn:ansatz::ode::TimeStepper::solve") /
      "repeats a step that was small from the start"_test = [](bool has_limit) {
    Setup<double> s;
    Stepper stepper({.end_time = has_limit ? 1e-6 : 1, .time_step = 1}, s.layout);
    bool fails = true;
    stepper.add_explicit_residual(clock_residual)
        .add_time_step_limit([&](double, const Vector&, double& dt_max) -> ode::EvaluationResult {
          if (has_limit) { dt_max = 1e-7; }
          return core::ok();
        })
        .add_step_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
          if (not fails) { return core::ok(); }
          fails = false;
          expect(that % stepper.statistics().dt <= 1.1e-7);
          return core::recoverable(core::EvaluationError::invalid_state, "negative density");
        })
        .add_postprocessor([](double, const Vector&) { return ode::EvaluationResult(core::ok()); },
                           core::AtTimes{1e-7});
    s.start_from(stepper, 0, 0);
    expect(that % failed_run(stepper, s.u).message == ""sv);
    expect(that % stepper.statistics().rejected_steps == 1U);
  } | std::vector{false, true};

  tag("fn:ansatz::ode::TimeStepper::solve") / "a failure of the smallest step is fatal"_test = [] {
    Setup<double> s;
    Stepper stepper({.end_time = 3, .time_step = 1, .min_time_step = 0.1}, s.layout);
    std::vector<double> tried;
    stepper.add_explicit_residual(clock_residual)
        .add_step_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
          if (stepper.statistics().step == 0) { return core::ok(); }
          tried.push_back(stepper.statistics().dt);
          return core::recoverable(core::EvaluationError::invalid_state,
                                   "negative density in cell 12");
        });
    s.start_from(stepper, 0, 0);
    std::string message;
    std::string file;
    try {
      stepper.solve(s.u).ignore();
    } catch (const core::FatalError& error) {
      message = error.message();
      file = error.where().file_name();
    }
    expect(file.ends_with("failed_steps_tests.cpp"))
        << "where the last failure was created, not" << file;
    expect(
        that % message ==
        "the step from the time 1 failed, also with the smallest size 0.1: "
        "negative density in cell 12"sv);
    expect(that % tried == std::vector{1.0, 0.25, 0.1});
    expect(that % stepper.statistics().step == 1U);
    expect(that % stepper.statistics().time == 1.0);
    expect(approx(s.u.owned_values()[0], 1.0, tolerance)) << "the last good state";
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "gives up after a bounded number of tries"_test = [] {
    const auto rejected = [](const ode::TimeStepperSettings& settings, double limit = 10) {
      Setup<double> s;
      Stepper stepper(settings, s.layout);
      stepper.add_explicit_residual(clock_residual)
          .add_step_postprocessor(fails_above(stepper, 0))
          .add_time_step_limit(
              [limit](double, const Vector&, double& dt_max) -> ode::EvaluationResult {
                dt_max = limit;
                return core::ok();
              });
      s.start_from(stepper, 0, 0);
      expect(fatal_message([&] { stepper.solve(s.u).ignore(); }).contains("negative density"));
      expect(that % stepper.statistics().step == 0U);
      return stepper.statistics().rejected_steps;
    };
    expect(that % rejected({.end_time = 1, .time_step = 1}) == 11U)
        << "4^-10 is less than a millionth";
    expect(that % rejected({.end_time = 1, .time_step = 1}, 1e-7) == 11U)
        << "of the step that was planned";
    expect(that % rejected({.end_time = 1, .time_step = 1, .failed_step_factor = 0.9}) == 127U);
    expect(that % rejected({.end_time = 1, .time_step = 1, .min_time_step = 1}) == 1U);
    // A step of 1 is lost to rounding, and those of 4 are not.
    expect(that % rejected({.start_time = 1e16, .end_time = 1e16 + 40, .time_step = 4}) == 1U);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") /
      "smaller steps end at requested times and keep to a limit"_test = [](ode::Method method) {
    ImplicitSetup<double> s;
    Stepper stepper({.end_time = 2, .time_step = 1, .method = method}, s.layout);
    std::vector<double> times;
    std::vector<double> sizes;
    stepper.add_explicit_residual(clock_residual)
        .add_implicit_residual(
            implicit_entrywise<double>([](double, double, double u_dot) { return u_dot - 1; }))
        .add_jvp(jvp_entrywise<double>([](double, double, double, double v_dot) { return v_dot; }))
        .add_time_step_limit([](double t, const Vector&, double& dt_max) -> ode::EvaluationResult {
          dt_max = t < 1 ? 0.3 : 1;
          return core::ok();
        })
        .add_step_postprocessor(fails_above(stepper, 0.2))
        .add_postprocessor(record_dt(stepper, sizes))
        .add_postprocessor(
            [&](double t, const Vector& u) -> ode::EvaluationResult {
              times.push_back(t);
              expect(approx(u.owned_values()[0], t, 1e-6));
              return core::ok();
            },
            core::AtTimes{0.01, 0.7, 0.71, 1.9});
    s.connect_and_start(stepper, 0, 0);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % times == std::vector{0.01, 0.7, 0.71, 1.9});
    expect(that % stepper.statistics().time == 2.0);
    expect(that % stepper.statistics().step == sizes.size());
    expect(that % stepper.statistics().rejected_steps > 1U);
    for (const double size : sizes) { expect(that % size < 0.20001); }
  } | std::vector{ode::Method::ssprk3, backward_euler};

  // The first step is half of 0.5, as one of 0.4 would leave a short one.
  tag("fn:ansatz::ode::TimeStepper::solve") /
      "reduces the size that was tried, in each run anew"_test = [] {
    Setup<double> s;
    Stepper stepper({.end_time = 0.5, .time_step = 0.4, .step_growth = 1}, s.layout);
    std::vector<double> sizes;
    stepper.add_explicit_residual(clock_residual)
        .add_step_postprocessor(fails_above(stepper, 0.2))
        .add_postprocessor(record_dt(stepper, sizes));
    s.start_from(stepper, 0, 0);
    for (int run = 0; run < 2; ++run) {
      sizes.clear();
      expect(static_cast<bool>(stepper.solve(s.u)));
      expect(that % sizes == std::vector<double>(8, 0.0625)) << "run" << run;
      expect(that % stepper.statistics().rejected_steps == 1U) << "run" << run;
    }
  };

  // The steps to the times are halved at first. Without growth of short steps, that would not end.
  tag("fn:ansatz::ode::TimeStepper::solve") /
      "steps between requested times grow back too"_test = [] {
    Setup<double> s;
    Stepper stepper({.end_time = 10, .time_step = 1}, s.layout);
    std::vector<double> sizes;
    bool fails = true;
    stepper.add_explicit_residual(clock_residual)
        .add_step_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
          if (not fails) { return core::ok(); }
          fails = false;
          return core::recoverable(core::EvaluationError::invalid_state, "negative density");
        })
        .add_postprocessor(record_dt(stepper, sizes), core::EveryInterval(1));
    s.start_from(stepper, 0, 0);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % sizes.size() == 10U) << fatal;
    expect(that % sizes.front() < 0.5);
    expect(that % sizes.back() == 1.0);
  };

  tag("fn:ansatz::ode::TimeStepper") /
      "rejects settings for failed steps that cannot work"_test = [] {
    Setup<double> s;
    const auto message = [&s](double min_step, double factor, double growth) {
      return fatal_message([&] {
        Stepper({.end_time = 1,
                 .time_step = 0.5,
                 .min_time_step = min_step,
                 .failed_step_factor = factor,
                 .step_growth = growth},
                s.layout);
      });
    };
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    for (const double bad : {-0.1, 0.6, nan}) {
      expect(that % message(bad, 0.5, 2) ==
             "the smallest time step has to be between 0 and the time step"sv);
    }
    for (const double bad : {0.0, 0.91, 1 - 1e-7, nan}) {
      expect(that % message(0.1, bad, 2) ==
             "the factor for a failed step has to be positive and at most 0.9"sv);
    }
    for (const double bad : {0.9, std::numeric_limits<double>::infinity(), nan}) {
      expect(that % message(0.1, 0.5, bad) ==
             "the growth of the steps has to be at least 1, and finite"sv);
    }
    expect(that % message(0.5, 0.5, 1) == ""sv);
  };
};
}  // namespace
