#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "stepper_setup.hpp"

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
