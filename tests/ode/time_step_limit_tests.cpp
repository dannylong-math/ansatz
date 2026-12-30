#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "../recording_communication.hpp"
#include "stepper_setup.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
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

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

const auto constant_slope = entrywise<double>([](double, double) { return 1.0; });

// Limits each step to a function of the time.
template <class F>
auto limit_at(F f) {
  return [f](double t, const Vector&, double& dt_max) -> ode::EvaluationResult {
    dt_max = f(t);
    return core::ok();
  };
}

// The error at t = 1 of u' = u cos(3 t), with steps that vary between h / 2 and 3 h / 2.
double error_with_varying_steps(double h) {
  Setup<double> s;
  Stepper stepper({.end_time = 1, .time_step = 1}, s.layout);
  stepper.add_explicit_residual(entrywise<double>([](double t, double u) { return u * std::cos(3 * t); }));
  stepper.add_time_step_limit(limit_at([h](double t) { return h * (1 + (0.5 * std::sin(20 * t))); }));
  stepper.add_postprocessor([](double, const Vector&) -> ode::EvaluationResult { return core::ok(); },
                            core::AtTimes{0.3, 0.77});
  s.start_from(stepper, 1, 1);
  expect(static_cast<bool>(stepper.solve(s.u)));
  return std::abs(s.u.owned_values()[0] - std::exp(std::sin(3.0) / 3));
}

const suite<"time step limit"> time_step_limit_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::add_time_step_limit") / "each step respects the limit at its start"_test =
      [] {
        const auto limit = [](double t) { return t < 0.5 ? 0.0625 : (t < 1 ? 0.125 : infinity); };
        Setup<double> s;
        Stepper stepper({.end_time = 2, .time_step = 0.25}, s.layout);
        std::vector<double> sizes;
        stepper.add_explicit_residual(constant_slope).add_time_step_limit(limit_at(limit));
        stepper.add_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
          sizes.push_back(stepper.statistics().dt);
          return core::ok();
        });
        s.start_from(stepper, 0, 0);
        expect(static_cast<bool>(stepper.solve(s.u)));
        std::vector<double> want{0};
        want.insert(want.end(), 8, 0.0625);
        want.insert(want.end(), 4, 0.125);
        want.insert(want.end(), 4, 0.25);  // the size in the settings
        expect(that % sizes == want);
        expect(that % stepper.statistics().time_step_limit_evaluations == 16U);
        expect(that % s.u.owned_values()[0] == 2.0);
      };

  tag("fn:ansatz::ode::TimeStepper::add_time_step_limit") / "sees the state at the start of the step"_test =
      [] {
        Setup<double> s;
        Stepper stepper({.end_time = 1, .time_step = 0.5}, s.layout);
        std::vector<double> times;
        std::vector<double> states;
        stepper.add_explicit_residual(constant_slope);
        stepper.add_time_step_limit([&](double t, const Vector& u, double& dt_max) -> ode::EvaluationResult {
          times.push_back(t);
          states.push_back(u.owned_values()[0]);
          expect(that % dt_max == infinity) << "no limit unless the function sets one";
          return core::ok();
        });
        stepper.add_step_postprocessor([](double, Vector& u) -> ode::EvaluationResult {
          u *= 2.0;
          return core::ok();
        });
        s.start_from(stepper, 0, 0);
        expect(static_cast<bool>(stepper.solve(s.u)));
        expect(that % times == std::vector{0.0, 0.5});
        constexpr double tolerance = 1e-15;
        expect(that % states.size() == 2U) << fatal;
        expect(approx(states[1], 1.0, tolerance)) << "after the changes";
      };

  tag("fn:ansatz::ode::TimeStepper::solve") / "steps that vary keep order 3 and the exact times"_test = [] {
    double error = error_with_varying_steps(0.1);
    for (const double h : {0.05, 0.025, 0.0125}) {
      const double next = error_with_varying_steps(h);
      constexpr double tolerance = 0.35;
      expect(approx(std::log2(error / next), 3.0, tolerance)) << "h=" << h;
      error = next;
    }
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "rounding does not add up if the steps vary"_test = [] {
    Setup<double> s;
    Stepper stepper({.end_time = 1000, .time_step = 1}, s.layout);
    core::EverySteps every_second(2);
    // Two steps are 0.3 together, but none of the numbers is exact.
    stepper.add_explicit_residual(constant_slope);
    stepper.add_time_step_limit([&](double, const Vector&, double& dt_max) -> ode::EvaluationResult {
      dt_max = every_second.is_due(stepper.statistics()) ? 0.1 : 0.2;
      return core::ok();
    });
    double largest_error = 0;
    stepper.add_postprocessor([&](double t, const Vector&) -> ode::EvaluationResult {
      const auto pairs = std::floor(static_cast<double>(stepper.statistics().step) / 2);
      if (t < 999) { largest_error = std::max(largest_error, std::abs(t - (pairs * 3 / 10))); }
      return core::ok();
    }, core::EverySteps(2));
    s.start_from(stepper, 0, 0);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % stepper.statistics().step > 6000U);
    expect(that % largest_error < 3e-13);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "a limit that is not positive is a failure"_test =
      [](double bad) {
        Setup<double> s;
        Stepper stepper({.end_time = 2, .time_step = 1}, s.layout);
        stepper.add_explicit_residual(constant_slope);
        stepper.add_time_step_limit(limit_at([bad](double t) { return t < 1 ? 1 : bad; }));
        s.start_from(stepper, 0, 0);
        const auto result = stepper.solve(s.u);
        expect(not result) << fatal;
        expect(result.error().error_code == ode::StepError::evaluation_failed);
        expect(result.error().message.starts_with("the time step limit is not positive: "));
        expect(that % stepper.statistics().time == 1.0);
        expect(that % s.u.owned_values()[0] == 1.0);
      } | std::array{0.0, -1.0, nan, -infinity};

  tag("fn:ansatz::ode::TimeStepper::solve") / "stops if the limit does not let the time advance"_test = [] {
    Setup<double> s;
    Stepper stepper({.end_time = 2, .time_step = 1}, s.layout);
    int evaluations = 0;
    stepper.add_explicit_residual([&](double, const Vector&, Vector&) -> ode::EvaluationResult {
      ++evaluations;
      return core::ok();
    });
    stepper.add_time_step_limit(limit_at([](double t) { return t < 1 ? 1 : 1e-20; }));
    s.start_from(stepper, 5, 5);
    const auto result = stepper.solve(s.u);
    expect(not result) << fatal;
    expect(result.error().error_code == ode::StepError::time_step_too_small);
    expect(that % result.error().message == "a step of 1e-20 does not change the time 1"sv);
    expect(that % stepper.statistics().time == 1.0);
    expect(that % evaluations == 4);
    expect(that % ode::to_string(ode::StepError::time_step_too_small) == "time_step_too_small"sv);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "stops if the limit cannot be computed"_test = [] {
    Setup<double> s;
    Stepper stepper({.end_time = 2, .time_step = 1}, s.layout);
    stepper.add_explicit_residual(constant_slope);
    stepper.add_time_step_limit([](double t, const Vector&, double& dt_max) -> ode::EvaluationResult {
      if (t < 1) { return core::ok(); }
      dt_max = nan;  // must not hide the failure
      return core::recoverable(core::EvaluationError::invalid_state, "no speed of sound");
    });
    s.start_from(stepper, 0, 0);
    const auto result = stepper.solve(s.u);
    expect(not result) << fatal;
    expect(that % result.error().message == "no speed of sound"sv);
    expect(that % stepper.statistics().step == 1U);
  };

  tag("fn:ansatz::ode::TimeStepper::add_time_step_limit") / "needs no message of its own"_test = [] {
    using RecordingVector = linalg::Vector<double, core::backend::Serial, RecordingCommunication<>>;
    const RecordingCommunication communication;
    const core::Context context(core::backend::Serial(), communication);
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 2}));
    auto u = layout.create_vector<double>(core::Lifetime::persistent);
    ode::TimeStepper stepper({.end_time = 4, .time_step = 1}, layout);
    stepper.add_explicit_residual(
        [](double, const RecordingVector&, RecordingVector&) -> ode::EvaluationResult { return core::ok(); });
    stepper.add_time_step_limit(
        [](double, const RecordingVector&, double&) -> ode::EvaluationResult { return core::ok(); });
    registry.connect(stepper);
    registry.allocate();
    expect(static_cast<bool>(stepper.solve(u)));
    expect(that % communication.log->reductions.size() == 12U) << "one for each stage";
  };

  tag("fn:ansatz::ode::TimeStepper::add_time_step_limit") / "rejects an empty function and a second one"_test =
      [] {
        Setup<double> s;
        Stepper stepper({.end_time = 1, .time_step = 1}, s.layout);
        const std::function<ode::EvaluationResult(double, const Vector&, double&)> empty;
        expect(that % fatal_message([&] { stepper.add_time_step_limit(empty); }) ==
               "the time step limit is an empty function"sv);
        const auto limit = limit_at([](double) { return 1.0; });
        stepper.add_time_step_limit(limit);
        expect(that % fatal_message([&] { stepper.add_time_step_limit(limit); }) ==
               "the time stepper has a time step limit already"sv);
      };
};
}  // namespace
