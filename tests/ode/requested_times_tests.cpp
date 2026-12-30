#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "stepper_setup.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <ranges>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;

using Vector = linalg::Vector<double>;
using Stepper = ode::TimeStepper<Vector>;
using Times = std::vector<double>;

// Notes the times at which it is called.
auto record(Times& times) {
  return [&times](double t, const Vector&) -> ode::EvaluationResult {
    times.push_back(t);
    return core::ok();
  };
}

// Notes the size of the last step.
auto record_dt(const Stepper& stepper, std::vector<double>& sizes) {
  return [&](double, const Vector&) -> ode::EvaluationResult {
    if (stepper.statistics().step > 0) { sizes.push_back(stepper.statistics().dt); }
    return core::ok();
  };
}

// The times at which a run calls a function with this schedule.
Times due_times(const ode::TimeStepperSettings& settings, const auto& schedule) {
  Setup<double> s;
  Stepper stepper(settings, s.layout);
  Times times;
  stepper.add_explicit_residual(entrywise<double>([](double, double) { return 1.0; }));
  stepper.add_postprocessor(record(times), schedule);
  s.start_from(stepper, 0, 0);
  expect(static_cast<bool>(stepper.solve(s.u)));
  expect(that % stepper.statistics().time == settings.end_time);
  const double duration = settings.end_time - settings.start_time;
  const double tolerance = 1e-12 * duration;
  expect(approx(s.u.owned_values()[0], duration, tolerance));
  return times;
}

const suite<"requested times"> requested_times_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::solve") / "steps end exactly at requested times"_test =
      [](double dt) {
        const ode::TimeStepperSettings settings{.end_time = 1, .time_step = dt};
        const Times irregular{0.1, 0.123456789, 0.5, 0.5000001, 0.9};
        expect(that % due_times(settings, core::AtTimes(irregular)) == irregular);
        expect(that % due_times(settings, core::EveryInterval(0.3)) == Times{0, 0.3, 2 * 0.3, 3 * 0.3});
        expect(that % due_times(settings, core::EveryInterval(0.3, 0.25)) ==
               Times{0.25, 0.25 + 0.3, 0.25 + (2 * 0.3)});
      } | std::array{0.01, 0.07, 0.1, 0.3, 5.0};

  tag("fn:ansatz::ode::TimeStepper::solve") / "requested times can be the start and the end"_test = [] {
    const ode::TimeStepperSettings settings{.start_time = 1, .end_time = 2, .time_step = 0.3};
    expect(that % due_times(settings, core::AtTimes{0.5, 1, 2, 2.5}) == Times{1, 2});
    expect(that % due_times(settings, core::EveryInterval(1)) == Times{1, 2});
    expect(that % due_times(settings, core::AtTimes{0.5, 2.0001}) == Times{});
  };

  // -0.9 + 3 * 0.3 is -1.1e-16.
  tag("fn:ansatz::ode::TimeStepper::solve") / "an end at 0 can differ by the rounding of the start"_test = [] {
    const ode::TimeStepperSettings settings{.start_time = -0.9, .end_time = 0, .time_step = 0.0375};
    const Times times = due_times(settings, core::EveryInterval(0.3, -0.9));
    expect(that % times.size() == 4U) << fatal;
    expect(that % times.back() == 0.0);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / tag("fn:ansatz::core::AllOf") /
      "when all schedules are due does not depend on the step"_test = [](double dt) {
    const ode::TimeStepperSettings settings{.end_time = 1, .time_step = dt};
    const core::AllOf both(core::EveryInterval(0.1), core::EveryInterval(0.25));
    expect(that % due_times(settings, both) == Times{0, 0.5, 1});
  } | std::array{0.05, 0.25, 1.0};

  // 3 * 0.1 is above 0.3, and 3 * 0.3 below 0.9.
  tag("fn:ansatz::ode::TimeStepper::solve") / "times that differ by rounding take one step"_test = [] {
    struct Case {
      double start;
      double end;
      double interval;
      std::size_t steps;
      Times due;
    };
    const std::vector<Case> cases{
        {.start = 0, .end = 0.3, .interval = 0.1, .steps = 3, .due = {0, 0.1, 0.2, 0.3}},
        {.start = 0, .end = 0.9, .interval = 0.3, .steps = 3, .due = {0, 0.3, 0.6, 0.9}},
        {.start = 0.3, .end = 0.5, .interval = 0.1, .steps = 2, .due = {0.3, 0.4, 0.5}},
    };
    for (const Case& c : cases) {
      Setup<double> s;
      Stepper stepper({.start_time = c.start, .end_time = c.end, .time_step = 1}, s.layout);
      Times by_interval;
      Times by_time;
      stepper.add_explicit_residual(entrywise<double>([](double, double) { return 1.0; }));
      stepper.add_postprocessor(record(by_interval), core::EveryInterval(c.interval));
      stepper.add_postprocessor(record(by_time), core::AtTimes(c.due));
      s.start_from(stepper, 0, 0);
      expect(static_cast<bool>(stepper.solve(s.u)));
      expect(that % stepper.statistics().step == c.steps) << "end=" << c.end;
      expect(that % by_interval == by_time) << "end=" << c.end;
      expect(that % by_time.size() == c.due.size()) << "end=" << c.end << fatal;
      expect(that % by_time.back() == c.end) << "the end is exact";
    }
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "makes no tiny step before a requested time"_test = [] {
    Setup<double> s;
    Stepper stepper({.end_time = 2, .time_step = 0.25}, s.layout);
    std::vector<double> sizes;
    stepper.add_explicit_residual(entrywise<double>([](double, double) { return 1.0; }));
    stepper.add_postprocessor(record_dt(stepper, sizes));
    Times times;
    stepper.add_postprocessor(record(times), core::AtTimes{1.01});
    s.start_from(stepper, 0, 0);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % times == Times{1.01});
    // 0.26 is left after three steps. At the end, 0.24 is not much less than a step.
    const std::vector<double> want{0.25, 0.25, 0.25, 0.13, 0.13, 0.25, 0.25, 0.25, 0.24};
    expect(that % sizes.size() == want.size()) << fatal;
    constexpr double tolerance = 1e-14;
    for (const auto& [size, expected] : std::views::zip(sizes, want)) {
      expect(approx(size, expected, tolerance));
    }
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "rounding does not add up in a long run"_test = [] {
    constexpr std::size_t steps = 50'000;
    Setup<double> s;
    Stepper stepper({.end_time = 5000, .time_step = 0.1}, s.layout);
    double largest_error = 0;
    double smallest = 1;
    double largest = 0;
    stepper.add_explicit_residual(entrywise<double>([](double, double) { return 1.0; }));
    stepper.add_postprocessor([&](double t, const Vector&) -> ode::EvaluationResult {
      const ode::StepStatistics& now = stepper.statistics();
      largest_error = std::max(largest_error, std::abs(t - (static_cast<double>(now.step) * 0.1)));
      if (now.step > 0) {
        smallest = std::min(smallest, now.dt);
        largest = std::max(largest, now.dt);
      }
      return core::ok();
    });
    s.start_from(stepper, 0, 0);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % stepper.statistics().step == steps);
    expect(that % largest_error < 1e-12) << "the last digit of the time";
    constexpr double tolerance = 1e-12;
    expect(approx(smallest, 0.1, tolerance));
    expect(approx(largest, 0.1, tolerance));
  };

  // The time is rounded by up to 6e-8 there. The sizes of the steps still add up to 0.75, also after
  // a run that ended early.
  tag("fn:ansatz::ode::TimeStepper::solve") / "the steps add up exactly at large times"_test = [] {
    Setup<double> s;
    Stepper stepper({.start_time = 1e9, .end_time = 1e9 + 0.75, .time_step = 0.1}, s.layout);
    bool fails = true;
    stepper.add_explicit_residual(entrywise<double>([](double, double) { return 1.0; }));
    stepper.add_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
      if (fails and stepper.statistics().step == 1) {
        return core::recoverable(core::EvaluationError::invalid_state, "disk full");
      }
      return core::ok();
    });
    s.start_from(stepper, 0, 0);
    expect(not stepper.solve(s.u));
    fails = false;
    s.u.zero();
    expect(static_cast<bool>(stepper.solve(s.u)));
    constexpr double tolerance = 1e-14;
    expect(approx(s.u.owned_values()[0], 0.75, tolerance));
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "misses no requested time in a long run"_test = [] {
    const Times times =
        due_times({.start_time = 100, .end_time = 1100, .time_step = 0.06}, core::EveryInterval(0.1));
    expect(that % times.size() == 10'001U) << fatal;
    Times want;
    for (const int i : std::views::iota(1000, 11'000)) { want.push_back(i * 0.1); }
    want.push_back(1100);  // the end
    expect(times == want);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "no function sees a time after the requested one"_test =
      [] {
        Setup<double> s;
        Stepper stepper({.end_time = 1, .time_step = 0.1}, s.layout);
        Times evaluated;
        Times changed;
        stepper.add_explicit_residual([&](double t, const Vector&, Vector&) -> ode::EvaluationResult {
          evaluated.push_back(t);
          return core::ok();
        });
        const auto note_change = [&](double t, Vector&) -> ode::EvaluationResult {
          changed.push_back(t);
          return core::ok();
        };
        stepper.add_stage_postprocessor(note_change).add_step_postprocessor(note_change);
        Times times;
        stepper.add_postprocessor(record(times));
        s.start_from(stepper, 0, 0);
        expect(static_cast<bool>(stepper.solve(s.u)));
        expect(that % times.size() == 11U) << fatal;
        expect(that % evaluated.size() == 30U) << fatal;
        expect(that % changed.size() == 40U) << fatal;
        for (std::size_t step = 0; step < 10; ++step) {
          const double after = times[step + 1];
          expect(that % evaluated[3 * step] == times[step]);
          expect(that % evaluated[(3 * step) + 1] == after);
          expect(that % changed[4 * step] == after);
          expect(that % changed[(4 * step) + 2] == after);
          expect(that % changed[(4 * step) + 3] == after);
        }
      };

  tag("fn:ansatz::ode::TimeStepper::add_postprocessor") / "takes combined schedules"_test = [] {
    const ode::TimeStepperSettings settings{.end_time = 1, .time_step = 0.25};
    // Two steps of 0.15 lead from 0.6 to 0.9. The first of them is the fourth one of the run.
    expect(that % due_times(settings, core::AnyOf(core::EverySteps(4), core::AtTimes{0.6, 0.9})) ==
           Times{0, 0.6, 0.75, 0.9});
    expect(that % due_times(settings, core::AllOf(core::EveryInterval(0.3), core::AtTimes{0.6, 0.7})) ==
           Times{0.6});
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "ignores a requested time that has passed"_test = [] {
    struct Asks {
      double time;
      static bool is_due(const ode::StepStatistics& /*statistics*/) { return true; }
      [[nodiscard]] double next_time(const ode::StepStatistics& /*statistics*/) const { return time; }
    };
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    for (const double time : {-1.0, 0.0, nan}) {
      expect(that % due_times({.end_time = 1, .time_step = 0.5}, Asks{time}) == Times{0, 0.5, 1});
    }
  };
};
}  // namespace
