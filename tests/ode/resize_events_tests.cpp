#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "halves.hpp"
#include "stepper_setup.hpp"

#include <cmath>
#include <cstddef>
#include <format>
#include <functional>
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

// Explicit steps for u' = sin(t) - k u^2.
struct Run : Halves {
  explicit Run(const ode::TimeStepperSettings& settings) : stepper(settings, layout) {
    stepper.add_explicit_residual([this](double t, const Vector& state, Vector& u_dot) -> ode::EvaluationResult {
      expect(that % u_dot.owned_values().size() == state.owned_values().size()) << fatal;
      for (std::size_t i = 0; i < state.owned_values().size(); ++i) {
        const double value = state.owned_values()[i];
        u_dot.owned_values()[i] += std::sin(t) - k.owned_values()[i] * value * value;
      }
      return core::ok();
    });
    registry.connect(stepper);
  }
  ode::TimeStepper<Vector> stepper;
};

const suite<"resize events"> resize_events_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::add_resize_event") /
      "explicit steps find the same solution when the size changes"_test = [] {
    const ode::TimeStepperSettings settings{.end_time = 1, .time_step = 0.1};
    Run fixed(settings);
    fixed.start();
    expect(static_cast<bool>(fixed.stepper.solve(fixed.u)));

    Run changing(settings);
    // Within the memory of the vectors, beyond it, and smaller.
    std::vector<core::LocalIndex> sizes{12, 40, 40, 2, 100, 6, 8, 30, 4, 20, 14};
    std::vector<double> times;
    changing.stepper.add_resize_event([&](double t, Vector&) -> ode::EvaluationResult {
      changing.resize(sizes.at(times.size()));
      times.push_back(t);
      return core::ok();
    }, core::Always());
    changing.start();
    expect(static_cast<bool>(changing.stepper.solve(changing.u)));

    expect(that % times.size() == 11U) << "at the start and after each step";
    expect(that % changing.u.owned_values().size() == 14U);
    expect(that % changing.values()[0] == fixed.values()[0]) << "the same bits";
    expect(that % changing.values()[1] == fixed.values()[1]) << "the same bits";
  };

  tag("fn:ansatz::ode::TimeStepper::add_resize_event") /
      "runs between the change of a step and what reads the state"_test = [] {
    Run run({.end_time = 0.2, .time_step = 0.1});
    std::vector<std::string> calls;
    const auto note = [&](const char* name) {
      return [&calls, &run, name](double t, const Vector& u) -> ode::EvaluationResult {
        calls.push_back(std::format("{} {} {} {}", name, run.stepper.statistics().step, t,
                                    u.owned_values().size()));
        return core::ok();
      };
    };
    // In another order than they run.
    run.stepper.add_postprocessor(note("read"))
        .add_resize_event([&](double t, Vector& u) {
          auto result = note("first event")(t, u);
          run.resize(run.layout.shape().owned + 2);
          return result;
        }, core::Always())
        .add_resize_event(note("second event"), core::EverySteps(2))
        .add_step_postprocessor(note("change"))
        .add_time_step_limit([&](double t, const Vector& u, double&) { return note("limit")(t, u); });
    run.start();
    expect(static_cast<bool>(run.stepper.solve(run.u)));
    // The number of steps so far, the time, and the number of unknowns.
    const std::vector<std::string> expected{
        "first event 0 0 10",   "second event 0 0 12",   "read 0 0 12",
        "limit 0 0 12",         "change 0 0.1 12",       //
        "first event 1 0.1 12", "read 1 0.1 14",         //
        "limit 1 0.1 14",       "change 1 0.2 14",       //
        "first event 2 0.2 14", "second event 2 0.2 16", "read 2 0.2 16"};
    expect(that % calls == expected);
  };

  tag("fn:ansatz::ode::TimeStepper::add_resize_event") /
      "steps end at the times that an event asks for"_test = [] {
    Run run({.end_time = 1, .time_step = 0.4});
    std::vector<double> events;
    std::vector<double> later_events;
    std::vector<double> reads;
    run.stepper.add_resize_event([&](double t, Vector&) -> ode::EvaluationResult {
      run.resize(20);
      events.push_back(t);
      return core::ok();
    }, core::AtTimes{0.3, 0.7});
    run.stepper.add_resize_event([&](double t, Vector&) -> ode::EvaluationResult {
      later_events.push_back(t);
      return core::ok();
    }, core::AtTimes{0.9});
    run.stepper.add_postprocessor([&](double t, const Vector&) -> ode::EvaluationResult {
      reads.push_back(t);
      return core::ok();
    }, core::AtTimes{0.5});
    run.start();
    expect(static_cast<bool>(run.stepper.solve(run.u)));
    expect(that % events == std::vector{0.3, 0.7});
    expect(that % later_events == std::vector{0.9});
    expect(that % reads == std::vector{0.5});
    expect(that % run.stepper.statistics().step == 5U) << "0.3, 0.5, 0.7, 0.9 and 1";
  };

  tag("fn:ansatz::ode::TimeStepper::add_resize_event") /
      "small steps after a failure do not depend on a resize"_test = [] {
    const auto sizes_of_steps = [](bool resizes) {
      Run run({.end_time = 1, .time_step = 0.25});
      std::vector<double> sizes;
      run.stepper
          .add_step_postprocessor([&](double, Vector&) -> ode::EvaluationResult {
            if (run.stepper.statistics().rejected_steps > 0) { return core::ok(); }
            return core::recoverable(core::EvaluationError::invalid_state, "the first one fails");
          })
          .add_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
            sizes.push_back(run.stepper.statistics().dt);
            return core::ok();
          })
          .add_resize_event([&](double, Vector&) -> ode::EvaluationResult {
            if (resizes) { run.resize(run.layout.shape().owned + 2); }
            return core::ok();
          }, core::Always());
      run.start();
      expect(static_cast<bool>(run.stepper.solve(run.u)));
      return sizes;
    };
    const std::vector<double> sizes = sizes_of_steps(true);
    expect(that % sizes.size() > 5U) << fatal;
    expect(that % sizes[1] == 0.0625) << "a quarter, after the failure";
    expect(that % sizes[2] == 0.0625 * 1.2) << "and slowly back";
    expect(that % sizes == sizes_of_steps(false));
  };

  tag("fn:ansatz::ode::TimeStepper::add_resize_event") / "a failure ends the run after the step"_test = [] {
    Run run({.end_time = 1, .time_step = 0.25});
    int others = 0;
    const auto count = [&](double, const Vector&) -> ode::EvaluationResult {
      ++others;
      return core::ok();
    };
    run.stepper
        .add_resize_event([&](double t, Vector&) -> ode::EvaluationResult {
          run.resize(20);
          if (t < 0.5) { return core::ok(); }
          return core::recoverable(core::EvaluationError::invalid_state, "no mesh for this");
        }, core::Always())
        .add_resize_event(count, core::Always())
        .add_postprocessor(count);
    run.start();
    const FailedRun failed = failed_run(run.stepper, run.u);
    expect(that % failed.message == "no mesh for this"sv);
    expect(not failed.is_fatal);
    expect(that % run.stepper.statistics().step == 2U);
    expect(that % run.stepper.statistics().rejected_steps == 0U) << "the step is not repeated";
    expect(that % others == 4) << "both at 0 and 0.25, and none after the failure";

    Run shorter({.end_time = 0.5, .time_step = 0.25});
    shorter.start();
    expect(static_cast<bool>(shorter.stepper.solve(shorter.u)));
    expect(that % run.values()[1] == shorter.values()[1]) << "the state after the step";

    const auto again = run.stepper.solve(run.u); // it is past 0.5 at once
    expect(not again and again.error().error_code == ode::StepError::evaluation_failed);
  };

  tag("fn:ansatz::ode::TimeStepper::add_resize_event") / "rejects an empty function"_test = [] {
    Run run({.end_time = 1, .time_step = 0.25});
    const std::function<ode::EvaluationResult(double, Vector&)> empty;
    expect(fatal_message([&] { run.stepper.add_resize_event(empty, core::Always()); }).contains("resize event"));
  };
};
}  // namespace
