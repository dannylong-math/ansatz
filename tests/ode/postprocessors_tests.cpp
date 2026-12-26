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

#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;

using Vector = linalg::Vector<double>;
using Stepper = ode::TimeStepper<Vector>;
using Calls = std::vector<std::string>;

constexpr double tolerance = 1e-14;

const auto no_change = entrywise<double>([](double, double) { return 0.0; });

double first(const Vector& u) { return u.owned_values()[0]; }

// Adds a number to the state.
auto add(double number) {
  return [number](double, Vector& u) -> ode::EvaluationResult {
    for (double& value : u.owned_values()) { value += number; }
    return core::ok();
  };
}

// Notes that it was called.
auto note(Calls& calls, std::string name) {
  return [&calls, name = std::move(name)](double, const Vector&) -> ode::EvaluationResult {
    calls.push_back(name);
    return core::ok();
  };
}

// Whether a stepper takes a function to postprocess the accepted states.
template <class F>
concept TakenAsPostprocessor =
    requires(Stepper& stepper, F f) { stepper.add_postprocessor(f, core::EverySteps(1)); };
static_assert(TakenAsPostprocessor<decltype([](double, const Vector&) -> ode::EvaluationResult {
  return core::ok();
})>);
static_assert(not TakenAsPostprocessor<decltype([](double, Vector&) -> ode::EvaluationResult {
  return core::ok();
})>);

const suite<"postprocessors"> postprocessors_suite = [] {
  // Without a time derivative, the stages are u, 3/4 u + 1/4 a and 1/3 u + 2/3 b. With 1 added to
  // each of them, a = 1, b = 1/4 + 1 and the last one is 5/6 + 1.
  tag("fn:ansatz::ode::TimeStepper::add_stage_postprocessor") / "changes the state of each stage"_test =
      [] {
        Setup<double> s;
        Stepper stepper({.start_time = 1, .end_time = 1.5, .time_step = 0.5}, s.layout);
        std::vector<double> evaluated;
        std::vector<double> times;
        stepper.add_explicit_residual([&](double, const Vector& u, Vector&) -> ode::EvaluationResult {
          evaluated.push_back(first(u));
          return core::ok();
        });
        stepper.add_stage_postprocessor([&](double t, Vector& u) {
          times.push_back(t);
          return add(1)(t, u);
        });
        s.start_from(stepper, 0, 0);
        expect(static_cast<bool>(stepper.solve(s.u)));
        expect(that % times == std::vector{1.5, 1.25, 1.5});
        expect(that % evaluated.size() == 3U) << fatal;
        expect(that % evaluated[0] == 0.0);
        expect(approx(evaluated[1], 1.0, tolerance));
        expect(approx(evaluated[2], 1.25, tolerance));
        expect(approx(first(s.u), 11.0 / 6, tolerance));
      };

  tag("fn:ansatz::ode::TimeStepper::add_step_postprocessor") / "changes the state after each step"_test =
      [] {
        Setup<double> s;
        Stepper stepper({.end_time = 1, .time_step = 0.5}, s.layout);
        std::vector<double> evaluated;
        std::vector<double> times;
        stepper.add_explicit_residual([&](double, const Vector& u, Vector&) -> ode::EvaluationResult {
          evaluated.push_back(first(u));
          return core::ok();
        });
        stepper.add_step_postprocessor([&](double t, Vector& u) {
          times.push_back(t);
          return add(3)(t, u);
        });
        s.start_from(stepper, 1, 1);
        expect(static_cast<bool>(stepper.solve(s.u)));
        expect(that % times == std::vector{0.5, 1.0});
        expect(that % evaluated.size() == 6U) << fatal;
        expect(approx(evaluated[2], 1.0, tolerance)) << "not between the stages";
        expect(approx(evaluated[3], 4.0, tolerance)) << "the next step starts from the change";
        expect(approx(first(s.u), 7.0, tolerance));
      };

  tag("fn:ansatz::ode::TimeStepper::add_postprocessor") /
      "runs at the start and after the steps when its schedule is due"_test = [] {
    Setup<double> s;
    Stepper stepper({.end_time = 1.25, .time_step = 0.25}, s.layout);
    stepper.add_explicit_residual(entrywise<double>([](double, double) { return 1.0; }));
    std::vector<double> times;
    std::vector<double> states;
    std::vector<std::size_t> steps;
    stepper.add_postprocessor([&](double t, const Vector& u) -> ode::EvaluationResult {
      times.push_back(t);
      states.push_back(first(u));
      return core::ok();
    }, core::EverySteps(2));
    stepper.add_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
      steps.push_back(stepper.statistics().step);
      return core::ok();
    });
    stepper.add_step_postprocessor(add(10));
    s.start_from(stepper, 0, 0);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % times == std::vector{0.0, 0.5, 1.0});
    expect(that % states.size() == 3U) << fatal;
    expect(that % states[0] == 0.0);
    expect(approx(states[1], 20.5, tolerance)) << "after the changes of the step";
    expect(approx(states[2], 41.0, 4 * tolerance));
    expect(that % steps == std::vector<std::size_t>{0, 1, 2, 3, 4, 5}) << "always without a schedule";
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "calls postprocessors in the order they were added"_test =
      [] {
        Setup<double> s;
        Stepper stepper({.end_time = 1, .time_step = 1}, s.layout);
        Calls calls;
        stepper.add_explicit_residual(no_change)
            .add_postprocessor(note(calls, "first output"))
            .add_step_postprocessor(note(calls, "first step"))
            .add_stage_postprocessor(note(calls, "first stage"))
            .add_postprocessor(note(calls, "second output"))
            .add_step_postprocessor(note(calls, "second step"))
            .add_stage_postprocessor(note(calls, "second stage"));
        s.start_from(stepper, 0, 0);
        expect(static_cast<bool>(stepper.solve(s.u)));
        expect(that % calls ==
               Calls{"first output", "second output",                             // the start
                     "first stage", "second stage", "first stage", "second stage",  //
                     "first stage", "second stage", "first step", "second step",
                     "first output", "second output"});
      };

  // Each one fails in the second of three steps. For a stage, also in the first two stages.
  tag("fn:ansatz::ode::TimeStepper::solve") / "a failing stage or step keeps the last good state"_test =
      [](int bad_call) {
        const bool in_stage = bad_call > 0;
        Setup<double> s;
        Stepper stepper({.end_time = 3, .time_step = 1}, s.layout);
        int evaluations = 0;
        int calls = 0;
        Calls others;
        stepper.add_explicit_residual([&](double, const Vector&, Vector& u_dot) -> ode::EvaluationResult {
          ++evaluations;
          for (double& value : u_dot.owned_values()) { value = 1; }
          return core::ok();
        });
        const auto fails = [&, bad = in_stage ? bad_call : 2](double t, Vector& u) -> ode::EvaluationResult {
          expect(static_cast<bool>(add(100)(t, u)));
          if (++calls == bad) {
            return core::recoverable(core::EvaluationError::invalid_state, "cannot limit");
          }
          return add(-100)(t, u);
        };
        if (in_stage) {
          stepper.add_stage_postprocessor(fails).add_stage_postprocessor(note(others, "stage"));
        } else {
          stepper.add_step_postprocessor(fails).add_step_postprocessor(note(others, "step"));
        }
        s.start_from(stepper, 0, 0);
        const auto result = stepper.solve(s.u);
        expect(not result) << fatal;
        expect(result.error().error_code == ode::StepError::evaluation_failed);
        expect(that % result.error().message == "cannot limit"sv);
        expect(approx(first(s.u), 1.0, 1e-12)) << "without the change of the failed function";
        expect(that % stepper.statistics().time == 1.0);
        expect(that % stepper.statistics().step == 1U);
        expect(that % evaluations == (in_stage ? bad_call : 6)) << "none after the failure";
        expect(that % others.size() == static_cast<std::size_t>(calls)) << "other ranks may need them";
      } | std::array{4, 5, 6, 0};

  tag("fn:ansatz::ode::TimeStepper::solve") / "stops after a failing output, with the new state"_test =
      [](std::size_t bad_step) {
        Setup<double> s;
        Stepper stepper({.end_time = 3, .time_step = 1}, s.layout);
        stepper.add_explicit_residual(entrywise<double>([](double, double) { return 1.0; }));
        Calls others;
        stepper.add_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
          if (stepper.statistics().step == bad_step) {
            return core::recoverable(core::EvaluationError::invalid_state, "disk full");
          }
          return core::ok();
        });
        stepper.add_postprocessor(note(others, "output"));
        s.start_from(stepper, 0, 0);
        const auto result = stepper.solve(s.u);
        expect(not result) << fatal;
        expect(that % result.error().message == "disk full"sv);
        expect(approx(first(s.u), static_cast<double>(bad_step), tolerance));
        expect(that % stepper.statistics().time == static_cast<double>(bad_step));
        expect(that % stepper.statistics().step == bad_step);
        expect(that % others.size() == bad_step + 1);
      } | std::array<std::size_t, 3>{0, 1, 3};

  tag("fn:ansatz::ode::TimeStepper::add_postprocessor") / "asks a schedule once for each step"_test = [] {
    struct CountsQuestions {
      std::vector<std::size_t>* steps;
      bool is_due(const ode::StepStatistics& statistics) {
        steps->push_back(statistics.step);
        return steps->size() == 2;
      }
    };
    Setup<double> s;
    Stepper stepper({.end_time = 3, .time_step = 1}, s.layout);
    std::vector<std::size_t> questions;
    Calls calls;
    stepper.add_explicit_residual(no_change).add_postprocessor(note(calls, "output"),
                                                               CountsQuestions{&questions});
    s.start_from(stepper, 0, 0);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % questions == std::vector<std::size_t>{0, 1, 2, 3});
    expect(that % calls.size() == 1U);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "sends a message only after functions that ran"_test = [] {
    using RecordingVector = linalg::Vector<double, core::backend::Serial, RecordingCommunication<>>;
    const auto reductions = [](auto add_functions) {
      const RecordingCommunication communication;
      const core::Context context(core::backend::Serial(), communication);
      core::MemoryRegistry registry(context);
      const linalg::Layout layout(registry.create_layout({.owned = 2}));
      auto u = layout.create_vector<double>(core::Lifetime::persistent);
      ode::TimeStepper stepper({.end_time = 4, .time_step = 1}, layout);
      stepper.add_explicit_residual(
          [](double, const RecordingVector&, RecordingVector&) -> ode::EvaluationResult {
            return core::ok();
          });
      add_functions(stepper);
      registry.connect(stepper);
      registry.allocate();
      expect(static_cast<bool>(stepper.solve(u)));
      return communication.log->reductions.size();
    };
    const auto nothing = [](double, const RecordingVector&) -> ode::EvaluationResult {
      return core::ok();
    };
    constexpr std::size_t stages = 4 * 3;
    expect(that % reductions([](auto&) {}) == stages);
    expect(that % reductions([&](auto& s) {
      s.add_postprocessor(nothing, core::EverySteps(4)).add_postprocessor(nothing, core::EverySteps(4));
    }) == stages + 2);
    expect(that % reductions([&](auto& s) {
      s.add_step_postprocessor(nothing).add_step_postprocessor(nothing);
    }) == stages + 4);
    expect(that % reductions([&](auto& s) { s.add_stage_postprocessor(nothing); }) == 2 * stages);
  };

  tag("fn:ansatz::ode::TimeStepper::add_stage_postprocessor") /
      tag("fn:ansatz::ode::TimeStepper::add_step_postprocessor") /
      tag("fn:ansatz::ode::TimeStepper::add_postprocessor") / "rejects an empty function"_test = [] {
    Setup<double> s;
    Stepper stepper({.end_time = 1, .time_step = 1}, s.layout);
    const std::function<ode::EvaluationResult(double, const Vector&)> empty;
    expect(that % fatal_message([&] { stepper.add_stage_postprocessor(empty); }) ==
           "the stage postprocessor is an empty function"sv);
    expect(that % fatal_message([&] { stepper.add_step_postprocessor(empty); }) ==
           "the step postprocessor is an empty function"sv);
    expect(that % fatal_message([&] { stepper.add_postprocessor(empty); }) ==
           "the postprocessor is an empty function"sv);
  };
};
}  // namespace
