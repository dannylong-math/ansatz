#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "../linalg/ring.hpp"
#include "stepper_setup.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;

constexpr ode::TimeStepperSettings settings{.end_time = 1, .time_step = 0.125};
constexpr ode::TimeStepperSettings without_smaller_steps{
    .end_time = 1, .time_step = 0.125, .min_time_step = 0.125};
constexpr int entries = Ring::entries;
constexpr int components = Ring::components;

double start_value(int entry, int component) { return 1 + (0.1 * entry) + component; }

// The time derivative of a value, from those of the entries before and after it.
double derivative(double t, double before, double here, double after) {
  return before - here + (0.1 * std::sin(t) * here * after);
}

constexpr auto add_nothing = [](auto& /*stepper*/) {};

// All values at the end time, computed on this rank alone. `add_functions(stepper)` adds more.
std::vector<double> reference(auto add_functions) {
  using Vector = linalg::Vector<double>;
  const core::Context context;
  core::MemoryRegistry registry(context);
  const linalg::Layout layout(registry.create_layout({.owned = entries, .components = components}));
  auto u = layout.create_vector<double>(core::Lifetime::persistent);
  ode::TimeStepper stepper(settings, layout);
  stepper.add_explicit_residual([](double t, const Vector& state, Vector& u_dot) -> ode::EvaluationResult {
    constexpr int size = entries * components;
    for (int i = 0; i < size; ++i) {
      const auto value = [&](int k) { return state.values()[static_cast<std::size_t>((k + size) % size)]; };
      u_dot.values()[static_cast<std::size_t>(i)] =
          derivative(t, value(i - components), value(i), value(i + components));
    }
    return core::ok();
  });
  add_functions(stepper);
  registry.connect(stepper);
  registry.allocate();
  for (int i = 0; i < entries * components; ++i) {
    u.values()[static_cast<std::size_t>(i)] = start_value(i / components, i % components);
  }
  expect(static_cast<bool>(stepper.solve(u)));
  return {u.values().begin(), u.values().end()};
}

// The same equation on a ring that is divided among the ranks.
class DividedRing {
 public:
  using Vector = Ring::Vector<double>;

  explicit DividedRing(bool some_ranks_empty)
      : ring_(some_ranks_empty), own_(ring_.owned(ring_.rank())), local_(own_) {
    std::ranges::copy(ring_.ghosts(ring_.rank()), std::back_inserter(local_));
    for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
      u.owned_values()[i] = start_value(own_[i / components], static_cast<int>(i % components));
    }
  }

  [[nodiscard]] Ring& ring() { return ring_; }
  // The number of a value in a vector of all ranks.
  [[nodiscard]] std::size_t global(std::size_t i) const {
    return (static_cast<std::size_t>(own_[i / components]) * components) + (i % components);
  }

  void evaluate(double t, const Vector& state, Vector& u_dot) const {
    state.refresh_ghosts();
    for (std::size_t i = 0; i < u_dot.owned_values().size(); ++i) {
      const int entry = own_[i / components];
      const auto value = [&](int other) {
        const auto place = std::ranges::find(local_, (other + entries) % entries) - local_.begin();
        return state.values()[(static_cast<std::size_t>(place) * components) + (i % components)];
      };
      u_dot.owned_values()[i] = derivative(t, value(entry - 1), value(entry), value(entry + 1));
    }
  }

 private:
  Ring ring_;
  std::vector<int> own_;    // the global numbers of the entries of this rank
  std::vector<int> local_;  // and then those of its ghosts

 public:
  Vector u = ring_.create_vector<double>();
};

// One rank fails in one call. The others still wait for its values then.
void check_failure(int bad_rank, int bad_call) {
  DividedRing divided(false);
  const bool fails_here = divided.ring().rank() == bad_rank;
  std::vector<double> after_first_step;
  int calls = 0;
  ode::TimeStepper stepper(without_smaller_steps, divided.ring().layout());
  stepper.add_explicit_residual([&](double t, const DividedRing::Vector& u,
                                    DividedRing::Vector& u_dot) -> ode::EvaluationResult {
    if (++calls == 4) { after_first_step.assign_range(u.owned_values()); }
    divided.evaluate(t, u, u_dot);
    if (fails_here and calls == bad_call) {
      return core::recoverable(core::EvaluationError::invalid_state, "negative density");
    }
    return core::ok();
  });
  divided.ring().connect(stepper);
  const FailedRun run = failed_run(stepper, divided.u);
  const std::string elsewhere = "evaluation_failed on rank " + std::to_string(bad_rank);
  expect(run.message.ends_with(fails_here ? "negative density" : elsewhere))
      << run.message << "bad_rank=" << bad_rank << "bad_call=" << bad_call;
  expect(that % run.is_fatal == (bad_call > 4)) << "the fourth call is for the accepted state";
  expect(that % calls == bad_call) << "no rank goes on after the failure";
  expect(that % stepper.statistics().time == settings.time_step);
  expect(std::ranges::equal(divided.u.owned_values(), after_first_step));
}

// Makes every value depend on whether it was changed before its neighbors read it.
constexpr auto add_changes = [](auto& stepper) {
  const auto halve = [](double, auto& u) -> ode::EvaluationResult {
    for (double& value : u.owned_values()) { value = value > 1 ? value / 2 : value; }
    return core::ok();
  };
  stepper.add_stage_postprocessor(halve).add_step_postprocessor(halve);
};

enum class Kind : std::uint8_t { stage, step, scheduled };

// A function fails on one rank in the second step, after it exchanged messages.
void check_failing_postprocessor(Kind kind, int bad_rank) {
  DividedRing divided(false);
  const bool fails_here = divided.ring().rank() == bad_rank;
  int calls = 0;
  ode::TimeStepper stepper(without_smaller_steps, divided.ring().layout());
  stepper.add_explicit_residual([&](double t, const DividedRing::Vector& u,
                                    DividedRing::Vector& u_dot) -> ode::EvaluationResult {
    divided.evaluate(t, u, u_dot);
    return core::ok();
  });
  const auto fails = [&, bad_call = kind == Kind::stage ? 5 : 2](
                         double, const DividedRing::Vector& u) -> ode::EvaluationResult {
    u.refresh_ghosts();
    if (++calls == bad_call and fails_here) {
      return core::recoverable(core::EvaluationError::invalid_state, "not a number");
    }
    return core::ok();
  };
  // Another one that needs all ranks, also after the failure.
  const auto sums = [](double, const DividedRing::Vector& u) -> ode::EvaluationResult {
    std::ignore = u.norm();
    return core::ok();
  };
  switch (kind) {
  case Kind::stage: stepper.add_stage_postprocessor(fails).add_stage_postprocessor(sums); break;
  case Kind::step: stepper.add_step_postprocessor(fails).add_step_postprocessor(sums); break;
  case Kind::scheduled:
    stepper.add_postprocessor(fails, core::EverySteps(1)).add_postprocessor(sums);
    break;
  }
  divided.ring().connect(stepper);
  const FailedRun run = failed_run(stepper, divided.u);
  const std::string elsewhere = "evaluation_failed on rank " + std::to_string(bad_rank);
  expect(run.message.ends_with(fails_here ? "not a number" : elsewhere))
      << run.message << "bad_rank=" << bad_rank;
  expect(that % run.is_fatal == (kind != Kind::scheduled));
  expect(that % stepper.statistics().step == 1U);
}

const suite<"time stepper on several ranks"> time_stepper_mpi_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::solve") / "gives the same bits on any number of ranks"_test =
      [](bool some_ranks_empty) {
        DividedRing divided(some_ranks_empty);
        ode::TimeStepper stepper(settings, divided.ring().layout());
        stepper.add_explicit_residual([&](double t, const DividedRing::Vector& u,
                                          DividedRing::Vector& u_dot) -> ode::EvaluationResult {
          divided.evaluate(t, u, u_dot);
          return core::ok();
        });
        divided.ring().connect(stepper);
        expect(static_cast<bool>(stepper.solve(divided.u)));
        const std::vector<double> want = reference(add_nothing);
        expect(that % stepper.statistics().step == 8U);
        for (std::size_t i = 0; i < divided.u.owned_values().size(); ++i) {
          expect(that % divided.u.owned_values()[i] == want[divided.global(i)]) << "i=" << i;
        }
      } | std::vector{false, true};

  tag("fn:ansatz::ode::TimeStepper::add_stage_postprocessor") /
      tag("fn:ansatz::ode::TimeStepper::add_step_postprocessor") /
      "neighbors see the changes of a postprocessor"_test = [](bool some_ranks_empty) {
    DividedRing divided(some_ranks_empty);
    ode::TimeStepper stepper(settings, divided.ring().layout());
    stepper.add_explicit_residual([&](double t, const DividedRing::Vector& u,
                                      DividedRing::Vector& u_dot) -> ode::EvaluationResult {
      divided.evaluate(t, u, u_dot);
      return core::ok();
    });
    add_changes(stepper);
    divided.ring().connect(stepper);
    expect(static_cast<bool>(stepper.solve(divided.u)));
    const std::vector<double> want = reference(add_changes);
    expect(want != reference(add_nothing));
    for (std::size_t i = 0; i < divided.u.owned_values().size(); ++i) {
      expect(that % divided.u.owned_values()[i] == want[divided.global(i)]) << "i=" << i;
    }
  } | std::vector{false, true};

  // One rank cannot take steps that are longer than 0.05. Alone, a single rank says so itself.
  tag("fn:ansatz::ode::TimeStepper::solve") /
      "all ranks repeat a step that failed on one of them"_test = [] {
    const auto check_step = [](const auto& stepper, bool fails) -> ode::EvaluationResult {
      if (not fails or stepper.statistics().dt < 0.05) { return core::ok(); }
      return core::recoverable(core::EvaluationError::invalid_state, "negative density");
    };
    std::size_t steps = 0;
    std::size_t rejected = 0;
    const std::vector<double> want = reference([&](auto& stepper) {
      stepper.add_step_postprocessor([&](double, const auto&) {
        steps = stepper.statistics().step + 1;
        rejected = stepper.statistics().rejected_steps;
        return check_step(stepper, true);
      });
    });
    expect(that % rejected > 1U) << "or the test shows nothing";
    const int ranks = core::comm::Mpi().size();
    for (int bad_rank = 0; bad_rank < ranks; ++bad_rank) {
      DividedRing divided(false);
      ode::TimeStepper stepper(settings, divided.ring().layout());
      stepper
          .add_explicit_residual([&](double t, const DividedRing::Vector& u,
                                     DividedRing::Vector& u_dot) -> ode::EvaluationResult {
            divided.evaluate(t, u, u_dot);
            return core::ok();
          })
          .add_step_postprocessor([&](double, const DividedRing::Vector& u) {
            u.refresh_ghosts();
            return check_step(stepper, divided.ring().rank() == bad_rank);
          });
      divided.ring().connect(stepper);
      expect(static_cast<bool>(stepper.solve(divided.u)));
      expect(that % stepper.statistics().step == steps);
      expect(that % stepper.statistics().rejected_steps == rejected);
      for (std::size_t i = 0; i < divided.u.owned_values().size(); ++i) {
        expect(that % divided.u.owned_values()[i] == want[divided.global(i)])
            << "i=" << i << "bad_rank=" << bad_rank;
      }
    }
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "all ranks see a failing postprocessor"_test = [] {
    const int ranks = core::comm::Mpi().size();
    for (int bad_rank = 0; bad_rank < ranks; ++bad_rank) {
      for (const Kind kind : {Kind::stage, Kind::step, Kind::scheduled}) {
        check_failing_postprocessor(kind, bad_rank);
      }
    }
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "all ranks see a failure on one of them"_test = [] {
    const int ranks = core::comm::Mpi().size();
    for (int bad_rank = 0; bad_rank < ranks; ++bad_rank) {
      for (const int bad_call : {4, 5, 6}) { check_failure(bad_rank, bad_call); }  // the second step
    }
  };
};
}  // namespace
