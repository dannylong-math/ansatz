#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "../vector_archetypes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

// Uses nothing of a vector that the concept does not promise.
template class ansatz::ode::TimeStepper<archetype::DistributedVector>;

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;

// A vector of two numbers with everything that a stepper needs.
template <class T>
struct Setup {
  using Vector = linalg::Vector<T>;

  core::Context<> context;
  core::MemoryRegistry<> registry{context};
  linalg::Layout<> layout{registry.create_layout({.owned = 2})};
  Vector u = layout.create_vector<T>(core::Lifetime::persistent);

  // Allocates, and sets both numbers.
  void start_from(ode::TimeStepper<Vector>& stepper, T first, T second) {
    registry.connect(stepper);
    registry.allocate();
    u.owned_values()[0] = first;
    u.owned_values()[1] = second;
  }
};

// The message of the fatal error that a function ends with, or nothing.
template <class F>
std::string fatal_message(F f) {
  try {
    f();
  } catch (const core::FatalError& error) { return std::string(error.message()); }
  return "";
}

// The residual u' = f(t, u) for each number on its own.
template <class T, class F>
auto entrywise(F f) {
  return [f](double t, const linalg::Vector<T>& u, linalg::Vector<T>& u_dot) -> ode::EvaluationResult {
    for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
      u_dot.owned_values()[i] = static_cast<T>(f(t, static_cast<double>(u.owned_values()[i])));
    }
    return core::ok();
  };
}

// Solves the equation from t = 0 to 1, starting from 1, with a number of steps.
template <class T, class F>
double error_at_end(F f, double exact, int steps) {
  Setup<T> s;
  ode::TimeStepper<linalg::Vector<T>> stepper({.end_time = 1, .time_step = 1.0 / steps}, s.layout);
  stepper.add_explicit_residual(entrywise<T>(f));
  s.start_from(stepper, 1, 1);
  expect(static_cast<bool>(stepper.solve(s.u)));
  return std::abs(static_cast<double>(s.u.owned_values()[0]) - exact);
}

const suite<"time stepper"> time_stepper_suite = [] {
  // For u' = a u, any method of order 3 with three stages multiplies by 1 + z + z^2/2 + z^3/6,
  // where z = a dt: 8/3 for z = 1 and 1/3 for z = -1.
  tag("fn:ansatz::ode::TimeStepper::solve") / "takes a step of a linear equation"_test = [] {
    Setup<double> s;
    ode::TimeStepper stepper({.end_time = 0.5, .time_step = 0.5}, s.layout);
    stepper.add_explicit_residual(
        [](double, const linalg::Vector<double>& u, linalg::Vector<double>& u_dot)
            -> ode::EvaluationResult {
          u_dot.owned_values()[0] = 2 * u.owned_values()[0];
          u_dot.owned_values()[1] = -2 * u.owned_values()[1];
          return core::ok();
        });
    s.start_from(stepper, 3.0, 3.0);
    expect(static_cast<bool>(stepper.solve(s.u)));
    constexpr double tolerance = 1e-15;
    expect(approx(s.u.owned_values()[0], 8.0, 4 * tolerance));
    expect(approx(s.u.owned_values()[1], 1.0, 4 * tolerance));
  };

  // The steps are large enough for the error to stay far above rounding, also in float.
  tag("fn:ansatz::ode::TimeStepper::solve") / "SSPRK3 has order 3"_test = []<class T>() {
    const auto check = [](auto f, double exact) {
      double error = error_at_end<T>(f, exact, 4);
      for (const int steps : {8, 16}) {
        const double next = error_at_end<T>(f, exact, steps);
        expect(that % next > 1e-5) << "rounding would matter";
        constexpr double tolerance = 0.25;
        expect(approx(std::log2(error / next), 3.0, tolerance)) << "steps=" << steps;
        error = next;
      }
    };
    check([](double t, double u) { return u * std::cos(3 * t); }, std::exp(std::sin(3.0) / 3));
    check([](double, double u) { return -4 * u * u; }, 1.0 / 5);
  } | std::tuple<double, float>{};

  tag("fn:ansatz::ode::TimeStepper::solve") / "ends exactly at the end time"_test = [] {
    struct Case {
      double start;
      double end;
      double dt;
      std::size_t steps;
      double last_dt;
    };
    constexpr std::array cases{
        Case{.start = 0, .end = 1, .dt = 0.1, .steps = 10, .last_dt = 0.1},
        Case{.start = 0, .end = 0.3, .dt = 0.1, .steps = 3, .last_dt = 0.1},  // 3 * 0.1 > 0.3
        Case{.start = 0, .end = 0.9, .dt = 0.3, .steps = 3, .last_dt = 0.3},  // 0.9 - 2 * 0.3 > 0.3
        Case{.start = 1e6, .end = 1e6 + 1, .dt = 1e-3, .steps = 1000, .last_dt = 1e-3},
        Case{.start = -1, .end = 1, .dt = 0.75, .steps = 3, .last_dt = 0.5},  // a shorter one
        Case{.start = 0, .end = 1, .dt = 8, .steps = 1, .last_dt = 1},
        Case{.start = 2, .end = 2, .dt = 1, .steps = 0, .last_dt = 0},
    };
    for (const Case& c : cases) {
      Setup<double> s;
      ode::TimeStepper stepper(
          {.start_time = c.start, .end_time = c.end, .time_step = c.dt}, s.layout);
      stepper.add_explicit_residual(entrywise<double>([](double, double) { return 1.0; }));
      s.start_from(stepper, 0, 0);
      expect(static_cast<bool>(stepper.solve(s.u)));
      const ode::StepStatistics& statistics = stepper.statistics();
      expect(that % statistics.time == c.end) << "end=" << c.end;
      expect(that % statistics.step == c.steps) << "end=" << c.end;
      expect(that % statistics.explicit_residual_evaluations == 3 * c.steps) << "end=" << c.end;
      constexpr double tolerance = 1e-8;
      expect(approx(statistics.dt, c.last_dt, tolerance)) << "end=" << c.end;
      expect(approx(s.u.owned_values()[0], c.end - c.start, tolerance)) << "end=" << c.end;
    }
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "passes the time of each stage"_test = [] {
    Setup<double> s;
    ode::TimeStepper stepper(
        {.start_time = 1, .end_time = 1.75, .time_step = 0.5}, s.layout);
    std::vector<double> times;
    stepper.add_explicit_residual(entrywise<double>([&times](double t, double) {
      if (times.empty() or times.back() != t) { times.push_back(t); }
      return 0.0;
    }));
    s.start_from(stepper, 0, 0);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % times == std::vector{1.0, 1.5, 1.25, 1.5, 1.75, 1.625});
  };

  tag("fn:ansatz::ode::TimeStepper::add_explicit_residual") /
      "sets the output to zero before each call, unless told not to"_test = [] {
    const auto accumulate = [](double, const linalg::Vector<double>&,
                               linalg::Vector<double>& u_dot) -> ode::EvaluationResult {
      for (double& value : u_dot.owned_values()) { value += 1; }
      return core::ok();
    };
    const auto after_a_step = [&](auto add) {
      Setup<double> s;
      ode::TimeStepper stepper({.end_time = 1, .time_step = 1}, s.layout);
      add(stepper);
      s.start_from(stepper, 0, 0);
      expect(static_cast<bool>(stepper.solve(s.u)));
      return s.u.owned_values()[0];
    };
    constexpr double tolerance = 1e-14;
    expect(approx(after_a_step([&](auto& s) { s.add_explicit_residual(accumulate); }), 1.0, tolerance));
    expect(approx(after_a_step([&](auto& s) {
      s.template add_explicit_residual<ode::Accumulate>(accumulate);
    }), 1.0, tolerance));
    // The residual finds what it left there and returns 1, 2 and 3, with weights 1/6, 1/6 and 2/3.
    expect(approx(after_a_step([&](auto& s) {
      s.template add_explicit_residual<ode::Overwrite>(accumulate);
    }), 2.5, tolerance));
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "a missing callback is an error before the first step"_test = [] {
    Setup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 1}, s.layout);
    s.start_from(stepper, 5, 5);
    expect(that % fatal_message([&] { stepper.solve(s.u).ignore(); }) ==
           "the method ssprk3 needs an explicit residual: call add_explicit_residual before solve"sv);
    expect(that % s.u.owned_values()[0] == 5.0);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "has to be connected to the registry"_test = [] {
    Setup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 1}, s.layout);
    stepper.add_explicit_residual(entrywise<double>([](double, double u) { return u; }));
    s.registry.allocate();
    expect(that % fatal_message([&] { stepper.solve(s.u).ignore(); }) ==
           "the time stepper has no memory: connect it to the registry before solve"sv);
  };

  tag("fn:ansatz::ode::TimeStepper::add_explicit_residual") / "rejects a second residual"_test = [] {
    Setup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 1}, s.layout);
    const auto residual = entrywise<double>([](double, double u) { return u; });
    stepper.add_explicit_residual(residual);
    expect(that % fatal_message([&] { stepper.add_explicit_residual(residual); }) ==
           "the time stepper has an explicit residual already"sv);
  };

  tag("fn:ansatz::ode::TimeStepper::add_explicit_residual") / "rejects an empty function"_test = [] {
    using Vector = linalg::Vector<double>;
    Setup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 1}, s.layout);
    const std::function<ode::EvaluationResult(double, const Vector&, Vector&)> empty;
    ode::EvaluationResult (*const null)(double, const Vector&, Vector&) = nullptr;
    constexpr auto message = "the explicit residual is an empty function"sv;
    expect(that % fatal_message([&] { stepper.add_explicit_residual(empty); }) == message);
    expect(that % fatal_message([&] { stepper.add_explicit_residual(null); }) == message);
    expect(that % fatal_message([&] { stepper.add_explicit_residual<ode::Overwrite>(null); }) ==
           message);
  };

  // They then need no transfer when the size changes.
  tag("fn:ansatz::ode::TimeStepper::create_storage") / "creates two scratch vectors"_test = [] {
    Setup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 1}, s.layout);
    s.registry.connect(stepper);
    const auto clients = s.registry.report().clients;
    expect(that % clients.size() == 2U) << fatal;  // the first one stands for u
    expect(that % clients[1].arrays == 2U);
    expect(that % clients[1].scratch > 0U);
    expect(that % clients[1].persistent == 0U);
  };

  tag("fn:ansatz::ode::TimeStepper") / "rejects settings that cannot work"_test = [] {
    constexpr double infinity = std::numeric_limits<double>::infinity();
    Setup<double> s;
    const auto message = [&s](const ode::TimeStepperSettings& settings) {
      return fatal_message([&] { ode::TimeStepper<linalg::Vector<double>>(settings, s.layout); });
    };
    constexpr auto bad_times = "the start and end time have to be finite, and the end not before the start"sv;
    expect(that % message({.time_step = 1}) == bad_times) << "without an end time";
    expect(that % message({.start_time = 1, .end_time = 0, .time_step = 1}) == bad_times);
    expect(that % message({.start_time = -infinity, .end_time = 0, .time_step = 1}) == bad_times);
    expect(that % message({.end_time = infinity, .time_step = 1}) == bad_times);
    constexpr auto bad_step = "the time step has to be positive and finite"sv;
    expect(that % message({.end_time = 1}) == bad_step) << "without a time step";
    expect(that % message({.end_time = 1, .time_step = 0}) == bad_step);
    expect(that % message({.end_time = 1, .time_step = -1}) == bad_step);
    expect(that % message({.end_time = 1, .time_step = infinity}) == bad_step);
    constexpr auto lost_step = "the time step is too small to change the time in double precision"sv;
    expect(that % message({.start_time = 1e16, .end_time = 1e16 + 2, .time_step = 0.5}) == lost_step);
    expect(that % message({.start_time = 0, .end_time = 1e16, .time_step = 0.5}) == lost_step);
    expect(that % message({.start_time = -1e16, .end_time = 0, .time_step = 0.5}) == lost_step);
    expect(that % message({.end_time = 1, .time_step = 1}) == ""sv);
  };

  // Fails in each stage of the second step. The state is then that after the first one.
  tag("fn:ansatz::ode::TimeStepper::solve") / "stops at the last good state after a failure"_test =
      [](int bad_stage) {
        Setup<double> s;
        ode::TimeStepper stepper({.end_time = 1, .time_step = 0.25},
                                                         s.layout);
        int calls = 0;
        stepper.add_explicit_residual<ode::Overwrite>(
            [&](double, const linalg::Vector<double>& u,
                linalg::Vector<double>& u_dot) -> ode::EvaluationResult {
              if (++calls == 3 + bad_stage) {
                return core::recoverable(core::EvaluationError::invalid_state, "negative density");
              }
              u_dot = 4 * u;
              return core::ok();
            });
        s.start_from(stepper, 3, 3);
        const auto result = stepper.solve(s.u);
        expect(not result) << fatal;
        expect(result.error().error_code == ode::StepError::evaluation_failed);
        expect(that % result.error().message == "negative density"sv);
        expect(that % calls == 3 + bad_stage) << "nothing is evaluated after the failure";
        expect(that % stepper.statistics().step == 1U);
        expect(that % stepper.statistics().time == 0.25);
        constexpr double tolerance = 1e-14;
        expect(approx(s.u.owned_values()[0], 8.0, tolerance));
      } | std::array{1, 2, 3};

  tag("fn:ansatz::ode::TimeStepper::solve") / "runs again after a change of the size"_test = [] {
    Setup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 1}, s.layout);
    stepper.add_explicit_residual(entrywise<double>([](double, double u) { return u; }));
    s.start_from(stepper, 3, 3);
    expect(static_cast<bool>(stepper.solve(s.u)));
    s.registry.resize(s.layout, {.owned = 100},
                      []<class T>(std::span<const T>, std::span<T> to) { std::ranges::fill(to, T(3)); });
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % stepper.statistics().step == 1U) << "counts from the start";
    constexpr double tolerance = 1e-14;
    expect(that % s.u.owned_values().size() == 100U) << fatal;
    expect(approx(s.u.owned_values()[99], 8.0, tolerance));
  };

  tag("fn:ansatz::ode::to_string") / "names the error"_test = [] {
    expect(that % ode::to_string(ode::StepError::evaluation_failed) == "evaluation_failed"sv);
  };
};
}  // namespace
