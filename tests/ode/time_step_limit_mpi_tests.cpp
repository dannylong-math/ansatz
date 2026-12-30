#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "../linalg/ring.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace ode = ansatz::ode;

using Vector = Ring::Vector<double>;

ode::EvaluationResult grow(double t, const Vector& u, Vector& u_dot) {
  u.refresh_ghosts();  // hangs if the ranks go separate ways
  std::ranges::fill(u_dot.owned_values(), std::cos(t));
  return core::ok();
}

const suite<"time step limit on several ranks"> time_step_limit_mpi_suite = [] {
  // Another rank has the smallest limit in each step. With `some_ranks_empty`, ranks without entries
  // set no limit.
  tag("fn:ansatz::ode::TimeStepper::add_time_step_limit") /
      "all ranks take the smallest step of any of them"_test = [](bool some_ranks_empty) {
    Ring ring(some_ranks_empty);
    auto u = ring.create_vector<double>();
    std::ranges::fill(u.owned_values(), 0.0);
    ode::TimeStepper stepper({.end_time = 1, .time_step = 0.5}, ring.layout());
    const auto limit = [&](int rank, std::size_t step) {
      const int turn = (rank + static_cast<int>(step)) % ring.size();
      const double smallest = 0.031 * static_cast<double>(1 + (step % 3));
      return ring.owned(rank).empty() ? std::numeric_limits<double>::infinity() : smallest * (turn + 1);
    };
    stepper.add_explicit_residual(grow);
    stepper.add_time_step_limit([&](double, const Vector&, double& dt_max) -> ode::EvaluationResult {
      const double own = limit(ring.rank(), stepper.statistics().step);
      if (not ring.owned(ring.rank()).empty()) { dt_max = own; }
      return core::ok();
    });
    int steps = 0;
    stepper.add_postprocessor([&](double t, const Vector&) -> ode::EvaluationResult {
      const double dt = stepper.statistics().dt;
      if (steps > 0) {
        double smallest = std::numeric_limits<double>::infinity();
        for (int rank = 0; rank < ring.size(); ++rank) {
          smallest = std::min(smallest, limit(rank, stepper.statistics().step - 1));
        }
        expect(that % dt <= smallest);
        // The two steps before the end can be smaller.
        if (t < 1 - (2 * smallest)) { expect(that % dt == smallest) << "step=" << steps; }
      }
      ++steps;
      std::array extremes{t, -t, dt, -dt};
      core::comm::Mpi().max(extremes);
      expect(that % extremes[0] == -extremes[1]) << "the same time on all ranks";
      expect(that % extremes[2] == -extremes[3]) << "the same step on all ranks";
      return core::ok();
    });
    ring.connect(stepper);
    expect(static_cast<bool>(stepper.solve(u)));
    expect(that % stepper.statistics().time == 1.0);
    expect(that % steps > 5);
  } | std::vector{false, true};

  tag("fn:ansatz::ode::TimeStepper::solve") / "all ranks see a failing limit"_test = [](bool returns_nan) {
    const int ranks = core::comm::Mpi().size();
    for (int bad_rank = 0; bad_rank < ranks; ++bad_rank) {
      Ring ring(false);
      auto u = ring.create_vector<double>();
      std::ranges::fill(u.owned_values(), 0.0);
      const bool is_bad = ring.rank() == bad_rank;
      ode::TimeStepper stepper({.end_time = 1, .time_step = 0.25}, ring.layout());
      stepper.add_explicit_residual(grow);
      stepper.add_time_step_limit([&](double t, const Vector& state, double& dt_max) -> ode::EvaluationResult {
        state.refresh_ghosts();
        if (t < 0.25 or not is_bad) { return core::ok(); }
        dt_max = std::numeric_limits<double>::quiet_NaN();
        if (returns_nan) { return core::ok(); }
        return core::recoverable(core::EvaluationError::invalid_state, "no speed of sound");
      });
      ring.connect(stepper);
      const auto result = stepper.solve(u);
      expect(not result) << "bad_rank=" << bad_rank << fatal;
      expect(result.error().error_code == ode::StepError::evaluation_failed);
      const std::string here =
          returns_nan ? "the time step limit is not positive: nan" : "no speed of sound";
      const std::string elsewhere = "evaluation_failed on rank " + std::to_string(bad_rank);
      expect(that % result.error().message == (is_bad ? here : elsewhere));
      expect(that % stepper.statistics().step == 1U);
    }
  } | std::vector{false, true};

  // It may communicate, so it hangs if some ranks leave it out.
  tag("fn:ansatz::ode::TimeStepper::add_time_step_limit") /
      "is asked on all ranks, also after a failing residual"_test = [] {
    const int ranks = core::comm::Mpi().size();
    for (int bad_rank = 0; bad_rank < ranks; ++bad_rank) {
      Ring ring(false);
      auto u = ring.create_vector<double>();
      std::ranges::fill(u.owned_values(), 0.0);
      ode::TimeStepper stepper({.end_time = 1, .time_step = 0.25}, ring.layout());
      stepper.add_explicit_residual([&](double t, const Vector& state, Vector& u_dot) -> ode::EvaluationResult {
        if (ring.rank() != bad_rank) { return grow(t, state, u_dot); }
        state.refresh_ghosts();
        return core::recoverable(core::EvaluationError::invalid_state, "no pressure");
      });
      int calls = 0;
      stepper.add_time_step_limit([&](double, const Vector& state, double& dt_max) -> ode::EvaluationResult {
        ++calls;
        state.refresh_ghosts();
        dt_max = 1;
        return core::ok();
      });
      ring.connect(stepper);
      const auto result = stepper.solve(u);
      expect(not result) << "bad_rank=" << bad_rank << fatal;
      expect(result.error().error_code == ode::StepError::evaluation_failed);
      expect(that % calls == 1) << "bad_rank=" << bad_rank;
    }
  };
};
}  // namespace
