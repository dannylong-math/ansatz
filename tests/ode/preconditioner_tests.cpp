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
#include <tuple>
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
    if (shift >= smallest_shift) { return core::ok(); }
    return core::recoverable(core::EvaluationError::inner_solve_failed, "singular");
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
  double smallest_shift = 0;  // for which it works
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

// Steps of size 1 with a solver that only claims to need the pair of nonlinear and linear
// iterations that `iterations(statistics)` returns, and with functions that `add(stepper)` adds.
struct ScriptedRun {
  ScriptedRun(auto iterations, double steps, auto add)
      : stepper({.end_time = steps, .time_step = 1, .method = backward_euler}, s.layout) {
    solver.succeeds = [this, iterations] {
      std::tie(solver.statistics.step, solver.statistics.linear_iterations) =
          iterations(stepper.statistics());
      return true;
    };
    stepper.add_implicit_residual(residual).add_jvp(jvp).add_nonlinear_solver(solver);
    add(stepper);
    s.start_from(stepper, 1, 1);
    expect(static_cast<bool>(stepper.solve(s.u)));
  }
  ImplicitSetup<double> s;
  ScriptedSolver solver;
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
    const Run run(long_run, [&](Stepper& stepper) {
      stepper.add_preconditioner(inverse, ode::UpdateStateIfOutdated{.max_extra_iterations = 1e9});
    });
    expect(that % run.stepper.statistics().step == 120U);
    expect(that % inverse.times == std::vector{0x1p-7, 52 * 0x1p-7, 103 * 0x1p-7});
    expect(that % inverse.shifts == std::vector{128.0, 128.0, 128.0}) << "only with the state";
    expect(that % run.stepper.statistics().state_updates == 3U);
    expect(that % run.stepper.statistics().shift_updates == 3U);
    expect(that % run.stepper.statistics().steps_since_state_update == 120U - 102U);
  };

  // The first solve after an update needs 2 linear iterations for each nonlinear one, then 4
  // after the next update, and so on. Each later solve needs 10 more than the one before.
  tag("fn:ansatz::ode::UpdateStateIfOutdated") /
      "updates the state early if the solves get slower"_test = [] {
    const auto slower = [](const ode::StepStatistics& now) {
      return std::pair(2, static_cast<int>(4 * now.state_updates +
                                           10 * now.steps_since_state_update));
    };
    Inverse inverse;
    std::vector<double> extra;
    const ScriptedRun run(slower, 9, [&](Stepper& stepper) {
      stepper.add_preconditioner(inverse).add_postprocessor(
          [&](double, const Vector&) -> ode::EvaluationResult {
            extra.push_back(stepper.statistics().extra_linear_iterations);
            return core::ok();
          });
    });
    expect(that % inverse.times == std::vector{1.0, 5.0, 9.0}) << "after 10 + 20 + 30 more than 50";
    expect(that % extra == std::vector{0.0, 0.0, 10.0, 30.0, 60.0, 0.0, 10.0, 30.0, 60.0, 0.0});

    Inverse patient;
    const ScriptedRun long_wait(slower, 9, [&](Stepper& stepper) {
      stepper.add_preconditioner(patient, ode::UpdateStateIfOutdated{.max_extra_iterations = 100});
    });
    expect(that % patient.times == std::vector{1.0, 6.0}) << "after 10 + 20 + 30 + 40";

    // With the exact inverse and a real solver
    const auto linear_iterations = [](double max_extra_iterations) {
      Inverse exact;
      const Run whole(long_run, [&](Stepper& stepper) {
        stepper.add_preconditioner(
            exact, ode::UpdateStateIfOutdated{.max_extra_iterations = max_extra_iterations});
      });
      return whole.stepper.statistics().linear_iterations;
    };
    expect(that % linear_iterations(50) < linear_iterations(1e9));
  };

  // A weak preconditioner needs many iterations from the start, and some steps are harder than
  // others.
  tag("fn:ansatz::ode::UpdateStateIfOutdated") /
      "keeps the state if a new one would not help"_test = [] {
    Inverse inverse;
    const ScriptedRun run([](const ode::StepStatistics& now) {
      const int nonlinear = static_cast<int>(now.step % 3);
      return std::pair(nonlinear, 80 * nonlinear);
    }, 51, [&](Stepper& stepper) { stepper.add_preconditioner(inverse); });
    expect(that % inverse.times == std::vector{1.0})
        << "a first solve without iterations tells nothing";
    expect(that % run.stepper.statistics().extra_linear_iterations == 0.0);
  };

  // The solve after the update fails, and does not count.
  tag("fn:ansatz::ode::StepStatistics") /
      "compares the iterations with a solve that succeeded"_test = [] {
    Inverse inverse;
    ImplicitSetup<double> s;
    Stepper stepper({.end_time = 2, .time_step = 1, .method = backward_euler}, s.layout);
    ScriptedSolver solver;
    solver.succeeds = [&] {
      const bool is_good = stepper.statistics().dt < 1;
      solver.statistics.step = 1;
      solver.statistics.linear_iterations = is_good ? 5 : 1000;
      return is_good;
    };
    stepper.add_implicit_residual(residual).add_jvp(jvp).add_nonlinear_solver(solver)
        .add_preconditioner(inverse, Never(), Never());
    s.start_from(stepper, 1, 1);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % stepper.statistics().rejected_steps == 1U);
    expect(that % stepper.statistics().extra_linear_iterations == 0.0);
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

  tag("fn:ansatz::ode::StepStatistics") / "has the iterations of the last solve only"_test = [] {
    struct Notes {
      std::vector<std::size_t>* linear;
      [[nodiscard]] bool is_due(const ode::StepStatistics& statistics) const {
        linear->push_back(statistics.linear_iterations_last_step);
        return false;
      }
    };
    std::vector<std::size_t> linear;
    Inverse inverse;
    const ScriptedRun run(
        [](const ode::StepStatistics& now) {
          return std::pair(1, 10 + static_cast<int>(now.step));
        },
        4, [&](Stepper& stepper) { stepper.add_preconditioner(inverse, Notes{&linear}); });
    expect(that % linear == std::vector<std::size_t>{0, 10, 11, 12});
    expect(that % run.stepper.statistics().linear_iterations == 10U + 11U + 12U + 13U);
  };

  tag("fn:ansatz::ode::StepStatistics") /
      "counts the age of the state, whatever happens to the shift"_test = [] {
    Inverse inverse;
    const Run run({.end_time = 1, .time_step = 0.125, .method = backward_euler},
                  [&](Stepper& stepper) {
                    stepper.add_preconditioner(inverse, ode::UpdateStateIfOutdated{.max_age = 4},
                                               core::Always());
                  });
    expect(that % inverse.times == std::vector{0.125, 0.625});
    expect(that % inverse.shifts.size() == 8U);
  };

  tag("fn:ansatz::ode::TimeStepper::add_preconditioner") /
      "calls only the updates that there are"_test = [] {
    struct Jacobi {
      ode::EvaluationResult apply(const Vector& r, Vector& z) {
        ++calls;
        z = r;
        return core::ok();
      }
      int calls = 0;
    };
    Jacobi fixed;
    const Run run(one_step, [&](Stepper& stepper) { stepper.add_preconditioner(fixed); });
    expect(that % fixed.calls > 0);
    expect(that % run.stepper.statistics().state_updates == 0U);
    expect(that % run.stepper.statistics().shift_updates == 0U);

    struct WithShift : Jacobi {
      ode::EvaluationResult update_shift(double) { return core::ok(); }
    };
    WithShift with_shift;
    const Run shifted(long_run, [&](Stepper& stepper) { stepper.add_preconditioner(with_shift); });
    expect(that % shifted.stepper.statistics().state_updates == 0U);
    expect(that % shifted.stepper.statistics().shift_updates == 1U)
        << "there is no state that gets old";
  };

  // A solver that gives up with an old preconditioner, as if that did not converge.
  tag("fn:ansatz::ode::TimeStepper::add_preconditioner") /
      "after a failed solve, updates an old one and repeats the step with the same size"_test = [] {
    Inverse inverse;
    std::vector<double> sizes;
    const Run run({.end_time = 1, .time_step = 0.125, .method = backward_euler}, [&](Stepper&
                                                                                         stepper) {
      stepper.add_preconditioner(inverse, Never(), Never())
          .add_jvp_setup([&](double t, const Vector&, const Vector&) -> ode::EvaluationResult {
            if (t - inverse.times.back() < 0.3) { return core::ok(); }
            return core::recoverable(core::EvaluationError::inner_solve_failed, "too old");
          })
          .add_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
            sizes.push_back(stepper.statistics().dt);
            return core::ok();
          });
    });
    expect(that % inverse.times == std::vector{0.125, 0.5, 0.875});
    expect(that % inverse.shifts == std::vector{8.0, 8.0, 8.0});
    expect(that % run.stepper.statistics().rejected_steps == 2U);
    expect(that % run.stepper.statistics().step == 8U);
    sizes.erase(sizes.begin());
    expect(that % sizes == std::vector<double>(8, 0.125));
  };

  tag("fn:ansatz::ode::TimeStepper::solve") /
      "reduces the step if a new preconditioner does not help"_test = [] {
    Inverse inverse;
    std::vector<double> tried;
    const Run run(
        {.end_time = 1, .time_step = 0.125, .method = backward_euler}, [&](Stepper& stepper) {
          stepper.add_preconditioner(inverse).add_jvp_setup(
              [&](double, const Vector&, const Vector&) -> ode::EvaluationResult {
                const ode::StepStatistics& statistics = stepper.statistics();
                if (statistics.step != 2 or statistics.dt < 0.03) { return core::ok(); }
                tried.push_back(statistics.dt);
                return core::recoverable(core::EvaluationError::invalid_state, "negative density");
              });
        });
    expect(that % tried == std::vector{0.125, 0.125, 0.03125});
    // The start, the update after the failure, and then one before each smaller size, for its time.
    expect(that % inverse.times.size() >= 4U) << fatal;
    expect(that % inverse.times[1] == 0.375);
    expect(that % inverse.times[2] == 0.28125);
    expect(that % inverse.times[3] == 0.2578125);
    expect(that % inverse.shifts.size() >= 4U) << fatal;
    expect(that % inverse.shifts[1] == 8.0);
    expect(that % inverse.shifts[2] == 32.0);
    expect(that % inverse.shifts[3] == 128.0);
    expect(that % run.stepper.statistics().rejected_steps == 3U);
  };

  tag("fn:ansatz::ode::TimeStepper::add_preconditioner") /
      "asks for the shift again if a step is repeated, but not for the state"_test = [] {
    struct Counts {
      int* asked;
      [[nodiscard]] bool is_due(const ode::StepStatistics&) const {
        ++*asked;
        return false;
      }
    };
    int state = 0;
    int shift = 0;
    Inverse inverse;
    const Run run({.end_time = 1, .time_step = 0.125, .method = backward_euler}, [&](Stepper&
                                                                                         stepper) {
      stepper.add_preconditioner(inverse, Counts{&state}, Counts{&shift})
          .add_step_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
            if (stepper.statistics().dt < 0.125) { return core::ok(); }
            return core::recoverable(core::EvaluationError::invalid_state, "too long");
          });
    });
    const auto steps = static_cast<int>(run.stepper.statistics().step);
    const auto rejected = static_cast<int>(run.stepper.statistics().rejected_steps);
    expect(that % rejected > 0);
    expect(that % state == steps);
    expect(that % shift == steps + rejected);
  };

  // The state was updated for the time after the step that failed, and works only for that.
  tag("fn:ansatz::ode::TimeStepper::solve") /
      "after a failed solve, updates one for another time"_test = [] {
    Inverse inverse;
    const Run run(
        {.end_time = 0.25, .time_step = 0.125, .method = backward_euler}, [&](Stepper& stepper) {
          stepper.add_preconditioner(inverse)
              .add_step_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
                if (stepper.statistics().dt < 0.125 or stepper.statistics().step > 0) {
                  return core::ok();
                }
                return core::recoverable(core::EvaluationError::invalid_state, "too long");
              })
              .add_jvp_setup([&](double t, const Vector&, const Vector&) -> ode::EvaluationResult {
                if (stepper.statistics().step > 0 or inverse.times.back() == t) {
                  return core::ok();
                }
                return core::recoverable(core::EvaluationError::inner_solve_failed,
                                         "for another time");
              });
        });
    expect(that % inverse.times == std::vector{0.125, 0.03125});
    expect(that % run.stepper.statistics().rejected_steps == 2U);
  };

  // The second step ends where the first one should have ended.
  tag("fn:ansatz::ode::TimeStepper::solve") /
      "after a failed solve, updates one of an earlier step"_test = [] {
    Inverse inverse;
    const Run run(
        {.end_time = 0.25, .time_step = 0.25, .failed_step_factor = 0.5, .method = backward_euler},
        [&](Stepper& stepper) {
          stepper.add_preconditioner(inverse)
              .add_step_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
                if (stepper.statistics().dt < 0.25) { return core::ok(); }
                return core::recoverable(core::EvaluationError::invalid_state, "too long");
              })
              .add_jvp_setup([&](double, const Vector&, const Vector&) -> ode::EvaluationResult {
                if (stepper.statistics().steps_since_state_update == 0) { return core::ok(); }
                return core::recoverable(core::EvaluationError::inner_solve_failed, "too old");
              });
        });
    expect(that % inverse.times == std::vector{0.25, 0.25});
    expect(that % inverse.starts[1] < inverse.starts[0]);
    expect(that % run.stepper.statistics().step == 2U);
  };

  tag("fn:ansatz::ode::TimeStepper::add_preconditioner") /
      "an update that is due survives a failure before it"_test = [] {
    Inverse inverse;
    bool fails = true;
    const Run run(
        {.end_time = 1, .time_step = 0.125, .method = backward_euler}, [&](Stepper& stepper) {
          stepper.add_preconditioner(inverse, core::EverySteps(4), Never())
              .add_residual_scale([&](double dt, const Vector&, const Vector& weights,
                                      Vector& scale) -> ode::EvaluationResult {
                scale += dt * weights;
                if (stepper.statistics().step != 4 or not fails) { return core::ok(); }
                fails = false;
                return core::recoverable(core::EvaluationError::invalid_state, "negative density");
              });
        });
    expect(that % inverse.times.size() >= 2U) << fatal;
    expect(that % inverse.times[0] == 0.125);
    expect(that % inverse.times[1] == 0.53125) << "in the first try that gets there";
  };

  // Only the shift is due, and only once.
  tag("fn:ansatz::ode::TimeStepper::solve") /
      "repeats an update that failed in a later step"_test = [] {
    struct Once {
      bool is_done = false;
      [[nodiscard]] bool is_due(const ode::StepStatistics& statistics) {
        return statistics.step == 2 and not std::exchange(is_done, true);
      }
    };
    Inverse inverse;
    const Run run({.end_time = 0.5, .time_step = 0.125, .method = backward_euler},
                  [&](Stepper& stepper) {
                    stepper.add_preconditioner(inverse, Never(), Once())
                        .add_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
                          if (stepper.statistics().step == 2) { inverse.smallest_shift = 10; }
                          return core::ok();
                        });
                  });
    expect(that % inverse.shifts == std::vector{8.0, 8.0, 32.0});
    expect(that % inverse.times == std::vector{0.125, 0.28125}) << "the state too";
  };

  // The solve fails with any shift but the right one.
  tag("fn:ansatz::ode::TimeStepper::solve") /
      "after a failed solve, updates another shift"_test = [] {
    struct WithShift {
      ode::EvaluationResult update_shift(double new_shift) {
        return inverse.update_shift(new_shift);
      }
      ode::EvaluationResult apply(const Vector& r, Vector& z) const { return inverse.apply(r, z); }
      Inverse& inverse;
    };
    Inverse inverse;
    WithShift with_shift{inverse};
    const Run run(
        {.end_time = 0.25, .time_step = 0.125, .method = backward_euler}, [&](Stepper& stepper) {
          stepper.add_preconditioner(with_shift, Never(), Never())
              .add_step_postprocessor([&](double, const Vector&) -> ode::EvaluationResult {
                if (stepper.statistics().dt < 0.125) { return core::ok(); }
                return core::recoverable(core::EvaluationError::invalid_state, "too long");
              })
              .add_jvp_setup([&](double, const Vector&, const Vector&) -> ode::EvaluationResult {
                if (inverse.shift == 1 / stepper.statistics().dt) { return core::ok(); }
                return core::recoverable(core::EvaluationError::inner_solve_failed, "wrong shift");
              });
        });
    expect(that % inverse.shifts.size() >= 2U) << fatal;
    expect(that % inverse.shifts[0] == 8.0);
    expect(that % inverse.shifts[1] == 32.0) << "for the smaller step from the same state";
    // One failure of the postprocessor, and one of the solver before each update but the first.
    expect(that % run.stepper.statistics().rejected_steps == inverse.shifts.size());
  };

  tag("fn:ansatz::ode::TimeStepper::solve") /
      "a failed update reduces the step, and is repeated"_test = [] {
    Inverse fragile;
    fragile.smallest_shift = 10;
    const Run run(one_step,
                  [&](Stepper& stepper) { stepper.add_preconditioner(fragile, Never(), Never()); });
    expect(that % fragile.shifts.size() >= 2U) << fatal;
    expect(that % fragile.shifts[0] == 4.0);
    expect(that % fragile.shifts[1] == 16.0);
    expect(that % fragile.times.size() == 2U) << "the state too, as nobody knows what was done";
    expect(that % run.stepper.statistics().rejected_steps == 1U);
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
