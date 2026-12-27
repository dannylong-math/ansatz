#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "implicit_setup.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;
namespace ode = ansatz::ode;
using Vector = linalg::Vector<double>;

constexpr auto backward_euler = ode::Method::backward_euler;

// u' = -4 u, for which a step of 0.25 halves the state.
const auto decay = implicit_entrywise<double>([](double, double u, double u_dot) { return u_dot + 4 * u; });
const auto decay_jvp =
    jvp_entrywise<double>([](double, double, double v, double v_dot) { return v_dot + 4 * v; });
constexpr double tolerance = 1e-7;

// Solves equations in which the numbers do not depend on each other, and keeps the scales.
struct DiagonalSolver {
  struct Scales {
    const Vector* unknowns;
    const Vector* residual;
    double max_step_length;
  };
  template <class E>
  core::Result<void, nonlin::SolveError> solve(E& equation, Vector& u, const Scales& scales) {
    unknowns.assign_range(scales.unknowns->owned_values());
    residual_scale.assign_range(scales.residual->owned_values());
    equation.jvp_setup(u).ignore();
    // The products belong to the state of the setup, whatever is computed in between.
    std::ranges::fill(ones.owned_values(), 1.0);
    equation.residual(ones, slope).ignore();
    equation.jvp(u, ones, slope).ignore();
    equation.residual(u, step).ignore();
    step.set_quotient(step, slope);
    u -= step;
    return core::ok();
  }
  [[nodiscard]] const nonlin::NonlinearSolveStatistics& last_statistics() const { return statistics; }

  Vector ones, slope, step;
  nonlin::NonlinearSolveStatistics statistics{.step = 1, .linear_iterations = 7};
  std::vector<double> unknowns{};
  std::vector<double> residual_scale{};
};

// Takes two steps from (3.5, -7.5) with functions that `add(stepper)` adds. Steps of 0.4 would leave a
// short one, so both have the size 0.25. The solver keeps the scales of the second one.
struct Step {
  explicit Step(auto add) : Step(add, decay) {}
  Step(auto add, auto residual) {
    ode::TimeStepper stepper({.end_time = 0.5, .time_step = 0.4, .method = backward_euler}, s.layout);
    stepper.add_implicit_residual(residual).add_jvp(decay_jvp).add_nonlinear_solver(solver);
    add(stepper);
    s.start_from(stepper, 3.5, -7.5);
    message = failed_run(stepper, s.u).message;
  }
  Vector create() { return s.layout.create_vector<double>(core::Lifetime::scratch); }

  Setup<double> s;
  DiagonalSolver solver{.ones = create(), .slope = create(), .step = create()};
  std::string message;
};

// Weights 2 and 2 |u|, by a function that adds to its output.
const auto own_weights = [](const Vector& u, Vector& weights) -> ode::EvaluationResult {
  weights.owned_values()[0] += 2;
  weights.owned_values()[1] += 2 * std::abs(u.owned_values()[1]);
  return core::ok();
};

// A scale that adds `factor` times the weights to its output.
auto scale_by(const double& factor) {
  return [&factor](double, const Vector&, const Vector& weights, Vector& scale) -> ode::EvaluationResult {
    scale += factor * weights;
    return core::ok();
  };
}

// The same equation, by an object that knows its scale, which refers to the object.
struct ScaledDecay {
  double factor = 10;
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector& u_dot, Vector& out) const {
    return decay(t, u, u_dot, out);
  }
  [[nodiscard]] auto residual_scale() { return scale_by(factor); }
};

const suite<"implicit steps"> implicit_steps_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::add_nonlinear_solver") /
      "scales the unknowns by error weights, and the residual by these times dt"_test = [] {
    Setup<double> s;
    const auto create = [&] { return s.layout.create_vector<double>(core::Lifetime::scratch); };
    DiagonalSolver solver{.ones = create(), .slope = create(), .step = create()};
    ode::TimeStepper stepper({.end_time = 0.25,
                              .time_step = 0.25,
                              .method = backward_euler,
                              .relative_tolerance = 0.5,
                              .absolute_tolerance = 0.25},
                             s.layout);
    stepper.add_implicit_residual(decay)
        .add_jvp([](double t, const Vector& u, const Vector& u_dot, const Vector& v, const Vector& v_dot,
                    Vector& out) -> ode::EvaluationResult {
          expect(that % u_dot.owned_values()[0] == 0.0) << "that of the setup, which is the start";
          return decay_jvp(t, u, u_dot, v, v_dot, out);
        })
        .add_nonlinear_solver(solver);
    s.start_from(stepper, 3.5, -7.5);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % s.u.owned_values()[0] == 1.75);
    expect(that % s.u.owned_values()[1] == -3.75);
    expect(that % solver.unknowns == std::vector{0.5, 0.25}) << "1 / (0.5 * 3.5 + 0.25)";
    expect(that % solver.residual_scale == std::vector{0.125, 0.0625});
    const ode::StepStatistics& statistics = stepper.statistics();
    expect(that % statistics.nonlinear_iterations == 1U);
    expect(that % statistics.linear_iterations == 7U);
    expect(that % statistics.implicit_residual_evaluations == 2U);
    expect(that % statistics.jvp_evaluations == 1U);
  };

  tag("fn:ansatz::ode::TimeStepper::add_error_weights") / "replaces the weights of the settings"_test = [] {
    const Step step([](auto& stepper) { stepper.add_error_weights(own_weights); });
    expect(that % step.message == ""sv);
    expect(that % step.solver.unknowns == std::vector{2.0, 7.5});
    expect(that % step.solver.residual_scale == std::vector{0.5, 1.875}) << "follows the weights";
  };

  tag("fn:ansatz::ode::TimeStepper::add_residual_scale") / "replaces the scale of the residual only"_test = [] {
    std::vector<double> starts;
    const Step step([&](auto& stepper) {
      stepper.add_error_weights(own_weights)
          .add_residual_scale([&](double dt, const Vector& u, const Vector& weights,
                                 Vector& scale) -> ode::EvaluationResult {
            expect(that % dt == 0.25);
            starts.push_back(u.owned_values()[0]);
            scale += 10 * weights;
            return core::ok();
          });
    });
    expect(that % step.message == ""sv);
    expect(that % step.solver.unknowns == std::vector{2.0, 7.5});
    expect(that % step.solver.residual_scale == std::vector{20.0, 75.0});
    expect(that % starts == std::vector{3.5, 1.75});
  };

  tag("fn:ansatz::ode::TimeStepper::add_implicit_residual") / "takes the scale from a residual that knows it"_test = [] {
    const auto weights = [](auto& stepper) { stepper.add_error_weights(own_weights); };
    const Step copied(weights, ScaledDecay());
    expect(that % copied.message == ""sv);
    expect(that % copied.solver.residual_scale == std::vector{20.0, 75.0});

    ScaledDecay residual;
    const Step referred(
        [&](auto& stepper) {
          weights(stepper);
          residual.factor = 100;
        },
        std::ref(residual));
    expect(that % referred.solver.residual_scale == std::vector{200.0, 750.0}) << "the object is not copied";

    const Step hidden(weights, [&](double t, const Vector& u, const Vector& u_dot, Vector& out) {
      return residual(t, u, u_dot, out);
    });
    expect(that % hidden.solver.residual_scale == std::vector{0.5, 1.875}) << "a lambda has no scale";
  };

  tag("fn:ansatz::ode::TimeStepper::add_residual_scale") / "replaces the scale of the residual itself"_test = [] {
    const double factor = 3;
    const Step after(
        [&](auto& stepper) { stepper.add_error_weights(own_weights).add_residual_scale(scale_by(factor)); },
        ScaledDecay());
    expect(that % after.solver.residual_scale == std::vector{6.0, 22.5});

    Setup<double> s;
    const auto create = [&] { return s.layout.create_vector<double>(core::Lifetime::scratch); };
    DiagonalSolver solver{.ones = create(), .slope = create(), .step = create()};
    ode::TimeStepper stepper({.end_time = 0.25, .time_step = 0.25, .method = backward_euler}, s.layout);
    stepper.add_error_weights(own_weights)
        .add_residual_scale(scale_by(factor))
        .add_implicit_residual(ScaledDecay())
        .add_jvp(decay_jvp)
        .add_nonlinear_solver(solver);
    s.start_from(stepper, 3.5, -7.5);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % solver.residual_scale == std::vector{6.0, 45.0}) << "added before the residual";
  };

  tag("fn:ansatz::ode::TimeStepper::add_error_weights") / tag("fn:ansatz::ode::TimeStepper::add_residual_scale") /
      "a failure ends the run before the step"_test = [] {
    const auto fails = [](auto&&...) -> ode::EvaluationResult {
      return core::recoverable(core::EvaluationError::invalid_state, "no weights");
    };
    const Step weights([&](auto& stepper) { stepper.add_error_weights(fails); });
    expect(that % weights.message == "no weights"sv);
    expect(that % weights.s.u.owned_values()[0] == 3.5);
    const Step scale([&](auto& stepper) { stepper.add_residual_scale(fails); });
    expect(scale.message.contains("no weights")) << "after smaller steps";
    expect(that % scale.s.u.owned_values()[0] == 3.5);
    expect(scale.solver.unknowns.empty()) << "the solver was not called";
  };

  // m u' = -4 m u^2, where the large mass m makes the residual large.
  tag("fn:ansatz::ode::TimeStepper::add_residual_scale") / "makes up for a mass matrix"_test = [] {
    const auto iterations = [](double mass, bool is_scaled) {
      ImplicitSetup<double> s;
      ode::TimeStepper stepper({.end_time = 1, .time_step = 0.25, .method = backward_euler}, s.layout);
      stepper
          .add_implicit_residual(implicit_entrywise<double>(
              [=](double, double u, double u_dot) { return mass * (u_dot + 4 * u * u); }))
          .add_jvp(jvp_entrywise<double>(
              [=](double, double u, double v, double v_dot) { return mass * (v_dot + 8 * u * v); }));
      if (is_scaled) {
        stepper.add_residual_scale([=](double dt, const Vector&, const Vector& weights,
                                       Vector& scale) -> ode::EvaluationResult {
          scale += dt / mass * weights;
          return core::ok();
        });
      }
      s.connect_and_start(stepper, 1, 2);
      expect(static_cast<bool>(stepper.solve(s.u)));
      return stepper.statistics().nonlinear_iterations;
    };
    const std::size_t expected = iterations(1, false);
    expect(that % iterations(1024, true) == expected);
    expect(that % iterations(1024, false) > expected) << "or the test shows nothing";
  };

  // Very small unknowns are solved as well as others if the absolute tolerance is as small.
  tag("fn:ansatz::ode::TimeStepper::solve") / "does not depend on the unit of the state"_test = [] {
    const auto run = [](double unit) {
      ImplicitSetup<double> s;
      ode::TimeStepper stepper({.end_time = 1,
                                .time_step = 0.25,
                                .method = backward_euler,
                                .absolute_tolerance = 1e-6 * unit},
                               s.layout);
      stepper
          .add_implicit_residual(implicit_entrywise<double>(
              [=](double, double u, double u_dot) { return u_dot + 4 * u * u / unit; }))
          .add_jvp(jvp_entrywise<double>(
              [=](double, double u, double v, double v_dot) { return v_dot + 8 * u * v / unit; }));
      s.connect_and_start(stepper, unit, 2 * unit);
      expect(static_cast<bool>(stepper.solve(s.u)));
      expect(that % stepper.statistics().nonlinear_iterations > 4U);
      return std::pair(stepper.statistics().nonlinear_iterations, s.u.owned_values()[0] / unit);
    };
    const auto [iterations, state] = run(1);
    const auto [small_iterations, small_state] = run(0x1p-60);
    expect(that % small_iterations == iterations);
    expect(approx(small_state, state, 1e-12));
  };

  // Rounding is about 1e-4 of the tolerances in the settings, so the solver cannot reach its default.
  tag("fn:ansatz::ode::TimeStepper::solve") / "takes implicit steps in float"_test = [] {
    ImplicitSetup<float> s({.residual_tolerance = 1e-3});
    ode::TimeStepper<linalg::Vector<float>> stepper(
        {.end_time = 0.5, .time_step = 0.25, .method = backward_euler}, s.layout);
    stepper
        .add_implicit_residual(implicit_entrywise<float>([](double, double u, double u_dot) { return u_dot + 4 * u * u; }))
        .add_jvp(jvp_entrywise<float>([](double, double u, double v, double v_dot) { return v_dot + 8 * u * v; }));
    s.connect_and_start(stepper, 6, 2);
    expect(static_cast<bool>(stepper.solve(s.u))) << fatal;
    // u + u^2 is 6 and then 2 for the first number.
    expect(approx(s.u.owned_values()[0], 1.0F, 1e-5F));
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "divides by the size of the step in full precision"_test = [] {
    ImplicitSetup<double> s({.residual_tolerance = 1e-9});
    ode::TimeStepper stepper({.end_time = 0.3, .time_step = 0.3, .method = backward_euler}, s.layout);
    stepper.add_implicit_residual(decay).add_jvp(decay_jvp);
    s.connect_and_start(stepper, 3.5, -7.5);
    expect(static_cast<bool>(stepper.solve(s.u)));
    constexpr double far_below_float = 1e-11;
    expect(approx(s.u.owned_values()[0], 3.5 / (1 + 4 * 0.3), far_below_float));
  };

  tag("fn:ansatz::ode::TimeStepper::statistics") / "counts the work of all steps"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 0.25, .method = backward_euler}, s.layout);
    std::size_t residuals = 0;
    std::size_t products = 0;
    stepper
        .add_implicit_residual([&](double t, const Vector& u, const Vector& u_dot, Vector& out) {
          ++residuals;
          return decay(t, u, u_dot, out);
        })
        .add_jvp([&](double t, const Vector& u, const Vector& u_dot, const Vector& v, const Vector& v_dot,
                     Vector& out) {
          ++products;
          return decay_jvp(t, u, u_dot, v, v_dot, out);
        });
    s.connect_and_start(stepper, 1, 2);
    expect(static_cast<bool>(stepper.solve(s.u)));
    const ode::StepStatistics& statistics = stepper.statistics();
    expect(that % residuals > 0U);
    expect(that % statistics.implicit_residual_evaluations == residuals);
    expect(that % statistics.jvp_evaluations == products);
    expect(that % statistics.nonlinear_iterations == residuals - 4) << "one more for each guess";
    expect(that % statistics.linear_iterations >= 4U);
    expect(that % statistics.explicit_residual_evaluations == 0U);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "a failed solve leaves the last good state"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper(
        {.end_time = 1, .time_step = 0.25, .min_time_step = 0.25, .method = backward_euler},
        s.layout);
    int calls_in_second_step = 0;
    std::size_t residuals = 0;
    stepper
        .add_implicit_residual([&](double t, const Vector& u, const Vector& u_dot,
                                   Vector& out) -> ode::EvaluationResult {
          ++residuals;
          // The solver has changed its state twice by then.
          if (t == 0.5 and ++calls_in_second_step >= 3) {
            return core::recoverable(core::EvaluationError::invalid_state, "negative density");
          }
          return implicit_entrywise<double>([](double, double x, double x_dot) { return x_dot + 4 * x * x; })(
              t, u, u_dot, out);
        })
        .add_jvp(jvp_entrywise<double>([](double, double u, double v, double v_dot) { return v_dot + 8 * u * v; }));
    s.connect_and_start(stepper, 2, 2);
    expect(fatal_message([&] { stepper.solve(s.u).ignore(); }).contains("negative density"));
    expect(that % stepper.statistics().step == 1U);
    expect(that % stepper.statistics().time == 0.25);
    expect(that % stepper.statistics().nonlinear_iterations > 1U) << "also those of the failed solve";
    expect(that % stepper.statistics().implicit_residual_evaluations == residuals);
    expect(approx(s.u.owned_values()[0], 1.0, tolerance)) << "u + u^2 = 2";
  };

  // The step is 1e5 times as long as the acceptable error, which is all that is known of a size here.
  tag("fn:ansatz::ode::TimeStepper::add_nonlinear_solver") / "solves steps from a state of 0"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper({.end_time = 0.1, .time_step = 0.1, .method = backward_euler}, s.layout);
    stepper.add_implicit_residual(implicit_entrywise<double>([](double, double u, double u_dot) { return u_dot + u - 1; }))
        .add_jvp(jvp_entrywise<double>([](double, double, double v, double v_dot) { return v_dot + v; }));
    s.connect_and_start(stepper, 0, 0);
    const auto result = stepper.solve(s.u);
    expect(bool(result)) << (result ? "" : result.error().message);
    expect(approx(s.u.owned_values()[0], 0.1 / 1.1, tolerance));
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "too few iterations are a failure"_test = [] {
    ImplicitSetup<double> s({.max_iterations = 1});
    ode::TimeStepper stepper(
        {.end_time = 1, .time_step = 0.25, .min_time_step = 0.25, .method = backward_euler},
        s.layout);
    stepper
        .add_implicit_residual(implicit_entrywise<double>([](double, double u, double u_dot) { return u_dot + 4 * u * u; }))
        .add_jvp(jvp_entrywise<double>([](double, double u, double v, double v_dot) { return v_dot + 8 * u * v; }));
    s.connect_and_start(stepper, 2, 2);
    expect(fatal_message([&] { stepper.solve(s.u).ignore(); }).contains("used all iterations"));
    expect(that % stepper.statistics().step == 0U);
    expect(that % s.u.owned_values()[0] == 2.0);
  };

  tag("fn:ansatz::ode::TimeStepper::add_stage_postprocessor") /
      tag("fn:ansatz::ode::TimeStepper::add_step_postprocessor") /
      "change the state after an implicit step, or undo it"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper(
        {.end_time = 1, .time_step = 0.25, .min_time_step = 0.25, .method = backward_euler},
        s.layout);
    stepper.add_implicit_residual(decay).add_jvp(decay_jvp);
    std::vector<double> times;
    stepper.add_stage_postprocessor([&](double t, Vector& u) -> ode::EvaluationResult {
      times.push_back(t);
      u.owned_values()[0] += 1;
      return core::ok();
    });
    stepper.add_step_postprocessor([&](double t, Vector& u) -> ode::EvaluationResult {
      u.owned_values()[0] *= 10;
      if (t == 0.5) { return core::recoverable(core::EvaluationError::invalid_state, "not a number"); }
      return core::ok();
    });
    s.connect_and_start(stepper, 2, 2);
    expect(fatal_message([&] { stepper.solve(s.u).ignore(); }).contains("not a number"));
    expect(that % times == std::vector{0.25, 0.5});
    expect(that % stepper.statistics().step == 1U);
    expect(approx(s.u.owned_values()[0], 20.0, 1e-5)) << "(2 / 2 + 1) * 10";
    expect(approx(s.u.owned_values()[1], 1.0, tolerance));
  };

  tag("fn:ansatz::ode::TimeStepper::add_postprocessor") / tag("fn:ansatz::ode::TimeStepper::add_time_step_limit") /
      "implicit steps end at requested times and keep to a limit"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 1, .method = backward_euler}, s.layout);
    // u' = t, so that each time and step can be seen in the state.
    stepper
        .add_implicit_residual(implicit_entrywise<double>([](double t, double, double u_dot) { return u_dot - t; }))
        .add_jvp(jvp_entrywise<double>([](double, double, double, double v_dot) { return v_dot; }))
        .add_time_step_limit([](double t, const Vector&, double& dt_max) -> ode::EvaluationResult {
          dt_max = t < 0.5 ? 0.25 : 1;
          return core::ok();
        });
    std::vector<double> times;
    stepper.add_postprocessor(
        [&](double t, const Vector&) -> ode::EvaluationResult {
          times.push_back(t);
          return core::ok();
        },
        core::AtTimes{0.375, 0.875});
    s.connect_and_start(stepper, 1, 1);
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % times == std::vector{0.375, 0.875});
    expect(that % stepper.statistics().time == 1.0);
    // Steps to 0.25, 0.375, 0.625, 0.875 and 1. Each adds its size times the time at its end.
    expect(that % stepper.statistics().step == 5U);
    expect(approx(s.u.owned_values()[0], 1.609375, tolerance));
  };

  tag("fn:ansatz::ode::TimeStepper::add_implicit_residual") / tag("fn:ansatz::ode::TimeStepper::add_jvp") /
      "set the output to zero before each call, unless told not to"_test = [] {
    // Each function returns whether it found zeros.
    const auto run = [](auto add) {
      ImplicitSetup<double> s;
      ode::TimeStepper stepper({.end_time = 0.5, .time_step = 0.25, .method = backward_euler}, s.layout);
      bool residual_got_zeros = true;
      bool jvp_got_zeros = true;
      const auto is_zero = [](const Vector& out) {
        return std::ranges::all_of(out.owned_values(), [](double x) { return x == 0; });
      };
      add(stepper,
          [&, is_zero](double t, const Vector& u, const Vector& u_dot, Vector& out) {
            residual_got_zeros = residual_got_zeros and is_zero(out);
            out.zero();
            return decay(t, u, u_dot, out);
          },
          [&, is_zero](double t, const Vector& u, const Vector& u_dot, const Vector& v, const Vector& v_dot,
                       Vector& out) {
            jvp_got_zeros = jvp_got_zeros and is_zero(out);
            out.zero();
            return decay_jvp(t, u, u_dot, v, v_dot, out);
          });
      s.connect_and_start(stepper, 1, 2);
      expect(static_cast<bool>(stepper.solve(s.u)));
      expect(approx(s.u.owned_values()[0], 0.25, tolerance));
      return std::pair(residual_got_zeros, jvp_got_zeros);
    };
    const auto accumulates = run([](auto& stepper, auto residual, auto jvp) {
      stepper.add_implicit_residual(residual).add_jvp(jvp);
    });
    expect(accumulates.first);
    expect(accumulates.second);
    const auto overwrites = run([](auto& stepper, auto residual, auto jvp) {
      stepper.template add_implicit_residual<ode::Overwrite>(residual).template add_jvp<ode::Overwrite>(jvp);
    });
    expect(not overwrites.first);
    expect(not overwrites.second);
  };

  tag("fn:ansatz::ode::TimeStepper::add_nonlinear_solver") / "rejects a second function or solver, and empty ones"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 1, .method = backward_euler}, s.layout);
    const std::function<ode::EvaluationResult(double, const Vector&, const Vector&, Vector&)> no_residual;
    const std::function<ode::EvaluationResult(double, const Vector&, const Vector&)> no_setup;
    const std::function<ode::EvaluationResult(const Vector&, Vector&)> no_weights;
    const std::function<ode::EvaluationResult(double, const Vector&, const Vector&, Vector&)> no_scale;
    const std::function<ode::EvaluationResult(double, const Vector&, const Vector&, const Vector&, const Vector&, Vector&)> no_jvp;
    expect(that % fatal_message([&] { stepper.add_implicit_residual(no_residual); }) ==
           "the implicit residual is an empty function"sv);
    expect(that % fatal_message([&] { stepper.add_jvp_setup(no_setup); }) ==
           "the setup for Jacobian-vector products is an empty function"sv);
    expect(that % fatal_message([&] { stepper.add_jvp(no_jvp); }) ==
           "the Jacobian-vector product is an empty function"sv);

    expect(that % fatal_message([&] { stepper.add_error_weights(no_weights); }) ==
           "the function for the error weights is an empty function"sv);
    expect(that % fatal_message([&] { stepper.add_residual_scale(no_scale); }) ==
           "the scale of the residual is an empty function"sv);

    const auto setup = [](double, const Vector&, const Vector&) -> ode::EvaluationResult { return core::ok(); };
    stepper.add_implicit_residual(decay).add_jvp(decay_jvp).add_jvp_setup(setup).add_nonlinear_solver(s.newton);
    expect(that % fatal_message([&] { stepper.add_implicit_residual(decay); }) ==
           "the time stepper has an implicit residual already"sv);
    expect(that % fatal_message([&] { stepper.add_jvp(decay_jvp); }) ==
           "the time stepper has a Jacobian-vector product already"sv);
    expect(that % fatal_message([&] { stepper.add_jvp_setup(setup); }) ==
           "the time stepper has a setup for Jacobian-vector products already"sv);
    const auto scale = [](double, const Vector&, const Vector&, Vector&) -> ode::EvaluationResult { return core::ok(); };
    stepper.add_error_weights(own_weights).add_residual_scale(scale);
    expect(that % fatal_message([&] { stepper.add_error_weights(own_weights); }) ==
           "the time stepper has error weights already"sv);
    expect(that % fatal_message([&] { stepper.add_residual_scale(scale); }) ==
           "the time stepper has a scale of the residual already"sv);
    expect(that % fatal_message([&] { stepper.add_nonlinear_solver(s.newton); }) ==
           "the time stepper has a nonlinear solver already"sv);
  };

  tag("fn:ansatz::ode::TimeStepper") / "rejects tolerances that cannot work"_test = [] {
    Setup<double> s;
    const auto message = [&s](double relative, double absolute) {
      return fatal_message([&] {
        ode::TimeStepper<Vector>({.end_time = 1,
                                  .time_step = 1,
                                  .relative_tolerance = relative,
                                  .absolute_tolerance = absolute},
                                 s.layout);
      });
    };
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double infinity = std::numeric_limits<double>::infinity();
    constexpr auto bad =
        "the tolerances have to be finite, the relative one not negative, and the absolute one positive"sv;
    expect(that % message(-1e-3, 1) == bad);
    expect(that % message(nan, 1) == bad);
    expect(that % message(infinity, 1) == bad);
    expect(that % message(1e-3, 0) == bad) << "a value of 0 would have an infinite weight";
    expect(that % message(1e-3, nan) == bad);
    expect(that % message(1e-3, infinity) == bad);
    expect(that % message(0, 1) == ""sv);
  };

  tag("fn:ansatz::ode::TimeStepper::create_storage") / "an implicit step needs five scratch vectors"_test = [] {
    Setup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 1, .method = backward_euler}, s.layout);
    s.registry.connect(stepper);
    const auto clients = s.registry.report().clients;
    expect(that % clients.size() == 2U) << fatal;  // the first one stands for u
    expect(that % clients[1].arrays == 5U);
    expect(that % clients[1].persistent == 0U);
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "takes implicit steps after a change of the size"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper({.end_time = 0.25, .time_step = 0.25, .method = backward_euler}, s.layout);
    stepper.add_implicit_residual(decay).add_jvp(decay_jvp);
    s.connect_and_start(stepper, 3, 3);
    expect(static_cast<bool>(stepper.solve(s.u)));
    s.registry.resize(s.layout, {.owned = 100},
                      []<class T>(std::span<const T>, std::span<T> to) { std::ranges::fill(to, T(3)); });
    expect(static_cast<bool>(stepper.solve(s.u)));
    expect(that % s.u.owned_values().size() == 100U) << fatal;
    expect(approx(s.u.owned_values()[99], 1.5, tolerance));
  };

  tag("fn:ansatz::ode::to_string") / "names methods and errors"_test = [] {
    expect(that % ode::to_string(backward_euler) == "backward_euler"sv);
    expect(that % ode::to_string(ode::StepError::nonlinear_solve_failed) == "nonlinear_solve_failed"sv);
  };
};
}  // namespace
