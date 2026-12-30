#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include "../allocation_counter.hpp"
#include "../vector_archetypes.hpp"
#include "equations.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <source_location>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;
using nonlin::SolveError;

// u = 1 for each entry, which a single step solves.
struct Ones {
  template <class V>
  Evaluation residual(const V& u, V& out) {
    for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
      out.owned_values()[i] = u.owned_values()[i] - 1;
    }
    return core::ok();
  }
  template <class V>
  Evaluation jvp_setup(const V& /*u*/) {
    return core::ok();
  }
  template <class V>
  Evaluation jvp(const V& /*u*/, const V& v, V& out) {
    out = v;
    return core::ok();
  }
};

// ln(u) = 0, which is NaN for a negative u. From 10, the first step leads there.
struct Logarithm {
  template <class V>
  Evaluation residual(const V& u, V& out) {
    out.values()[0] = std::log(u.values()[0]);
    return core::ok();
  }
  template <class V>
  Evaluation jvp_setup(const V& /*u*/) {
    return core::ok();
  }
  template <class V>
  Evaluation jvp(const V& u, const V& v, V& out) {
    out.values()[0] = v.values()[0] / u.values()[0];
    return core::ok();
  }
};

// The residual is always 1, and each step has the length 1.
struct NoSolution {
  template <class V>
  Evaluation residual(const V& /*u*/, V& out) {
    out.values()[0] = 1;
    return core::ok();
  }
  template <class V>
  Evaluation jvp_setup(const V& /*u*/) {
    return core::ok();
  }
  template <class V>
  Evaluation jvp(const V& /*u*/, const V& v, V& out) {
    out = v;
    return core::ok();
  }
};

// A linear solver of an application, with errors of its own. It notes what it is asked for.
enum class OwnError : unsigned char { unsolved };
struct OwnSolver {
  using Vector = linalg::Vector<double>;
  using Status = core::Result<void, OwnError>;

  Status solve(auto& a, const Vector& b, Vector& x, double tolerance, const Vector* scale) {
    tolerances.push_back(tolerance);
    last_scale = scale;
    return gmres.solve(a, b, x, tolerance, scale).transform_error([](auto /*error*/) {
      return OwnError::unsolved;
    });
  }
  Status solve(auto& a, auto& /*p*/, const Vector& b, Vector& x, double tolerance, const Vector* scale) {
    return solve(a, b, x, tolerance, scale);
  }
  [[nodiscard]] const auto& last_statistics() const { return gmres.last_statistics(); }

  linalg::Gmres<Vector>& gmres;
  std::vector<double> tolerances{};
  const Vector* last_scale = nullptr;
};

void expect_error(const core::Result<void, SolveError>& result, SolveError error,
                  std::source_location where = std::source_location::current()) {
  expect(not result, where) << fatal;
  expect(that % result.error().error_code == error, where) << result.error().message;
}

// The largest entry of the residual, computed without the solver.
double largest_residual(const auto& u) {
  const double x = u.values()[0];
  const double y = u.values()[1];
  return std::max(std::abs(x * x + y * y - 25), std::abs(x * y - 12));
}

const suite<"newton solver"> newton_solver_suite = [] {
  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "solves an equation written as a class"_test = [] {
    Newton newton({5.0, 2.0});
    CircleAndHyperbola equation;
    expect(bool(newton.solver.solve(equation, newton.u))) << fatal;
    constexpr double tolerance = 1e-5;
    expect(approx(newton.u.values()[0], 4.0, tolerance));
    expect(approx(newton.u.values()[1], 3.0, tolerance));
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") /
      "succeeds if the largest entry of the residual is small"_test = [] {
    constexpr double tolerance = 1e-3;
    Newton newton(std::vector(100, 1 + 0.9 * tolerance), {.residual_tolerance = tolerance, .guess_tolerance = 1});
    Ones equation;
    expect(bool(newton.solver.solve(equation, newton.u)));
    expect(that % newton.solver.last_statistics().step == 0) << "although the norm is 9 times as large";
    expect(approx(newton.solver.last_statistics().residual_norm, 9 * tolerance, 1e-12));

    newton.u.values()[70] = 1 - 1.1 * tolerance;
    expect(bool(newton.solver.solve(equation, newton.u)));
    expect(that % newton.solver.last_statistics().step == 1);
    expect(approx(newton.u.values()[70], 1.0, tolerance));
  };

  tag("fn:ansatz::nonlin::NewtonSettings::guess_tolerance") / "is stricter than the tolerance by default"_test = [] {
    Ones equation;
    for (const auto [factor, steps] : {std::pair(0.02, 1), std::pair(0.005, 0)}) {
      Newton newton({1 + factor * 1e-3}, {.residual_tolerance = 1e-3});
      expect(bool(newton.solver.solve(equation, newton.u)));
      expect(that % newton.solver.last_statistics().step == steps) << "factor=" << factor;
    }
  };

  tag("fn:ansatz::nonlin::NewtonSettings::min_linear_tolerance") /
      "keeps linear systems from being solved too accurately"_test = [] {
    Newton newton({5.0, 2.0});
    CircleAndHyperbola equation;
    const auto last_tolerance = [&](double least) {
      nonlin::NewtonSolver solver({.residual_tolerance = 1e-2, .forcing = nonlin::Forcing::constant,
                                   .forcing_constant = 1e-6, .min_linear_tolerance = least},
                                  newton.layout);
      newton.registry.connect(solver);
      OwnSolver own{.gmres = newton.gmres};
      solver.add_linear_solver(own);
      newton.set(newton.u, {5, 2});
      expect(bool(solver.solve(equation, newton.u)));
      return own.tolerances.back();
    };
    expect(that % last_tolerance(0.5) == 0.5 * 1e-2);
    expect(that % last_tolerance(0) < 1e-6);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") /
      "a linear solve that reduces nothing is a failure"_test = [] {
    NoSolution equation;  // whose Jacobian is replaced by 0
    struct Singular : NoSolution {
      Evaluation jvp(const linalg::Vector<double>& /*u*/, const linalg::Vector<double>& /*v*/,
                     linalg::Vector<double>& out) {
        out.zero();
        return core::ok();
      }
    } singular{equation};
    Newton newton({0.0});
    expect_error(newton.solver.solve(singular, newton.u), SolveError::linear_solve_failed);
  };

  tag("fn:ansatz::nonlin::NewtonSettings::residual_tolerance") / "can be 0 for an exact solution"_test = [] {
    Newton newton({2.0}, {.residual_tolerance = 0});
    Ones equation;
    expect(bool(newton.solver.solve(equation, newton.u)));
    expect(that % newton.u.values()[0] == 1.0);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "the unit of an equation does not matter"_test = [] {
    // The scale decides in which order GMRES finds the parts of a step, so solve for all of them.
    const nonlin::NewtonSettings settings{.forcing = nonlin::Forcing::constant, .forcing_constant = 1e-3};
    CircleAndHyperbola plain;
    Newton expected({5.0, 2.0}, settings);
    expect(bool(expected.solver.solve(plain, expected.u))) << fatal;

    CircleAndHyperbola in_small_unit{.unit = 1024 * 1024};
    Newton newton({5.0, 2.0}, settings);
    auto scale = newton.create();
    newton.set(scale, {1.0 / in_small_unit.unit, 1.0});
    expect(bool(newton.solver.solve(in_small_unit, newton.u, {.residual = &scale}))) << fatal;
    const auto& statistics = newton.solver.last_statistics();
    expect(that % statistics.step == expected.solver.last_statistics().step);
    expect(that % statistics.linear_iterations == expected.solver.last_statistics().linear_iterations);
    expect(approx(newton.u.values()[0], expected.u.values()[0], 1e-14));
    expect(approx(newton.u.values()[1], expected.u.values()[1], 1e-14));
    expect(approx(statistics.residual_max, largest_residual(newton.u), 1e-14));
  };

  tag("fn:ansatz::nonlin::NewtonSettings::forcing_constant") /
      "is the accuracy of a linear solve, in the scaled 2-norm"_test = [] {
    CircleAndHyperbola equation;
    Newton newton({5.0, 2.0});
    auto scale = newton.create();
    newton.set(scale, {0.5, 3.0});
    nonlin::NewtonSolver solver({.forcing = nonlin::Forcing::constant, .forcing_constant = 0.25}, newton.layout);
    newton.registry.connect(solver);
    OwnSolver own{.gmres = newton.gmres};
    solver.add_linear_solver(own);
    expect(bool(solver.solve(equation, newton.u, {.residual = &scale})));
    expect(that % own.tolerances.size() == static_cast<std::size_t>(solver.last_statistics().step)) << fatal;
    expect(approx(own.tolerances[0], 0.25 * std::hypot(0.5 * 4, 3 * 2), 1e-14));
    expect(that % own.last_scale == &scale);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "a small step alone is a failure"_test = [] {
    // Rounding errors keep the residual above 1e-6 in this unit. Without a scale, the solver hardly
    // sees the second equation.
    CircleAndHyperbola equation{.unit = 1e12};
    Newton newton({5.0, 2.1});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::step_too_small);
    const auto& statistics = newton.solver.last_statistics();
    expect(that % statistics.step_norm < 1e-10);
    expect(that % statistics.residual_max > 1e-6);
    expect(approx(std::hypot(newton.u.values()[0], newton.u.values()[1]), 5.0, 1e-10));
  };

  tag("fn:ansatz::nonlin::Scales::unknowns") / "is how a step is measured"_test = [] {
    CircleAndHyperbola equation;
    Newton newton({5.0, 2.0}, {.max_iterations = 1});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::max_iterations);
    const double dx = newton.u.values()[0] - 5;
    const double dy = newton.u.values()[1] - 2;
    expect(approx(newton.solver.last_statistics().step_norm, std::hypot(dx, dy), 1e-14));

    Newton scaled({5.0, 2.0}, {.max_iterations = 1});
    auto scale = scaled.create();
    scaled.set(scale, {100, 200});
    expect_error(scaled.solver.solve(equation, scaled.u, {.unknowns = &scale}),
                 SolveError::max_iterations);
    expect(approx(scaled.solver.last_statistics().step_norm, std::hypot(100 * dx, 200 * dy), 1e-11));
  };

  tag("fn:ansatz::nonlin::NonlinearSolveStatistics::relative_step") /
      "is the largest step, relative to the size of the unknown"_test = [] {
    NoSolution equation;  // steps from 99 to 98
    Newton newton({99.0}, {.max_iterations = 1});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::max_iterations);
    expect(approx(newton.solver.last_statistics().relative_step, 1 / (1 + 98.0), 1e-15));

    auto scale = newton.create();
    newton.set(scale, {4});
    newton.set(newton.u, {-1});  // to -2
    expect_error(newton.solver.solve(equation, newton.u, {.unknowns = &scale}), SolveError::max_iterations);
    expect(approx(newton.solver.last_statistics().relative_step, 1 / (0.25 + 2), 1e-15));
  };

  tag("fn:ansatz::nonlin::NewtonSettings::max_iterations") / "ends a solve"_test = [] {
    CircleAndHyperbola equation;
    Newton newton({5.0, 2.0}, {.max_iterations = 2});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::max_iterations);
    const auto& statistics = newton.solver.last_statistics();
    expect(that % statistics.step == 2);
    expect(that % statistics.residual_evaluations == 3);
    expect(approx(statistics.residual_max, largest_residual(newton.u), 1e-14));
    expect(that % statistics.residual_max < largest_residual(Newton({5.0, 2.0}).u));
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "says why the linear solver failed"_test = [] {
    CircleAndHyperbola equation;
    Newton newton({5.0, 2.0}, {.first_forcing_term = 1e-6, .require_linear_tolerance = true}, {.max_iterations = 1});
    const auto result = newton.solver.solve(equation, newton.u);
    expect_error(result, SolveError::linear_solve_failed);
    expect(result.error().message.contains("GMRES used all iterations")) << result.error().message;
    expect(result.error().message.contains("the linear system of step 1 ")) << result.error().message;
    expect(that % newton.u.values()[0] == 5.0) << "no step was taken";
    expect(that % newton.solver.last_statistics().step == 0);
    expect(that % newton.solver.last_statistics().linear_iterations == 1);
    expect(that % newton.solver.last_statistics().jvp_evaluations ==
           newton.gmres.last_statistics().operator_applications);
  };

  tag("fn:ansatz::nonlin::NewtonSettings::require_linear_tolerance") /
      "is off, so that a rough linear solution is used"_test = [] {
    CircleAndHyperbola equation;
    Newton newton({5.0, 2.0}, {.first_forcing_term = 1e-6}, {.max_iterations = 1});
    expect(bool(newton.solver.solve(equation, newton.u)));
    expect(that % largest_residual(newton.u) < 1e-5);
  };

  tag("fn:ansatz::nonlin::NewtonSettings::require_linear_tolerance") /
      "does not matter if the equation failed"_test = [] {
    // GMRES has made progress before it restarts for the second time.
    FailsAt<CircleAndHyperbola> equation{.equation = {}, .function = Function::jvp, .failing_call = 4};
    Newton newton({5.0, 2.0}, {.first_forcing_term = 1e-6}, {.restart = 1, .start_from_zero = true});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::evaluation_failed);
    expect(that % newton.solver.last_statistics().step == 0);
    expect(newton.gmres.last_statistics().residual_norm < newton.gmres.last_statistics().initial_residual_norm);
  };

  tag("fn:ansatz::nonlin::NewtonSettings::max_step_length") / "also limits a step that a search lengthens"_test = [] {
    // Twice the step would be allowed by the residual, but only 1.5 times by the length.
    UnitSlope equation{[](double u) { return u == 1 ? 1.0 : 0.3; }};
    Newton newton({1.0}, {.strategy = nonlin::Strategy::line_search,
                          .max_iterations = 1,
                          .max_step_length = 1.5,
                          .curvature = 0.2});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::max_iterations);
    expect(that % newton.u.values()[0] == -0.5);
    expect(that % newton.solver.last_statistics().residual_evaluations == 3);
  };

  tag("fn:ansatz::nonlin::NewtonSettings::max_step_length") / "may be reached often, but not five times in a row"_test = [] {
    // From 100, three of the longest steps, one of 0.5, and then three more.
    UnitSlope equation{[](double u) { return u > 97 ? 5.0 : u > 96.6 ? 0.5 : u > 94 ? 5.0 : 0.0; }};
    Newton newton({100.0}, {.max_step_length = 1});
    expect(bool(newton.solver.solve(equation, newton.u)));
    expect(that % newton.solver.last_statistics().step == 7);
    expect(that % newton.u.values()[0] == 93.5);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") /
      "after a failure of the equation, u is the last good state"_test = [] {
    Newton expected({5.0, 2.0}, {.max_iterations = 1});
    CircleAndHyperbola plain;
    expected.solver.solve(plain, expected.u).ignore();
    // The first call after one step.
    for (const auto [function, call] :
         {std::pair(Function::jvp_setup, 2),
          std::pair(Function::jvp, expected.solver.last_statistics().jvp_evaluations + 1)}) {
      FailsAt<CircleAndHyperbola> equation{.equation = {}, .function = function, .failing_call = call};
      Newton newton({5.0, 2.0});
      const auto result = newton.solver.solve(equation, newton.u);
      expect_error(result, SolveError::evaluation_failed);
      expect(result.error().message.contains("no density")) << result.error().message;
      expect(that % result.error().message.contains("the linear system of step 2 ") ==
             (function == Function::jvp)) << result.error().message;
      expect(that % equation.calls == call) << "nothing is called after a failure";
      expect(that % newton.u.values()[0] == expected.u.values()[0]);
      expect(that % newton.u.values()[1] == expected.u.values()[1]);
      const auto& statistics = newton.solver.last_statistics();
      expect(that % statistics.step == 1);
      expect(that % statistics.residual_max == expected.solver.last_statistics().residual_max);
      expect(that % statistics.step_norm == expected.solver.last_statistics().step_norm);
    }
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "a residual has to be finite"_test = [](double number) {
    Ones equation;
    Newton newton({1.0, number});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::evaluation_failed);
    expect(std::isnan(newton.solver.last_statistics().residual_max)) << "it is not known";
    expect(std::isnan(newton.solver.last_statistics().residual_norm));
  } | std::vector{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()};

  tag("fn:ansatz::nonlin::PreconditionedEquation") / "its preconditioner reaches GMRES"_test = [] {
    const std::vector guess{1.0, 1.0, 1.0, 1.0, 1.0};
    Cubes plain{.b = {1, 1e1, 1e2, 1e3, 1e4}};
    Newton without(guess, {.residual_tolerance = 1e-8});
    expect(bool(without.solver.solve(plain, without.u))) << fatal;

    PreconditionedCubes equation{plain};
    Newton with(guess, {.residual_tolerance = 1e-8});
    expect(bool(with.solver.solve(equation, with.u))) << fatal;
    const auto& statistics = with.solver.last_statistics();
    expect(that % statistics.linear_iterations == statistics.step) << "it is the exact inverse";
    expect(that % equation.preconditioned == statistics.step);
    expect(that % without.solver.last_statistics().linear_iterations > 2 * statistics.linear_iterations);
    for (std::size_t i = 0; i < 5; ++i) {
      expect(approx(with.u.values()[i], std::cbrt(plain.b[i]), 1e-8)) << "i=" << i;
    }
  };

  tag("fn:ansatz::nonlin::NewtonSolver::last_statistics") / "a failed guess hides the last solve"_test = [] {
    Newton newton({2.0});
    Ones equation;
    expect(bool(newton.solver.solve(equation, newton.u)));
    newton.u.values()[0] = std::numeric_limits<double>::quiet_NaN();
    expect_error(newton.solver.solve(equation, newton.u), SolveError::evaluation_failed);
    const auto& statistics = newton.solver.last_statistics();
    expect(that % statistics.step == 0);
    expect(std::isnan(statistics.residual_max));
    expect(std::isnan(statistics.residual_norm));
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "shortens a step to a state without a residual"_test = [] {
    Newton newton({10.0}, {.max_iterations = 1});
    Logarithm equation;  // which returns NaN there, and reports no failure
    expect_error(newton.solver.solve(equation, newton.u), SolveError::max_iterations);
    const auto& statistics = newton.solver.last_statistics();
    expect(approx(statistics.step_norm, 10 * std::log(10.0) / 4, 1e-13)) << "halved twice";
    expect(approx(newton.u.values()[0], 10 - statistics.step_norm, 1e-13));
    expect(that % statistics.residual_evaluations == 4);

    Newton to_the_end({10.0});
    expect(bool(to_the_end.solver.solve(equation, to_the_end.u)));
    expect(approx(to_the_end.u.values()[0], 1.0, 1e-5));

    Newton with_failure({5.0, 2.0});
    FailsAt<CircleAndHyperbola> fails{.equation = {}, .function = Function::residual, .failing_call = 3};
    expect(bool(with_failure.solver.solve(fails, with_failure.u))) << "also if the failure is reported";
    expect(that % largest_residual(with_failure.u) < 1e-5);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "gives up if no step leads to a residual"_test = [] {
    struct OnlyAtGuess : NoSolution {
      Evaluation residual(const linalg::Vector<double>& u, linalg::Vector<double>& out) {
        out.values()[0] = 1;
        if (u.values()[0] == 7) { return core::ok(); }
        return core::recoverable(core::EvaluationError::invalid_state, "no density");
      }
    } equation;
    Newton newton({7.0});
    const auto result = newton.solver.solve(equation, newton.u);
    expect_error(result, SolveError::line_search_failed);
    expect(result.error().message.contains("no density")) << result.error().message;
    const auto& statistics = newton.solver.last_statistics();
    expect(that % newton.u.values()[0] == 7.0);
    expect(that % statistics.step == 0);
    expect(that % statistics.residual_evaluations == 6) << "at the guess and at 5 other states";
    expect(that % statistics.residual_max == 1.0);
  };

  tag("fn:ansatz::nonlin::NewtonSettings::max_step_length") / "limits the scaled 2-norm of a step"_test = [] {
    Cubes equation{.b = {1000, 1000}};
    Newton newton({1.0, 1.0}, {.max_iterations = 1, .max_step_length = 0.5});
    auto scale = newton.create();
    newton.set(scale, {0.3, 0.4});
    expect_error(newton.solver.solve(equation, newton.u, {.unknowns = &scale}), SolveError::max_iterations);
    expect(approx(newton.solver.last_statistics().step_norm, 0.5, 1e-14));
    const double change = newton.u.values()[0] - 1;
    expect(approx(change, 1.0, 1e-14)) << "in the direction of the Newton step";
  };

  tag("fn:ansatz::nonlin::NewtonSettings::max_step_length") /
      "is 1000 times the size of the guess by default, and at least 1"_test = [] {
    // The Newton step is about 1e6 / 3 from a guess of 1e-2, and far more from the smaller one.
    Cubes equation{.b = {1e2}};
    for (const auto [guess, longest] : {std::pair(1e-2, 10.0), std::pair(1e-4, 1.0)}) {
      Newton newton({guess}, {.max_iterations = 1});
      expect_error(newton.solver.solve(equation, newton.u), SolveError::max_iterations);
      expect(approx(newton.solver.last_statistics().step_norm, longest, 1e-12)) << "guess=" << guess;
    }
    constexpr double none = std::numeric_limits<double>::infinity();
    Newton unlimited({1e-2}, {.max_iterations = 1});
    expect_error(unlimited.solver.solve(equation, unlimited.u, {.max_step_length = none}),
                 SolveError::max_iterations);
    expect(that % unlimited.solver.last_statistics().step_norm > 1e5);
    Newton limited({1e-2}, {.max_iterations = 1, .max_step_length = 2});
    expect_error(limited.solver.solve(equation, limited.u, {.max_step_length = none}), SolveError::max_iterations);
    expect(approx(limited.solver.last_statistics().step_norm, 2.0, 1e-12)) << "the settings decide";
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "gives up after five of the longest steps"_test = [] {
    NoSolution equation;  // whose steps have the length 1
    Newton newton({0.0}, {.max_step_length = 0.5});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::line_search_failed);
    expect(that % newton.solver.last_statistics().step == 5);
    expect(that % newton.u.values()[0] == -2.5);
  };

  tag("fn:ansatz::nonlin::Strategy::line_search") / "shortens a step that makes the residual larger"_test = [] {
    // atan(u) = 0. The full step from 2 leads to -3.5, and the next ones ever further away.
    struct Arctangent : NoSolution {
      using Vector = linalg::Vector<double>;
      Evaluation residual(const Vector& u, Vector& out) {
        out.values()[0] = std::atan(u.values()[0]);
        return core::ok();
      }
      Evaluation jvp(const Vector& u, const Vector& v, Vector& out) {
        out.values()[0] = v.values()[0] / (1 + u.values()[0] * u.values()[0]);
        return core::ok();
      }
    } equation;
    Newton full({2.0});
    expect(not full.solver.solve(equation, full.u));
    Newton newton({2.0}, {.strategy = nonlin::Strategy::line_search});
    expect(bool(newton.solver.solve(equation, newton.u)));
    expect(approx(newton.u.values()[0], 0.0, 1e-5));
  };

  tag("fn:ansatz::nonlin::Strategy::line_search") / "a search can pass states without a residual"_test = [] {
    // The full step from 1 leads to 0, where the residual is large. Between 0 and 0.94 there is none.
    UnitSlope equation{[](double u) {
      if (u == 0) { return 10.0; }
      return u > 0.94 ? u : std::numeric_limits<double>::quiet_NaN();
    }};
    Newton newton({1.0}, {.strategy = nonlin::Strategy::line_search, .max_iterations = 1});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::max_iterations);
    expect(that % newton.u.values()[0] > 0.94);
    expect(that % newton.u.values()[0] < 0.96);
    expect(that % newton.solver.last_statistics().residual_max == newton.u.values()[0]);
  };

  tag("fn:ansatz::nonlin::Strategy::line_search") / "says why it found no step"_test = [] {
    // States between 0 and the limit have no residual. The first one that is tried after 0 is 0.8.
    for (const double limit : {0.0, 0.85, 1.0}) {
      UnitSlope equation{[&](double u) {
        if (u == 1) { return 1.0; }
        return u > limit or u == 0 ? 2.0 : std::numeric_limits<double>::quiet_NaN();
      }};
      Newton newton({1.0}, {.strategy = nonlin::Strategy::line_search});
      const auto result = newton.solver.solve(equation, newton.u);
      expect_error(result, SolveError::line_search_failed);
      expect(that % result.error().message.contains("not finite") == (limit == 1)) << result.error().message;
      expect(that % newton.u.values()[0] == 1.0);
      expect(that % newton.solver.last_statistics().residual_max == 1.0);
      expect(that % newton.solver.last_statistics().step == 0);
    }
  };

  tag("fn:ansatz::nonlin::Strategy::line_search") / "ends without a smallest step"_test = [] {
    UnitSlope equation{[](double u) { return u == 1 ? 1.0 : 2.0; }};
    Newton newton({1.0}, {.strategy = nonlin::Strategy::line_search, .step_tolerance = 0});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::step_too_small);
    expect(that % newton.u.values()[0] == 1.0);
  };

  tag("fn:ansatz::nonlin::NewtonSettings::max_short_steps") / "ends a solve with steps that are too short"_test = [] {
    // From 1, no state between 0.5 and 0 is good. Those before are so good that a longer step
    // should be possible, but the search finds none.
    UnitSlope equation{[](double u) {
      if (u == 1) { return 1.0; }
      return u > 0.5 ? 0.1 : 10.0;
    }};
    for (const auto [most, error] :
         {std::pair(1, SolveError::max_iterations), std::pair(0, SolveError::line_search_failed)}) {
      Newton newton({1.0}, {.strategy = nonlin::Strategy::line_search,
                            .max_iterations = 1,
                            .max_short_steps = most});
      expect_error(newton.solver.solve(equation, newton.u), error);
      expect(that % newton.solver.last_statistics().step == 1);
      expect(approx(newton.u.values()[0], 0.5, 1e-9));
    }
  };

  tag("fn:ansatz::nonlin::NewtonSettings::max_short_steps") / "counts them in the whole solve"_test = [] {
    // Short steps to 0.5 and 0.38, and a full one to 0.4 in between.
    UnitSlope equation{[](double u) {
      if (u == 1) { return 1.0; }
      if (u > 0.5) { return 0.1; }
      if (u > 0.398 and u < 0.41) { return 0.05; }
      return u > 0.38 and u < 0.398 ? 0.005 : 10.0;
    }};
    Newton newton({1.0}, {.strategy = nonlin::Strategy::line_search, .max_iterations = 3, .max_short_steps = 1});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::line_search_failed);
    expect(that % newton.solver.last_statistics().step == 3);
  };

  tag("fn:ansatz::nonlin::Strategy::line_search") / "ends if the residual fails from some call on"_test = [] {
    int calls = 0;  // the first three lead to a search between 0.9 and 0
    UnitSlope equation{[&](double u) {
      if (++calls > 3) { return std::numeric_limits<double>::quiet_NaN(); }
      return u == 1 ? 1.0 : u > 0.5 ? 0.1 : 10.0;
    }};
    Newton newton({1.0}, {.strategy = nonlin::Strategy::line_search});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::line_search_failed);
    expect(that % newton.u.values()[0] == 1.0);
  };

  tag("fn:ansatz::nonlin::NewtonSettings::sufficient_decrease") / "is how much a step has to gain"_test = [] {
    // The full step reduces half of the square of the residual from 0.5 to 0.405, and the slope
    // promises to reduce it by 1. A shorter step gains less.
    UnitSlope equation{[](double u) { return 0.9 + 0.1 * u; }};
    for (const auto [fraction, error] :
         {std::pair(0.09, SolveError::max_iterations), std::pair(0.2, SolveError::line_search_failed)}) {
      Newton newton({1.0}, {.strategy = nonlin::Strategy::line_search,
                            .max_iterations = 1,
                            .sufficient_decrease = fraction});
      expect_error(newton.solver.solve(equation, newton.u), error);
    }
  };

  tag("fn:ansatz::nonlin::NewtonSettings::curvature") / "is the gain that asks for a longer step"_test = [] {
    // The full step gains 0.5 times what the slope promises. Twice the step gains nothing.
    UnitSlope equation{[](double u) { return u; }};
    for (const auto [fraction, u] : {std::pair(0.6, 0.0), std::pair(0.4, -0.5)}) {
      Newton newton({1.0}, {.strategy = nonlin::Strategy::line_search,
                            .max_iterations = 1,
                            .curvature = fraction});
      newton.solver.solve(equation, newton.u).ignore();
      expect(that % newton.u.values()[0] == u) << "fraction=" << fraction;
    }
  };

  tag("fn:ansatz::nonlin::NewtonSettings::step_tolerance") / "is the largest step that is too small"_test = [] {
    // From 0 to -1, which is 1 / (1 + 1) of the size of the unknown.
    Newton newton({0.0}, {.step_tolerance = 0.5, .max_iterations = 3});
    NoSolution equation;
    expect_error(newton.solver.solve(equation, newton.u), SolveError::step_too_small);
    expect(that % newton.solver.last_statistics().step == 1);
    expect(that % newton.solver.last_statistics().step_norm == 1.0);
  };

  tag("fn:ansatz::nonlin::NewtonSettings::step_tolerance") / "allows tiny steps that help"_test = [] {
    // The solver takes the slope for 1, so each step leaves the fraction 1 - slope of the residual.
    for (const auto [slope, is_solved] : {std::pair(0.9, true), std::pair(0.6, true), std::pair(0.4, false)}) {
      UnitSlope equation{[slope](double u) { return slope * u; }};
      Newton newton({1e-12});
      auto scale = newton.create();
      Newton<>::set(scale, {1e12});
      const auto result = newton.solver.solve(equation, newton.u, {.residual = &scale});
      expect(that % newton.solver.last_statistics().relative_step < nonlin::NewtonSettings{}.step_tolerance);
      expect(that % static_cast<bool>(result) == is_solved) << "slope=" << slope;
      if (is_solved) {
        expect(that % newton.solver.last_statistics().step > 1) << "slope=" << slope;
      } else {
        expect(that % newton.solver.last_statistics().step == 1);
        expect_error(result, SolveError::step_too_small);
      }
    }
  };

  tag("fn:ansatz::nonlin::NewtonSettings::step_tolerance") / "suits unknowns of any size"_test = [] {
    // Rounding keeps the residual of the large root of u^3 = 1e30 above the tolerance.
    Newton large({3e10});
    Cubes equation{.b = {1.1e30}};
    expect_error(large.solver.solve(equation, large.u), SolveError::step_too_small);
    expect(approx(large.u.values()[0], std::cbrt(1.1e30), 1e-3));
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "a preconditioner can fail"_test = [] {
    Newton newton({1.0, 1.0});
    FailsAt<PreconditionedCubes> equation{
        .equation{{.b = {1, 10}}}, .function = Function::precondition, .failing_call = 2};
    const auto result = newton.solver.solve(equation, newton.u);
    expect_error(result, SolveError::evaluation_failed);
    expect(result.error().message.contains("no density")) << result.error().message;
  };

  tag("fn:ansatz::nonlin::NewtonSolver::set_refresh_schedule") / "decides when to set up the preconditioner"_test = [] {
    Newton newton({1.0, 1.0});
    LaggedCubes equation{Cubes{.b = {1, 1e3}}};
    newton.solver.set_refresh_schedule(core::Always());
    std::vector<int> ages;
    newton.solver.add_monitor(
        [&](const nonlin::NonlinearSolveStatistics& statistics) { ages.push_back(statistics.preconditioner_age); });
    expect(bool(newton.solver.solve(equation, newton.u)));
    const auto& statistics = newton.solver.last_statistics();
    expect(that % statistics.step > 3);
    expect(that % equation.setups == statistics.step);
    expect(that % statistics.preconditioner_setups == statistics.step);
    expect(that % statistics.linear_iterations == statistics.step) << "it is the exact inverse";
    expect(that % ages.back() == 1);

    newton.set(newton.u, {1, 1});
    equation.setups = 0;
    newton.solver.set_refresh_schedule(core::EverySteps(3));
    expect(bool(newton.solver.solve(equation, newton.u)));
    expect(that % equation.setups == (statistics.step + 2) / 3);
  };

  tag("fn:ansatz::nonlin::RefreshIfOutdated") / "is due for the first step, and after many or large ones"_test = [] {
    nonlin::RefreshIfOutdated schedule;
    expect(schedule.is_due({.step = 0}));
    expect(not schedule.is_due({.step = 1, .preconditioner_age = 9, .relative_step = 1.5}));
    expect(schedule.is_due({.step = 1, .preconditioner_age = 10}));
    expect(schedule.is_due({.step = 1, .relative_step = 1.6}));
    const nonlin::RefreshIfOutdated other{.max_age = 2, .max_relative_step = 0.5, .at_start = false};
    expect(not other.is_due({.step = 0, .preconditioner_age = 1}));
    expect(other.is_due({.step = 0, .preconditioner_age = 2}));
    expect(other.is_due({.step = 1, .relative_step = 0.6}));
  };

  tag("fn:ansatz::nonlin::NewtonSolver::refresh_preconditioner") / "is needed if solves do not start with it"_test = [] {
    Newton newton({9.0});
    LaggedCubes equation{Cubes{.b = {1e3}}};
    newton.solver.set_refresh_schedule(nonlin::RefreshIfOutdated{.at_start = false});
    const auto setups = [&](double guess) {
      equation.setups = 0;
      newton.set(newton.u, {guess});
      expect(bool(newton.solver.solve(equation, newton.u)));
      expect(that % newton.solver.last_statistics().preconditioner_setups == equation.setups);
      return equation.setups;
    };
    expect(that % setups(9) == 1) << "there is none yet";
    expect(that % newton.solver.last_statistics().preconditioner_age == newton.solver.last_statistics().step);
    const int age = newton.solver.last_statistics().preconditioner_age;
    expect(that % setups(9.9) == 0);
    expect(that % newton.solver.last_statistics().preconditioner_age ==
           age + newton.solver.last_statistics().step) << "it goes on with the next solve";
    newton.solver.refresh_preconditioner();
    expect(that % setups(9.8) == 1);
    expect(that % equation.prepared_at == 9.8);
    expect(that % setups(9.9) == 0) << "only once";
    newton.solver.after_resize();
    expect(that % setups(9.8) == 1) << "the registry calls it";

    newton.solver.set_refresh_schedule(core::Always());
    equation.is_broken = true;
    newton.set(newton.u, {9});
    expect_error(newton.solver.solve(equation, newton.u), SolveError::evaluation_failed);
    equation.is_broken = false;
    newton.solver.set_refresh_schedule(nonlin::RefreshIfOutdated{.at_start = false});
    expect(that % setups(9) == 1) << "as the last setup failed";
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "a failure with an old preconditioner is not the end"_test = [] {
    // The preconditioner reports a failure unless it was set up at the current state.
    struct OnlyIfNew : LaggedCubes {
      using Vector = linalg::Vector<double>;
      Evaluation precondition(const Vector& r, Vector& z) {
        LaggedCubes::precondition(r, z).ignore();
        if (old_slope == slope) { return core::ok(); }
        return core::recoverable(core::EvaluationError::invalid_state, "too old");
      }
    } equation{{Cubes{.b = {1e3}}}};
    Newton newton({9.0});
    expect(bool(newton.solver.solve(equation, newton.u)));
    const auto& statistics = newton.solver.last_statistics();
    expect(that % statistics.step > 1);
    expect(that % equation.setups == statistics.step);
    expect(that % statistics.linear_iterations == statistics.step);

    equation.setups = 0;
    equation.is_broken = true;
    newton.set(newton.u, {9});
    const auto result = newton.solver.solve(equation, newton.u);
    expect_error(result, SolveError::evaluation_failed);
    expect(result.error().message.contains("no setup")) << result.error().message;
    equation.is_broken = false;
    expect(bool(newton.solver.solve(equation, newton.u))) << "the next solve sets it up";
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "an old preconditioner stays if no state has a residual"_test = [] {
    struct OnlyAtGuess : LaggedCubes {
      using Vector = linalg::Vector<double>;
      Evaluation residual(const Vector& u, Vector& out) {
        if (u.owned_values()[0] == only) { return LaggedCubes::residual(u, out); }
        return core::recoverable(core::EvaluationError::invalid_state, "outside");
      }
      double only = 9;
    } equation{{Cubes{.b = {1e3}}}};
    Newton newton({9.0});
    newton.solver.set_refresh_schedule(nonlin::RefreshIfOutdated{.at_start = false});
    for (const int setups : {1, 0}) {  // the preconditioner is old in the second solve
      const auto result = newton.solver.solve(equation, newton.u);
      expect_error(result, SolveError::line_search_failed);
      expect(result.error().message.contains("outside")) << result.error().message;
      expect(that % newton.solver.last_statistics().preconditioner_setups == setups);
      expect(that % newton.solver.last_statistics().residual_evaluations == 6);
    }
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "a tiny step with an old preconditioner is not the end"_test = [] {
    struct Lagged : NoSolution {
      using Vector = linalg::Vector<double>;
      Evaluation precondition_setup(const Vector& /*u*/) {
        ++setups;
        return core::ok();
      }
      Evaluation precondition(const Vector& r, Vector& z) {
        z = r;
        return core::ok();
      }
      int setups = 0;
    } equation;
    Newton newton({0.0}, {.step_tolerance = 0.5});
    newton.solver.set_refresh_schedule(nonlin::RefreshIfOutdated{.at_start = false});
    for (const int steps : {1, 2}) {  // the preconditioner is old in the second solve
      newton.set(newton.u, {0});
      expect_error(newton.solver.solve(equation, newton.u), SolveError::step_too_small);
      expect(that % newton.solver.last_statistics().step == steps);
      expect(that % equation.setups == steps);
    }
  };

  tag("fn:ansatz::nonlin::NewtonSolver::add_monitor") / "monitors see every step"_test = [] {
    Newton newton({5.0, 2.0});
    std::vector<nonlin::NonlinearSolveStatistics> seen;
    std::vector<int> even;
    newton.solver
        .add_monitor([&](const nonlin::NonlinearSolveStatistics& statistics) { seen.push_back(statistics); })
        .add_monitor([&](const nonlin::NonlinearSolveStatistics& statistics) { even.push_back(statistics.step); },
                     core::EverySteps(2));
    CircleAndHyperbola equation;
    expect(bool(newton.solver.solve(equation, newton.u)));
    const auto& last = newton.solver.last_statistics();
    expect(that % last.step > 2);
    expect(that % seen.size() == static_cast<std::size_t>(last.step) + 1) << fatal;
    expect(that % seen[0].step == 0);
    expect(that % seen[0].step_norm == 0.0);
    expect(that % seen[0].residual_max == 4.0) << "25 + 4 - 25";
    expect(approx(seen[0].residual_norm, std::sqrt(20.0), 1e-14)) << "of 4 and 10 - 12";
    expect(that % seen[1].step == 1);
    expect(that % seen[1].step_norm > 0.0);
    expect(that % seen[0].relative_step == 0.0);
    expect(that % seen[1].relative_step > 0.0);
    expect(that % seen[1].jvp_evaluations >= seen[1].linear_iterations);
    expect(that % seen.back().residual_max == last.residual_max);
    expect(that % even.size() == static_cast<std::size_t>(last.step) / 2 + 1);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::last_statistics") / "belong to the last solve"_test = [] {
    Newton newton({5.0, 2.0}, {.guess_tolerance = 1});
    CircleAndHyperbola equation;
    expect(bool(newton.solver.solve(equation, newton.u)));
    expect(that % newton.solver.last_statistics().step > 0);
    expect(bool(newton.solver.solve(equation, newton.u)));
    const auto& statistics = newton.solver.last_statistics();
    expect(that % statistics.step == 0);
    expect(that % statistics.linear_iterations == 0);
    expect(that % statistics.residual_evaluations == 1);
    expect(that % statistics.jvp_evaluations == 0);
    expect(that % statistics.step_norm == 0.0);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") /
      "each linear solve starts from 0, whatever GMRES does"_test = [] {
    CircleAndHyperbola equation;
    Newton expected({5.0, 2.0});
    expect(bool(expected.solver.solve(equation, expected.u)));
    Newton newton({5.0, 2.0}, {}, {.start_from_zero = false});
    expect(bool(newton.solver.solve(equation, newton.u)));
    const auto& statistics = newton.solver.last_statistics();
    expect(that % newton.u.values()[0] == expected.u.values()[0]);
    expect(that % newton.u.values()[1] == expected.u.values()[1]);
    expect(that % statistics.jvp_evaluations ==
           expected.solver.last_statistics().jvp_evaluations + statistics.step);
  };

  tag("fn:ansatz::nonlin::NewtonSolver") / "vectors of float"_test = [] {
    Newton<float> newton({5.0F, 2.0F}, {.residual_tolerance = 1e-4});
    CircleAndHyperbola equation;
    expect(bool(newton.solver.solve(equation, newton.u)));
    expect(approx(newton.u.values()[0], 4.0F, 1e-4F));
  };

  tag("fn:ansatz::nonlin::NewtonSolver") / "needs nothing beyond the vector concepts"_test = [] {
    const archetype::Layout layout(4);
    linalg::Gmres<archetype::DistributedVector> gmres({}, layout);
    nonlin::NewtonSolver<archetype::DistributedVector> solver({}, layout);
    int registry = 0;
    gmres.create_storage(registry);
    solver.create_storage(registry);
    solver.add_linear_solver(gmres);
    auto u = layout.create_vector<double>(core::Lifetime::persistent);
    auto scale = layout.create_vector<double>(core::Lifetime::persistent);
    u.numbers = {1, 2, 3, 4};
    scale.numbers = {1, 2, 1, 2};
    struct {
      using Vector = archetype::DistributedVector;
      Evaluation residual(const Vector& x, Vector& out) {
        for (std::size_t i = 0; i < 4; ++i) { out.numbers[i] = x.numbers[i] * x.numbers[i] - 4; }
        return core::ok();
      }
      Evaluation jvp_setup(const Vector& /*x*/) { return core::ok(); }
      Evaluation jvp(const Vector& x, const Vector& v, Vector& out) {
        for (std::size_t i = 0; i < 4; ++i) { out.numbers[i] = 2 * x.numbers[i] * v.numbers[i]; }
        return core::ok();
      }
    } equation;
    expect(bool(solver.solve(equation, u, {.unknowns = &scale, .residual = &scale})));
    for (const double x : u.numbers) { expect(approx(x, 2.0, 1e-5)); }
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "allocates nothing"_test = [] {
    Newton newton({1.0, 1.0});
    PreconditionedCubes equation{Cubes{.b = {1, 10}}};
    expect(that % count_allocations([&] {
      expect(bool(newton.solver.solve(equation, newton.u)));
    }) == 0);
  };

  tag("fn:ansatz::nonlin::NewtonSolver") / "wrong use is a fatal error"_test = [] {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto create = [](nonlin::NewtonSettings settings) { Newton newton({1.0}, settings); };
    expect(throws<core::FatalError>([&] { create({.residual_tolerance = -1}); }));
    expect(throws<core::FatalError>([&] { create({.residual_tolerance = nan}); }));
    expect(throws<core::FatalError>([&] { create({.step_tolerance = -1}); }));
    expect(throws<core::FatalError>([&] { create({.step_tolerance = nan}); }));
    expect(throws<core::FatalError>([&] { create({.max_iterations = 0}); }));
    expect(throws<core::FatalError>([&] { create({.forcing_constant = 0}); }));
    expect(throws<core::FatalError>([&] { create({.forcing_constant = 1}); }));
    expect(throws<core::FatalError>([&] { create({.forcing_constant = nan}); }));
    expect(throws<core::FatalError>([&] { create({.forcing_gamma = 0}); }));
    expect(throws<core::FatalError>([&] { create({.forcing_gamma = 1.1}); }));
    expect(throws<core::FatalError>([&] { create({.forcing_alpha = 1}); }));
    expect(throws<core::FatalError>([&] { create({.forcing_alpha = 2.1}); }));
    expect(throws<core::FatalError>([&] { create({.first_forcing_term = 1}); }));
    expect(throws<core::FatalError>([&] { create({.min_forcing_term = 0}); }));
    expect(throws<core::FatalError>([&] { create({.min_forcing_term = 0.95}); })) << "above the largest";
    expect(throws<core::FatalError>([&] { create({.max_forcing_term = 1}); }));
    expect(throws<core::FatalError>([&] { create({.min_linear_tolerance = nan}); }));
    expect(throws<core::FatalError>([&] { create({.guess_tolerance = -1}); }));
    expect(throws<core::FatalError>([&] { create({.max_step_length = -1}); }));
    expect(throws<core::FatalError>([&] { create({.max_step_length = nan}); }));
    expect(throws<core::FatalError>([&] { create({.sufficient_decrease = 0}); }));
    expect(throws<core::FatalError>([&] { create({.sufficient_decrease = 0.95}); })) << "above the curvature";
    expect(throws<core::FatalError>([&] { create({.curvature = 1}); }));
    expect(throws<core::FatalError>([&] { create({.max_short_steps = -1}); }));

    Newton newton({2.0});
    Ones equation;
    expect(throws<core::FatalError>([&] { newton.solver.add_linear_solver(newton.gmres); })) << "twice";
    nonlin::NewtonSolver other({}, newton.layout);
    const auto solve = [&] { other.solve(equation, newton.u).ignore(); };
    newton.registry.connect(other);
    expect(throws<core::FatalError>(solve)) << "no linear solver";
    nonlin::NewtonSolver unconnected({}, newton.layout);
    unconnected.add_linear_solver(newton.gmres);
    expect(throws<core::FatalError>([&] { unconnected.solve(equation, newton.u).ignore(); }));
    other.add_linear_solver(newton.gmres);
    expect(nothrow(solve));
  };
};
}  // namespace
