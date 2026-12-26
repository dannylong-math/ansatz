#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include "equations.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <source_location>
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
    Newton newton(std::vector(100, 1 + 0.9 * tolerance), {.residual_tolerance = tolerance});
    Ones equation;
    expect(bool(newton.solver.solve(equation, newton.u)));
    expect(that % newton.solver.last_statistics().step == 0) << "although the norm is 9 times as large";
    expect(approx(newton.solver.last_statistics().residual_norm, 9 * tolerance, 1e-12));

    newton.u.values()[70] = 1 - 1.1 * tolerance;
    expect(bool(newton.solver.solve(equation, newton.u)));
    expect(that % newton.solver.last_statistics().step == 1);
    expect(approx(newton.u.values()[70], 1.0, tolerance));
  };

  tag("fn:ansatz::nonlin::NewtonSettings::residual_tolerance") / "can be 0 for an exact solution"_test = [] {
    Newton newton({2.0}, {.residual_tolerance = 0});
    Ones equation;
    expect(bool(newton.solver.solve(equation, newton.u)));
    expect(that % newton.u.values()[0] == 1.0);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "the unit of an equation does not matter"_test = [] {
    CircleAndHyperbola plain;
    Newton expected({5.0, 2.0});
    expect(bool(expected.solver.solve(plain, expected.u))) << fatal;

    CircleAndHyperbola in_small_unit{.unit = 1024 * 1024};
    Newton newton({5.0, 2.0});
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
    nonlin::NewtonSolver solver({.forcing_constant = 0.25}, newton.layout);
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
    const nonlin::NewtonSettings settings{.step_tolerance = 10, .max_iterations = 1};
    Newton newton({5.0, 2.0}, settings);
    expect_error(newton.solver.solve(equation, newton.u), SolveError::step_too_small);
    const double dx = newton.u.values()[0] - 5;
    const double dy = newton.u.values()[1] - 2;
    expect(approx(newton.solver.last_statistics().step_norm, std::hypot(dx, dy), 1e-14));

    Newton scaled({5.0, 2.0}, settings);
    auto scale = scaled.create();
    scaled.set(scale, {100, 200});
    expect_error(scaled.solver.solve(equation, scaled.u, {.unknowns = &scale}),
                 SolveError::max_iterations);
    expect(approx(scaled.solver.last_statistics().step_norm, std::hypot(100 * dx, 200 * dy), 1e-11));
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
    expect(that % seen[1].jvp_evaluations >= seen[1].linear_iterations);
    expect(that % seen.back().residual_max == last.residual_max);
    expect(that % even.size() == static_cast<std::size_t>(last.step) / 2 + 1);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::last_statistics") / "belong to the last solve"_test = [] {
    Newton newton({5.0, 2.0});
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
};
}  // namespace
