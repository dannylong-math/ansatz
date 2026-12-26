#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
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
};
}  // namespace
