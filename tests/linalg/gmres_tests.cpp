#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/gmres.hpp>

#include "krylov_problems.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <source_location>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using linalg::LinearSolveError;

void expect_error(const core::Result<void, LinearSolveError>& result, LinearSolveError error,
                  std::source_location where = std::source_location::current()) {
  expect(not result, where) << fatal;
  expect(that % result.error().error_code == error, where) << result.error().message;
}

const suite<"gmres"> gmres_suite = [] {
  tag("fn:ansatz::linalg::Gmres::solve") / "one step finds the smallest residual"_test = [] {
    System system(2);
    linalg::Gmres solver({.max_iterations = 1}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 1});
    Matrix a = diagonal({1, 2});
    expect_error(solver.solve(a, system.b, system.x, 0.1), LinearSolveError::max_iterations);
    // The smallest |b - c A b| is at c = 3/5.
    constexpr double tolerance = 1e-14;
    expect(approx(system.x.values()[0], 0.6, tolerance));
    expect(approx(system.x.values()[1], 0.6, tolerance));
    expect(approx(solver.last_statistics().residual_norm, std::sqrt(0.2), tolerance));
    expect(approx(solver.last_statistics().initial_residual_norm, std::sqrt(2.0), tolerance));
  };

  tag("fn:ansatz::linalg::Gmres::solve") /
      "needs one step for each different eigenvalue"_test = [] {
    System system(6);
    linalg::Gmres solver({}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 4, 3, 6, 12});
    Matrix a = diagonal({1, 2, 4, 1, 2, 4});
    constexpr double tolerance = 1e-13;
    expect(bool(solver.solve(a, system.b, system.x, tolerance))) << fatal;
    expect(that % solver.last_statistics().step == 3);
    expect(that % solver.last_statistics().restarts == 0);
    expect(that % a.residual(system.b, system.x) <= tolerance);
    expect(approx(system.x.values()[5], 3.0, tolerance));
  };

  tag("fn:ansatz::linalg::Gmres::solve") / "restarts until the true residual is small"_test = [] {
    System system(50);
    linalg::Gmres solver({.restart = 7}, system.layout);
    system.connect(solver);
    std::ranges::fill(system.b.values(), 1.0);
    Matrix a = transport(50);
    constexpr double tolerance = 1e-10;
    expect(bool(solver.solve(a, system.b, system.x, tolerance))) << fatal;
    const auto& statistics = solver.last_statistics();
    const double residual = a.residual(system.b, system.x);
    expect(that % residual <= tolerance);
    expect(approx(statistics.residual_norm, residual, 1e-14));
    expect(that % statistics.step > 7);
    expect(that % statistics.restarts == (statistics.step - 1) / 7);
    expect(that % statistics.operator_applications == a.applications);
    // One for each step, one for the first residual and one at the end of each cycle.
    expect(that % a.applications == statistics.step + statistics.restarts + 2);
    expect(that % statistics.preconditioner_applications == 0);
  };
};
}  // namespace
