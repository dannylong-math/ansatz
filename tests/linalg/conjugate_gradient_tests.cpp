#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/conjugate_gradient.hpp>
#include <ansatz/linalg/vector.hpp>

#include "krylov_problems.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <source_location>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using linalg::ConjugateGradient;
using linalg::LinearSolveError;

constexpr double nan = std::numeric_limits<double>::quiet_NaN();

void expect_error(const core::Result<void, LinearSolveError>& result, LinearSolveError error,
                  std::source_location where = std::source_location::current()) {
  expect(not result, where) << fatal;
  expect(that % result.error().error_code == error, where) << result.error().message;
}

const suite<"conjugate gradient"> conjugate_gradient_suite = [] {
  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "one step goes to the lowest point of a line"_test = [] {
    System system(2);
    ConjugateGradient solver({.max_iterations = 1}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 1});
    Matrix a = diagonal({1, 2});
    expect_error(solver.solve(a, system.b, system.x, 0.1), LinearSolveError::max_iterations);
    // x A x / 2 - b x is smallest at 2/3 b on the line through b.
    constexpr double tolerance = 1e-14;
    expect(approx(system.x.values()[0], 2.0 / 3, tolerance));
    expect(approx(system.x.values()[1], 2.0 / 3, tolerance));
    expect(approx(solver.last_statistics().residual_norm, std::sqrt(2.0) / 3, tolerance));
    expect(approx(solver.last_statistics().initial_residual_norm, std::sqrt(2.0), tolerance));
    expect(that % solver.last_statistics().step == 1);
  };

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "needs one step for each different eigenvalue"_test = [] {
    System system(6);
    ConjugateGradient solver({}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 4, 3, 6, 12});
    Matrix a = diagonal({1, 2, 4, 1, 2, 4});
    constexpr double tolerance = 1e-13;
    expect(bool(solver.solve(a, system.b, system.x, tolerance))) << fatal;
    expect(that % solver.last_statistics().step == 3);
    expect(that % solver.last_statistics().restarts == 0);
    expect(approx(system.x.values()[5], 3.0, tolerance));
  };

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "the reported residual is the true one"_test = [] {
    System system(50);
    ConjugateGradient solver({}, system.layout);
    system.connect(solver);
    for (std::size_t i = 0; i < 50; ++i) { system.b.values()[i] = std::sin(static_cast<double>(i * i)); }
    Matrix a = diffusion(50, 0.1);
    constexpr double tolerance = 1e-10;
    expect(bool(solver.solve(a, system.b, system.x, tolerance))) << fatal;
    const auto& statistics = solver.last_statistics();
    const double residual = a.residual(system.b, system.x);
    expect(that % residual <= tolerance);
    expect(approx(statistics.residual_norm, residual, 1e-14));
    expect(that % statistics.restarts == 0);
    expect(that % statistics.operator_applications == a.applications);
    // One for each step, one for the first residual and one for the last.
    expect(that % a.applications == statistics.step + 2);
    expect(that % statistics.preconditioner_applications == 0);
  };

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a solution that is given needs no step"_test = [] {
    System system(3);
    ConjugateGradient solver({}, system.layout);
    system.connect(solver);
    Matrix a = diagonal({1, 2, 4});
    expect(bool(solver.solve(a, system.b, system.x, 0))) << "b and x are 0";
    expect(that % solver.last_statistics().step == 0);
    expect(that % system.solution() == std::vector{0.0, 0.0, 0.0});

    system.set(system.b, {1, 2, 4});
    system.set(system.x, {1, 1, 1});
    expect(bool(solver.solve(a, system.b, system.x, 0)));
    expect(that % solver.last_statistics().step == 0);
    expect(that % system.solution() == std::vector{1.0, 1.0, 1.0});
  };

  tag("fn:ansatz::linalg::ConjugateGradientSettings::start_from_zero") / "ignores what x holds"_test = [] {
    System system(3);
    ConjugateGradient solver({.start_from_zero = true}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 4});
    system.set(system.x, {nan, nan, nan});
    Matrix a = diagonal({1, 2, 4});
    constexpr double tolerance = 1e-13;
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    expect(that % a.applications == solver.last_statistics().step + 1) << "one less than usual";
    expect(approx(system.x.values()[1], 1.0, tolerance));
  };

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "an indefinite matrix is a breakdown"_test = [] {
    System system(2);
    ConjugateGradient solver({}, system.layout);
    system.connect(solver);
    Matrix a = diagonal({1, -1});
    // The product of the first direction with the matrix is negative, 0, or positive. In the last
    // case, the first step makes the residual smaller.
    for (const double second : {2.0, 1.0, 0.5, 0.1}) {
      system.set(system.b, {1, second});
      system.x.zero();
      const auto result = solver.solve(a, system.b, system.x, 1e-10);
      expect_error(result, LinearSolveError::breakdown);
      expect(that % solver.last_statistics().restarts == 0) << "it does not try again";
      expect(that % solver.last_statistics().residual_norm <= solver.last_statistics().initial_residual_norm);
      expect(approx(solver.last_statistics().residual_norm, a.residual(system.b, system.x), 1e-14));
      if (second != 1) { expect(result.error().message.contains("positive definite")) << result.error().message; }
    }
  };

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a singular matrix"_test = [] {
    System system(3);
    ConjugateGradient solver({}, system.layout);
    system.connect(solver);
    constexpr double tolerance = 1e-13;
    Matrix a = diagonal({1, 2, 0});
    system.set(system.b, {1, 2, 0});
    expect(bool(solver.solve(a, system.b, system.x, tolerance))) << "this b has a solution";
    expect(approx(system.x.values()[1], 1.0, tolerance));

    system.set(system.b, {1, 2, 3});
    system.x.zero();
    expect_error(solver.solve(a, system.b, system.x, tolerance), LinearSolveError::breakdown);
    expect(that % solver.last_statistics().residual_norm >= 3.0) << "there is no better one";
    expect(approx(solver.last_statistics().residual_norm, a.residual(system.b, system.x), 1e-13));

    system.x.zero();
    Matrix nothing = diagonal({0, 0, 0});
    expect_error(solver.solve(nothing, system.b, system.x, tolerance), LinearSolveError::breakdown);
    expect(that % system.solution() == std::vector{0.0, 0.0, 0.0});
  };
};
}  // namespace
