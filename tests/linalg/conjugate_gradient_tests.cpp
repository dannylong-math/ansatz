#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/conjugate_gradient.hpp>
#include <ansatz/linalg/inner_solve.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../allocation_counter.hpp"
#include "../vector_archetypes.hpp"
#include "krylov_problems.hpp"

#include <algorithm>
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
using Vector = linalg::Vector<double>;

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

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "needs one step for each different eigenvalue"_test =
      [](bool single_message) {
    System system(6);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 4, 3, 6, 12});
    Matrix a = diagonal({1, 2, 4, 1, 2, 4});
    constexpr double tolerance = 1e-13;
    expect(bool(solver.solve(a, system.b, system.x, tolerance))) << fatal;
    expect(that % solver.last_statistics().step == 3);
    expect(that % solver.last_statistics().restarts == 0);
    expect(approx(system.x.values()[5], 3.0, tolerance));
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "the reported residual is the true one"_test =
      [](bool single_message) {
    System system(50);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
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
    // One for each step, one for the first residual and one for the last. With one message, the
    // solver learns that it is done only after the operator was applied again.
    expect(that % a.applications == statistics.step + (single_message ? 3 : 2));
    expect(that % statistics.preconditioner_applications == 0);
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "stops as soon as the tolerance is reached"_test =
      [](bool single_message) {
    System system(50);
    std::ranges::fill(system.b.values(), 1.0);
    Matrix a = diffusion(50, 1);
    constexpr double tolerance = 1e-3;
    ConjugateGradient solver({.single_message = single_message}, system.layout);
    system.connect(solver);
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    const int step = solver.last_statistics().step;
    expect(that % step < 20);

    ConjugateGradient shorter({.max_iterations = step - 1, .single_message = single_message}, system.layout);
    system.connect(shorter);
    system.x.zero();
    expect_error(shorter.solve(a, system.b, system.x, tolerance), LinearSolveError::max_iterations);

    ConjugateGradient enough({.max_iterations = step, .single_message = single_message}, system.layout);
    system.connect(enough);
    system.x.zero();
    expect(bool(enough.solve(a, system.b, system.x, tolerance)));
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradientSettings::max_iterations") /
      "too few leave the guess if the residual has grown"_test = [] {
    System system(2);
    ConjugateGradient solver({.max_iterations = 1}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 0.1});
    Matrix a = diagonal({1, 100});
    expect_error(solver.solve(a, system.b, system.x, 1e-10), LinearSolveError::max_iterations);
    expect(that % system.solution() == std::vector{0.0, 0.0});
    expect(that % solver.last_statistics().residual_norm == solver.last_statistics().initial_residual_norm);
  };

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a solution that is given needs no step"_test =
      [](bool single_message) {
    System system(3);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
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
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a zero right-hand side brings x to 0"_test = [] {
    System system(3);
    ConjugateGradient solver({}, system.layout);
    system.connect(solver);
    system.set(system.x, {1, 2, 3});
    Matrix a = diagonal({1, 2, 4});
    constexpr double tolerance = 1e-12;
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    for (const double value : system.solution()) { expect(that % std::abs(value) <= tolerance); }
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

    // Without the scale, the residual of 0 would be within the tolerance.
    const std::vector scale(3, 1000.0);
    system.set(system.scale, scale);
    system.set(system.x, {nan, nan, nan});
    expect(bool(solver.solve(a, system.b, system.x, 10, &system.scale)));
    expect(that % a.residual(system.b, system.x, scale) <= 10.0);
  };

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a guess that is far away takes another start"_test =
      [](bool single_message) {
    // The rounding errors of the first residual are larger than the tolerance.
    System system(20);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
    system.connect(solver);
    std::ranges::fill(system.b.values(), 1.0);
    for (std::size_t i = 0; i < 20; ++i) { system.x.values()[i] = 1e12 * std::sin(static_cast<double>(i)); }
    Matrix a = diffusion(20, 0.1);
    constexpr double tolerance = 1e-9;
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    expect(that % solver.last_statistics().restarts > 0);
    expect(that % a.residual(system.b, system.x) <= tolerance);
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a tolerance below rounding is stagnation"_test =
      [](bool single_message) {
    System system(20);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
    system.connect(solver);
    Matrix a = diffusion(20, 0.1);
    std::ranges::fill(system.b.values(), 1.0);
    for (const double tolerance : {0.0, 1e-17}) {
      system.x.zero();
      expect_error(solver.solve(a, system.b, system.x, tolerance), LinearSolveError::stagnation);
      expect(that % a.residual(system.b, system.x) < 1e-13) << "the solution is still good";
      expect(that % solver.last_statistics().step < 100) << "it does not use all iterations";
    }
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "an indefinite matrix is a breakdown"_test =
      [](bool single_message) {
    System system(2);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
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
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "never claims a wrong solution"_test =
      [](bool single_message) {
    constexpr std::size_t n = 12;
    constexpr double tolerance = 1e-8;
    System system(n);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
    system.connect(solver);
    int breakdowns = 0;
    const auto check = [&](Matrix a, int seed) {
      for (std::size_t i = 0; i < n; ++i) {
        system.b.values()[i] = std::sin(static_cast<double>((i + 1) * static_cast<std::size_t>(seed)));
      }
      system.x.zero();
      const auto result = solver.solve(a, system.b, system.x, tolerance);
      const double residual = a.residual(system.b, system.x);
      if (result) { expect(that % residual <= 1.0001 * tolerance) << "seed=" << seed; }
      if (not result and result.error().error_code == LinearSolveError::breakdown) { ++breakdowns; }
      expect(approx(solver.last_statistics().residual_norm, residual, 1e-9 * (1 + residual)));
      expect(that % solver.last_statistics().residual_norm <= solver.last_statistics().initial_residual_norm);
    };
    constexpr int seeds = 50;
    for (int seed = 1; seed <= seeds; ++seed) {
      check(diffusion(n, -0.07 * seed), seed);  // indefinite, for the last ones negative definite
    }
    expect(that % breakdowns == seeds) << "none of them is positive definite";
    for (int seed = 1; seed <= seeds; ++seed) { check(transport(n), seed); }  // not symmetric
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a singular matrix"_test =
      [](bool single_message) {
    System system(3);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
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
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "one matrix does not matter for the next"_test = [] {
    System system(3);
    ConjugateGradient solver({}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 4});
    for (const double size : {1.0, 1e-20}) {
      system.x.zero();
      Matrix a = diagonal({size, 2 * size, 4 * size});
      expect(bool(solver.solve(a, system.b, system.x, 1e-13))) << "size=" << size;
    }
  };

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a condition number of 1e11 is not yet singular"_test =
      [](bool single_message) {
    System system(2);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 1});
    Matrix a = diagonal({1, 1e-11});
    expect(bool(solver.solve(a, system.b, system.x, 1e-4)));
    expect(approx(system.x.values()[1] * 1e-11, 1.0, 1e-4));

    // Also if the residual grows by a factor of 5000 in the first step.
    System larger(3);
    ConjugateGradient second({.single_message = single_message}, larger.layout);
    larger.connect(second);
    larger.set(larger.b, {1, 1e-4, 1});
    Matrix c = diagonal({1, 1e8, 1e-3});
    expect(bool(second.solve(c, larger.b, larger.x, 1e-6)));
    expect(that % second.last_statistics().restarts == 0);
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a system without a solution does not take all iterations"_test =
      [](bool single_message) {
    // Diffusion without a flow through the ends, which a constant does not change.
    Matrix a = diffusion(50);
    a.rows[0][0] = 1;
    a.rows[49][49] = 1;
    System system(50);
    ConjugateGradient solver({.max_iterations = 100000, .single_message = single_message}, system.layout);
    system.connect(solver);
    for (std::size_t i = 0; i < 50; ++i) { system.b.values()[i] = std::sin(static_cast<double>(i * i)); }
    expect_error(solver.solve(a, system.b, system.x, 1e-10), LinearSolveError::breakdown);
    expect(that % solver.last_statistics().step < 200);

    double mean = 0;
    for (const double value : system.b.values()) { mean += value / 50; }
    for (double& value : system.b.values()) { value -= mean; }
    system.x.zero();
    expect(bool(solver.solve(a, system.b, system.x, 1e-10))) << "now there is a solution";
    expect(that % a.residual(system.b, system.x) <= 1.0001e-10);
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "eigenvalues of 0 are found soon"_test =
      [](bool single_message) {
    constexpr std::size_t n = 100;
    System system(n);
    ConjugateGradient solver({.max_iterations = 100000, .single_message = single_message}, system.layout);
    system.connect(solver);
    std::vector<double> eigenvalues(n);
    for (std::size_t i = 0; i < n; ++i) {
      eigenvalues[i] = i % 50 == 7 ? 0 : std::pow(1000, -static_cast<double>(i) / n);
      system.b.values()[i] = std::sin(static_cast<double>(i * i));
    }
    Matrix a = diagonal(eigenvalues);
    expect_error(solver.solve(a, system.b, system.x, 1e-10), LinearSolveError::breakdown);
    expect(that % solver.last_statistics().step < 300);
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a failure of the operator ends the solve"_test = [] {
    System system(4);
    ConjugateGradient solver({}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 3, 4});
    // The first residual, the steps, and the residual at the end.
    for (int failing = 1; failing <= 6; ++failing) {
      system.x.zero();
      FailsAt a{.matrix = diffusion(4), .failing = failing};
      const auto result = solver.solve(a, system.b, system.x, 1e-10);
      expect_error(result, LinearSolveError::evaluation_failed);
      expect(result.error().message.contains("no density")) << result.error().message;
      expect(that % a.matrix.applications == failing) << "nothing is applied afterwards";
      expect(that % system.solution() == std::vector<double>(4)) << "failing=" << failing;
      expect(that % solver.last_statistics().residual_norm ==
             solver.last_statistics().initial_residual_norm) << "that of x";
      expect(that % solver.last_statistics().step == std::max(0, failing - 2));
    }
  };

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "NaN and infinity are a breakdown"_test =
      [](bool single_message) {
    System system(3);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
    system.connect(solver);
    for (const double wrong : {nan, std::numeric_limits<double>::infinity()}) {
      system.set(system.b, {0, 1, 1});
      system.x.zero();
      Matrix a = diagonal({1, 2, 4});
      a.rows[0][2] = wrong;
      expect_error(solver.solve(a, system.b, system.x, 1e-10), LinearSolveError::breakdown);
      expect(that % system.solution() == std::vector{0.0, 0.0, 0.0});
      a = diagonal({1, 2, 4});
      system.set(system.b, {1, wrong, 1});
      expect_error(solver.solve(a, system.b, system.x, 1e-10), LinearSolveError::breakdown);
      expect(that % a.applications == 1);
    }
    system.set(system.b, {1, 1, 1});
    ConjugateGradient from_zero({.start_from_zero = true, .single_message = single_message}, system.layout);
    system.connect(from_zero);
    Matrix large = diagonal({1, std::numeric_limits<double>::infinity(), 1});
    const auto infinite = from_zero.solve(large, system.b, system.x, 1e-10);
    expect_error(infinite, LinearSolveError::breakdown);
    expect(that % large.applications == 1) << "it stops at once";
    expect(infinite.error().message.contains("not finite")) << infinite.error().message;
    system.x.zero();
    FailsAt second{.matrix = diagonal({1, 2, 4}), .failing = 2, .is_reported = false};
    expect_error(solver.solve(second, system.b, system.x, 1e-10), LinearSolveError::breakdown);
    expect(that % second.matrix.applications == 2) << "it stops at once";
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a residual that grows too large is a breakdown"_test =
      [](bool single_message) {
    System system(100);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
    system.connect(solver);
    std::vector<double> numbers(100, 1.0);
    numbers.back() = 1e-153;
    system.set(system.b, numbers);
    numbers.back() = 1e308;  // the first step leaves about 5e154 in this entry
    Matrix a = diagonal(numbers);
    const auto result = solver.solve(a, system.b, system.x, 1e-10);
    expect_error(result, LinearSolveError::breakdown);
    expect(result.error().message.contains("not finite")) << result.error().message;
    expect(that % solver.last_statistics().step == 0);
    expect(that % system.solution() == std::vector<double>(100));
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a preconditioner brings eigenvalues together"_test =
      [](bool flexible) {
    System system(6);
    ConjugateGradient solver({.flexible = flexible}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 3, 4, 5, 6});
    Matrix a = diagonal({1, 10, 100, 1000, 3, 30});
    Matrix p = diagonal({1, 0.1, 0.01, 0.001, 1, 0.1});  // leaves the eigenvalues 1 and 3
    constexpr double tolerance = 1e-12;
    expect(bool(solver.solve(a, p, system.b, system.x, tolerance))) << fatal;
    const auto& statistics = solver.last_statistics();
    expect(that % statistics.step == 2);
    expect(that % a.residual(system.b, system.x) <= tolerance);
    expect(approx(system.x.values()[3], 0.004, tolerance));
    expect(approx(statistics.initial_residual_norm, std::sqrt(91.0), tolerance)) << "that of the system";
    expect(that % statistics.preconditioner_applications == p.applications);
    expect(that % p.applications == 3) << "one more than there are steps";
    expect(that % a.applications == 4);
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradientSettings::flexible") / "allows a preconditioner that changes"_test =
      [](bool single_message) {
    // Good for one half of the unknowns, then for the other.
    struct Alternating {
      Matrix matrix;
      Evaluation apply(const Vector& x, Vector& y) {
        const int turn = matrix.applications++ % 2;
        for (std::size_t i = 0; i < x.values().size(); ++i) {
          const bool is_good = static_cast<int>(i) % 2 == turn;
          y.values()[i] = x.values()[i] * (is_good ? matrix.rows[i][i] : 0.1);
        }
        return core::ok();
      }
    };
    std::vector<double> eigenvalues(20);
    std::vector<double> inverses(20);
    for (std::size_t i = 0; i < 20; ++i) {
      eigenvalues[i] = 1 + static_cast<double>(i);
      inverses[i] = 1 / eigenvalues[i];
    }
    System system(20);
    Matrix a = diagonal(eigenvalues);
    std::ranges::fill(system.b.values(), 1.0);
    constexpr double tolerance = 1e-9;
    std::vector<int> steps;
    for (const bool flexible : {true, false}) {
      ConjugateGradient solver(
          {.max_iterations = 200, .flexible = flexible, .single_message = single_message}, system.layout);
      system.connect(solver);
      system.x.zero();
      Alternating p{diagonal(inverses)};
      const auto result = solver.solve(a, p, system.b, system.x, tolerance);
      expect(result or not flexible);
      expect(approx(solver.last_statistics().residual_norm, a.residual(system.b, system.x), 1e-12));
      steps.push_back(solver.last_statistics().step);
    }
    expect(that % steps[0] < 60);
    expect(that % (2 * steps[0]) < steps[1]) << "the other form needs the same one each time";
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradientSettings::flexible") /
      "changes nothing if the preconditioner stays the same"_test = [] {
    System system(50);
    Matrix a = diffusion(50, 0.1);
    std::vector<double> numbers(50);
    for (std::size_t i = 0; i < 50; ++i) { numbers[i] = 1 / (2 + static_cast<double>(i % 3)); }
    Matrix p = diagonal(numbers);
    std::ranges::fill(system.b.values(), 1.0);
    std::vector<std::vector<double>> solutions;
    std::vector<int> steps;
    for (const bool flexible : {false, true}) {
      ConjugateGradient solver({.flexible = flexible}, system.layout);
      system.connect(solver);
      system.x.zero();
      expect(bool(solver.solve(a, p, system.b, system.x, 1e-8)));
      solutions.push_back(system.solution());
      steps.push_back(solver.last_statistics().step);
    }
    expect(that % steps[0] == steps[1]);
    for (std::size_t i = 0; i < 50; ++i) { expect(approx(solutions[0][i], solutions[1][i], 1e-12)); }
  };

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "an inner solve as preconditioner"_test =
      [](bool single_message) {
    System system(200);
    Matrix a = diffusion(200, 0.001);
    for (std::size_t i = 0; i < 200; ++i) { system.b.values()[i] = std::sin(static_cast<double>(i * i)); }
    ConjugateGradient outer({.single_message = single_message}, system.layout);
    ConjugateGradient inner({.start_from_zero = true}, system.layout);
    system.connect(outer);
    system.connect(inner);
    linalg::InnerSolve p({.relative_tolerance = 0.1}, inner, a);
    constexpr double tolerance = 1e-9;
    expect(bool(outer.solve(a, p, system.b, system.x, tolerance)));
    expect(that % a.residual(system.b, system.x) <= 1.0001 * tolerance);
    expect(that % outer.last_statistics().step < 30) << "each step should win about one digit";
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a preconditioner that is not positive definite"_test =
      [](bool flexible) {
    for (const bool single_message : {false, true}) {
      System system(4);
      ConjugateGradient solver({.max_iterations = 100, .flexible = flexible, .single_message = single_message},
                               system.layout);
      system.connect(solver);
      Matrix a = diffusion(4);
      constexpr double tolerance = 1e-10;
      const Matrix rotation{{{0, 1, 0, 0}, {-1, 0, 0, 0}, {0, 0, 0, 1}, {0, 0, -1, 0}}};
      for (Matrix p : {diagonal({-1, -1, -1, -1}), diagonal({0, 0, 0, 0}), diagonal({1, 1, -2, 1}), rotation}) {
        system.set(system.b, {1, 2, 3, 4});
        system.x.zero();
        const auto result = solver.solve(a, p, system.b, system.x, tolerance);
        expect_error(result, LinearSolveError::breakdown);
        expect(result.error().message.contains("preconditioner is not positive")) << result.error().message;
      }
      // It makes progress in the first step.
      Matrix identity = diagonal({1, 1, 1, 1});
      Matrix p = diagonal({1, 1, 1, -1});
      system.set(system.b, {1, 1, 1, 0.1});
      system.x.zero();
      expect_error(solver.solve(identity, p, system.b, system.x, tolerance), LinearSolveError::breakdown);
      expect(that % solver.last_statistics().residual_norm < 1.0);
      expect(that % solver.last_statistics().restarts == 0) << "it does not try again";

      // Not symmetric. It can work or not, but the result has to be true.
      for (int seed = 1; seed <= 50; ++seed) {
        p = transport(4);
        for (std::size_t i = 0; i < 4; ++i) { p.rows[i][(i + 2) % 4] = 2 * std::sin(static_cast<double>(i) + seed); }
        system.x.zero();
        const auto result = solver.solve(a, p, system.b, system.x, tolerance);
        const double residual = a.residual(system.b, system.x);
        expect(not result or residual <= 1.0001 * tolerance) << "seed=" << seed;
        expect(approx(solver.last_statistics().residual_norm, residual, 1e-12)) << "seed=" << seed;
      }
    }
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a failure of the preconditioner ends the solve"_test = [] {
    System system(4);
    ConjugateGradient solver({}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 3, 4});
    for (int failing = 1; failing <= 5; ++failing) {
      system.x.zero();
      Matrix a = diffusion(4);
      FailsAt p{.matrix = diagonal({1, 2, 1, 2}), .failing = failing};
      const auto result = solver.solve(a, p, system.b, system.x, 1e-10);
      if (failing == 5) {
        expect(bool(result)) << "the residual is small already, so this call is not needed";
        continue;
      }
      expect_error(result, LinearSolveError::evaluation_failed);
      expect(result.error().message.contains("no density")) << result.error().message;
      expect(that % p.matrix.applications == failing);
      expect(that % solver.last_statistics().step == failing - 1);
      expect(that % system.solution() == std::vector<double>(4)) << "failing=" << failing;
    }
  };

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a scale changes only the norm"_test = [] {
    System system(20);
    ConjugateGradient solver({}, system.layout);
    system.connect(solver);
    std::vector<double> scale(20);
    for (std::size_t i = 0; i < 20; ++i) { scale[i] = 1 + 1000 * static_cast<double>(i % 5); }
    system.set(system.scale, scale);
    std::ranges::fill(system.b.values(), 1.0);
    Matrix a = diffusion(20, 0.1);
    constexpr double tolerance = 100;  // well before the last step, which would solve it exactly
    double estimate = 0;
    solver.add_monitor([&](const linalg::LinearSolveStatistics& statistics) { estimate = statistics.residual_norm; });
    expect(bool(solver.solve(a, system.b, system.x, tolerance, &system.scale)));
    expect(that % solver.last_statistics().restarts == 0);
    expect(approx(estimate, solver.last_statistics().residual_norm, 1e-9)) << "with the scale as well";
    const double residual = a.residual(system.b, system.x, scale);
    expect(that % residual <= tolerance);
    expect(approx(solver.last_statistics().residual_norm, residual, 1e-9));
    const int step = solver.last_statistics().step;
    const std::vector<double> solution = system.solution();

    // Without a scale, the same number of steps ends at the same place.
    ConjugateGradient plain({.max_iterations = step}, system.layout);
    system.connect(plain);
    system.x.zero();
    plain.solve(a, system.b, system.x, 0).ignore();
    expect(that % system.solution() == solution);
  };

  tag("fn:ansatz::linalg::ConjugateGradient::add_monitor") / "monitors see every step"_test =
      [](bool single_message) {
    System system(50);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
    system.connect(solver);
    std::vector<int> steps;
    std::vector<double> residuals;
    int calls = 0;
    solver
        .add_monitor([&](const linalg::LinearSolveStatistics& statistics) {
          steps.push_back(statistics.step);
          residuals.push_back(statistics.residual_norm);
        })
        .add_monitor([&](const linalg::LinearSolveStatistics&) { ++calls; }, core::EverySteps(10));
    std::ranges::fill(system.b.values(), 1.0);
    Matrix a = diffusion(50, 0.1);
    expect(bool(solver.solve(a, system.b, system.x, 1e-10)));
    const auto& statistics = solver.last_statistics();
    expect(that % steps.size() == static_cast<std::size_t>(statistics.step) + 1) << fatal;
    for (std::size_t i = 0; i < steps.size(); ++i) { expect(that % steps[i] == static_cast<int>(i)); }
    expect(that % calls == statistics.step / 10 + 1);
    expect(approx(residuals.front(), std::sqrt(50.0), 1e-13)) << "the first one is that of the guess";
    expect(approx(residuals.back(), statistics.residual_norm, 1e-13)) << "it was right";
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient") / "vectors of float"_test =
      [](bool single_message) {
    System<float> system(20);
    ConjugateGradient<linalg::Vector<float>> solver({.single_message = single_message}, system.layout);
    system.connect(solver);
    std::ranges::fill(system.b.values(), 1.0F);
    Matrix a = diffusion(20, 0.1);
    expect(bool(solver.solve(a, system.b, system.x, 1e-4)));
    expect(that % a.residual(system.b, system.x) <= 1.1e-4);
    expect_error(solver.solve(a, system.b, system.x, 1e-12), LinearSolveError::stagnation);
    // Its condition number is close to 1 / epsilon.
    Matrix nearly_singular = diagonal(std::vector(20, 1.0));
    nearly_singular.rows[3][3] = 1e-6;
    system.x.zero();
    expect_error(solver.solve(nearly_singular, system.b, system.x, 1e-4), LinearSolveError::breakdown);
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient") / "works with what the concept promises"_test =
      [](bool single_message) {
    const archetype::Layout layout(4);
    auto b = layout.create_vector<double>(core::Lifetime::persistent);
    auto x = layout.create_vector<double>(core::Lifetime::persistent);
    b.numbers = {1, 4, 12, 32};
    ConjugateGradient solver({.single_message = single_message}, layout);
    solver.create_storage(layout);
    constexpr double tolerance = 1e-12;
    expect(bool(solver.solve(Stretch{{1, 2, 4, 8}}, b, x, tolerance)));
    expect(approx(x.numbers[3], 4.0, tolerance));
    x.zero();
    expect(bool(solver.solve(Stretch{{1, 2, 4, 8}}, b, x, tolerance, &b)));
    expect(approx(x.numbers[2], 3.0, tolerance));
    x.zero();
    expect(bool(solver.solve(Stretch{{1, 2, 4, 8}}, Stretch{{1, 1, 0.5, 0.5}}, b, x, tolerance, &b)));
    expect(approx(x.numbers[2], 3.0, tolerance));
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "allocates nothing"_test =
      [](bool single_message) {
    System system(50);
    ConjugateGradient solver({.single_message = single_message}, system.layout);
    system.connect(solver);
    std::ranges::fill(system.b.values(), 1.0);
    Matrix a = diffusion(50, 0.1);
    Matrix p = diagonal(std::vector(50, 0.5));
    expect(that % count_allocations([&] {
      expect(bool(solver.solve(a, p, system.b, system.x, 1e-10)));
    }) == 0);
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient") / "wrong use is a fatal error"_test = [] {
    System system(2);
    expect(throws<core::FatalError>([&] { ConjugateGradient({.max_iterations = 0}, system.layout); }));
    ConjugateGradient solver({}, system.layout);
    Matrix a = diagonal({1, 2});
    const auto solve = [&](double tolerance) {
      solver.solve(a, system.b, system.x, tolerance).ignore();
    };
    expect(throws<core::FatalError>([&] { solve(1); })) << "not connected";
    system.connect(solver);
    expect(nothrow([&] { solve(1); }));
    expect(throws<core::FatalError>([&] { solve(-1); }));
    expect(throws<core::FatalError>([&] { solve(nan); }));
  };
};
}  // namespace
