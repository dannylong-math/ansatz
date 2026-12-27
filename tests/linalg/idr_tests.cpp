#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/idr.hpp>
#include <ansatz/linalg/inner_solve.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../allocation_counter.hpp"
#include "../vector_archetypes.hpp"
#include "krylov_problems.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <source_location>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using linalg::Idr;
using linalg::LinearSolveError;

constexpr double nan = std::numeric_limits<double>::quiet_NaN();
constexpr std::array all_s{1, 2, 4, 8};

void expect_error(const core::Result<void, LinearSolveError>& result, LinearSolveError error,
                  std::source_location where = std::source_location::current()) {
  expect(not result, where) << fatal;
  expect(that % result.error().error_code == error, where) << result.error().message;
}

std::vector<double> waves(std::size_t n) {
  std::vector<double> numbers(n);
  for (std::size_t i = 0; i < n; ++i) { numbers[i] = std::sin(static_cast<double>(i * i)); }
  return numbers;
}

// Transport on a square of n x n cells, against and along the wind.
Matrix wind(std::size_t n) {
  Matrix a{std::vector(n * n, std::vector<double>(n * n))};
  for (std::size_t i = 0; i < n * n; ++i) {
    a.rows[i][i] = 4;
    if (i % n > 0) { a.rows[i][i - 1] = -1.6; }
    if (i % n + 1 < n) { a.rows[i][i + 1] = -0.4; }
    if (i >= n) { a.rows[i][i - n] = -1.6; }
    if (i + n < n * n) { a.rows[i][i + n] = -0.4; }
  }
  return a;
}

const suite<"IDR(s)"> idr_suite = [] {
  tag("fn:ansatz::linalg::Idr::solve") / "takes as many steps as the published algorithm"_test = [] {
    struct Case {
      Matrix a;
      std::vector<double> b;
      double tolerance;
      std::array<int, 4> steps;  // for each s
    };
    // Counted with a program in Python that follows Algorithm 913 of the ACM and has the same random
    // vectors. Without rounding errors, a system of n equations takes at most n + n / s steps.
    const std::vector<Case> cases{
        {transport(50), std::vector(50, 1.0), 1e-10, {93, 74, 62, 56}},
        {diffusion(50, 0.1), waves(50), 1e-10, {84, 72, 62, 56}},
        {transport(200), std::vector(200, 1.0), 1e-8, {167, 167, 158, 164}},  // GMRES: 146
        {wind(20), std::vector(400, 1.0), 1e-8, {73, 67, 61, 56}},            // GMRES: 50
    };
    for (const Case& c : cases) {
      for (std::size_t j = 0; j != all_s.size(); ++j) {
        Matrix a = c.a;
        System system(a.rows.size());
        Idr solver({.s = all_s.at(j)}, system.layout);
        system.connect(solver);
        system.set(system.b, c.b);
        expect(bool(solver.solve(a, system.b, system.x, c.tolerance))) << fatal;
        const auto& statistics = solver.last_statistics();
        // Rounding errors may move the end a little on another computer.
        expect(approx(statistics.step, c.steps.at(j), 2)) << "n=" << c.b.size() << ", s=" << all_s.at(j);
        expect(that % statistics.restarts == 0);
        const double residual = a.residual(system.b, system.x);
        expect(that % residual <= 1.0001 * c.tolerance);
        expect(approx(statistics.residual_norm, residual, 1e-12));
      }
    }
  };

  tag("fn:ansatz::linalg::Idr::solve") / "stops as soon as the tolerance is reached"_test = [](int s) {
    System system(200);
    system.set(system.b, std::vector(200, 1.0));
    Matrix a = transport(200);
    constexpr double tolerance = 1e-3;
    Idr solver({.s = s}, system.layout);
    system.connect(solver);
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    const int step = solver.last_statistics().step;
    expect(that % step < 170);

    Idr shorter({.s = s, .max_iterations = step - 1}, system.layout);
    system.connect(shorter);
    system.x.zero();
    expect_error(shorter.solve(a, system.b, system.x, tolerance), LinearSolveError::max_iterations);
    expect(that % shorter.last_statistics().step == step - 1);
    expect(approx(shorter.last_statistics().residual_norm, a.residual(system.b, system.x), 1e-12));

    Idr enough({.s = s, .max_iterations = step}, system.layout);
    system.connect(enough);
    system.x.zero();
    expect(bool(enough.solve(a, system.b, system.x, tolerance)));
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "a limit that comes too early is not stagnation"_test = [](int s) {
    System system(50);
    Idr solver({.s = s, .max_iterations = 3}, system.layout);
    system.connect(solver);
    system.set(system.b, waves(50));
    const double before = shift(50).residual(system.b, system.x);
    Matrix a = shift(50);
    expect_error(solver.solve(a, system.b, system.x, 1e-10), LinearSolveError::max_iterations);
    expect(that % solver.last_statistics().step == 3);
    expect(that % a.applications == 5);
    expect(approx(a.residual(system.b, system.x), before, 1e-12)) << "x is still the guess";
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "a solution that is given needs no step"_test = [] {
    System system(3);
    Idr solver({}, system.layout);
    system.connect(solver);
    Matrix a = diagonal({1, 2, 4});
    expect(bool(solver.solve(a, system.b, system.x, 0))) << "b and x are 0";
    system.set(system.b, {1, 2, 4});
    system.set(system.x, {1, 1, 1});
    expect(bool(solver.solve(a, system.b, system.x, 0)));
    expect(that % solver.last_statistics().step == 0);
    expect(that % system.solution() == std::vector{1.0, 1.0, 1.0});
  };

  tag("fn:ansatz::linalg::IdrSettings::start_from_zero") / "ignores what x holds"_test = [] {
    System system(200);
    Idr solver({.start_from_zero = true}, system.layout);
    system.connect(solver);
    system.set(system.b, std::vector(200, 1.0));
    system.set(system.x, std::vector(200, nan));
    Matrix a = transport(200);
    constexpr double tolerance = 1e-6;
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    expect(that % a.residual(system.b, system.x) <= tolerance);
    expect(that % a.applications == solver.last_statistics().step + 1) << "one less than usual";
  };

  tag("fn:ansatz::linalg::Idr::add_monitor") / "monitors see every step"_test = [](int s) {
    System system(200);
    Idr solver({.s = s}, system.layout);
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
    system.set(system.b, std::vector(200, 1.0));
    Matrix a = transport(200);
    expect(bool(solver.solve(a, system.b, system.x, 1e-10)));
    const auto& statistics = solver.last_statistics();
    expect(that % steps.size() == static_cast<std::size_t>(statistics.step) + 1) << fatal;
    for (std::size_t i = 0; i < steps.size(); ++i) { expect(that % steps[i] == static_cast<int>(i)); }
    expect(that % calls == statistics.step / 10 + 1);
    expect(approx(residuals.front(), std::sqrt(200.0), 1e-13)) << "the first one is that of the guess";
    expect(approx(residuals.back(), statistics.residual_norm, 1e-12)) << "it was right";
  } | all_s;

  tag("fn:ansatz::linalg::Idr") / "wrong use is a fatal error"_test = [] {
    System system(2);
    expect(throws<core::FatalError>([&] { Idr({.max_iterations = 0}, system.layout); }));
    expect(throws<core::FatalError>([&] { Idr({.s = 0}, system.layout); }));
    expect(throws<core::FatalError>([&] { Idr({.s = -1}, system.layout); }));
    Idr solver({}, system.layout);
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

  tag("fn:ansatz::linalg::Idr::solve") / "gives the same solution as GMRES"_test = [](int s) {
    constexpr double tolerance = 1e-11;
    for (const Matrix& matrix : {transport(50), diffusion(50, 0.1), diffusion(50, -0.5), shift(50), wind(7)}) {
      const std::size_t n = matrix.rows.size();
      System system(n);
      Idr solver({.s = s}, system.layout);
      linalg::Gmres gmres({.restart = 60}, system.layout);
      system.connect(solver);
      system.connect(gmres);
      system.set(system.b, waves(n));
      Matrix a = matrix;
      expect(bool(solver.solve(a, system.b, system.x, tolerance)));
      expect(that % a.residual(system.b, system.x) <= 1.0001 * tolerance);
      const std::vector<double> x = system.solution();
      system.x.zero();
      expect(bool(gmres.solve(a, system.b, system.x, tolerance)));
      const std::vector<double> expected = system.solution();
      for (std::size_t i = 0; i < n; ++i) { expect(approx(x[i], expected[i], 1e-9)) << "i=" << i; }
    }
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "s can be larger than the system"_test = [](int s) {
    for (const std::size_t n : {1U, 2U, 3U, 5U}) {
      System system(n);
      Idr solver({.s = s}, system.layout);
      system.connect(solver);
      system.set(system.b, std::vector(n, 1.0));
      Matrix a = transport(n);
      expect(bool(solver.solve(a, system.b, system.x, 1e-13)));
      expect(that % a.residual(system.b, system.x) <= 1.01e-13);
      expect(that % solver.last_statistics().step <= static_cast<int>(n) + 1) << "n=" << n;

      // Below the rounding errors. It ends soon, and keeps the solution.
      system.x.zero();
      const auto result = solver.solve(a, system.b, system.x, 0);
      expect(result or result.error().error_code != LinearSolveError::max_iterations);
      expect(that % a.residual(system.b, system.x) < 1e-14);
      expect(that % solver.last_statistics().step < 100);
    }
  } | std::array{5, 8, 20};

  tag("fn:ansatz::linalg::Idr::solve") / "a guess that is far away takes another start"_test = [](int s) {
    // The rounding errors of the first residual are larger than the tolerance.
    System system(20);
    Idr solver({.s = s}, system.layout);
    system.connect(solver);
    system.set(system.b, std::vector(20, 1.0));
    system.set(system.x, waves(20));
    system.x *= 1e12;
    Matrix a = transport(20);
    constexpr double tolerance = 1e-9;
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    expect(that % solver.last_statistics().restarts > 0);
    expect(that % a.residual(system.b, system.x) <= tolerance);
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "a tolerance below rounding is stagnation"_test = [](int s) {
    System system(50);
    Idr solver({.s = s, .max_iterations = 100000}, system.layout);
    system.connect(solver);
    Matrix a = transport(50);
    system.set(system.b, std::vector(50, 1.0));
    for (const double tolerance : {0.0, 1e-17}) {
      system.x.zero();
      expect_error(solver.solve(a, system.b, system.x, tolerance), LinearSolveError::stagnation);
      expect(that % a.residual(system.b, system.x) < 1e-13) << "the solution is still good";
      expect(that % solver.last_statistics().step < 1000) << "it does not use all iterations";
    }
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "a singular matrix"_test = [](int s) {
    System system(3);
    Idr solver({.s = s, .max_iterations = 100000}, system.layout);
    system.connect(solver);
    constexpr double tolerance = 1e-12;
    Matrix a = diagonal({1, 2, 0});
    system.set(system.b, {1, 2, 0});
    expect(bool(solver.solve(a, system.b, system.x, tolerance))) << "this b has a solution";
    expect(approx(system.x.values()[1], 1.0, tolerance));

    system.set(system.b, {1, 2, 3});
    system.x.zero();
    expect_error(solver.solve(a, system.b, system.x, tolerance), LinearSolveError::breakdown);
    expect(that % solver.last_statistics().step < 1000);
    expect(that % solver.last_statistics().residual_norm >= 3 - 1e-14) << "there is no better one";
    expect(approx(solver.last_statistics().residual_norm, a.residual(system.b, system.x), 1e-13));

    system.x.zero();
    Matrix nothing = diagonal({0, 0, 0});
    const auto result = solver.solve(nothing, system.b, system.x, tolerance);
    expect_error(result, LinearSolveError::breakdown);
    expect(result.error().message.contains("singular")) << result.error().message;
    expect(that % nothing.applications == 3) << "it stops at once";
    expect(that % system.solution() == std::vector{0.0, 0.0, 0.0});
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "a singular matrix is found if only rounding errors are left"_test =
      [] {
    constexpr std::size_t n = 6;
    for (std::size_t k = 0; k < 14; ++k) {
      Matrix a{std::vector(n, std::vector<double>(n))};
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          const auto place = static_cast<double>((i * n) + j + k);
          a.rows[i][j] = std::sin(place * place);
        }
        a.rows[i][n - 1] = a.rows[i][0];
      }
      System system(n);
      Idr solver({.s = 8, .max_iterations = 100000}, system.layout);
      system.connect(solver);
      system.set(system.b, std::vector(n, 1.0));
      const auto result = solver.solve(a, system.b, system.x, 1e-10);
      expect(not result) << "k=" << k << fatal;
      expect(that % result.error().error_code == LinearSolveError::breakdown) << "k=" << k;
    }
  };

  tag("fn:ansatz::linalg::Idr::solve") / "a small product by chance is no singular matrix"_test = [](int s) {
    System<float> system(36);
    Idr<linalg::Vector<float>> solver({.s = s}, system.layout);
    system.connect(solver);
    Matrix a = wind(6);
    // Found among 8000: a product of these is about 20 times its rounding errors.
    for (const std::uint64_t seed : {1263U, 5414U}) {
      system.b.set_random(seed);
      system.x.zero();
      expect(bool(solver.solve(a, system.b, system.x, 1e-3))) << "seed=" << seed;
    }
  } | std::array{4, 8};

  tag("fn:ansatz::linalg::Idr::solve") / "a system without a solution does not take all iterations"_test =
      [](int s) {
    // Diffusion without a flow through the ends, which a constant does not change.
    Matrix a = diffusion(50);
    a.rows[0][0] = 1;
    a.rows[49][49] = 1;
    System system(50);
    Idr solver({.s = s, .max_iterations = 100000}, system.layout);
    system.connect(solver);
    std::vector<double> numbers = waves(50);
    system.set(system.b, numbers);
    const auto result = solver.solve(a, system.b, system.x, 1e-10);
    expect_error(result, LinearSolveError::breakdown);
    expect(result.error().message.contains("singular")) << result.error().message;
    expect(that % solver.last_statistics().step < 10000);

    double mean = 0;
    for (const double value : numbers) { mean += value / 50; }
    for (double& value : numbers) { value -= mean; }
    system.set(system.b, numbers);
    system.x.zero();
    expect(bool(solver.solve(a, system.b, system.x, 1e-10))) << "now there is a solution";
    expect(that % a.residual(system.b, system.x) <= 1.0001e-10);
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "a skew-symmetric matrix"_test = [](int s) {
    const auto rotation = [](std::size_t n) {
      Matrix a = diffusion(n, -2);
      for (std::size_t i = 1; i < n; ++i) { a.rows[i - 1][i] = 1; }
      return a;
    };
    // In the first step of s = 1, the best length would be 0.
    for (const std::size_t n : {2U, 4U, 20U}) {
      System system(n);
      Idr solver({.s = s}, system.layout);
      system.connect(solver);
      system.set(system.b, std::vector(n, 1.0));
      Matrix a = rotation(n);
      expect(bool(solver.solve(a, system.b, system.x, 1e-9))) << "n=" << n;
      expect(that % a.residual(system.b, system.x) <= 1.0001e-9);
      expect(that % solver.last_statistics().step < 150);
    }
    // The residual of a large one grows without a limit.
    System system(200);
    Idr solver({.s = s, .max_iterations = 100000}, system.layout);
    system.connect(solver);
    system.set(system.b, waves(200));
    Matrix a = rotation(200);
    const auto result = solver.solve(a, system.b, system.x, 1e-9);
    if (s == 8) {
      expect(bool(result)) << "a large s gets there after many more steps than a GMRES";
    } else {
      expect_error(result, LinearSolveError::breakdown);
      expect(result.error().message.contains("skew")) << result.error().message;
    }
    expect(that % solver.last_statistics().step < 5000);
    expect(that % solver.last_statistics().residual_norm <= solver.last_statistics().initial_residual_norm);
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "a condition number of 1e10"_test = [](int s) {
    System system(20);
    Idr solver({.s = s, .max_iterations = 5000}, system.layout);
    system.connect(solver);
    std::vector<double> eigenvalues(20);
    for (std::size_t i = 0; i < 20; ++i) { eigenvalues[i] = std::pow(10, -10 * static_cast<double>(i) / 19); }
    Matrix a = diagonal(eigenvalues);
    system.set(system.b, std::vector(20, 1.0));
    expect(bool(solver.solve(a, system.b, system.x, 1e-6)));
    expect(approx(1e-10 * system.x.values()[19], 1.0, 1e-6));
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "never claims a wrong solution"_test = [](int s) {
    constexpr std::size_t n = 6;
    constexpr double tolerance = 1e-8;
    System system(n);
    Idr solver({.s = s, .max_iterations = 3000}, system.layout);
    system.connect(solver);
    for (int seed = 1; seed <= 200; ++seed) {
      Matrix a = diagonal(std::vector(n, 0.0));
      double number = seed;
      for (auto& row : a.rows) {
        for (double& entry : row) { entry = std::sin(number *= 1.7); }
      }
      const bool is_singular = seed % 2 == 0;
      if (is_singular) {
        for (auto& row : a.rows) { row[4] = row[1] - row[2]; }
      }
      for (double& value : system.b.values()) { value = std::sin(number *= 1.7); }
      system.x.zero();
      const auto result = solver.solve(a, system.b, system.x, tolerance);
      const double residual = a.residual(system.b, system.x);
      expect(static_cast<bool>(result) != is_singular) << "seed=" << seed;
      if (result) { expect(that % residual <= 1.0001 * tolerance) << "seed=" << seed; }
      const auto& statistics = solver.last_statistics();
      // If the matrix is singular, x can have a large part that the matrix maps to 0.
      const double rounding = 1e-14 * (1 + system.x.max_norm());
      expect(approx(statistics.residual_norm, residual, rounding)) << "seed=" << seed << rounding;
      expect(that % statistics.residual_norm <= statistics.initial_residual_norm);
      expect(that % statistics.operator_applications == a.applications);
    }
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "a failure of the operator ends the solve"_test = [](int s) {
    System system(30);
    Idr solver({.s = s}, system.layout);
    system.connect(solver);
    system.set(system.b, waves(30));
    Matrix a = transport(30);
    expect(bool(solver.solve(a, system.b, system.x, 1e-3)));
    expect(that % a.applications == solver.last_statistics().step + 2) << "none is in vain" << fatal;
    // The first residual, the steps, and the residual at the end.
    for (int failing = 1; failing <= a.applications; ++failing) {
      system.x.zero();
      FailsAt b{.matrix = transport(30), .failing = failing};
      const auto result = solver.solve(b, system.b, system.x, 1e-3);
      expect_error(result, LinearSolveError::evaluation_failed);
      expect(result.error().message.contains("no density")) << result.error().message;
      expect(that % b.matrix.applications == failing) << "nothing is applied afterwards";
      expect(that % system.solution() == std::vector<double>(30)) << "failing=" << failing;
      expect(that % solver.last_statistics().residual_norm ==
             solver.last_statistics().initial_residual_norm) << "that of x";
      expect(that % solver.last_statistics().step == std::max(0, failing - 2));
    }
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "NaN and infinity are a breakdown"_test = [](int s) {
    System system(8);
    Idr solver({.s = s}, system.layout);
    system.connect(solver);
    for (const double wrong : {nan, std::numeric_limits<double>::infinity()}) {
      system.set(system.b, std::vector(8, 1.0));
      system.x.zero();
      Matrix a = transport(8);
      a.rows[0][2] = wrong;
      const auto result = solver.solve(a, system.b, system.x, 1e-10);
      expect_error(result, LinearSolveError::breakdown);
      expect(result.error().message.contains("not finite")) << result.error().message;
      a = transport(8);
      system.x.zero();
      system.b.values()[5] = wrong;
      expect_error(solver.solve(a, system.b, system.x, 1e-10), LinearSolveError::breakdown);
      expect(that % a.applications == 1);
    }
    system.set(system.b, std::vector(8, 1.0));
    for (int failing = 2; failing <= 8; ++failing) {
      system.x.zero();
      FailsAt a{.matrix = transport(8), .failing = failing, .is_reported = false};
      const auto result = solver.solve(a, system.b, system.x, 1e-10);
      expect_error(result, LinearSolveError::breakdown);
      expect(result.error().message.contains("not finite")) << result.error().message;
      expect(that % a.matrix.applications == failing) << "it stops at once";
      expect(that % system.solution() == std::vector<double>(8));
    }
  } | all_s;

  tag("fn:ansatz::linalg::IdrSettings::seed") / "the same seed gives the same result each time"_test = [] {
    System system(200);
    system.set(system.b, std::vector(200, 1.0));
    Matrix a = transport(200);
    Idr solver({}, system.layout);
    Idr same({}, system.layout);
    Idr other({.seed = 1}, system.layout);
    system.connect(solver);
    system.connect(same);
    system.connect(other);
    const auto solve = [&](auto& with) {
      system.x.zero();
      expect(bool(with.solve(a, system.b, system.x, 1e-8)));
      return system.solution();
    };
    const std::vector<double> first = solve(solver);
    expect(solve(other) != first);
    expect(solve(solver) == first) << "whatever was solved before";
    expect(solve(same) == first);
  };

  tag("fn:ansatz::linalg::Idr::solve") / "works after a change of the size"_test = [] {
    System system(4);
    Idr solver({}, system.layout);
    system.connect(solver);
    for (const int n : {4, 60, 9}) {
      system.resize(n);
      Matrix a = transport(static_cast<std::size_t>(n));
      expect(bool(solver.solve(a, system.b, system.x, 1e-10))) << "n=" << n;
      expect(that % a.residual(system.b, system.x) <= 1.0001e-10);
    }
  };

  tag("fn:ansatz::linalg::Idr::solve") / "a preconditioner saves steps"_test = [] {
    // The diagonal has entries between 3.1 and 63.1. Counted with the program in Python.
    constexpr std::size_t n = 100;
    constexpr std::array without{20, 21, 17, 16};
    constexpr std::array with{10, 10, 9, 9};  // GMRES: 8
    Matrix a = transport(n);
    std::vector<double> inverse(n);
    for (std::size_t i = 0; i < n; ++i) {
      a.rows[i][i] += 1 + 10 * static_cast<double>(i % 7);
      inverse[i] = 1 / a.rows[i][i];
    }
    System system(n);
    system.set(system.b, std::vector(n, 1.0));
    constexpr double tolerance = 1e-8;
    for (std::size_t j = 0; j != all_s.size(); ++j) {
      Idr solver({.s = all_s.at(j)}, system.layout);
      system.connect(solver);
      system.x.zero();
      expect(bool(solver.solve(a, system.b, system.x, tolerance)));
      expect(approx(solver.last_statistics().step, without.at(j), 1)) << "s=" << all_s.at(j);
      expect(that % solver.last_statistics().preconditioner_applications == 0);

      Matrix p = diagonal(inverse);
      system.x.zero();
      expect(bool(solver.solve(a, p, system.b, system.x, tolerance)));
      const auto& statistics = solver.last_statistics();
      expect(approx(statistics.step, with.at(j), 1)) << "s=" << all_s.at(j);
      expect(that % a.residual(system.b, system.x) <= 1.0001 * tolerance);
      expect(approx(statistics.initial_residual_norm, 10.0, 1e-13)) << "that of the system";
      expect(that % p.applications == statistics.step) << "one for each";
      expect(that % statistics.preconditioner_applications == p.applications);
    }
  };

  tag("fn:ansatz::linalg::Idr::solve") / "the exact inverse as preconditioner takes one step"_test = [](int s) {
    System system(3);
    Idr solver({.s = s}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 10, 100});
    Matrix a = diagonal({1, 2, 4});
    Matrix p = diagonal({1, 0.5, 0.25});
    expect(bool(solver.solve(a, p, system.b, system.x, 1e-12)));
    expect(that % solver.last_statistics().step == 1);
    expect(approx(system.x.values()[2], 25.0, 1e-13));
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "an inner solve as preconditioner"_test = [](int s) {
    System system(200);
    Matrix a = transport(200);
    system.set(system.b, waves(200));
    Idr outer({.s = s}, system.layout);
    Idr inner({.start_from_zero = true, .seed = 1}, system.layout);
    linalg::Gmres gmres({.start_from_zero = true}, system.layout);
    system.connect(outer);
    system.connect(inner);
    system.connect(gmres);
    constexpr double tolerance = 1e-9;
    const auto check = [&](auto& solver) {
      linalg::InnerSolve p({.relative_tolerance = 0.01}, solver, a);
      system.x.zero();
      expect(bool(outer.solve(a, p, system.b, system.x, tolerance)));
      expect(that % a.residual(system.b, system.x) <= 1.0001 * tolerance);
      expect(that % outer.last_statistics().step < 12) << "each step should win about two digits";
      expect(that % outer.last_statistics().restarts == 0);
    };
    check(inner);
    check(gmres);
    // The other way round.
    linalg::InnerSolve p({.relative_tolerance = 0.01}, inner, a);
    linalg::Gmres outer_gmres({}, system.layout);
    system.connect(outer_gmres);
    system.x.zero();
    expect(bool(outer_gmres.solve(a, p, system.b, system.x, tolerance)));
    expect(that % outer_gmres.last_statistics().step < 12);
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "starts again after a step that leads nowhere"_test = [](int s) {
    // Gives 0 in its third application.
    struct ZeroOnce {
      int applications = 0;
      Evaluation apply(const linalg::Vector<double>& x, linalg::Vector<double>& y) {
        y = (++applications == 3 ? 0.0 : 0.5) * x;
        return core::ok();
      }
    };
    System system(50);
    Idr solver({.s = s}, system.layout);
    system.connect(solver);
    system.set(system.b, waves(50));
    Matrix a = transport(50);
    expect(bool(solver.solve(a, ZeroOnce{}, system.b, system.x, 1e-10))) << fatal;
    expect(that % solver.last_statistics().restarts == 1);
    expect(that % a.residual(system.b, system.x) <= 1.0001e-10);
  } | std::array{2, 4, 8};

  tag("fn:ansatz::linalg::Idr::solve") / "a failure of the preconditioner ends the solve"_test = [](int s) {
    System system(30);
    Idr solver({.s = s}, system.layout);
    system.connect(solver);
    system.set(system.b, waves(30));
    const Matrix half = diagonal(std::vector(30, 0.5));
    Matrix p = half;
    Matrix a = transport(30);
    expect(bool(solver.solve(a, p, system.b, system.x, 1e-3)));
    expect(that % p.applications == solver.last_statistics().step) << fatal;
    for (int failing = 1; failing <= p.applications; ++failing) {
      for (const bool is_reported : {true, false}) {
        system.x.zero();
        FailsAt q{.matrix = half, .failing = failing, .is_reported = is_reported};
        const auto result = solver.solve(a, q, system.b, system.x, 1e-3);
        expect_error(result, is_reported ? LinearSolveError::evaluation_failed : LinearSolveError::breakdown);
        expect(result.error().message.contains(is_reported ? "no density" : "not finite"));
        expect(that % q.matrix.applications == failing) << "it stops at once";
        expect(that % solver.last_statistics().step == failing - 1);
        expect(that % system.solution() == std::vector<double>(30)) << "failing=" << failing;
      }
    }
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "a scale does the same as a change of the units"_test = [](int s) {
    constexpr std::size_t n = 50;
    constexpr double tolerance = 1e-6;
    System system(n);
    Idr solver({.s = s}, system.layout);
    system.connect(solver);
    std::vector<double> estimates;
    solver.add_monitor([&](const linalg::LinearSolveStatistics& statistics) {
      estimates.push_back(statistics.residual_norm);
    });
    // The unknowns and equations of `a` have other units. Powers of 2 cause no rounding errors.
    Matrix same_units = transport(n);
    Matrix a = same_units;
    std::vector<double> scale(n);
    for (std::size_t i = 0; i < n; ++i) { scale[i] = std::pow(2, static_cast<double>(i % 5) * 4); }
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) { a.rows[i][j] *= scale[j] / scale[i]; }
    }
    system.set(system.scale, scale);
    Matrix p = diagonal(std::vector(n, 0.5));

    for (const bool has_preconditioner : {true, false}) {
      const auto solve = [&](Matrix& matrix, const linalg::Vector<double>* with) {
        estimates.clear();
        system.x.zero();
        expect(bool(has_preconditioner ? solver.solve(matrix, p, system.b, system.x, tolerance, with)
                                       : solver.solve(matrix, system.b, system.x, tolerance, with)));
        expect(that % solver.last_statistics().restarts == 0);
      };
      system.set(system.b, std::vector(n, 1.0));
      solve(same_units, nullptr);
      const std::vector<double> expected = system.solution();
      const std::vector<double> expected_estimates = estimates;

      for (std::size_t i = 0; i < n; ++i) { system.b.values()[i] = 1 / scale[i]; }
      solve(a, &system.scale);
      expect(estimates == expected_estimates);
      for (std::size_t i = 0; i < n; ++i) { expect(that % (scale[i] * system.x.values()[i]) == expected[i]); }
      expect(that % a.residual(system.b, system.x, scale) <= 1.0001 * tolerance);
      expect(approx(estimates.back(), solver.last_statistics().residual_norm, 1e-10));
    }

    Idr from_zero({.s = s, .start_from_zero = true}, system.layout);
    system.connect(from_zero);
    system.set(system.b, std::vector(n, 1e-3));
    system.set(system.x, std::vector(n, nan));
    // Without the scale, 0 would be within this tolerance.
    expect(bool(from_zero.solve(a, system.b, system.x, 1, &system.scale)));
    expect(that % a.residual(system.b, system.x, scale) <= 1.0001);
    expect(that % from_zero.last_statistics().step > 0);
  } | all_s;

  tag("fn:ansatz::linalg::Idr") / "vectors of float"_test = [](int s) {
    System<float> system(50);
    Idr<linalg::Vector<float>> solver({.s = s, .max_iterations = 100000}, system.layout);
    system.connect(solver);
    system.set(system.b, std::vector(50, 1.0));
    Matrix a = transport(50);
    expect(bool(solver.solve(a, system.b, system.x, 1e-4)));
    expect(that % a.residual(system.b, system.x) <= 1.1e-4);
    expect_error(solver.solve(a, system.b, system.x, 1e-12), LinearSolveError::stagnation);
    expect(that % solver.last_statistics().step < 1000);

    // Without a solution, as a constant does not change the flow.
    a = diffusion(50);
    a.rows[0][0] = 1;
    a.rows[49][49] = 1;
    system.x.zero();
    expect_error(solver.solve(a, system.b, system.x, 1e-4), LinearSolveError::breakdown);
    expect(that % solver.last_statistics().step < 2000);
  } | all_s;

  tag("fn:ansatz::linalg::Idr") / "works with what the concept promises"_test = [](int s) {
    const archetype::Layout layout(4);
    auto b = layout.create_vector<double>(core::Lifetime::persistent);
    auto x = layout.create_vector<double>(core::Lifetime::persistent);
    b.numbers = {1, 4, 12, 32};
    Idr solver({.s = s}, layout);
    solver.create_storage(layout);
    constexpr double tolerance = 1e-11;
    expect(bool(solver.solve(Stretch{{1, 2, 4, 8}}, b, x, tolerance)));
    expect(approx(x.numbers[3], 4.0, tolerance));
    x.zero();
    expect(bool(solver.solve(Stretch{{1, 2, 4, 8}}, Stretch{{1, 1, 0.5, 0.5}}, b, x, tolerance, &b)));
    expect(approx(x.numbers[2], 3.0, tolerance));
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "allocates nothing"_test = [](int s) {
    System system(50);
    Idr solver({.s = s}, system.layout);
    system.connect(solver);
    system.set(system.b, std::vector(50, 1.0));
    Matrix a = transport(50);
    Matrix p = diagonal(std::vector(50, 0.5));
    expect(that % count_allocations([&] {
      expect(bool(solver.solve(a, p, system.b, system.x, 1e-10)));
    }) == 0);
  } | all_s;

  tag("fn:ansatz::linalg::Idr::create_storage") / "takes 3 s + 4 vectors"_test = [](int s) {
    const core::Context context;
    core::MemoryRegistry registry(context);
    constexpr std::size_t n = 512;
    const linalg::Layout layout(registry.create_layout({.owned = n}, {.headroom = 0}));
    Idr solver({.s = s}, layout);
    registry.connect(solver);
    expect(that % registry.allocate().bytes() ==
           (3 * static_cast<std::size_t>(s) + 4) * n * sizeof(double));
  } | all_s;
};
}  // namespace
