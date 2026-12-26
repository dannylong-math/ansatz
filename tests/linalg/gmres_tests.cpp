#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/gmres.hpp>

#include "../allocation_counter.hpp"
#include "../vector_archetypes.hpp"
#include "krylov_problems.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <source_location>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using linalg::GmresSettings;
using linalg::LinearSolveError;
using linalg::Orthogonalization;
using Vector = linalg::Vector<double>;

// Tests with this parameter hold for both.
constexpr std::array methods{Orthogonalization::repeated, Orthogonalization::delayed};
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

// Leaves NaN in the output of the n-th application, and reports a failure or forgets to.
struct FailsAt {
  Matrix matrix;
  int failing;
  bool is_reported = true;

  Evaluation apply(const Vector& x, Vector& y) {
    auto result = matrix.apply(x, y);
    if (matrix.applications != failing) { return result; }
    std::ranges::fill(y.owned_values(), nan);
    if (!is_reported) { return result; }
    return result.and_also(
        [] { return Evaluation(core::recoverable(core::EvaluationError::invalid_state, "no density")); });
  }
};

// Multiplies each entry by its own number.
struct Stretch {
  std::array<double, 4> factors;
  Evaluation apply(const archetype::DistributedVector& x, archetype::DistributedVector& y) {
    for (std::size_t i = 0; i < 4; ++i) { y.numbers[i] = factors[i] * x.numbers[i]; }
    return core::ok();
  }
};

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
      "needs one step for each different eigenvalue"_test =
      [](Orthogonalization orthogonalization) {
    System system(6);
    linalg::Gmres solver({.orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 4, 3, 6, 12});
    Matrix a = diagonal({1, 2, 4, 1, 2, 4});
    constexpr double tolerance = 1e-13;
    expect(bool(solver.solve(a, system.b, system.x, tolerance))) << fatal;
    expect(that % solver.last_statistics().step == 3);
    expect(that % solver.last_statistics().restarts == 0);
    expect(that % a.residual(system.b, system.x) <= tolerance);
    expect(approx(system.x.values()[5], 3.0, tolerance));
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "restarts until the true residual is small"_test =
      [](Orthogonalization orthogonalization) {
    System system(50);
    linalg::Gmres solver({.restart = 7, .orthogonalization = orthogonalization}, system.layout);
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
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "the basis stays orthogonal for a hard matrix"_test =
      [](Orthogonalization orthogonalization) {
    constexpr int n = 40;
    std::vector<double> eigenvalues(n);
    for (int i = 0; i < n; ++i) { eigenvalues[static_cast<std::size_t>(i)] = std::pow(10, -i / 5.0); }
    System system(n);
    linalg::Gmres solver({.restart = n, .orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    std::ranges::fill(system.b.values(), 1.0);
    Matrix a = diagonal(eigenvalues);
    constexpr double tolerance = 1e-6;
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    expect(that % solver.last_statistics().restarts == 0);
    expect(that % a.residual(system.b, system.x) <= tolerance);
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "stops as soon as the tolerance is reached"_test =
      [](Orthogonalization orthogonalization) {
    System system(50);
    std::ranges::fill(system.b.values(), 1.0);
    std::vector<double> eigenvalues(50);
    for (std::size_t i = 0; i < 50; ++i) { eigenvalues[i] = 1 + static_cast<double>(i) / 50; }
    Matrix a = diagonal(eigenvalues);
    constexpr double tolerance = 1e-3;
    linalg::Gmres solver({.restart = 30, .orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    const int step = solver.last_statistics().step;
    expect(that % step < 10);
    expect(that % solver.last_statistics().restarts == 0);

    linalg::Gmres shorter(
        {.restart = 30, .max_iterations = step - 1, .orthogonalization = orthogonalization}, system.layout);
    system.connect(shorter);
    system.x.zero();
    expect_error(shorter.solve(a, system.b, system.x, tolerance), LinearSolveError::max_iterations);
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "a solution that is given needs no step"_test =
      [](Orthogonalization orthogonalization) {
    System system(3);
    linalg::Gmres solver({.orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    Matrix a = diagonal({1, 2, 4});
    expect(bool(solver.solve(a, system.b, system.x, 0))) << "b and x are 0";
    expect(that % solver.last_statistics().step == 0);
    expect(that % system.solution() == std::vector{0.0, 0.0, 0.0});

    system.set(system.b, {1, 2, 4});
    system.set(system.x, {1, 1, 1});
    expect(bool(solver.solve(a, system.b, system.x, 0)));
    expect(that % solver.last_statistics().step == 0);
    expect(that % solver.last_statistics().residual_norm == 0.0);
    expect(that % system.solution() == std::vector{1.0, 1.0, 1.0});
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "a zero right-hand side brings x to 0"_test = [] {
    System system(3);
    linalg::Gmres solver({}, system.layout);
    system.connect(solver);
    system.set(system.x, {1, 2, 3});
    Matrix a = diagonal({1, 2, 4});
    constexpr double tolerance = 1e-12;
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    for (const double value : system.solution()) { expect(that % std::abs(value) <= tolerance); }
  };

  tag("fn:ansatz::linalg::Gmres::solve") / "a good guess saves steps"_test =
      [](Orthogonalization orthogonalization) {
    System system(20);
    linalg::Gmres solver({.orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    Matrix a = transport(20);
    std::ranges::fill(system.b.values(), 1.0);
    expect(bool(solver.solve(a, system.b, system.x, 1e-3)));
    const int first = solver.last_statistics().step;
    const double residual = solver.last_statistics().residual_norm;
    expect(bool(solver.solve(a, system.b, system.x, 1e-4)));
    expect(approx(solver.last_statistics().initial_residual_norm, residual, 1e-12));
    expect(that % solver.last_statistics().step < first);
  } | methods;

  tag("fn:ansatz::linalg::GmresSettings::start_from_zero") / "ignores what x holds"_test = [] {
    System system(3);
    linalg::Gmres solver({.start_from_zero = true}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 4});
    system.set(system.x, {nan, nan, nan});
    Matrix a = diagonal({1, 2, 4});
    constexpr double tolerance = 1e-13;
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    expect(that % a.applications == solver.last_statistics().step + 1) << "one less than usual";
    expect(approx(system.x.values()[1], 1.0, tolerance));
  };

  tag("fn:ansatz::linalg::Gmres::solve") / "stops if the residual does not get smaller"_test =
      [](Orthogonalization orthogonalization) {
    System system(5);
    system.set(system.b, {1, 0, 0, 0, 0});
    Matrix a = shift(5);
    linalg::Gmres solver({.restart = 4, .orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    expect_error(solver.solve(a, system.b, system.x, 0.5), LinearSolveError::stagnation);
    expect(that % solver.last_statistics().step == 4);
    expect(that % solver.last_statistics().residual_norm == 1.0);
    expect(that % system.solution() == std::vector<double>(5));

    linalg::Gmres larger({.restart = 5, .orthogonalization = orthogonalization}, system.layout);
    system.connect(larger);
    expect(bool(larger.solve(a, system.b, system.x, 1e-14)));
    expect(that % larger.last_statistics().step == 5);
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "a tolerance below rounding is stagnation"_test =
      [](Orthogonalization orthogonalization) {
    System system(20);
    linalg::Gmres solver({.orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    Matrix a = transport(20);
    std::ranges::fill(system.b.values(), 1.0);
    expect_error(solver.solve(a, system.b, system.x, 0), LinearSolveError::stagnation);
    expect(that % a.residual(system.b, system.x) < 1e-13) << "the solution is still good";
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "a cycle that is cut short is not stagnation"_test =
      [](Orthogonalization orthogonalization) {
    System system(5);
    system.set(system.b, {1, 0, 0, 0, 0});
    Matrix a = shift(5);
    linalg::Gmres solver(
        {.restart = 4, .max_iterations = 2, .orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    expect_error(solver.solve(a, system.b, system.x, 0.5), LinearSolveError::max_iterations);
    expect(that % solver.last_statistics().step == 2);

    linalg::Gmres whole(
        {.restart = 4, .max_iterations = 4, .orthogonalization = orthogonalization}, system.layout);
    system.connect(whole);
    expect_error(whole.solve(a, system.b, system.x, 0.5), LinearSolveError::stagnation);
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "0.1 percent less in a cycle is enough"_test =
      [](Orthogonalization orthogonalization) {
    System system(2);
    system.set(system.b, {1, 0});
    linalg::Gmres solver(
        {.restart = 1, .max_iterations = 10, .orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    // With one vector, each cycle multiplies the residual by the sine of the angle of a rotation.
    const auto rotation = [](double sine) {
      const double cosine = std::sqrt(1 - sine * sine);
      return Matrix{{{cosine, -sine}, {sine, cosine}}};
    };
    constexpr double tolerance = 1e-12;
    Matrix slow = rotation(0.998);
    expect_error(solver.solve(slow, system.b, system.x, 0.5), LinearSolveError::max_iterations);
    expect(approx(solver.last_statistics().residual_norm, std::pow(0.998, 10), tolerance));

    system.x.zero();
    Matrix too_slow = rotation(0.9995);
    expect_error(solver.solve(too_slow, system.b, system.x, 0.5), LinearSolveError::stagnation);
    expect(that % solver.last_statistics().step == 1);
    expect(approx(solver.last_statistics().residual_norm, 0.9995, tolerance)) << "x is still used";
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "a singular matrix"_test =
      [](Orthogonalization orthogonalization) {
    System system(3);
    linalg::Gmres solver({.orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    constexpr double tolerance = 1e-14;
    Matrix a = diagonal({1, 2, 0});
    system.set(system.b, {1, 2, 0});
    expect(bool(solver.solve(a, system.b, system.x, tolerance))) << "this b has a solution";

    system.set(system.b, {1, 2, 3});
    system.x.zero();
    expect_error(solver.solve(a, system.b, system.x, tolerance), LinearSolveError::breakdown);
    expect(approx(solver.last_statistics().residual_norm, 3.0, tolerance)) << "the best there is";
    expect(that % solver.last_statistics().restarts > 0) << "the first cycle made progress";
    expect(approx(a.residual(system.b, system.x), 3.0, tolerance));

    system.x.zero();
    Matrix nothing = diagonal({0, 0, 0});
    expect_error(solver.solve(nothing, system.b, system.x, tolerance), LinearSolveError::breakdown);
    expect(that % system.solution() == std::vector{0.0, 0.0, 0.0});
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "a failure of the operator ends the solve"_test =
      [](Orthogonalization orthogonalization) {
    System system(4);
    linalg::Gmres solver({.restart = 2, .orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 3, 4});
    // The first residual, two steps, the next residual and one more step.
    const std::vector<double> after_first_cycle = [&] {
      linalg::Gmres shorter(
          {.restart = 2, .max_iterations = 2, .orthogonalization = orthogonalization}, system.layout);
      system.connect(shorter);
      Matrix a = transport(4);
      shorter.solve(a, system.b, system.x, 1e-10).ignore();
      return system.solution();
    }();
    for (int failing = 1; failing <= 5; ++failing) {
      system.x.zero();
      FailsAt a{.matrix = transport(4), .failing = failing};
      const auto result = solver.solve(a, system.b, system.x, 1e-10);
      expect_error(result, LinearSolveError::evaluation_failed);
      expect(result.error().message.contains("no density")) << result.error().message;
      expect(that % a.matrix.applications == failing) << "nothing is applied afterwards";
      expect(that % system.solution() == (failing < 5 ? std::vector<double>(4) : after_first_cycle))
          << "x is the last good one, failing=" << failing;
    }
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "NaN and infinity are a breakdown"_test =
      [](Orthogonalization orthogonalization) {
    System system(3);
    linalg::Gmres solver({.orthogonalization = orthogonalization}, system.layout);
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
    FailsAt second{.matrix = diagonal({1, 2, 4}), .failing = 2, .is_reported = false};
    expect_error(solver.solve(second, system.b, system.x, 1e-10), LinearSolveError::breakdown);
    expect(that % second.matrix.applications == 2) << "it stops at once";
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "a preconditioner acts from the right"_test =
      [](Orthogonalization orthogonalization) {
    System system(4);
    linalg::Gmres solver({.orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 3, 4});
    Matrix a = diagonal({1, 10, 100, 1000});
    Matrix inverse = diagonal({1, 0.1, 0.01, 0.001});
    constexpr double tolerance = 1e-13;
    expect(bool(solver.solve(a, inverse, system.b, system.x, tolerance)));
    expect(that % solver.last_statistics().step == 1);
    expect(that % solver.last_statistics().preconditioner_applications == inverse.applications);
    expect(approx(system.x.values()[3], 0.004, tolerance));

    // Half of the inverse changes nothing, but would change the residual from the left.
    Matrix halves = diagonal({0.5, 0.05, 0.005, 0.0005});
    system.x.zero();
    expect(bool(solver.solve(a, halves, system.b, system.x, tolerance)));
    expect(approx(solver.last_statistics().initial_residual_norm, std::sqrt(30.0), tolerance));
    expect(that % a.residual(system.b, system.x) <= tolerance);
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "a failure of the preconditioner ends the solve"_test = [] {
    System system(4);
    linalg::Gmres solver({.max_iterations = 2, .flexible = false}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 3, 4});
    for (const int failing : {1, 2, 3}) {
      Matrix a = transport(4);
      FailsAt p{.matrix = diagonal({1, 2, 1, 2}), .failing = failing};
      expect_error(solver.solve(a, p, system.b, system.x, 1e-10), LinearSolveError::evaluation_failed);
      expect(that % system.solution() == std::vector<double>(4)) << "failing=" << failing;
    }
  };

  tag("fn:ansatz::linalg::Gmres::solve") / "minimizes the scaled residual"_test =
      [](Orthogonalization orthogonalization) {
    System system(2);
    linalg::Gmres solver(
        {.max_iterations = 1, .orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 1});
    system.set(system.scale, {1, 10});
    Matrix a = diagonal({1, 2});
    expect_error(solver.solve(a, system.b, system.x, 0.1, &system.scale), LinearSolveError::max_iterations);
    // The smallest |(1, 10) - c (1, 20)| is at c = 201/401.
    constexpr double tolerance = 1e-13;
    expect(approx(system.x.values()[0], 201.0 / 401, tolerance));
    expect(approx(system.x.values()[1], 201.0 / 401, tolerance));
    expect(approx(solver.last_statistics().initial_residual_norm, std::sqrt(101.0), tolerance));
    expect(approx(solver.last_statistics().residual_norm, std::sqrt(101 - 201.0 * 201 / 401), tolerance));

    linalg::Gmres from_zero(
        {.max_iterations = 1, .start_from_zero = true, .orthogonalization = orthogonalization},
        system.layout);
    system.connect(from_zero);
    const std::vector<double> solution = system.solution();
    from_zero.solve(a, system.b, system.x, 0.1, &system.scale).ignore();
    expect(that % system.solution() == solution);
    expect(that % from_zero.last_statistics().residual_norm == solver.last_statistics().residual_norm);
    expect(approx(from_zero.last_statistics().initial_residual_norm, std::sqrt(101.0), tolerance));
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "the units of the unknowns do not matter"_test =
      [](bool flexible) {
        constexpr std::size_t n = 12;
        System plain(n);
        System scaled(n);
        linalg::Gmres solver({.restart = 5, .flexible = flexible}, plain.layout);
        linalg::Gmres scaled_solver({.restart = 5, .flexible = flexible}, scaled.layout);
        plain.connect(solver);
        scaled.connect(scaled_solver);
        // Every second unknown, with its equation, in another unit. Powers of 2 are exact.
        Matrix a = transport(n);
        Matrix b = a;
        Matrix p = diagonal(std::vector(n, 0.5));
        const auto unit = [](std::size_t i) { return i % 2 == 0 ? 1.0 : 1024.0; };
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) { b.rows[i][j] *= unit(i) / unit(j); }
          plain.b.values()[i] = 1;
          scaled.b.values()[i] = unit(i);
          scaled.scale.values()[i] = 1 / unit(i);
        }
        expect(bool(solver.solve(a, p, plain.b, plain.x, 1e-8)));
        expect(bool(scaled_solver.solve(b, p, scaled.b, scaled.x, 1e-8, &scaled.scale)));
        for (std::size_t i = 0; i < n; ++i) { scaled.x.values()[i] /= unit(i); }
        expect(that % scaled.solution() == plain.solution());
        expect(that % scaled_solver.last_statistics().step == solver.last_statistics().step);
        expect(that % scaled_solver.last_statistics().residual_norm ==
               solver.last_statistics().residual_norm);
      } | std::vector{false, true};

  tag("fn:ansatz::linalg::Gmres::solve") / "the scaled residual is the true one"_test =
      [](Orthogonalization orthogonalization) {
    System system(50);
    linalg::Gmres solver({.restart = 7, .orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    std::vector<double> scale(50);
    for (std::size_t i = 0; i < 50; ++i) { scale[i] = 1 + static_cast<double>(i % 5); }
    system.set(system.scale, scale);
    std::ranges::fill(system.b.values(), 1.0);
    Matrix a = transport(50);
    expect(bool(solver.solve(a, system.b, system.x, 1e-8, &system.scale)));
    const double residual = a.residual(system.b, system.x, scale);
    expect(that % residual <= 1.0001e-8);
    expect(approx(solver.last_statistics().residual_norm, residual, 1e-13));
  } | methods;

  tag("fn:ansatz::linalg::GmresSettings::flexible") / "allows a preconditioner that changes"_test =
      [](Orthogonalization orthogonalization) {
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
    linalg::Gmres solver({.orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    Alternating p{diagonal(inverses)};
    expect(bool(solver.solve(a, p, system.b, system.x, tolerance))) << "flexible is the default";
    expect(that % a.residual(system.b, system.x) <= tolerance);
    expect(that % solver.last_statistics().restarts == 0) << "what it expected was true";
    expect(that % p.matrix.applications == solver.last_statistics().step);

    linalg::Gmres plain({.flexible = false, .orthogonalization = orthogonalization}, system.layout);
    system.connect(plain);
    system.x.zero();
    p.matrix.applications = 0;
    const auto result = plain.solve(a, p, system.b, system.x, tolerance);
    expect(not result or plain.last_statistics().restarts > 0) << "the other form needs the same one";
    expect(approx(plain.last_statistics().residual_norm, a.residual(system.b, system.x), 1e-12))
        << "it does not claim more than it has";
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "x never gets worse"_test = [] {
    // The last call, which computes the correction, does something else than those before.
    struct Unreliable {
      int applications = 0;
      Evaluation apply(const Vector& x, Vector& y) {
        y = (++applications == 3 ? -100.0 : 1.0) * x;
        return core::ok();
      }
    };
    System system(5);
    linalg::Gmres solver({.restart = 2, .flexible = false}, system.layout);
    system.connect(solver);
    system.set(system.b, {1, 2, 3, 4, 5});
    system.set(system.x, {1, 1, 1, 1, 1});
    Matrix a = transport(5);
    expect_error(solver.solve(a, Unreliable(), system.b, system.x, 1e-10), LinearSolveError::stagnation);
    expect(that % system.solution() == std::vector(5, 1.0));
    expect(that % solver.last_statistics().residual_norm ==
           solver.last_statistics().initial_residual_norm);
  };

  tag("fn:ansatz::linalg::GmresSettings::flexible") /
      "changes nothing if the preconditioner stays the same"_test = [] {
    System system(20);
    Matrix a = transport(20);
    std::vector<double> numbers(20);
    for (std::size_t i = 0; i < 20; ++i) { numbers[i] = 1 / (2 + static_cast<double>(i % 3)); }
    std::ranges::fill(system.b.values(), 1.0);
    std::vector<std::vector<double>> solutions;
    std::vector<int> steps;
    for (const bool flexible : {false, true}) {
      Matrix p = diagonal(numbers);
      linalg::Gmres solver({.flexible = flexible}, system.layout);
      system.connect(solver);
      system.x.zero();
      expect(bool(solver.solve(a, p, system.b, system.x, 1e-8)));
      solutions.push_back(system.solution());
      steps.push_back(solver.last_statistics().step);
      expect(that % p.applications == steps.back() + (flexible ? 0 : 1));
      expect(that % solver.last_statistics().preconditioner_applications == p.applications);
    }
    expect(that % steps[0] == steps[1]);
    for (std::size_t i = 0; i < 20; ++i) { expect(approx(solutions[0][i], solutions[1][i], 1e-12)); }
  };

  tag("fn:ansatz::linalg::GmresSettings::orthogonalization") / "both forms take the same steps"_test = [] {
    System system(50);
    Matrix a = transport(50);
    Matrix p = diagonal(std::vector(50, 0.3));
    p.rows[3][7] = 0.2;
    std::ranges::fill(system.b.values(), 1.0);
    std::vector<std::vector<double>> solutions;
    std::vector<linalg::LinearSolveStatistics> statistics;
    for (const Orthogonalization orthogonalization : methods) {
      linalg::Gmres solver({.restart = 13, .orthogonalization = orthogonalization}, system.layout);
      system.connect(solver);
      system.x.zero();
      expect(bool(solver.solve(a, p, system.b, system.x, 1e-9)));
      solutions.push_back(system.solution());
      statistics.push_back(solver.last_statistics());
    }
    expect(that % statistics[0].step > 13);
    expect(that % statistics[0].step == statistics[1].step);
    expect(that % statistics[0].operator_applications == statistics[1].operator_applications);
    for (std::size_t i = 0; i < 50; ++i) { expect(approx(solutions[0][i], solutions[1][i], 1e-12)); }
  };

  tag("fn:ansatz::linalg::Gmres::add_monitor") / "monitors see every step"_test =
      [](Orthogonalization orthogonalization) {
    System system(50);
    linalg::Gmres solver({.restart = 7, .orthogonalization = orthogonalization}, system.layout);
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
    Matrix a = transport(50);
    expect(bool(solver.solve(a, system.b, system.x, 1e-10)));
    const auto& statistics = solver.last_statistics();
    expect(that % steps.size() == static_cast<std::size_t>(statistics.step) + 1) << fatal;
    for (std::size_t i = 0; i < steps.size(); ++i) { expect(that % steps[i] == static_cast<int>(i)); }
    expect(that % calls == statistics.step / 10 + 1);
    expect(approx(residuals.front(), std::sqrt(50.0), 1e-13)) << "the first one is that of the guess";
    expect(std::ranges::is_sorted(residuals, std::greater<>())) << "GMRES never gets worse";
    expect(approx(residuals.back(), statistics.residual_norm, 1e-14)) << "it was right";
  } | methods;

  tag("fn:ansatz::linalg::Gmres") / "vectors of float"_test = [] {
    System<float> system(20);
    linalg::Gmres<linalg::Vector<float>> solver({}, system.layout);
    system.connect(solver);
    std::ranges::fill(system.b.values(), 1.0F);
    Matrix a = transport(20);
    expect(bool(solver.solve(a, system.b, system.x, 1e-4)));
    expect(that % a.residual(system.b, system.x) <= 1.1e-4);
  };

  tag("fn:ansatz::linalg::Gmres") / "a basis of float still gives a solution in double"_test =
      [](Orthogonalization orthogonalization) {
    System system(20);
    linalg::Gmres<Vector, float> solver({.orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    std::ranges::fill(system.b.values(), 1.0);
    Matrix a = transport(20);
    constexpr double tolerance = 1e-12;
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));
    expect(that % solver.last_statistics().restarts > 0) << "one cycle is as precise as float";
    expect(that % a.residual(system.b, system.x) <= tolerance);
  } | methods;

  tag("fn:ansatz::linalg::Gmres") / "a basis of float can be too inexact"_test =
      [](Orthogonalization orthogonalization) {
    // Regular, but close to the matrix with ones only.
    Matrix a{std::vector(4, std::vector(4, 1.0))};
    for (std::size_t i = 0; i < 4; ++i) { a.rows[i][i] += 1e-7; }
    System system(4);
    system.set(system.b, {1, 2, 3, 4});
    constexpr double tolerance = 1e-8;
    linalg::Gmres solver({.orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    expect(bool(solver.solve(a, system.b, system.x, tolerance)));

    linalg::Gmres<Vector, float> inexact({.orthogonalization = orthogonalization}, system.layout);
    system.connect(inexact);
    system.x.zero();
    const auto result = inexact.solve(a, system.b, system.x, tolerance);
    expect_error(result, LinearSolveError::breakdown);
    expect(result.error().message.contains("precision of the basis")) << result.error().message;
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "the second pass repairs the first one"_test =
      [](Orthogonalization orthogonalization) {
    // Products are wrong by up to 1e-4, and by 1e-8 after a correction.
    const archetype::Layout layout(4, 1e-4);
    auto b = layout.create_vector<double>(core::Lifetime::persistent);
    auto x = layout.create_vector<double>(core::Lifetime::persistent);
    b.numbers = {1, 1, 1, 1};
    linalg::Gmres<archetype::DistributedVector> solver(
        {.restart = 4, .orthogonalization = orthogonalization}, layout);
    solver.create_storage(layout);
    expect(bool(solver.solve(Stretch{{1, 2, 4, 8}}, b, x, 1e-6)));
    expect(that % solver.last_statistics().restarts == 0);
    expect(that % solver.last_statistics().step == 4);

    x.zero();
    expect(bool(solver.solve(Stretch{{1, 2, 4, 8}}, Stretch{{3, 1, 1, 2}}, b, x, 1e-6)));
    expect(that % solver.last_statistics().restarts == 0) << "also with a preconditioner";
  } | methods;

  tag("fn:ansatz::linalg::Gmres") / "works with what the concept promises"_test =
      [](Orthogonalization orthogonalization) {
    struct Doubles {
      Evaluation apply(const archetype::DistributedVector& x, archetype::DistributedVector& y) {
        y = 2 * x;
        return core::ok();
      }
    };
    const archetype::Layout layout(4);
    auto b = layout.create_vector<double>(core::Lifetime::persistent);
    auto x = layout.create_vector<double>(core::Lifetime::persistent);
    b.numbers = {2, 4, 6, 8};
    linalg::Gmres<archetype::DistributedVector> solver(
        {.orthogonalization = orthogonalization}, layout);
    solver.create_storage(layout);
    constexpr double tolerance = 1e-14;
    expect(bool(solver.solve(Doubles(), b, x, tolerance)));
    x.zero();
    expect(bool(solver.solve(Doubles(), Doubles(), b, x, tolerance, &b)));
    expect(approx(x.numbers[3], 4.0, tolerance));
  } | methods;

  tag("fn:ansatz::linalg::Gmres::solve") / "allocates nothing"_test =
      [](Orthogonalization orthogonalization) {
    System system(50);
    linalg::Gmres solver({.restart = 7, .orthogonalization = orthogonalization}, system.layout);
    system.connect(solver);
    std::ranges::fill(system.b.values(), 1.0);
    Matrix a = transport(50);
    Matrix p = diagonal(std::vector(50, 0.5));
    expect(that % count_allocations([&] {
      expect(bool(solver.solve(a, p, system.b, system.x, 1e-10)));
    }) == 0);
  } | methods;

  tag("fn:ansatz::linalg::Gmres") / "wrong use is a fatal error"_test = [] {
    System system(2);
    const auto create = [&](GmresSettings settings) { linalg::Gmres solver(settings, system.layout); };
    expect(throws<core::FatalError>([&] { create({.restart = 0}); }));
    expect(throws<core::FatalError>([&] { create({.max_iterations = 0}); }));
    linalg::Gmres solver({}, system.layout);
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
