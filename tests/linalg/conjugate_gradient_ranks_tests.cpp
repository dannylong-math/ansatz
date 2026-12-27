#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/conjugate_gradient.hpp>
#include <ansatz/linalg/inner_solve.hpp>
#include <ansatz/linalg/vector.hpp>

#include "krylov_problems.hpp"
#include "krylov_ranks.hpp"
#include "ring.hpp"
#include "ring_operators.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using linalg::ConjugateGradient;
using linalg::LinearSolveError;
using namespace krylov_ranks;

// A Problem with the matrix diffusion(n, 0.1), or with a smaller diagonal.
struct Diffusion : Problem {
  explicit Diffusion(double middle = 2.1) {
    row.lower = 1;
    row.middle = middle;
    row.upper = 1;
    is_last_rank = row.rank + 1 == row.size;
  }
  bool is_last_rank;
};

const suite<"conjugate gradient on several ranks"> conjugate_gradient_ranks_suite = [] {
  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "finds the solution of one rank in as many steps"_test =
      [](bool single_message) {
    constexpr double tolerance = 1e-10;
    Diffusion problem;
    ConjugateGradient solver({.single_message = single_message}, problem.layout);
    problem.registry.connect(solver);
    expect(bool(solver.solve(problem.row, problem.b, problem.x, tolerance))) << fatal;

    const auto n = static_cast<std::size_t>(problem.row.all_cells());
    System alone(n);
    ConjugateGradient solver_alone({.single_message = single_message}, alone.layout);
    alone.connect(solver_alone);
    std::ranges::fill(alone.b.values(), 1.0);
    Matrix a = diffusion(n, 0.1);
    expect(bool(solver_alone.solve(a, alone.b, alone.x, tolerance))) << fatal;

    expect(that % solver.last_statistics().step == solver_alone.last_statistics().step);
    const std::vector<double> expected = alone.solution();
    const auto before = static_cast<std::size_t>(problem.row.cells_before());
    const std::span x = std::as_const(problem.x).owned_values();
    for (std::size_t i = 0; i != x.size(); ++i) {
      expect(approx(x[i], expected[before + i], 1e-9)) << "i=" << i;
    }
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "gives the same bits each time and on all ranks"_test =
      [](bool single_message) {
    Diffusion problem;
    ConjugateGradient solver({.single_message = single_message}, problem.layout);
    problem.registry.connect(solver);
    std::vector<double> first;
    double residual = 0;
    for (int repetition = 0; repetition < 5; ++repetition) {
      std::this_thread::sleep_for(std::chrono::microseconds(300 * ((problem.row.rank + repetition) % 4)));
      problem.x.zero();
      expect(bool(solver.solve(problem.row, problem.b, problem.x, 1e-10)));
      const std::vector<double> x(problem.x.owned_values().begin(), problem.x.owned_values().end());
      if (repetition == 0) {
        first = x;
        residual = solver.last_statistics().residual_norm;
      }
      expect(x == first) << "repetition=" << repetition;
      expect(solver.last_statistics().residual_norm == residual) << "repetition=" << repetition;
    }
    expect(problem.is_same(residual));
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "gives the same bits for each way to share memory"_test = [] {
    std::vector<std::vector<double>> solutions;
    for (const auto sharing : {core::Sharing::messages, core::Sharing::shared_copy, core::Sharing::in_place}) {
      const Ring ring(false, sharing);
      auto b = ring.create_vector<double>();
      auto x = ring.create_vector<double>();
      double number = 1 + 100 * ring.rank();
      for (double& value : b.owned_values()) { value = 1 / ++number; }
      ConjugateGradient solver({.max_iterations = 5}, ring.layout());
      solver.create_storage(ring.layout());
      // It is not symmetric, but the first steps make progress nevertheless.
      expect(not solver.solve(RingTransport(ring), b, x, 1e-14));
      expect(that % solver.last_statistics().step == 5);
      expect(that % solver.last_statistics().residual_norm < solver.last_statistics().initial_residual_norm);
      solutions.emplace_back(x.owned_values().begin(), x.owned_values().end());
    }
    expect(solutions[1] == solutions[0]);
    expect(solutions[2] == solutions[0]);
  };

  tag("fn:ansatz::linalg::ConjugateGradientSettings::single_message") / "decides how many messages a step sends"_test =
      [](bool with_preconditioner) {
    for (const bool single_message : {false, true}) {
      Diffusion problem;
      ConjugateGradient solver({.single_message = single_message}, problem.layout);
      problem.registry.connect(solver);
      Halves p{.is_last_rank = false, .failing = 0};
      problem.communication().log->reductions.clear();  // of the check of the neighbors
      expect(bool(with_preconditioner ? solver.solve(problem.row, p, problem.b, problem.x, 1e-3)
                                      : solver.solve(problem.row, problem.b, problem.x, 1e-3)));
      const auto step = static_cast<std::size_t>(solver.last_statistics().step);
      expect(that % step > 3U);
      expect(that % problem.communication().log->reductions.size() == (single_message ? 1 : 2) * step + 3)
          << "one for each residual that is computed, and one with the first products";
    }
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "all ranks learn of a failure on one"_test =
      [](bool single_message) {
    for (const int failing : {1, 2, 5}) {
      Diffusion problem;
      ConjugateGradient solver({.single_message = single_message}, problem.layout);
      problem.registry.connect(solver);
      problem.row.failing = failing;
      const auto result = solver.solve(problem.row, problem.b, problem.x, 1e-10);
      expect(not result) << fatal;
      expect(that % result.error().error_code == LinearSolveError::evaluation_failed);
      expect(that % problem.row.applications == failing);
      const std::string& message = result.error().message;
      expect(message.contains(problem.is_last_rank ? "no density" : "on rank")) << message;
    }
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a preconditioner that fails on one rank stops all of them"_test =
      [](bool single_message) {
    for (const int failing : {1, 5}) {
      Diffusion problem;
      ConjugateGradient solver({.single_message = single_message}, problem.layout);
      problem.registry.connect(solver);
      Halves p{.is_last_rank = problem.is_last_rank, .failing = failing};
      const auto result = solver.solve(problem.row, p, problem.b, problem.x, 1e-10);
      expect(not result) << fatal;
      expect(that % result.error().error_code == LinearSolveError::evaluation_failed);
      expect(that % p.applications == failing);
      // With one message, the other ranks wait for those of the operator, so this one sends them too.
      expect(that % problem.row.applications == failing + (single_message ? 1 : 0)) << "failing=" << failing;
    }
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradientSettings::flexible") / "an inner solve as preconditioner"_test =
      [](bool single_message) {
    Diffusion problem;
    ConjugateGradient outer({.single_message = single_message}, problem.layout);
    ConjugateGradient inner({.start_from_zero = true}, problem.layout);
    problem.registry.connect(outer);
    problem.registry.connect(inner);
    linalg::InnerSolve p({.relative_tolerance = 0.1}, inner, problem.row);
    constexpr double tolerance = 1e-9;
    expect(bool(outer.solve(problem.row, p, problem.b, problem.x, tolerance)));
    expect(that % outer.last_statistics().step <= 15);
    expect(that % outer.last_statistics().restarts == 0);
    auto rest = problem.layout.create_vector<double>(core::Lifetime::scratch);
    expect(bool(problem.row.apply(problem.x, rest)));
    rest -= problem.b;
    expect(that % rest.norm() <= 1.0001 * tolerance);
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "an indefinite matrix is a breakdown on all ranks"_test =
      [](bool single_message) {
    Diffusion problem(0.5);
    ConjugateGradient solver({.single_message = single_message}, problem.layout);
    problem.registry.connect(solver);
    const auto result = solver.solve(problem.row, problem.b, problem.x, 1e-10);
    expect(not result) << fatal;
    expect(that % result.error().error_code == LinearSolveError::breakdown);
    expect(problem.is_same(solver.last_statistics().step));
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "all ranks see that the matrix is indefinite on others"_test =
      [](bool single_message) {
    Diffusion problem;
    problem.row.lower = problem.row.upper = 0;
    problem.row.middle = problem.row.rank == 0 ? 1 : -1;
    ConjugateGradient solver({.single_message = single_message}, problem.layout);
    problem.registry.connect(solver);
    const auto result = solver.solve(problem.row, problem.b, problem.x, 1e-10);
    expect(static_cast<bool>(result) == (problem.row.size == 1));
    if (!result) { expect(that % result.error().error_code == LinearSolveError::breakdown); }
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "NaN on one rank is a breakdown on all"_test = [] {
    Diffusion problem;
    ConjugateGradient solver({}, problem.layout);
    problem.registry.connect(solver);
    if (problem.row.rank == 0) { problem.b.values()[3] = std::numeric_limits<double>::quiet_NaN(); }
    const auto result = solver.solve(problem.row, problem.b, problem.x, 1e-10);
    expect(not result) << fatal;
    expect(that % result.error().error_code == LinearSolveError::breakdown);
  };

  tag("fn:ansatz::linalg::ConjugateGradient::solve") / "a rank without entries takes part"_test = [] {
    const core::Context<Serial, Recording> context{Serial(), Recording()};
    core::MemoryRegistry<Serial, Recording> registry(context);
    const bool is_empty = context.communication().rank() == 1;
    const linalg::Layout layout(registry.create_layout({.owned = is_empty ? 0 : 4}));
    auto b = layout.create_vector<double>(core::Lifetime::persistent);
    auto x = layout.create_vector<double>(core::Lifetime::persistent);
    ConjugateGradient solver({}, layout);
    registry.connect(solver);
    registry.allocate();
    std::ranges::fill(b.values(), 1.0);
    Matrix a = is_empty ? Matrix{} : diagonal({1, 2, 4, 2});
    expect(bool(solver.solve(a, b, x, 1e-13)));
    expect(that % solver.last_statistics().step == 3);
    if (!is_empty) { expect(approx(x.values()[2], 0.25, 1e-13)); }
  };
};
}  // namespace
