#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/vector.hpp>

#include "krylov_problems.hpp"
#include "krylov_ranks.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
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
using linalg::LinearSolveError;
using linalg::Orthogonalization;
using namespace krylov_ranks;

const suite<"gmres on several ranks"> gmres_ranks_suite = [] {
  tag("fn:ansatz::linalg::Gmres::solve") / "finds the solution of one rank in as many steps"_test = [] {
    constexpr double tolerance = 1e-10;
    Problem problem;
    linalg::Gmres solver({.restart = 8}, problem.layout);
    problem.registry.connect(solver);
    expect(bool(solver.solve(problem.row, problem.b, problem.x, tolerance))) << fatal;

    const auto n = static_cast<std::size_t>(problem.row.all_cells());
    System alone(n);
    linalg::Gmres solver_alone({.restart = 8}, alone.layout);
    alone.connect(solver_alone);
    std::ranges::fill(alone.b.values(), 1.0);
    Matrix a = transport(n);
    expect(bool(solver_alone.solve(a, alone.b, alone.x, tolerance))) << fatal;

    expect(that % solver.last_statistics().step == solver_alone.last_statistics().step);
    expect(that % solver.last_statistics().restarts > 0);
    const std::vector<double> expected = alone.solution();
    const auto before = static_cast<std::size_t>(problem.row.cells_before());
    const std::span x = std::as_const(problem.x).owned_values();
    for (std::size_t i = 0; i != x.size(); ++i) {
      expect(approx(x[i], expected[before + i], 1e-9)) << "i=" << i;
    }
  };

  tag("fn:ansatz::linalg::Gmres::solve") / "gives the same bits each time and on all ranks"_test =
      [](Orthogonalization orthogonalization) {
    Problem problem;
    linalg::Gmres solver({.restart = 8, .orthogonalization = orthogonalization}, problem.layout);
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
  } | std::vector{Orthogonalization::repeated, Orthogonalization::delayed};

  tag("fn:ansatz::linalg::Gmres::solve") / "sends two messages for each step"_test = [] {
    Problem problem;
    linalg::Gmres solver({.restart = 100}, problem.layout);
    problem.registry.connect(solver);
    problem.communication().log->reductions.clear();  // of the check of the neighbors
    expect(bool(solver.solve(problem.row, problem.b, problem.x, 1e-3)));
    const auto step = static_cast<std::size_t>(solver.last_statistics().step);
    expect(that % step > 3U);
    expect(that % problem.communication().log->reductions.size() == 2 * step + 2)
        << "and one for each residual";
  };

  tag("fn:ansatz::linalg::GmresSettings::orthogonalization") /
      "one message for each step is enough"_test = [] {
    Problem problem;
    linalg::Gmres solver({.restart = 100, .orthogonalization = Orthogonalization::delayed}, problem.layout);
    problem.registry.connect(solver);
    problem.communication().log->reductions.clear();  // of the check of the neighbors
    expect(bool(solver.solve(problem.row, problem.b, problem.x, 1e-3)));
    const auto step = static_cast<std::size_t>(solver.last_statistics().step);
    expect(that % step > 3U);
    expect(that % problem.communication().log->reductions.size() == step + 3)
        << "one for each residual, and one at the end of the cycle";
  };

  tag("fn:ansatz::linalg::Gmres::solve") / "all ranks learn of a failure on one"_test = [] {
    for (const int failing : {1, 3, 7, -1, -3, -7}) {
      Problem problem;
      const auto method = failing > 0 ? Orthogonalization::repeated : Orthogonalization::delayed;
      linalg::Gmres solver({.restart = 5, .orthogonalization = method}, problem.layout);
      problem.registry.connect(solver);
      problem.row.failing = std::abs(failing);
      const auto result = solver.solve(problem.row, problem.b, problem.x, 1e-10);
      expect(not result) << fatal;
      expect(that % result.error().error_code == LinearSolveError::evaluation_failed);
      expect(that % problem.row.applications == std::abs(failing));
      const std::string& message = result.error().message;
      const bool has_failed = problem.row.rank + 1 == problem.row.size;
      expect(message.contains(has_failed ? "no density" : "on rank")) << message;
    }
  };

  tag("fn:ansatz::linalg::Gmres::solve") /
      "a preconditioner that fails on one rank stops all of them"_test = [](bool flexible) {
    // Without `flexible`, the last call computes the solution from the basis of 5 vectors.
    for (const int failing : {1, 3, flexible ? 5 : 6}) {
      Problem problem;
      linalg::Gmres solver({.restart = 5, .flexible = flexible}, problem.layout);
      problem.registry.connect(solver);
      Halves p{.is_last_rank = problem.row.rank + 1 == problem.row.size, .failing = failing};
      const auto result = solver.solve(problem.row, p, problem.b, problem.x, 1e-10);
      expect(not result) << fatal;
      expect(that % result.error().error_code == LinearSolveError::evaluation_failed);
      expect(that % p.applications == failing);
      // The other ranks wait for the messages of the operator, so this one sends them as well.
      expect(that % problem.row.applications == failing + 1) << "failing=" << failing;
    }
  } | std::vector{false, true};

  tag("fn:ansatz::linalg::Gmres::solve") / "NaN on one rank is a breakdown on all"_test = [] {
    Problem problem;
    linalg::Gmres solver({}, problem.layout);
    problem.registry.connect(solver);
    if (problem.row.rank == 0) { problem.b.values()[3] = std::numeric_limits<double>::quiet_NaN(); }
    const auto result = solver.solve(problem.row, problem.b, problem.x, 1e-10);
    expect(not result) << fatal;
    expect(that % result.error().error_code == LinearSolveError::breakdown);
  };

  tag("fn:ansatz::linalg::Gmres::solve") / "a rank without entries takes part"_test = [] {
    const core::Context<Serial, Recording> context{Serial(), Recording()};
    core::MemoryRegistry<Serial, Recording> registry(context);
    const bool is_empty = context.communication().rank() == 1;
    const linalg::Layout layout(registry.create_layout({.owned = is_empty ? 0 : 4}));
    auto b = layout.create_vector<double>(core::Lifetime::persistent);
    auto x = layout.create_vector<double>(core::Lifetime::persistent);
    linalg::Gmres solver({}, layout);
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
