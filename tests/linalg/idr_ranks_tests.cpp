#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/idr.hpp>
#include <ansatz/linalg/inner_solve.hpp>
#include <ansatz/linalg/vector.hpp>

#include "krylov_problems.hpp"
#include "krylov_ranks.hpp"
#include "ring.hpp"
#include "ring_operators.hpp"

#include <algorithm>
#include <array>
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
using linalg::Idr;
using linalg::LinearSolveError;
using namespace krylov_ranks;

constexpr std::array all_s{1, 2, 4, 8};

const suite<"IDR(s) on several ranks"> idr_ranks_suite = [] {
  tag("fn:ansatz::linalg::Idr::solve") / "finds the solution of one rank"_test = [](int s) {
    constexpr double tolerance = 1e-10;
    Problem problem;
    Idr solver({.s = s}, problem.layout);
    problem.registry.connect(solver);
    expect(bool(solver.solve(problem.row, problem.b, problem.x, tolerance))) << fatal;

    const auto n = static_cast<std::size_t>(problem.row.all_cells());
    System alone(n);
    Idr solver_alone({.s = s}, alone.layout);
    alone.connect(solver_alone);
    std::ranges::fill(alone.b.values(), 1.0);
    Matrix a = transport(n);
    expect(bool(solver_alone.solve(a, alone.b, alone.x, tolerance))) << fatal;

    // The random numbers differ, so the number of steps can as well, but not by much.
    const int steps = solver_alone.last_statistics().step;
    expect(approx(solver.last_statistics().step, steps, problem.row.size == 1 ? 0.5 : 2 + 0.15 * steps));
    const std::vector<double> expected = alone.solution();
    const auto before = static_cast<std::size_t>(problem.row.cells_before());
    const std::span x = std::as_const(problem.x).owned_values();
    for (std::size_t i = 0; i != x.size(); ++i) {
      expect(approx(x[i], expected[before + i], 1e-9)) << "i=" << i;
    }
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "gives the same bits each time and on all ranks"_test = [] {
    Problem problem;
    Idr solver({}, problem.layout);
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
    expect(problem.is_same(solver.last_statistics().step));
  };

  tag("fn:ansatz::linalg::Idr::solve") / "gives the same bits for each way to share memory"_test = [](int s) {
    std::vector<std::vector<double>> solutions;
    for (const auto sharing : {core::Sharing::messages, core::Sharing::shared_copy, core::Sharing::in_place}) {
      Ring ring(false, sharing);
      auto b = ring.create_vector<double>();
      auto x = ring.create_vector<double>();
      double number = 1 + 100 * ring.rank();
      for (double& value : b.owned_values()) { value = 1 / ++number; }
      Idr solver({.s = s}, ring.layout());
      ring.connect(solver);
      expect(bool(solver.solve(RingTransport(ring), b, x, 1e-10)));
      solutions.emplace_back(x.owned_values().begin(), x.owned_values().end());
    }
    expect(solutions[1] == solutions[0]);
    expect(solutions[2] == solutions[0]);
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "a step sends one message, or two when the end is near"_test =
      [](int s) {
    for (const bool with_preconditioner : {false, true}) {
      Problem problem;
      problem.row.middle = 2.4;  // the residual falls steadily
      Idr solver({.s = s}, problem.layout);
      problem.registry.connect(solver);
      std::vector<double> norms;
      solver.add_monitor([&](const linalg::LinearSolveStatistics& statistics) {
        norms.push_back(statistics.residual_norm);
      });
      Halves p{.is_last_rank = false, .failing = 0};
      auto& reductions = problem.communication().log->reductions;
      reductions.clear();  // of the check of the neighbors
      constexpr double tolerance = 1e-5;
      expect(bool(with_preconditioner ? solver.solve(problem.row, p, problem.b, problem.x, tolerance)
                                      : solver.solve(problem.row, problem.b, problem.x, tolerance)));
      const auto step = solver.last_statistics().step;
      const auto close = std::count_if(norms.begin(), norms.end() - 1,
                                       [](double norm) { return norm <= 100 * tolerance; });
      expect(that % step > 5);
      expect(that % close < step);
      // The 10 equations of a single rank are solved so suddenly that the solver learns of it late.
      const int in_vain = problem.row.applications - step - 2;
      expect(that % in_vain <= (problem.row.size == 1 ? 1 : 0));
      expect(that % static_cast<int>(reductions.size()) == step + static_cast<int>(close) + in_vain + 2)
          << "one for each residual that is computed";
    }
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "all ranks learn of a failure on one, whenever it happens"_test =
      [](int s) {
    const auto solve = [&](int failing_operator, int failing_preconditioner) {
      Problem problem;
      const bool is_last_rank = problem.row.rank + 1 == problem.row.size;
      Idr solver({.s = s}, problem.layout);
      problem.registry.connect(solver);
      problem.row.failing = failing_operator;
      Halves p{.is_last_rank = is_last_rank, .failing = failing_preconditioner};
      const auto result = solver.solve(problem.row, p, problem.b, problem.x, 0.05);
      expect(problem.is_same(solver.last_statistics().step));
      if (failing_operator + failing_preconditioner == 0) {
        expect(bool(result));
        expect(that % (p.applications + 2) == problem.row.applications);
        expect(that % p.applications == solver.last_statistics().step) << "none in vain";
        expect(that % p.applications > 1);
        return p.applications;
      }
      expect(not result) << fatal;
      expect(that % result.error().error_code == LinearSolveError::evaluation_failed);
      const std::string& message = result.error().message;
      expect(message.contains(is_last_rank ? "no density" : "on rank")) << message;
      if (failing_operator > 0) { expect(that % problem.row.applications == failing_operator); }
      if (failing_preconditioner > 0) { expect(that % p.applications == failing_preconditioner); }
      return 0;
    };
    const int steps = solve(0, 0);
    for (int failing = 1; failing <= steps + 2; ++failing) { solve(failing, 0); }
    for (int failing = 1; failing <= steps; ++failing) { solve(0, failing); }
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "a singular matrix is a breakdown on all ranks"_test = [](int s) {
    Problem problem;
    problem.row.lower = problem.row.upper = 0;
    problem.row.middle = problem.row.rank == 0 ? 0 : 1;
    Idr solver({.s = s, .max_iterations = 100000}, problem.layout);
    problem.registry.connect(solver);
    const auto result = solver.solve(problem.row, problem.b, problem.x, 1e-10);
    expect(not result) << fatal;
    expect(that % result.error().error_code == LinearSolveError::breakdown);
    expect(problem.is_same(solver.last_statistics().step));
    expect(that % solver.last_statistics().step < 10000);
  } | all_s;

  tag("fn:ansatz::linalg::Idr::solve") / "NaN on one rank is a breakdown on all"_test = [] {
    Problem problem;
    Idr solver({}, problem.layout);
    problem.registry.connect(solver);
    if (problem.row.rank == 0) { problem.b.values()[3] = std::numeric_limits<double>::quiet_NaN(); }
    const auto result = solver.solve(problem.row, problem.b, problem.x, 1e-10);
    expect(not result) << fatal;
    expect(that % result.error().error_code == LinearSolveError::breakdown);
  };

  tag("fn:ansatz::linalg::Idr::solve") / "an inner solve as preconditioner"_test = [] {
    Problem problem;
    Idr outer({}, problem.layout);
    Idr inner({.start_from_zero = true, .seed = 1}, problem.layout);
    problem.registry.connect(outer);
    problem.registry.connect(inner);
    linalg::InnerSolve p({.relative_tolerance = 0.01}, inner, problem.row);
    constexpr double tolerance = 1e-9;
    expect(bool(outer.solve(problem.row, p, problem.b, problem.x, tolerance)));
    expect(that % outer.last_statistics().step <= 10);
    auto rest = problem.layout.create_vector<double>(core::Lifetime::scratch);
    expect(bool(problem.row.apply(problem.x, rest)));
    rest -= problem.b;
    expect(that % rest.norm() <= 1.0001 * tolerance);
  };

  tag("fn:ansatz::linalg::Idr::solve") / "a rank without entries takes part"_test = [](int s) {
    const core::Context<Serial, Recording> context{Serial(), Recording()};
    core::MemoryRegistry<Serial, Recording> registry(context);
    const bool is_empty = context.communication().rank() == 1;
    const linalg::Layout layout(registry.create_layout({.owned = is_empty ? 0 : 4}));
    auto b = layout.create_vector<double>(core::Lifetime::persistent);
    auto x = layout.create_vector<double>(core::Lifetime::persistent);
    Idr solver({.s = s}, layout);
    registry.connect(solver);
    registry.allocate();
    std::ranges::fill(b.values(), 1.0);
    Matrix a = is_empty ? Matrix{} : diagonal({1, 2, 4, 2});
    expect(bool(solver.solve(a, b, x, 1e-12)));
    if (!is_empty) { expect(approx(x.values()[2], 0.25, 1e-12)); }
  } | all_s;
};
}  // namespace
