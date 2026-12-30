#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../recording_communication.hpp"
#include "krylov_problems.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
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
using core::LocalIndex;
using linalg::GmresSettings;
using linalg::LinearSolveError;
using linalg::Orthogonalization;
using Serial = core::backend::Serial;
using Recording = RecordingCommunication<core::comm::Mpi>;
using Vector = linalg::Vector<double, Serial, Recording>;

// The matrix transport(n), where n is the number of cells on all ranks. Rank r has 10 + 5 r.
struct Row {
  [[nodiscard]] static int cells(int rank) { return 10 + 5 * rank; }
  [[nodiscard]] int all_cells() const {
    int sum = 0;
    for (int other = 0; other < size; ++other) { sum += cells(other); }
    return sum;
  }
  [[nodiscard]] int cells_before() const {
    int sum = 0;
    for (int other = 0; other < rank; ++other) { sum += cells(other); }
    return sum;
  }
  // The ghost of the lower neighbor comes first, if there is one.
  [[nodiscard]] std::vector<linalg::GhostNeighbor> neighbors() const {
    const LocalIndex own = cells(rank);
    std::vector<linalg::GhostNeighbor> result;
    LocalIndex next = own;
    if (rank > 0) {
      result.push_back({.rank = rank - 1, .send = {0}, .receive = {.begin = next, .end = next + 1}});
      ++next;
    }
    if (rank + 1 < size) {
      result.push_back({.rank = rank + 1, .send = {own - 1}, .receive = {.begin = next, .end = next + 1}});
    }
    return result;
  }

  // The failure happens on one rank, after the messages were sent.
  Evaluation apply(const Vector& x, Vector& y) {
    x.refresh_ghosts();
    const auto from = x.values();
    const auto own = static_cast<std::size_t>(cells(rank));
    for (std::size_t i = 0; i < own; ++i) {
      double sum = 2.1 * from[i];
      if (i > 0) { sum -= 1.3 * from[i - 1]; }
      if (i == 0 && rank > 0) { sum -= 1.3 * from[own]; }
      if (i + 1 < own) { sum -= 0.7 * from[i + 1]; }
      if (i + 1 == own && rank + 1 < size) { sum -= 0.7 * from.back(); }
      y.values()[i] = sum;
    }
    if (++applications == failing && rank == size - 1) {
      return core::recoverable(core::EvaluationError::invalid_state, "no density");
    }
    return core::ok();
  }

  int rank;
  int size;
  int failing = 0;
  int applications = 0;
};

// A preconditioner without messages. It fails on the last rank only.
struct Halves {
  Evaluation apply(const Vector& x, Vector& y) {
    y = 0.5 * x;
    if (++applications == failing && is_last_rank) {
      return core::recoverable(core::EvaluationError::invalid_state, "no density");
    }
    return core::ok();
  }

  bool is_last_rank;
  int failing;
  int applications = 0;
};

struct Problem {
  Problem() {
    registry.allocate();
    std::ranges::fill(b.owned_values(), 1.0);
  }

  [[nodiscard]] const Recording& communication() const { return context.communication(); }

  // Whether all ranks have the same number, to the last bit.
  [[nodiscard]] bool is_same(double number) const {
    std::vector<double> range{number, -number};
    core::comm::Mpi().max(range);
    return range[0] == -range[1];
  }

  core::Context<Serial, Recording> context{Serial(), Recording()};
  core::MemoryRegistry<Serial, Recording> registry{context};
  Row row{.rank = context.communication().rank(), .size = context.communication().size()};
  linalg::Layout<Serial, Recording> layout{
      registry.create_layout({.owned = Row::cells(row.rank),
                              .ghost = (row.rank > 0 ? 1 : 0) + (row.rank + 1 < row.size ? 1 : 0)}),
      row.neighbors()};
  Vector b = layout.create_vector<double>(core::Lifetime::persistent);
  Vector x = layout.create_vector<double>(core::Lifetime::persistent);
};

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
