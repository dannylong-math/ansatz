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
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include "../recording_communication.hpp"
#include "equations.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;
using core::LocalIndex;
using nonlin::SolveError;
using Serial = core::backend::Serial;
using Recording = RecordingCommunication<core::comm::Mpi>;

// 2 u_i - u_(i-1) - u_(i+1) + u_i^3 = f_i for a row of 30 cells, with 0 beyond both ends. The
// right-hand side is made from a known solution. The cells are divided unevenly among the ranks.
struct Chain {
  static constexpr int cells = 30;
  static double solution(int i) { return i < 0 or i >= cells ? 0 : 1 + std::sin(i); }
  [[nodiscard]] int begin(int of_rank) const { return cells * of_rank * (of_rank + 1) / (size * (size + 1)); }
  [[nodiscard]] int count() const { return begin(rank + 1) - begin(rank); }

  // The ghost of the lower neighbor comes first, if there is one.
  [[nodiscard]] std::vector<linalg::GhostNeighbor> neighbors() const {
    const LocalIndex own = count();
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

  // Sets y_i = 2 x_i - x_(i-1) - x_(i+1) + reaction(i, x_i), where i counts from 0 on each rank.
  template <class V>
  void apply(const V& x, V& y, const auto& reaction) const {
    x.refresh_ghosts();
    const auto from = x.values();
    const auto own = static_cast<std::size_t>(count());
    for (std::size_t i = 0; i < own; ++i) {
      double left = 0;
      double right = 0;
      if (i > 0) { left = from[i - 1]; }
      if (i == 0 and rank > 0) { left = from[own]; }
      if (i + 1 < own) { right = from[i + 1]; }
      if (i + 1 == own and rank + 1 < size) { right = from.back(); }
      y.values()[i] = 2 * from[i] - left - right + reaction(i, from[i]);
    }
  }
  template <class V>
  Evaluation residual(const V& u, V& out) {
    apply(u, out, [this](std::size_t i, double x) {
      const int cell = begin(rank) + static_cast<int>(i);
      const double s = solution(cell);
      return x * x * x - (2 * s - solution(cell - 1) - solution(cell + 1) + s * s * s);
    });
    return core::ok();
  }
  template <class V>
  Evaluation jvp_setup(const V& u) {
    slope.clear();
    for (const double x : u.owned_values()) { slope.push_back(3 * x * x); }
    return core::ok();
  }
  template <class V>
  Evaluation jvp(const V& /*u*/, const V& v, V& out) {
    apply(v, out, [this](std::size_t i, double x) { return slope[i] * x; });
    return core::ok();
  }
  template <class V>
  Evaluation precondition(const V& r, V& z) {
    for (std::size_t i = 0; i < slope.size(); ++i) { z.values()[i] = r.values()[i] / (2 + slope[i]); }
    return core::ok();
  }

  int rank;
  int size;
  std::vector<double> slope;
};

// The same with a preconditioner that has a setup of its own.
struct LaggedChain {
  template <class V>
  Evaluation residual(const V& u, V& out) {
    return chain.residual(u, out);
  }
  template <class V>
  Evaluation jvp_setup(const V& u) {
    return chain.jvp_setup(u);
  }
  template <class V>
  Evaluation jvp(const V& u, const V& v, V& out) {
    return chain.jvp(u, v, out);
  }
  template <class V>
  Evaluation precondition_setup(const V& u) {
    return old_chain.jvp_setup(u);
  }
  template <class V>
  Evaluation precondition(const V& r, V& z) {
    return old_chain.precondition(r, z);
  }
  Chain chain;
  Chain old_chain;  // at the state of the last setup
};

// The chain on the ranks of a communication, with the guess 1.
template <core::Communication C>
struct Problem {
  explicit Problem(const nonlin::NewtonSettings& settings = {}) : solver(settings, layout) {
    registry.connect(gmres);
    registry.connect(solver);
    solver.add_linear_solver(gmres);
    registry.allocate();
    for (double& x : u.owned_values()) { x = 1; }
  }

  core::Context<Serial, C> context{Serial(), C()};
  core::MemoryRegistry<Serial, C> registry{context};
  Chain chain{.rank = context.communication().rank(), .size = context.communication().size(), .slope = {}};
  linalg::Layout<Serial, C> layout{
      registry.create_layout(
          {.owned = chain.count(), .ghost = static_cast<LocalIndex>(chain.neighbors().size())}),
      chain.neighbors()};
  linalg::Vector<double, Serial, C> u = layout.template create_vector<double>(core::Lifetime::persistent);
  linalg::Gmres<linalg::Vector<double, Serial, C>> gmres{{.start_from_zero = true}, layout};
  nonlin::NewtonSolver<linalg::Vector<double, Serial, C>> solver;
};

// Whether all ranks have the same number, to the last bit.
bool is_same(double number) {
  std::vector<double> range{number, -number};
  core::comm::Mpi().max(range);
  return range[0] == -range[1];
}

const suite<"newton solver on several ranks"> newton_solver_ranks_suite = [] {
  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "finds the solution of one rank in as many steps"_test = [] {
    const nonlin::NewtonSettings settings{.residual_tolerance = 1e-9};
    Problem<Recording> problem(settings);
    expect(bool(problem.solver.solve(problem.chain, problem.u))) << fatal;
    for (int i = 0; i != problem.chain.count(); ++i) {
      const double expected = Chain::solution(problem.chain.begin(problem.chain.rank) + i);
      expect(approx(problem.u.values()[static_cast<std::size_t>(i)], expected, 1e-8)) << "i=" << i;
    }

    Problem<core::comm::Single> alone(settings);
    expect(bool(alone.solver.solve(alone.chain, alone.u))) << fatal;
    const auto& statistics = problem.solver.last_statistics();
    expect(that % statistics.step > 2);
    expect(that % statistics.step == alone.solver.last_statistics().step);
    expect(that % statistics.linear_iterations == alone.solver.last_statistics().linear_iterations);
    expect(is_same(statistics.residual_max));
    expect(is_same(statistics.residual_norm));
    expect(is_same(statistics.step_norm));
    expect(is_same(statistics.relative_step));
    expect(approx(statistics.relative_step, alone.solver.last_statistics().relative_step, 1e-12));
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "sends five messages for each step"_test = [] {
    Problem<Recording> problem;
    const auto& log = *problem.context.communication().log;
    const std::size_t before = log.reductions.size();
    expect(bool(problem.solver.solve(problem.chain, problem.u)));
    const auto& statistics = problem.solver.last_statistics();
    // GMRES sends two for each iteration, and two more for each solve.
    const int of_gmres = 2 * statistics.linear_iterations + 2 * statistics.step;
    const int of_guess = 3;
    expect(that % (log.reductions.size() - before) ==
           static_cast<std::size_t>(5 * statistics.step + of_guess + of_gmres));
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "a failure on one rank ends the solve on all"_test =
      [](Function function) {
    // At each call in turn, until there are no more.
    for (int call = 1;; ++call) {
      Problem<Recording> problem;
      const bool is_last = problem.chain.rank + 1 == problem.chain.size;
      FailsAt<Chain> equation{
          .equation = problem.chain, .function = function, .failing_call = call, .is_failing = is_last};
      const auto result = problem.solver.solve(equation, problem.u);
      if (equation.calls < call) {
        expect(bool(result));
        expect(that % call > 3);
        break;
      }
      expect(not result) << "call=" << call << fatal;
      expect(that % result.error().error_code == SolveError::evaluation_failed);
      const std::string& message = result.error().message;
      expect(message.contains(is_last ? "no density" : "on rank")) << message;
      expect(that % equation.calls == call) << "nobody goes on";
      expect(is_same(problem.solver.last_statistics().step));
    }
  } | std::vector{Function::jvp_setup, Function::jvp, Function::precondition};

  tag("fn:ansatz::nonlin::NewtonSolver::solve") /
      "a failure at a trial state on one rank shortens the step on all"_test = [](nonlin::Strategy strategy) {
    // The first call is at the guess, which has to succeed.
    for (int call = 2;; ++call) {
      Problem<Recording> problem({.strategy = strategy});
      // From here, the first steps are far too long.
      for (double& x : problem.u.owned_values()) { x = 0.01; }
      const bool is_last = problem.chain.rank + 1 == problem.chain.size;
      FailsAt<Chain> equation{.equation = problem.chain,
                              .function = Function::residual,
                              .failing_call = call,
                              .is_failing = is_last};
      const auto result = problem.solver.solve(equation, problem.u);
      expect(bool(result)) << "call=" << call << fatal;
      const auto& statistics = problem.solver.last_statistics();
      expect(is_same(statistics.step));
      expect(is_same(statistics.residual_norm));
      expect(is_same(statistics.step_norm));
      expect(that % equation.calls == statistics.residual_evaluations);
      const bool has_search = statistics.residual_evaluations > statistics.step + 2;
      expect(that % has_search == (strategy == nonlin::Strategy::line_search)) << "call=" << call;
      if (equation.calls < call) { break; }
    }
  } | std::vector{nonlin::Strategy::full_step, nonlin::Strategy::line_search};

  tag("fn:ansatz::nonlin::NewtonSolver::solve") /
      "all ranks try again with a new preconditioner if one of them fails"_test = [](Function function) {
    int solved = 0;
    int failed = 0;
    for (int call = 1;; call += call < 4 ? 1 : 5) {
      Problem<Recording> problem;
      const bool is_last = problem.chain.rank + 1 == problem.chain.size;
      FailsAt<LaggedChain> equation{
          .equation = {problem.chain, problem.chain}, .function = function, .failing_call = call, .is_failing = is_last};
      const auto result = problem.solver.solve(equation, problem.u);
      const auto& statistics = problem.solver.last_statistics();
      expect(is_same(result ? 0 : 1 + static_cast<int>(result.error().error_code)));
      expect(is_same(statistics.step));
      expect(is_same(statistics.preconditioner_setups));
      if (equation.calls < call) { break; }
      ++(result ? solved : failed);
      expect(that % (result ? 2 : 1) == statistics.preconditioner_setups) << "call=" << call;
    }
    expect(that % failed > 0) << "with a new one, there is nothing else to try";
    expect(that % solved > 0);
  } | std::vector{Function::precondition, Function::jvp};

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "a failure at the guess on one rank ends the solve"_test = [] {
    Problem<Recording> problem;
    FailsAt<Chain> equation{.equation = problem.chain,
                            .function = Function::residual,
                            .failing_call = 1,
                            .is_failing = problem.chain.rank == 0};
    const auto result = problem.solver.solve(equation, problem.u);
    expect(not result) << fatal;
    expect(that % result.error().error_code == SolveError::evaluation_failed);
    expect(that % equation.calls == 1);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "NaN on one rank ends the solve on all"_test = [] {
    Problem<Recording> problem;
    if (problem.chain.rank == 0) { problem.u.values()[0] = std::numeric_limits<double>::quiet_NaN(); }
    const auto result = problem.solver.solve(problem.chain, problem.u);
    expect(not result) << fatal;
    expect(that % result.error().error_code == SolveError::evaluation_failed);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "a rank without unknowns takes part"_test = [] {
    const core::Context<Serial, Recording> context{Serial(), Recording()};
    core::MemoryRegistry<Serial, Recording> registry(context);
    const bool is_empty = context.communication().rank() == 1;
    const linalg::Layout layout(registry.create_layout({.owned = is_empty ? 0 : 2}));
    auto u = layout.create_vector<double>(core::Lifetime::persistent);
    linalg::Gmres gmres({.start_from_zero = true}, layout);
    nonlin::NewtonSolver solver({}, layout);
    solver.add_linear_solver(gmres);
    registry.connect(gmres);
    registry.connect(solver);
    registry.allocate();
    for (double& x : u.values()) { x = 1; }
    Cubes equation{.b = is_empty ? std::vector<double>{} : std::vector<double>{8, 27}};
    expect(bool(solver.solve(equation, u)));
    if (not is_empty) { expect(approx(u.values()[1], 3.0, 1e-6)); }
  };
};
}  // namespace
