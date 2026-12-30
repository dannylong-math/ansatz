// That solvers and operators work with block vectors as with any other.
#include <boost/ut.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/composed_operators.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/idr.hpp>
#include <ansatz/linalg/inner_solve.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/neumann_series.hpp>
#include <ansatz/linalg/precision_cast.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include "block_problems.hpp"
#include "krylov_problems.hpp"

#include <array>
#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;
using core::Lifetime;
using linalg::GmresSettings;
using linalg::Orthogonalization;

const std::vector<double> solution{1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12};

void expect_near(const std::vector<double>& got, const std::vector<double>& want, double tolerance) {
  expect(that % got.size() == want.size()) << fatal;
  for (std::size_t i = 0; i < got.size(); ++i) { expect(approx(got[i], want[i], tolerance)) << "i=" << i; }
}

// What a solve gave.
struct Outcome {
  bool is_solved;
  int steps;
  int restarts;
  std::vector<double> x;
};

void expect_same(const std::pair<Outcome, Outcome>& outcomes) {
  const auto& [one, blocks] = outcomes;
  expect(one.is_solved);
  expect(blocks.is_solved);
  expect(that % blocks.steps == one.steps);
  expect(that % blocks.restarts == one.restarts);
  expect_near(blocks.x, solution, 1e-9);
}

// The equations A u + u^3 = f, whose solution is known.
struct Reaction {
  Matrix a = transport(12);
  std::vector<double> slope{};  // of u^3 at the state of the last jvp_setup

  template <class V>
  Evaluation residual(const V& u, V& out) {
    const std::vector<double> x = numbers_of(u);
    std::vector<double> r = product(a, x);
    const std::vector<double> linear = product(a, solution);
    for (std::size_t i = 0; i < r.size(); ++i) {
      r[i] += x[i] * x[i] * x[i] - linear[i] - solution[i] * solution[i] * solution[i];
    }
    set_numbers(out, r);
    return core::ok();
  }
  template <class V>
  Evaluation jvp_setup(const V& u) {
    slope = numbers_of(u);
    for (double& x : slope) { x = 3 * x * x; }
    return core::ok();
  }
  template <class V>
  Evaluation jvp(const V& /*u*/, const V& v, V& out) {
    const std::vector<double> x = numbers_of(v);
    std::vector<double> y = product(a, x);
    for (std::size_t i = 0; i < y.size(); ++i) { y[i] += slope[i] * x[i]; }
    set_numbers(out, y);
    return core::ok();
  }
};

const suite<"solvers with blocks"> block_solvers_suite = [] {
  tag("fn:ansatz::linalg::Gmres::solve") / tag("fn:ansatz::linalg::BlockVector") /
      "takes the same steps as for one long vector"_test = []<class T>() {
    for (const Orthogonalization method : {Orthogonalization::repeated, Orthogonalization::delayed}) {
      for (const int restart : {5, 30}) {
        for (const bool flexible : {true, false}) {
          expect_same(with_and_without_blocks([&](auto& registry, const auto& layout) {
            auto b = layout.template create_vector<double>(Lifetime::persistent);
            auto x = layout.template create_vector<double>(Lifetime::persistent);
            linalg::Gmres<decltype(b), T> solver(
                {.restart = restart, .flexible = flexible, .orthogonalization = method}, layout);
            registry.connect(solver);
            set_numbers(b, product(transport(12), solution));
            const bool is_solved(solver.solve(BlockMatrix{transport(12)}, b, x, 1e-11));
            const auto& statistics = solver.last_statistics();
            return Outcome{is_solved, statistics.step, statistics.restarts, numbers_of(x)};
          }));
        }
      }
    }
  } | std::tuple<double, float>{};

  tag("fn:ansatz::linalg::Gmres::solve") / tag("fn:ansatz::linalg::BlockVector") /
      "takes a preconditioner and a scale"_test = [](bool flexible) {
    expect_same(with_and_without_blocks([&](auto& registry, const auto& layout) {
      auto b = layout.template create_vector<double>(Lifetime::persistent);
      auto x = layout.template create_vector<double>(Lifetime::persistent);
      auto scale = layout.template create_vector<double>(Lifetime::persistent);
      set_numbers(scale, std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
      linalg::Gmres solver({.start_from_zero = true, .flexible = flexible}, layout);
      registry.connect(solver);
      set_numbers(b, product(transport(12), solution));
      BlockMatrix preconditioner{diagonal({1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2})};
      const bool is_solved(solver.solve(BlockMatrix{transport(12)}, preconditioner, b, x, 1e-11, &scale));
      const auto& statistics = solver.last_statistics();
      return Outcome{is_solved, statistics.step, statistics.restarts, numbers_of(x)};
    }));
  } | std::array{false, true};

  // The random vectors are others than for one long vector, so the steps differ.
  tag("fn:ansatz::linalg::Idr::solve") / tag("fn:ansatz::linalg::BlockVector") / "solves with blocks"_test =
      [](int s) {
    const auto [one, blocks] = with_and_without_blocks([&](auto& registry, const auto& layout) {
      auto b = layout.template create_vector<double>(Lifetime::persistent);
      auto x = layout.template create_vector<double>(Lifetime::persistent);
      auto scale = layout.template create_vector<double>(Lifetime::persistent);
      set_numbers(scale, std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
      linalg::Idr solver({.s = s}, layout);
      registry.connect(solver);
      set_numbers(b, product(transport(12), solution));
      BlockMatrix preconditioner{diagonal({1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2})};
      const bool is_solved(solver.solve(BlockMatrix{transport(12)}, preconditioner, b, x, 1e-10, &scale));
      const auto& statistics = solver.last_statistics();
      return Outcome{is_solved, statistics.step, statistics.restarts, numbers_of(x)};
    });
    for (const Outcome& outcome : {one, blocks}) {
      expect(outcome.is_solved);
      expect(that % outcome.steps <= 12 + (12 / s) + 1) << "the most without rounding errors, and one";
      expect_near(outcome.x, solution, 1e-9);
    }
  } | std::array{1, 2, 4, 8};

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / tag("fn:ansatz::linalg::Idr::solve") /
      "Newton's method works with IDR(s)"_test = [] {
    const auto [one, blocks] = with_and_without_blocks([](auto& registry, const auto& layout) {
      auto u = layout.template create_vector<double>(Lifetime::persistent);
      set_numbers(u, std::vector(12, 1.0));
      linalg::Idr idr({.start_from_zero = true}, layout);
      nonlin::NewtonSolver solver({.residual_tolerance = 1e-9}, layout);
      solver.add_linear_solver(idr);
      registry.connect(idr);
      registry.connect(solver);
      const bool is_solved(solver.solve(Reaction{}, u));
      return Outcome{is_solved, solver.last_statistics().step, 0, numbers_of(u)};
    });
    for (const Outcome& outcome : {one, blocks}) {
      expect(outcome.is_solved);
      expect_near(outcome.x, solution, 1e-9);
    }
  };

  tag("fn:ansatz::linalg::PrecisionCast::apply") / tag("fn:ansatz::linalg::InnerSolve::apply") /
      tag("fn:ansatz::linalg::BlockVector") / "an inner solve in float is a preconditioner"_test = [] {
    const auto outcomes = with_and_without_blocks([](auto& registry, const auto& layout) {
      auto b = layout.template create_vector<double>(Lifetime::persistent);
      auto x = layout.template create_vector<double>(Lifetime::persistent);
      auto single = layout.template create_vector<float>(Lifetime::scratch);
      linalg::Gmres outer({}, layout);
      linalg::Gmres<decltype(single)> inner({.start_from_zero = true}, layout);
      linalg::PrecisionCast preconditioner(
          linalg::InnerSolve({.relative_tolerance = 1e-3}, inner, BlockMatrix{transport(12)}), layout);
      registry.connect(outer);
      registry.connect(inner);
      registry.connect(preconditioner);
      set_numbers(b, product(transport(12), solution));
      const bool is_solved(outer.solve(BlockMatrix{transport(12)}, preconditioner, b, x, 1e-11));
      return Outcome{is_solved, outer.last_statistics().step, 0, numbers_of(x)};
    });
    expect_same(outcomes);
    expect(that % outcomes.second.steps <= 6) << "each step gains a factor of about 1000";
  };

  tag("fn:ansatz::linalg::SumOperator::apply") / tag("fn:ansatz::linalg::ComposedOperator::apply") /
      tag("fn:ansatz::linalg::NeumannSeries::apply") / tag("fn:ansatz::linalg::BlockVector") /
      "composed operators give the same as for one long vector"_test = [] {
    const auto [one, blocks] = with_and_without_blocks([](auto& registry, const auto& layout) {
      const BlockMatrix a{transport(12)};
      const BlockMatrix b{shift(12)};
      auto x = layout.template create_vector<double>(Lifetime::persistent);
      auto y = layout.template create_vector<double>(Lifetime::persistent);
      // The series of degree 2 for 0.5 A, applied to A x + 3 A B x
      linalg::ComposedOperator all(
          linalg::NeumannSeries(linalg::ScaledOperator(0.5, a), 2, layout),
          linalg::SumOperator(a, linalg::ScaledOperator(3, linalg::ComposedOperator(a, b, layout)), layout),
          layout);
      registry.connect(all);
      set_numbers(x, solution);
      expect(bool(all.apply(x, y)));
      return numbers_of(y);
    });
    expect(that % blocks == one);
    expect(that % blocks[3] != 0.0);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / tag("fn:ansatz::linalg::BlockVector") /
      "takes the same steps as for one long vector"_test = [](bool scaled) {
    expect_same(with_and_without_blocks([&](auto& registry, const auto& layout) {
      auto u = layout.template create_vector<double>(Lifetime::persistent);
      auto scale = layout.template create_vector<double>(Lifetime::persistent);
      set_numbers(u, std::vector(12, 1.0));
      set_numbers(scale, std::vector<double>{1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2});
      linalg::Gmres gmres({.start_from_zero = true}, layout);
      nonlin::NewtonSolver solver({.residual_tolerance = 1e-9}, layout);
      solver.add_linear_solver(gmres);
      registry.connect(gmres);
      registry.connect(solver);
      const nonlin::Scales<decltype(u)> scales{.unknowns = &scale, .residual = &scale};
      const bool is_solved(solver.solve(Reaction{}, u, scaled ? scales : nonlin::Scales<decltype(u)>{}));
      return Outcome{is_solved, solver.last_statistics().step, 0, numbers_of(u)};
    }));
  } | std::array{false, true};
};
}  // namespace
