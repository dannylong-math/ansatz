// Compares the Newton solver with KINSOL, step by step.
#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include "equations.hpp"
#include "kinsol/problems.hpp"
#include "kinsol/reference_data.hpp"

#include <algorithm>
#include <cstddef>
#include <string_view>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
namespace nonlin = ansatz::nonlin;

// A problem of the reference data in the form that the solver expects.
struct Equation {
  template <class V>
  Evaluation residual(const V& u, V& out) {
    if (problem.residual(u.owned_values(), out.owned_values())) { return core::ok(); }
    return core::recoverable(core::EvaluationError::invalid_state, "the residual is not defined");
  }
  template <class V>
  Evaluation jvp_setup(const V& /*u*/) {
    return core::ok();
  }
  template <class V>
  Evaluation jvp(const V& u, const V& v, V& out) {
    problem.jvp(u.owned_values(), v.owned_values(), out.owned_values());
    return core::ok();
  }

  const kinsol::Problem& problem;
};

const suite<"newton solver and KINSOL"> newton_solver_kinsol_suite = [] {
  tag("fn:ansatz::nonlin::NewtonSolver::solve") /
      "the defaults take the steps of KINSOL with a constant forcing term"_test = [] {
    const auto* const run = std::ranges::find(kinsol::runs, "bratu_full_newton_constant"sv, &kinsol::Run::name);
    expect(run != std::ranges::end(kinsol::runs)) << fatal;
    const auto problem = kinsol::make_problem(run->problem);
    Newton newton(problem->start().initial_guess, {},
                  {.restart = run->settings.krylov_dimension, .start_from_zero = true});
    std::vector<nonlin::NonlinearSolveStatistics> states;
    newton.solver.add_monitor(
        [&](const nonlin::NonlinearSolveStatistics& statistics) { states.push_back(statistics); });
    Equation equation{.problem = *problem};
    expect(bool(newton.solver.solve(equation, newton.u))) << fatal;  // all scales are 1

    expect(that % states.size() == run->iterations.size() + 1) << fatal;
    constexpr double accuracy = 1e-6;  // relative
    for (std::size_t i = 0; i != run->iterations.size(); ++i) {
      const kinsol::Iteration& expected = run->iterations[i];
      const auto& before = states[i];
      const auto& after = states[i + 1];
      expect(approx(before.residual_norm / expected.residual_norm, 1.0, accuracy)) << "i=" << i;
      expect(approx(before.residual_max / expected.residual_max, 1.0, accuracy)) << "i=" << i;
      expect(approx(after.step_norm / expected.step_length, 1.0, accuracy)) << "i=" << i;
      expect(that % (after.linear_iterations - before.linear_iterations) == expected.linear_iterations)
          << "i=" << i;
    }
    expect(approx(states.back().residual_norm / run->final_residual_norm, 1.0, accuracy));
    expect(approx(states.back().residual_max / run->final_residual_max, 1.0, accuracy));
    expect(that % states.back().residual_evaluations == run->residual_evaluations);
  };
};
}  // namespace
