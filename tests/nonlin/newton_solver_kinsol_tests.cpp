// Compares the Newton solver with KINSOL, step by step.
//
// Our GMRES also computes the residual of its solution, once in each cycle, so it applies the
// Jacobian more often. Everything else is the same unless a comment beside the run says otherwise.
#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include "equations.hpp"
#include "kinsol/problems.hpp"
#include "kinsol/reference_data.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;
using nonlin::SolveError;
using Vector = linalg::Vector<double>;

// A problem of the reference data in the form that the solver expects.
struct Equation {
  Evaluation residual(const Vector& u, Vector& out) {
    ++residuals;
    if (problem.residual(u.owned_values(), out.owned_values())) { return core::ok(); }
    return core::recoverable(core::EvaluationError::invalid_state, "the residual is not defined");
  }
  static Evaluation jvp_setup(const Vector& /*u*/) { return core::ok(); }
  Evaluation jvp(const Vector& u, const Vector& v, Vector& out) {
    problem.jvp(u.owned_values(), v.owned_values(), out.owned_values());
    return core::ok();
  }

  const kinsol::Problem& problem;
  int residuals = 0;  // how often it was computed
  std::vector<double> diagonal{};
  int setups = 0;  // of the preconditioner
};

// Divides by the diagonal of the Jacobian at the last setup.
struct PreconditionedEquation : Equation {
  Evaluation precondition_setup(const Vector& u) {
    ++setups;
    diagonal.resize(u.owned_values().size());
    problem.jacobian_diagonal(u.owned_values(), diagonal);
    return core::ok();
  }
  Evaluation precondition(const Vector& r, Vector& z) const {
    for (std::size_t i = 0; i != diagonal.size(); ++i) {
      z.owned_values()[i] = r.owned_values()[i] / diagonal[i];
    }
    return core::ok();
  }
};

// GMRES, which notes each solve.
struct RecordingGmres {
  using Status = core::Result<void, linalg::LinearSolveError>;
  struct Solve {
    double tolerance;
    linalg::LinearSolveStatistics statistics;
    bool converged;
    int setups;  // of the preconditioner so far
  };

  Status solve(auto& a, const Vector& b, Vector& x, double tolerance, const Vector* scale) {
    return record(tolerance, gmres.solve(a, b, x, tolerance, scale));
  }
  Status solve(auto& a, auto& p, const Vector& b, Vector& x, double tolerance, const Vector* scale) {
    return record(tolerance, gmres.solve(a, p, b, x, tolerance, scale));
  }
  Status record(double tolerance, Status solved) {
    solves.push_back({tolerance, gmres.last_statistics(), bool(solved), equation.setups});
    return solved;
  }
  [[nodiscard]] const auto& last_statistics() const { return gmres.last_statistics(); }

  linalg::Gmres<Vector>& gmres;
  const Equation& equation;
  std::vector<Solve> solves{};
};

nonlin::NewtonSettings settings_for(const kinsol::Settings& settings) {
  using nonlin::Forcing;
  return {.strategy = settings.strategy == kinsol::Strategy::line_search ? nonlin::Strategy::line_search
                                                                         : nonlin::Strategy::full_step,
          .residual_tolerance = settings.residual_tolerance,
          .step_tolerance = settings.step_tolerance,
          .max_iterations = settings.max_iterations,
          .forcing = settings.forcing == kinsol::Forcing::choice_1   ? Forcing::choice_1
                     : settings.forcing == kinsol::Forcing::choice_2 ? Forcing::choice_2
                                                                     : Forcing::constant,
          .forcing_constant = settings.forcing_constant,
          .forcing_gamma = settings.forcing_gamma,
          .forcing_alpha = settings.forcing_alpha,
          .max_step_length = settings.max_step_length,
          .max_short_steps = settings.max_beta_failures};
}

// What our solver did with one of the stored problems.
struct Outcome {
  std::vector<nonlin::NonlinearSolveStatistics> states;  // at the guess and after each step
  nonlin::NonlinearSolveStatistics last;
  std::vector<RecordingGmres::Solve> linear_solves;
  int residual_evaluations = 0;
  int setups = 0;
  bool is_solved = false;
  SolveError error{};
};

const kinsol::Run& find_run(std::string_view name) {
  const auto* const run = std::ranges::find(kinsol::runs, name, &kinsol::Run::name);
  if (run == std::ranges::end(kinsol::runs)) { throw std::invalid_argument(std::string(name)); }
  return *run;
}

// With `failing_residual`, the residual fails once more than it does in the problem, at this call.
Outcome solve(const kinsol::Run& run, int failing_residual = 0) {
  const auto problem = kinsol::make_problem(run.problem);
  const auto& start = problem->start();
  const int restart = run.settings.krylov_dimension;
  Newton newton(start.initial_guess, {},
                {.restart = restart,
                 .max_iterations = restart * (1 + run.settings.max_restarts),
                 .start_from_zero = true});
  nonlin::NewtonSolver solver(settings_for(run.settings), newton.layout);
  newton.registry.connect(solver);
  PreconditionedEquation equation{{.problem = *problem}};
  RecordingGmres gmres{.gmres = newton.gmres, .equation = equation};
  solver.add_linear_solver(gmres);
  Outcome outcome;
  solver.add_monitor([&](const nonlin::NonlinearSolveStatistics& statistics) {
    outcome.states.push_back(statistics);
  });
  auto unknown_scale = newton.create();
  auto residual_scale = newton.create();
  Newton<>::set(unknown_scale, start.unknown_scale);
  Newton<>::set(residual_scale, start.residual_scale);
  const auto solve_equation = [&]<class E>(E& any_equation) {
    FailsAt<E&> with_failure{
        .equation = any_equation, .function = Function::residual, .failing_call = failing_residual};
    return solver.solve(with_failure, newton.u,
                        {.unknowns = &unknown_scale, .residual = &residual_scale});
  };
  const auto result = run.settings.precondition ? solve_equation(equation)
                                                : solve_equation(static_cast<Equation&>(equation));
  outcome.is_solved = bool(result);
  if (not result) { outcome.error = result.error().error_code; }
  outcome.last = solver.last_statistics();
  outcome.linear_solves = gmres.solves;
  outcome.residual_evaluations = equation.residuals;
  outcome.setups = equation.setups;
  return outcome;
}

// Relative to the expected number, which is stored with 10 digits.
constexpr double accuracy = 1e-6;
// The forcing term of choice 1 is a difference of two norms that are nearly equal.
constexpr double forcing_accuracy = 1e-4;

// The first `count` iterations of a run.
void expect_same_iterations(const Outcome& got, const kinsol::Run& run, std::size_t count) {
  // Smaller norms than this are rounding errors.
  const double rounding = 1e-13 * run.iterations[0].residual_norm;
  expect(that % got.linear_solves.size() >= count) << run.name << fatal;
  for (std::size_t i = 0; i != count; ++i) {
    const kinsol::Iteration& expected = run.iterations[i];
    const auto number = static_cast<std::size_t>(expected.number);
    const auto where = std::string(run.name) + ", iteration " + std::to_string(i + 1);
    const auto& linear = got.linear_solves[i];
    expect(that % got.states.size() >= number) << where << fatal;
    const auto& before = got.states[number - 1];
    const auto same = [&](double a, double b, double within) {
      return approx(a, b, within * b + rounding);
    };
    expect(same(before.residual_norm, expected.residual_norm, accuracy)) << where;
    expect(same(before.residual_max, expected.residual_max, accuracy)) << where;
    expect(approx(linear.tolerance / before.residual_norm / expected.linear_tolerance, 1.0, forcing_accuracy))
        << where;
    expect(that % linear.statistics.step == expected.linear_iterations) << where;
    const int setups_before = i == 0 ? 0 : got.linear_solves[i - 1].setups;
    expect(that % (linear.setups > setups_before) == expected.setup) << where;
    expect(that % linear.converged == expected.linear_converged) << where;
    if (expected.step_factor > 0) {
      expect(that % got.states.size() > number) << where << fatal;
      // The factor is stored with 6 digits.
      const double within = expected.step_factor == 1 ? accuracy : 1e-5;
      const double length = expected.step_length * expected.step_factor;
      expect(approx(got.states[number].step_norm / length, 1.0, within)) << where;
    }
  }
}

void expect_same_result(const Outcome& got, const kinsol::Run& run) {
  const double rounding = 1e-13 * run.iterations[0].residual_norm;
  const auto& last = got.last;
  expect(that % got.linear_solves.size() == run.iterations.size()) << run.name;
  // The last iteration takes no step if it fails.
  const kinsol::Iteration& last_iteration = run.iterations.back();
  expect(that % last.step == last_iteration.number - (last_iteration.step_factor > 0 ? 0 : 1)) << run.name;
  expect(that % last.linear_iterations == run.linear_iterations) << run.name;
  expect(approx(last.residual_norm, run.final_residual_norm, accuracy * run.final_residual_norm + rounding))
      << run.name;
  expect(approx(last.residual_max, run.final_residual_max, accuracy * run.final_residual_max + rounding))
      << run.name;
}

void expect_same_run(std::string_view name, int saved_residuals = 0) {
  const kinsol::Run& run = find_run(name);
  const Outcome got = solve(run);
  expect(that % got.is_solved == (run.return_name == "KIN_SUCCESS")) << name;
  expect_same_iterations(got, run, run.iterations.size());
  expect_same_result(got, run);
  expect(that % got.residual_evaluations == run.residual_evaluations - saved_residuals) << name;
  expect(that % got.setups == run.preconditioner_setups) << name;
}

const suite<"newton solver and KINSOL"> newton_solver_kinsol_suite = [] {
  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "full steps with every forcing term"_test = [] {
    for (const auto* const name :
         {"bratu_full_newton_choice_1", "bratu_full_newton_choice_2", "bratu_full_newton_constant",
          "bratu_choice_2_parameters", "rosenbrock_full_newton_choice_1", "robertson_full_newton"}) {
      expect_same_run(name);
    }
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") /
      "linear solves that miss their tolerance are good enough"_test = [] {
    expect_same_run("bratu_short_linear_solves");
    expect_same_run("bratu_restarted_gmres");
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "steps of limited length"_test = [] {
    expect_same_run("bratu_limited_step");
    expect_same_run("bratu_five_longest_steps");
    expect(that % solve(find_run("bratu_five_longest_steps")).error == SolveError::line_search_failed);
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "states without a residual"_test = [] {
    expect_same_run("logarithm_full_newton");
    // Each trial state is outside of the domain, so no step is taken.
    expect_same_run("logarithm_far_full_newton");
    expect(that % solve(find_run("logarithm_far_full_newton")).error == SolveError::line_search_failed);
  };

  tag("fn:ansatz::nonlin::Strategy::line_search") / "with every forcing term"_test = [] {
    for (const auto* const name : {"rosenbrock_line_search_choice_1", "rosenbrock_line_search_choice_2",
                                   "rosenbrock_line_search_constant", "robertson_line_search"}) {
      expect_same_run(name);
    }
  };

  tag("fn:ansatz::nonlin::Strategy::line_search") / "lengthens a step that is too short"_test = [] {
    expect_same_run("short_step");
    // KINSOL gives up if it cannot compute the residual during a search. We count this as a
    // residual that is too large, which the third one is here. So nothing changes.
    const kinsol::Run& run = find_run("short_step");
    const Outcome got = solve(run, 3);
    expect(got.is_solved);
    expect_same_iterations(got, run, run.iterations.size());
    expect_same_result(got, run);
  };

  tag("fn:ansatz::nonlin::Strategy::line_search") / "states without a residual"_test = [] {
    // In the first iteration, KINSOL halves the step. Then it tries to lengthen it, but only to the
    // same length, and computes the same residual again. We do not.
    expect_same_run("logarithm_line_search", 1);
    expect_same_run("logarithm_far_line_search");
    expect(that % solve(find_run("logarithm_far_line_search")).error == SolveError::line_search_failed);
  };

  tag("fn:ansatz::nonlin::Strategy::line_search") / "gets stuck near a local minimum"_test = [] {
    // The Jacobian is singular there. From the seventh iteration on, the steps are rounding errors
    // of it, cut to the largest length, so they are not the same in any two programs.
    const kinsol::Run& run = find_run("freudenstein_roth_line_search");
    const Outcome got = solve(run);
    expect(not got.is_solved);
    expect(that % got.error == SolveError::line_search_failed);
    expect_same_iterations(got, run, 6);
    expect(approx(got.last.residual_norm, run.final_residual_norm, accuracy * run.final_residual_norm));
    expect(approx(got.last.residual_max, run.final_residual_max, accuracy * run.final_residual_max));
  };

  tag("fn:ansatz::nonlin::RefreshIfOutdated") / "sets up the preconditioner when KINSOL does"_test = [] {
    expect_same_run("bratu_preconditioned");      // after 10 iterations
    expect_same_run("logarithm_preconditioned");  // after large steps
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "a stuck search is repeated with a new preconditioner"_test = [] {
    expect_same_run("freudenstein_roth_retry");

    // The steps get tiny near a singular Jacobian. From the eighth on, their lengths follow from
    // differences of f that are close to rounding errors, so only the first digits are the same. In
    // the tenth, f = 30 has to fall by about 1e-14. KINSOL finds no such step, sets up the
    // preconditioner, and gets stuck again. We find two more steps, shorter than 1e-7, so the
    // preconditioner is also set up once because of its age. Then we get stuck in the same way.
    const kinsol::Run& run = find_run("freudenstein_roth_preconditioned");
    const Outcome got = solve(run);
    expect(that % got.error == SolveError::line_search_failed);
    expect_same_iterations(got, run, 7);
    expect(that % got.linear_solves[8].setups == 1);
    const std::size_t solves = got.linear_solves.size();
    expect(that % (got.linear_solves[solves - 1].setups - got.linear_solves[solves - 2].setups) == 1)
        << "the last iteration is repeated";
    expect(approx(got.last.residual_norm, run.final_residual_norm, accuracy * run.final_residual_norm));
    expect(approx(got.last.residual_max, run.final_residual_max, accuracy * run.final_residual_max));
  };

  tag("fn:ansatz::nonlin::NewtonSolver::solve") / "too few iterations"_test = [] {
    expect_same_run("bratu_too_few_iterations");
    expect(that % solve(find_run("bratu_too_few_iterations")).error == SolveError::max_iterations);
  };
};
}  // namespace
