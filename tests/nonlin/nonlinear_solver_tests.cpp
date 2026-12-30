#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/conjugate_gradient.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/idr.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include "../vector_archetypes.hpp"
#include "equations.hpp"

#include <cmath>
#include <string>
#include <type_traits>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;
using nonlin::SolveError;
using Vector = archetype::DistributedVector;

// Declares what an equation needs, except that one function may have the wrong result.
enum class Part { none, residual, jvp_setup, jvp, precondition };
template <Part wrong>
struct Equation {
  template <Part part>
  using Returned = std::conditional_t<part == wrong, bool, Evaluation>;
  Returned<Part::residual> residual(const Vector& u, Vector& out);
  Returned<Part::jvp_setup> jvp_setup(const Vector& u);
  Returned<Part::jvp> jvp(const Vector& u, const Vector& v, Vector& out);
};
template <Part wrong>
struct Preconditioned : Equation<wrong> {
  std::conditional_t<wrong == Part::precondition, bool, Evaluation> precondition(const Vector& r, Vector& z);
};
static_assert(nonlin::NonlinearEquation<Equation<Part::none>, Vector>);
static_assert(not nonlin::NonlinearEquation<Equation<Part::residual>, Vector>);
static_assert(not nonlin::NonlinearEquation<Equation<Part::jvp_setup>, Vector>);
static_assert(not nonlin::NonlinearEquation<Equation<Part::jvp>, Vector>);
static_assert(not nonlin::NonlinearEquation<Preconditioned<Part::jvp>, Vector>);

static_assert(nonlin::NonlinearEquation<Preconditioned<Part::none>, Vector>);
static_assert(nonlin::PreconditionedEquation<Preconditioned<Part::none>, Vector>);
static_assert(not nonlin::PreconditionedEquation<Equation<Part::none>, Vector>);
static_assert(not nonlin::NonlinearEquation<Preconditioned<Part::precondition>, Vector>,
              "a preconditioner that cannot be used is a mistake, and must not be left out silently");

template <class Returned, class Base>
struct WithSetup : Base {
  Returned precondition_setup(const Vector& u);
};
static_assert(nonlin::PreconditionerSetup<WithSetup<Evaluation, Preconditioned<Part::none>>, Vector>);
static_assert(nonlin::NonlinearEquation<WithSetup<Evaluation, Preconditioned<Part::none>>, Vector>);
static_assert(not nonlin::NonlinearEquation<WithSetup<bool, Preconditioned<Part::none>>, Vector>);
static_assert(not nonlin::NonlinearEquation<WithSetup<Evaluation, Equation<Part::none>>, Vector>,
              "a setup without a preconditioner is a mistake");

// An operator, and a solver with errors of its own.
struct Operator {
  Evaluation apply(const Vector& x, Vector& y);
};
enum class DirectSolveError : unsigned char { singular };
template <class Returned, class Statistics>
struct Direct {
  Returned solve(Operator& a, const Vector& b, Vector& x, double tolerance, const Vector* scale);
  Returned solve(Operator& a, Operator& p, const Vector& b, Vector& x, double tolerance, const Vector* scale);
  const Statistics& last_statistics() const;
};
struct NoSteps {
  double initial_residual_norm;
  double residual_norm;
};
struct NoNorm {
  int step;
  double initial_residual_norm;
};
struct NoInitialNorm {
  int step;
  double residual_norm;
};
using Status = core::Result<void, DirectSolveError>;
template <class S>
constexpr bool is_linear_solver = nonlin::LinearSolver<S, Operator, Operator, Vector>;
static_assert(is_linear_solver<linalg::Gmres<Vector>>);
static_assert(is_linear_solver<linalg::ConjugateGradient<Vector>>);
static_assert(is_linear_solver<linalg::Idr<Vector>>);
static_assert(is_linear_solver<Direct<Status, linalg::LinearSolveStatistics>>);
static_assert(not is_linear_solver<Direct<core::Result<int, DirectSolveError>, linalg::LinearSolveStatistics>>);
static_assert(not is_linear_solver<Direct<bool, linalg::LinearSolveStatistics>>);
static_assert(not is_linear_solver<Direct<Status, NoSteps>>);
static_assert(not is_linear_solver<Direct<Status, NoNorm>>);
static_assert(not is_linear_solver<Direct<Status, NoInitialNorm>>);

const suite<"nonlinear solver"> nonlinear_solver_suite = [] {
  tag("fn:ansatz::nonlin::to_string") / "errors have names"_test = [] {
    const auto name = [](SolveError error) { return std::string(to_string(error)); };
    expect(that % name(SolveError::max_iterations) == std::string("max_iterations"));
    expect(that % name(SolveError::line_search_failed) == std::string("line_search_failed"));
    expect(that % name(SolveError::step_too_small) == std::string("step_too_small"));
    expect(that % name(SolveError::linear_solve_failed) == std::string("linear_solve_failed"));
    expect(that % name(SolveError::evaluation_failed) == std::string("evaluation_failed"));
  };

  tag("fn:ansatz::nonlin::NonlinearSolveStatistics") / "an unknown residual is not a small one"_test = [] {
    const nonlin::NonlinearSolveStatistics statistics;
    expect(std::isnan(statistics.residual_max));
    expect(std::isnan(statistics.residual_norm));
  };

  tag("fn:ansatz::nonlin::NonlinearEquation") / "the equation for tests of solvers is right"_test = [] {
    static_assert(nonlin::NonlinearEquation<CircleAndHyperbola, linalg::Vector<double>>);
    const core::Context<> context;
    core::MemoryRegistry<> registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 2}));
    const auto create = [&](double x, double y) {
      auto vector = layout.create_vector<double>(core::Lifetime::persistent);
      CircleAndHyperbola::set(vector, x, y);
      return vector;
    };
    registry.allocate();
    CircleAndHyperbola equation{.unit = 10};
    const auto u = create(5, 2);
    auto out = create(0, 0);
    expect(bool(equation.residual(u, out)));
    expect(that % out.values()[0] == 40.0) << "10 (25 + 4 - 25)";
    expect(that % out.values()[1] == -2.0);
    expect(bool(equation.jvp_setup(u)));
    expect(bool(equation.jvp(u, create(3, 7), out)));
    expect(that % out.values()[0] == 580.0) << "10 (2 5 3 + 2 2 7)";
    expect(that % out.values()[1] == 41.0) << "5 7 + 2 3";
    expect(bool(equation.residual(create(4, 3), out)));
    expect(that % out.max_norm() == 0.0);
  };
};
}  // namespace
