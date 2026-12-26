#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/ode/nonlinear_solver.hpp>

#include "../vector_archetypes.hpp"

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace nonlin = ansatz::nonlin;
namespace ode = ansatz::ode;
using Vector = archetype::DistributedVector;

// Only their types matter, so none of them is defined.
struct Equation {
  using Evaluation = core::Result<void, core::EvaluationError>;
  Evaluation residual(const Vector& u, Vector& out);
  Evaluation jvp_setup(const Vector& u);
  Evaluation jvp(const Vector& u, const Vector& v, Vector& out);
};

struct Scales {
  const Vector* unknowns;
  const Vector* residual;
  double max_step_length;
};
struct Counts {
  int step;
  int linear_iterations;
};
struct StepsOnly {
  int step;
};
template <class Returned, class Statistics>
struct Solver {
  Returned solve(Equation& equation, Vector& u, const Scales& scales);
  [[nodiscard]] const Statistics& last_statistics() const;
};
struct WithoutScales {
  core::Result<void, core::EvaluationError> solve(Equation& equation, Vector& u);
  [[nodiscard]] const Counts& last_statistics() const;
};
enum class OwnError : unsigned char { diverged };

template <class S>
constexpr bool is_solver = ode::NonlinearSolver<S, Equation, Vector>;
static_assert(is_solver<nonlin::NewtonSolver<Vector>>);
static_assert(is_solver<Solver<core::Result<void, OwnError>, Counts>>);
static_assert(not is_solver<Solver<core::Result<int, OwnError>, Counts>>);
static_assert(not is_solver<Solver<bool, Counts>>);
static_assert(not is_solver<Solver<core::Result<void, OwnError>, StepsOnly>>);
static_assert(not is_solver<WithoutScales>);

const suite<"nonlinear solver of a time stepper"> nonlinear_solver_suite = [] {
  tag("fn:ansatz::ode::NonlinearSolver") / "tells which solvers a stepper takes"_test = [] {
    expect(true) << "or this does not compile";
  };
};
}  // namespace
