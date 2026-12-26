#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../vector_archetypes.hpp"
#include "krylov_problems.hpp"

#include <string>
#include <vector>

namespace {
using namespace boost::ut;
namespace linalg = ansatz::linalg;
using linalg::LinearSolveError;
using Vector = linalg::Vector<double>;

static_assert(linalg::LinearOperator<Matrix, Vector>);
static_assert(linalg::LinearOperator<const linalg::SmallMatrix<double, 2, 3>,
                                     linalg::SmallVector<double, 3>, linalg::SmallVector<double, 2>>);
static_assert(not linalg::LinearOperator<Vector, Vector>);
static_assert(linalg::KrylovVector<Vector, float>);
static_assert(linalg::KrylovVector<archetype::DistributedVector>);
static_assert(not linalg::KrylovVector<archetype::Vector<>>);

const suite<"linear solver"> linear_solver_suite = [] {
  tag("fn:ansatz::linalg::to_string") / "errors have names"_test = [] {
    expect(that % std::string(to_string(LinearSolveError::max_iterations)) ==
           std::string("max_iterations"));
    expect(that % std::string(to_string(LinearSolveError::breakdown)) == std::string("breakdown"));
    expect(that % std::string(to_string(LinearSolveError::stagnation)) == std::string("stagnation"));
    expect(that % std::string(to_string(LinearSolveError::evaluation_failed)) ==
           std::string("evaluation_failed"));
  };

  tag("fn:ansatz::linalg::LinearOperator") / "the matrix for tests of solvers is right"_test = [] {
    System system(3);
    system.set(system.x, {1, 2, 3});
    Matrix a = transport(3);
    expect(bool(a.apply(system.x, system.b)));
    constexpr double tolerance = 1e-14;
    expect(approx(system.b.values()[0], 2.1 - 1.4, tolerance));
    expect(approx(system.b.values()[1], -1.3 + 4.2 - 2.1, tolerance));
    expect(approx(system.b.values()[2], -2.6 + 6.3, tolerance));
    expect(that % a.residual(system.b, system.x) < tolerance);
    system.b.values()[1] += 4;
    expect(approx(a.residual(system.b, system.x), 4.0, tolerance));
  };
};
}  // namespace
