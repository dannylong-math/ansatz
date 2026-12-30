// The code shown in website/src/content/docs/guides/linalg.mdx, between the markers //! [tag].

#include <boost/ut.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>

#include <cmath>
#include <tuple>
//! [newton]
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/linalg/small_lu.hpp>

namespace core = ansatz::core;
namespace linalg = ansatz::linalg;

// Moves x closer to a solution of f(x) = 0.
template <class Real, std::size_t N, class Function>
core::EvaluationError newton_step(const Function& f, linalg::SmallVector<Real, N>& x) {
  const linalg::SmallMatrix<Real, N, N> slopes = core::jacobian(f, x);
  linalg::SmallLU<Real, N> lu;
  if (core::any_of(lu.factorize(slopes))) return core::EvaluationError::inner_solve_failed;
  linalg::SmallVector<Real, N> step;
  lu.solve(f(x), step);
  x -= step;
  return core::EvaluationError::none;
}
//! [newton]

namespace {
using namespace boost::ut;

const suite<"linalg guide, small"> linalg_small_guide_suite = [] {
  tag("fn:ansatz::linalg::SmallLU") / "Newton's method finds where two curves meet"_test =
      []<class Real>() {
        // The circle x^2 + y^2 = 4 and the line x = y.
        using Vector = linalg::SmallVector<Real, 2>;
        const auto f = [](const Vector& x) { return Vector{x.dot(x) - 4, x[0] - x[1]}; };
        Vector x{1, 2};
        for (int i = 0; i < 6; ++i) {
          expect(newton_step(f, x) == core::EvaluationError::none);
        }
        expect(core::all_of(core::abs(x[0] - std::sqrt(2.0)) < 1e-14));
        expect(core::all_of(core::abs(x[1] - std::sqrt(2.0)) < 1e-14));

        x = {};
        expect(newton_step(f, x) == core::EvaluationError::inner_solve_failed);
      } | std::tuple<double, core::Simd<double, 4>>{};
};
}  // namespace
