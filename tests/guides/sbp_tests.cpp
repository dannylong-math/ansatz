// The code shown in website/src/content/docs/guides/sbp.mdx, between the markers //! [tag].

#include <boost/ut.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>

#include <cmath>
#include <tuple>
//! [integrate]
#include <ansatz/sbp/quadrature.hpp>

#include <cstddef>

namespace sbp = ansatz::sbp;

// The integral of f from a to a + h, exact for polynomials up to degree 7.
template <class Function>
double integrate(const Function& f, double a, double h) {
  constexpr auto rule = sbp::Gauss::quadrature<4>();
  double sum = 0;
  for (std::size_t i = 0; i < 4; ++i) sum += h * rule.weights[i] * f(a + h * rule.nodes[i]);
  return sum;
}
//! [integrate]

//! [interpolate]
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/sbp/lagrange.hpp>

namespace linalg = ansatz::linalg;

// Values at 4 Gauss points, from those at 3 Lobatto nodes.
template <class Real>
linalg::SmallVector<Real, 4> at_points(const linalg::SmallVector<Real, 3>& at_nodes) {
  constexpr auto nodes = sbp::Lobatto::quadrature<3>().nodes;
  constexpr auto points = sbp::Gauss::quadrature<4>().nodes;
  constexpr linalg::SmallMatrix<Real, 4, 3> matrix(sbp::interpolation_matrix(nodes, points));
  return matrix * at_nodes;
}
//! [interpolate]

//! [own-operator]
#include <ansatz/sbp/line_operator.hpp>

// Finite differences on three nodes: central in the middle, one-sided at the ends.
struct FiniteDifferences {
  static constexpr int node_count = 3;
  static constexpr int degree = 1; // exact for straight lines

  static linalg::SmallVector<double, 3> nodes() { return {0, 0.5, 1}; }
  static linalg::SmallMatrix<double, 3, 3> derivative() {
    return linalg::SmallMatrix<double, 3, 3>({{-2, 2, 0}, {-1, 0, 1}, {0, -2, 2}});
  }
  static linalg::SmallVector<double, 3> norm() { return {0.25, 0.5, 0.25}; }
  static linalg::SmallVector<double, 3> left_boundary() { return {1, 0, 0}; }
  static linalg::SmallVector<double, 3> right_boundary() { return {0, 0, 1}; }
};
static_assert(sbp::SbpOperator1D<FiniteDifferences>);
//! [own-operator]

//! [slab]
#include <ansatz/linalg/small_lu.hpp>
#include <ansatz/sbp/time_slab.hpp>

// The solution of u' = rate * u at time dt, if it is u_prev at time 0.
template <std::size_t N>
double step(const sbp::TimeSlab<N>& slab, double rate, double dt, double u_prev) {
  linalg::SmallMatrix<double, N, N> a = slab.derivative();
  for (std::size_t i = 0; i < N; ++i) a[i, i] -= dt * rate;
  linalg::SmallLU<double, N> lu;
  if (lu.factorize(a)) return std::nan("");
  linalg::SmallVector<double, N> u; // the solution at each node
  lu.solve(u_prev * slab.initial(), u);
  return slab.final().dot(u);
}
//! [slab]

#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/testing.hpp>

namespace {
using namespace boost::ut;

const suite<"sbp guide"> sbp_guide_suite = [] {
  tag("fn:ansatz::sbp::Gauss") / "integrates a polynomial"_test = [] {
    const double got = integrate([](double x) { return std::pow(x, 7); }, 1, 2);
    expect(approx(got, 820.0, 1e-11));  // (3^8 - 1) / 8
  };

  tag("fn:ansatz::sbp::interpolation_matrix") / "evaluates a parabola at the points"_test =
      []<class Real>() {
        const auto values = at_points(linalg::SmallVector<Real, 3>{0, 0.25F, 1});  // x^2
        const auto points = sbp::Gauss::quadrature<4>().nodes;
        for (std::size_t i = 0; i < 4; ++i) {
          const Real want(static_cast<float>(points[i] * points[i]));
          expect(ansatz::core::all_of(ansatz::core::abs(values[i] - want) < Real(1e-6F))) << i;
        }
      } | std::tuple<float, ansatz::core::Simd<float, 4>>{};

  tag("fn:ansatz::sbp::testing::check_operator") / "accepts the operator of the guide"_test = [] {
    //! [check]
    const auto result = sbp::testing::check_operator(FiniteDifferences());
    expect(static_cast<bool>(result)) << (result ? "" : result.error().message);
    //! [check]
  };

  tag("fn:ansatz::sbp::TimeSlab") / "follows an exponential"_test = [] {
    //! [slab-use]
    const double radau = step(sbp::TimeSlab<3>(), -1, 0.1, 1);
    const sbp::TimeSlab lobatto_slab{sbp::PolynomialOperator<sbp::Lobatto, 3>()};
    const double lobatto = step(lobatto_slab, -1, 0.1, 1);
    //! [slab-use]
    expect(approx(radau, std::exp(-0.1), 1e-9));
    expect(approx(lobatto, std::exp(-0.1), 1e-7));
  };
};
}  // namespace
