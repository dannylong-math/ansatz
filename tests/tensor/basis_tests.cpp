#include <boost/ut.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>

#include "../sbp/all_sizes.hpp"

#include <cstddef>
#include <tuple>

namespace {
using namespace boost::ut;
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using ansatz::sbp::Gauss;
using ansatz::sbp::Lobatto;
using ansatz::sbp::PolynomialOperator;
using ansatz::sbp::Radau;
using ansatz::tensor::Basis1D;
using ansatz::tensor::LagrangeBasis;
using sbp_support::polynomial;

constexpr double tolerance = 1e-13;

// A basis with the given numbers of nodes and points, and matrices of the size Rows x Columns.
template <int Nodes, int Points, bool Collocated, std::size_t Rows, std::size_t Columns>
struct Basis {
  static constexpr int node_count = Nodes;
  static constexpr int point_count = Points;
  static constexpr bool is_collocated = Collocated;
  static constexpr SmallMatrix<double, Rows, Columns> interpolation() { return {}; }
  static constexpr SmallMatrix<double, Rows, Columns> derivative() { return {}; }
  static constexpr SmallVector<double, Rows> weights() { return {}; }
};

static_assert(Basis1D<Basis<2, 3, false, 3, 2>>);
static_assert(Basis1D<Basis<2, 2, true, 2, 2>>);
static_assert(not Basis1D<Basis<2, 3, false, 2, 3>>, "one row for each point, not for each node");
static_assert(not Basis1D<Basis<2, 3, true, 3, 2>>, "the points cannot be the nodes");
static_assert(not Basis1D<int>);

// Operators on a line can be used without a wrapper.
static_assert(Basis1D<PolynomialOperator<Lobatto, 4>>);
static_assert(Basis1D<PolynomialOperator<Gauss, 1>>);

static_assert(Basis1D<LagrangeBasis<Lobatto, 3, Gauss, 5>>);
static_assert(not LagrangeBasis<Lobatto, 3, Gauss, 5>::is_collocated);
static_assert(not LagrangeBasis<Lobatto, 3, Gauss, 3>::is_collocated);
static_assert(not LagrangeBasis<Lobatto, 3, Lobatto, 4>::is_collocated);
static_assert(LagrangeBasis<Lobatto, 3, Lobatto, 3>::is_collocated);

const suite<"tensor basis"> basis_suite = [] {
  // More points than nodes, fewer, as many, and one node.
  tag("fn:ansatz::tensor::LagrangeBasis") / "evaluates and integrates polynomials"_test =
      []<class Basis>() {
        constexpr std::size_t n = Basis::node_count;
        constexpr std::size_t q = Basis::point_count;
        const auto& nodes = Basis::nodes();
        const auto& points = Basis::points();
        for (int degree = 0; degree < static_cast<int>(n); ++degree) {
          for (std::size_t i = 0; i < q; ++i) {
            double value = 0;
            double slope = 0;
            for (std::size_t j = 0; j < n; ++j) {
              const double u = polynomial(degree, nodes[j]).value;
              value += Basis::interpolation()[i, j] * u;
              slope += Basis::derivative()[i, j] * u;
            }
            expect(approx(value, polynomial(degree, points[i]).value, tolerance))
                << "degree=" << degree << "point=" << i;
            expect(approx(slope, polynomial(degree, points[i]).slope, 10 * tolerance))
                << "degree=" << degree << "point=" << i;
          }
        }
        double sum = 0;
        double moment = 0;
        for (std::size_t i = 0; i < q; ++i) {
          sum += Basis::weights()[i];
          moment += Basis::weights()[i] * points[i];
        }
        expect(approx(sum, 1.0, tolerance));
        expect(approx(moment, 0.5, tolerance));
      } |
      std::tuple<LagrangeBasis<Lobatto, 3, Gauss, 5>, LagrangeBasis<Radau, 4, Gauss, 2>,
                 LagrangeBasis<Lobatto, 4, Lobatto, 4>, LagrangeBasis<Gauss, 1, Gauss, 2>>{};
};
}  // namespace
