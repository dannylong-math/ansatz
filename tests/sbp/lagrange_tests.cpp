#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/sbp/lagrange.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include "all_sizes.hpp"

#include <cstddef>
#include <limits>
#include <tuple>

namespace {
using namespace boost::ut;
using namespace ansatz::sbp;
using ansatz::core::Simd;
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using sbp_support::for_each_size;
using sbp_support::polynomial;

constexpr double tolerance = 32 * std::numeric_limits<double>::epsilon();

// Each is evaluated by the compiler within its default limits.
template <class Rule, std::size_t N>
constexpr SmallVector<double, N> nodes = Rule::template quadrature<N>().nodes;
template <class Rule, std::size_t N>
constexpr SmallMatrix<double, N, N> slopes_at_nodes =
    derivative_matrix(nodes<Rule, N>, nodes<Rule, N>);

// Not nodes, except for the ends.
constexpr SmallVector<double, 5> points{0, 0.03, 0.4, 0.77, 1};
template <class Rule, std::size_t N>
constexpr SmallMatrix<double, 5, N> values_at_points =
    interpolation_matrix(nodes<Rule, N>, points);
template <class Rule, std::size_t N>
constexpr SmallMatrix<double, 5, N> slopes_at_points = derivative_matrix(nodes<Rule, N>, points);

template <std::size_t Rows, std::size_t Columns>
void expect_same(const SmallMatrix<double, Rows, Columns>& got,
                 const SmallMatrix<double, Rows, Columns>& want) {
  for (std::size_t i = 0; i < Rows; ++i) {
    for (std::size_t j = 0; j < Columns; ++j) {
      expect(approx(got[i, j], want[i, j], tolerance)) << i << j;
    }
  }
}

const suite<"lagrange"> lagrange_suite = [] {
  // By hand, from (2x - 1)(x - 1), 4x(1 - x) and x(2x - 1).
  tag("fn:ansatz::sbp::interpolation_matrix") / tag("fn:ansatz::sbp::derivative_matrix") /
      "is right for three equidistant nodes"_test = [] {
    const SmallVector<double, 3> three{0, 0.5, 1};
    expect_same(interpolation_matrix(three, SmallVector<double, 2>{0.25, 1}),
                SmallMatrix<double, 2, 3>({{0.375, 0.75, -0.125}, {0, 0, 1}}));
    expect_same(derivative_matrix(three, SmallVector<double, 2>{0.25, 1}),
                SmallMatrix<double, 2, 3>({{-2, 2, 0}, {1, -4, 3}}));
  };

  tag("fn:ansatz::sbp::interpolation_matrix") / "one node gives a constant"_test = [] {
    const SmallVector<double, 1> one{0.5};
    expect_same(interpolation_matrix(one, points),
                SmallMatrix<double, 5, 1>({{1}, {1}, {1}, {1}, {1}}));
    expect_same(derivative_matrix(one, points), SmallMatrix<double, 5, 1>());
  };

  // A kernel gets the matrices in its own type of number, without a calculation in the run.
  tag("fn:ansatz::sbp::derivative_matrix") / "converts at compile time"_test = []<class Real>() {
    static constexpr SmallMatrix<Real, 4, 4> converted(slopes_at_nodes<Lobatto, 4>);
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        const Real want = Real(static_cast<float>(slopes_at_nodes<Lobatto, 4>[i, j]));
        expect(ansatz::core::all_of(converted[i, j] == want)) << i << j;
      }
    }
  } | std::tuple<float, Simd<float, 8>>{};

  for_each_size([]<class Rule, std::size_t N>(const char* name) {
    tag("fn:ansatz::sbp::interpolation_matrix") / tag("fn:ansatz::sbp::derivative_matrix") /
        "is exact for polynomials"_test = [&] {
      for (int degree = 0; degree < static_cast<int>(N); ++degree) {
        SmallVector<double, N> at_nodes;
        for (std::size_t j = 0; j < N; ++j) {
          at_nodes[j] = polynomial(degree, nodes<Rule, N>[j]).value;
        }
        const SmallVector<double, 5> values = values_at_points<Rule, N> * at_nodes;
        const SmallVector<double, 5> slopes = slopes_at_points<Rule, N> * at_nodes;
        const SmallVector<double, N> slopes_there = slopes_at_nodes<Rule, N> * at_nodes;
        // Steep polynomials react to the rounding of the nodes and points.
        constexpr double value_tolerance = tolerance * N;
        constexpr double slope_tolerance = tolerance * N * N;
        for (std::size_t i = 0; i < 5; ++i) {
          const auto want = polynomial(degree, points[i]);
          expect(approx(values[i], want.value, value_tolerance)) << name << N << degree << i;
          expect(approx(slopes[i], want.slope, slope_tolerance)) << name << N << degree << i;
        }
        for (std::size_t i = 0; i < N; ++i) {
          const double want = polynomial(degree, nodes<Rule, N>[i]).slope;
          expect(approx(slopes_there[i], want, slope_tolerance)) << name << N << degree << i;
        }
      }
    };

    tag("fn:ansatz::sbp::interpolation_matrix") / "is the identity at the nodes, exactly"_test =
        [&] {
      const auto same = interpolation_matrix(nodes<Rule, N>, nodes<Rule, N>);
      for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
          expect(that % same[i, j] == (i == j ? 1.0 : 0.0)) << name << N << i << j;
        }
      }
    };
  });

  // As on the edge of a cell that touches two smaller ones.
  tag("fn:ansatz::sbp::interpolation_matrix") / "goes from a cell to its halves"_test = [] {
    const SmallVector<double, 4>& x = nodes<Lobatto, 4>;
    const SmallVector<double, 4> second_half = 0.5 * x + 0.5 * SmallVector<double, 4>{1, 1, 1, 1};
    const auto to_half = interpolation_matrix(x, second_half);
    SmallVector<double, 4> cubes;
    for (std::size_t i = 0; i < 4; ++i) { cubes[i] = x[i] * x[i] * x[i]; }
    const SmallVector<double, 4> got = to_half * cubes;
    for (std::size_t i = 0; i < 4; ++i) {
      const double want = second_half[i] * second_half[i] * second_half[i];
      expect(approx(got[i], want, tolerance)) << i;
    }
  };
};
}  // namespace
