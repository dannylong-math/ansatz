#include <boost/ut.hpp>
#include <ansatz/linalg/small_lu.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/sbp/time_slab.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {
using namespace boost::ut;
using namespace ansatz::sbp;
using ansatz::linalg::SmallLU;
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;

// Usable by the compiler. With one node, the method is backward Euler: u_dot = (u - u_prev) / dt.
static_assert(TimeSlab<1>().nodes()[0] == 1.0);
static_assert(TimeSlab<1>().derivative()[0, 0] == 1.0);
static_assert(TimeSlab<1>().initial()[0] == 1.0);
static_assert(TimeSlab<1>().final()[0] == 1.0);

// The matrix of a Runge-Kutta method turns derivatives at the nodes into changes since the start of
// the step. So it is the inverse of the matrix of the slab.
template <std::size_t N>
void expect_inverse(const SmallMatrix<double, N, N>& derivative,
                    const SmallMatrix<double, N, N>& runge_kutta) {
  constexpr double tolerance = 1e-14;
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      double product = 0;
      for (std::size_t k = 0; k < N; ++k) product += derivative[i, k] * runge_kutta[k, j];
      expect(approx(product, i == j ? 1.0 : 0.0, tolerance)) << i << j;
    }
  }
}

// One step for u' = rate(t) u.
template <std::size_t N, class Rate>
double step(const TimeSlab<N>& slab, const Rate& rate, double t, double dt, double u) {
  SmallMatrix<double, N, N> a = slab.derivative();
  for (std::size_t i = 0; i < N; ++i) a[i, i] -= dt * rate(t + dt * slab.nodes()[i]);
  SmallLU<double, N> lu;
  expect(not lu.factorize(a)) << fatal;
  SmallVector<double, N> at_nodes;
  lu.solve(u * slab.initial(), at_nodes);
  return slab.final().dot(at_nodes);
}

// The error at time 2 for u' = cos(t) u, which has the solution exp(sin(t)).
template <std::size_t N>
double error(const TimeSlab<N>& slab, int steps) {
  const double dt = 2.0 / steps;
  double u = 1;
  for (int k = 0; k < steps; ++k) {
    u = step(slab, [](double t) { return std::cos(t); }, k * dt, dt, u);
  }
  return std::abs(u - std::exp(std::sin(2.0)));
}

template <class Rule, std::size_t N>
void expect_order(int order) {
  constexpr double tolerance = 0.15;
  const TimeSlab slab{PolynomialOperator<Rule, N>()};
  expect(approx(std::log2(error(slab, 16) / error(slab, 32)), order, tolerance)) << N << "nodes";
}

// Calls check(slab) for each rule with 2 and 3 nodes.
template <class Check>
void for_each_slab(const Check& check) {
  check(TimeSlab<2>());
  check(TimeSlab<3>());
  check(TimeSlab(PolynomialOperator<Gauss, 2>()));
  check(TimeSlab(PolynomialOperator<Gauss, 3>()));
  check(TimeSlab(PolynomialOperator<Lobatto, 2>()));
  check(TimeSlab(PolynomialOperator<Lobatto, 3>()));
}

// The size of the solution of u' = i w u after one slab of length 1 that starts with u = 1. The
// real parts at all nodes come first, then the imaginary ones.
template <std::size_t N>
double oscillation(const TimeSlab<N>& slab, double w) {
  SmallMatrix<double, 2 * N, 2 * N> a;
  SmallVector<double, 2 * N> b;
  for (std::size_t i = 0; i < N; ++i) {
    b[i] = slab.initial()[i];
    for (std::size_t j = 0; j < N; ++j) {
      a[i, j] = slab.derivative()[i, j];
      a[N + i, N + j] = slab.derivative()[i, j];
    }
    a[i, N + i] = w;
    a[N + i, i] = -w;
  }
  SmallLU<double, 2 * N> lu;
  expect(not lu.factorize(a)) << fatal;
  lu.solve(b, b);
  double real = 0;
  double imaginary = 0;
  for (std::size_t j = 0; j < N; ++j) {
    real += slab.final()[j] * b[j];
    imaginary += slab.final()[j] * b[N + j];
  }
  return std::hypot(real, imaginary);
}

// The operator with the ends as its two nodes, but with the later one first.
struct LaterNodeFirst {
  static constexpr int node_count = 2;
  static constexpr int degree = 1;
  [[nodiscard]] static SmallVector<double, 2> nodes() { return {1, 0}; }
  [[nodiscard]] static SmallMatrix<double, 2, 2> derivative() {
    return SmallMatrix<double, 2, 2>({{1, -1}, {1, -1}});
  }
  [[nodiscard]] static SmallVector<double, 2> norm() { return {0.5, 0.5}; }
  [[nodiscard]] static SmallVector<double, 2> left_boundary() { return {0, 1}; }
  [[nodiscard]] static SmallVector<double, 2> right_boundary() { return {1, 0}; }
};

const suite<"time slab"> time_slab_suite = [] {
  tag("fn:ansatz::sbp::TimeSlab") / "is Radau IIA by default"_test = [] {
    expect_inverse(TimeSlab<2>().derivative(),
                   SmallMatrix<double, 2, 2>({{5. / 12, -1. / 12}, {3. / 4, 1. / 4}}));
  };

  tag("fn:ansatz::sbp::TimeSlab") / "is Lobatto IIIC with Lobatto nodes"_test = [] {
    expect_inverse(TimeSlab(PolynomialOperator<Lobatto, 3>()).derivative(),
                   SmallMatrix<double, 3, 3>({{1. / 6, -1. / 3, 1. / 6},
                                              {1. / 6, 5. / 12, -1. / 12},
                                              {1. / 6, 2. / 3, 1. / 6}}));
  };

  tag("fn:ansatz::sbp::TimeSlab") / "Radau has order 2n - 1"_test = [] {
    expect_order<Radau, 2>(3);
    expect_order<Radau, 3>(5);
  };

  tag("fn:ansatz::sbp::TimeSlab") / "Gauss has order 2n - 1"_test = [] {
    expect_order<Gauss, 2>(3);
    expect_order<Gauss, 3>(5);
  };

  tag("fn:ansatz::sbp::TimeSlab") / "Lobatto has order 2n - 2"_test = [] {
    expect_order<Lobatto, 2>(2);
    expect_order<Lobatto, 3>(4);
  };

  // Up to components much faster than the slab can resolve. A method that only stays stable would
  // keep their size.
  tag("fn:ansatz::sbp::TimeSlab") / "damps very stiff components"_test = [] {
    for_each_slab([](const auto& slab) {
      for (int k = 0; k <= 8; ++k) {
        const double rate = std::pow(10, k);
        const double left = step(slab, [&](double) { return -rate; }, 0, 1, 1);
        expect(that % std::abs(left) < std::min(1.0, 10 / rate))
            << slab.nodes().size() << slab.nodes()[0] << "rate=" << rate;
      }
    });
  };

  tag("fn:ansatz::sbp::TimeSlab") / "never amplifies an oscillation"_test = [] {
    for_each_slab([](const auto& slab) {
      for (int k = -14; k <= 26; ++k) {
        const double w = std::pow(1.5, k);  // from 0.003 to 40000
        expect(that % oscillation(slab, w) <= 1 + 1e-14) << slab.nodes().size() << "w=" << w;
      }
    });
  };

  tag("fn:ansatz::sbp::TimeSlab") / "takes any operator, with nodes in any order"_test = [] {
    const auto rate = [](double t) { return std::cos(t); };
    const double want = step(TimeSlab(PolynomialOperator<Lobatto, 2>()), rate, 0, 0.5, 1);
    expect(approx(step(TimeSlab(LaterNodeFirst()), rate, 0, 0.5, 1), want, 1e-14));
  };

  tag("fn:ansatz::sbp::TimeSlab") / "ends with the last node if that is at the end"_test = [] {
    const TimeSlab<3> slab;
    expect(that % slab.final()[0] == 0.0);
    expect(that % slab.final()[1] == 0.0);
    expect(that % slab.final()[2] == 1.0);
  };
};
}  // namespace
