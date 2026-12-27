// Derivatives of functions that calculate with small vectors and matrices.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/with_derivative.hpp>
#include <ansatz/linalg/small_lu.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include "small_support.hpp"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using ansatz::linalg::SmallLU;
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using small_support::all_types;
using small_support::in_one_lane;
using small_support::lane;
using small_support::lanes;
using small_support::set_lane;

template <class T>
constexpr double tolerance = std::same_as<decltype(lane(T(), 0)), float> ? 2e-6 : 1e-14;

// A different vector in each lane: (1, -2, 2), (2, -3, 3), ...
template <class T>
SmallVector<T, 3> sample() {
  SmallVector<T, 3> x;
  for (int l = 0; l < lanes<T>; ++l) {
    set_lane(x[0], l, 1.0 + l);
    set_lane(x[1], l, -2.0 - l);
    set_lane(x[2], l, 2.0 + l);
  }
  return x;
}

// f = |x| (2 x + w) . x, with w = (1, 0, -1)
template <class T>
T scaled_energy(const SmallVector<T, 3>& x) {
  const SmallVector<T, 3> w{1, 0, -1};
  const SmallVector<T, 3> y = 2 * x + w;
  return x.norm() * y.dot(x);
}

// x . x, with a stated derivative that is wrong on purpose, to see that it is used.
struct SquaredLength {
  template <class X> auto operator()(const X& x) const { return x.dot(x); }
  template <class X> auto derivative(const X& x, const X& dx) const { return 3 * x.dot(dx); }
};

// Compares the derivatives of the solution of n equations, by each number of the matrix, with a
// formula.
template <class T, std::size_t n>
void check_solve() {
  // For f = c . x with A x = b, the derivative by A_ij is -z_i x_j, where A^T z = c.
  SmallVector<T, n> b;
  SmallVector<T, n> c;
  for (std::size_t i = 0; i < n; ++i) {
    b[i] = static_cast<T>(i + 1);
    c[i] = static_cast<T>((i * i) % 3) - 1;
  }
  const auto solve = [](const auto& entry, const SmallVector<T, n>& right) {
    SmallMatrix<T, n, n> a;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) { a[i, j] = entry(i, j); }
    }
    SmallLU<T, n> lu;
    SmallVector<T, n> x;
    if (not core::any_of(lu.factorize(a))) { lu.solve(right, x); }
    return x;
  };
  // Large on the diagonal, but with the rows in another order in each lane.
  SmallVector<T, n * n> entries;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      for (int l = 0; l < lanes<T>; ++l) {
        const std::size_t row = (3 * i + static_cast<std::size_t>(l) + 1) % n;
        const auto small = static_cast<double>((row + 2 * j) % 3);
        set_lane(entries[i * n + j], l, row == j ? 8.0 : small);
      }
    }
  }
  const auto f = [&](const SmallVector<T, n * n>& a) {
    return solve([&](std::size_t i, std::size_t j) { return a[i * n + j]; }, b).dot(c);
  };
  const auto slopes = core::gradient(f, entries);
  const auto x = solve([&](std::size_t i, std::size_t j) { return entries[i * n + j]; }, b);
  const auto z = solve([&](std::size_t i, std::size_t j) { return entries[j * n + i]; }, c);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      for (int l = 0; l < lanes<T>; ++l) {
        const double want = -double{lane(z[i], l)} * lane(x[j], l);
        expect(approx(lane(slopes[i * n + j], l), want, tolerance<T>))
            << "lane=" << l << i << j;
      }
    }
  }
}

// Expects the first and second derivative of a function of one number that returns a vector.
//
// Its lanes are at 2, 3, ... The other arguments are functions of an index and such a number.
template <class T, class Function, class First, class Second>
void check_along(const Function& f, const First& first, const Second& second) {
  T p = 0;
  for (int l = 0; l < lanes<T>; ++l) { set_lane(p, l, 2.0 + l); }
  const auto slope = [&](const T& at) { return core::jvp(f, at, T(1)).derivative; };
  const auto [once, twice] = core::jvp(slope, p, T(1));
  for (int l = 0; l < lanes<T>; ++l) {
    for (std::size_t i = 0; i < 3; ++i) {
      const double allowed = 100 * tolerance<T>;
      expect(approx(lane(once[i], l), first(i, 2.0 + l), allowed)) << "lane=" << l << "i=" << i;
      expect(approx(lane(twice[i], l), second(i, 2.0 + l), allowed)) << "lane=" << l << "i=" << i;
    }
  }
}

const suite<"small derivatives"> small_derivatives_suite = [] {
  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::linalg::SmallVector") /
      "differentiates sums, products and norms of small vectors"_test = []<class T>() {
        const auto x = sample<T>();
        const auto slopes = core::gradient([](const auto& at) { return scaled_energy(at); }, x);
        for (int l = 0; l < lanes<T>; ++l) {
          const double a = 1.0 + l;
          const double b = -2.0 - l;
          const double c = 2.0 + l;
          const double norm = std::sqrt(a * a + b * b + c * c);
          const double q = 2 * norm * norm + a - c;
          const double allowed = tolerance<T> * norm * q;
          expect(approx(lane(slopes[0], l), a / norm * q + norm * (4 * a + 1), allowed));
          expect(approx(lane(slopes[1], l), b / norm * q + norm * 4 * b, allowed));
          expect(approx(lane(slopes[2], l), c / norm * q + norm * (4 * c - 1), allowed));
        }
      } | all_types{};

  tag("fn:ansatz::core::jvp") / tag("fn:ansatz::linalg::SmallVector") /
      "differentiates a function with small vectors twice"_test = []<class T>() {
        // f = (x . x)^2 has the gradient 4 (x . x) x, and that the derivative
        // 8 (x . d) x + 4 (x . x) d along d.
        const auto f = [](const SmallVector<T, 3>& x) { return x.dot(x) * x.dot(x); };
        const auto slope = [&](const SmallVector<T, 3>& x) { return core::gradient(f, x); };
        const auto x = sample<T>();
        const auto [first, second] = core::jvp(slope, x, {0, 1, 0});
        for (int l = 0; l < lanes<T>; ++l) {
          const double b = -2.0 - l;
          const double square = 2 * b * b + (1.0 + l) * (1.0 + l);
          const double size = 20 * square;
          for (std::size_t i = 0; i < 3; ++i) {
            const double xi = lane(x[i], l);
            expect(approx(lane(first[i], l), 4 * square * xi, tolerance<T> * size));
            expect(approx(lane(second[i], l), 8 * b * xi + (i == 1 ? 4 * square : 0),
                          tolerance<T> * size));
          }
        }
      } | all_types{};

  tag("fn:ansatz::core::jacobian") / tag("fn:ansatz::linalg::SmallMatrix::apply") /
      "the derivative of a product is the matrix"_test = []<class T>() {
        const SmallMatrix<T, 2, 3> a({{1, 2, 3}, {4, 5, 6}});
        const auto product = [&](const SmallVector<T, 3>& x) {
          return a * x;
        };
        const SmallMatrix slopes = core::jacobian(product, sample<T>());
        static_assert(std::same_as<decltype(slopes), const SmallMatrix<T, 2, 3>>);
        for (std::size_t i = 0; i < 2; ++i) {
          for (std::size_t j = 0; j < 3; ++j) {
            expect(core::all_of(slopes[i, j] == a[i, j])) << i << j;
          }
        }
      } | all_types{};

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::WithDerivative") /
      "uses the stated derivative of a function of a small vector"_test = []<class T>() {
        const auto x = sample<T>();
        const auto slopes = core::gradient(core::WithDerivative{SquaredLength{}}, x);
        for (std::size_t i = 0; i < 3; ++i) { expect(core::all_of(slopes[i] == 3 * x[i])) << i; }
      } | all_types{};

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::linalg::SmallMatrix") /
      "differentiates by a matrix"_test = []<class T>() {
        // The derivative of x . (a x) by a_ij is x_i x_j.
        const auto x = sample<T>();
        const auto f = [&](const SmallMatrix<T, 3, 3>& a) { return x.dot(a * x); };
        const SmallMatrix<T, 3, 3> start({{1, 2, 3}, {4, 5, 6}, {7, 8, 9}});
        const auto slopes = core::gradient(f, start);
        for (std::size_t i = 0; i < 3; ++i) {
          for (std::size_t j = 0; j < 3; ++j) {
            expect(core::all_of(slopes[i, j] == x[i] * x[j])) << i << j;
          }
        }
      } | all_types{};

  tag("fn:ansatz::core::jvp") / tag("fn:ansatz::linalg::SmallMatrix") /
      tag("fn:ansatz::linalg::outer") / "differentiates sums and products of matrices"_test =
      []<class T>() {
        // f = x x^T - x_0 a has the derivative x d^T + d x^T - d_0 a along d.
        const SmallMatrix<T, 3, 3> a({{1, 2, 3}, {4, 5, 6}, {7, 8, 9}});
        const auto f = [&](const SmallVector<T, 3>& x) { return outer(x, x) - x[0] * a; };
        const auto x = sample<T>();
        const SmallVector<T, 3> d{2, 1, -1};
        const auto slopes = core::jvp(f, x, d).derivative;
        for (std::size_t i = 0; i < 3; ++i) {
          for (std::size_t j = 0; j < 3; ++j) {
            const T want = x[i] * d[j] + d[i] * x[j] - 2 * a[i, j];
            expect(core::all_of(slopes[i, j] == want)) << i << j;
          }
        }
      } | all_types{};

  // Enzyme 0.0.263 is easily wrong about constants of which some are replaced. The next tests fail
  // with it if the conversion to another type of number is a loop.
  static constexpr SmallMatrix<double, 3, 3> constants({{0, 1, 2}, {3, 1, -1}, {1, 4, 1}});

  tag("fn:ansatz::core::jvp") / tag("fn:ansatz::linalg::SmallVector") /
      "differentiates a constant vector with a replaced value"_test = []<class T>() {
        static constexpr SmallVector<double, 3> numbers{0, 1, 2};
        // (p + 1) (p, 1, 2)
        const auto f = [](const T& p) {
          SmallVector<T, 3> x(numbers);
          x[0] = p;
          return SmallVector<T, 3>(p * x + x);
        };
        check_along<T>(
            f, [](std::size_t i, double p) { return i == 0 ? 2 * p + 1 : static_cast<double>(i); },
            [](std::size_t i, double) { return i == 0 ? 2.0 : 0.0; });
      } | all_types{};

  tag("fn:ansatz::core::jvp") / tag("fn:ansatz::linalg::SmallMatrix") /
      "differentiates a constant matrix with a replaced number"_test = []<class T>() {
        // The product with (p, p^2, 1) is (2 p^2 + 2, 3 p + p^2 - 1, p + 4 p^2 + 1).
        const auto f = [](const T& p) {
          SmallMatrix<T, 3, 3> a(constants);
          a[0, 0] = p;
          return a * SmallVector<T, 3>{p, p * p, 1};
        };
        check_along<T>(
            f, [](std::size_t i, double p) { return std::array{4 * p, 3 + 2 * p, 1 + 8 * p}[i]; },
            [](std::size_t i, double) { return std::array{4.0, 2.0, 8.0}[i]; });
      } | all_types{};

  tag("fn:ansatz::core::jvp") / tag("fn:ansatz::linalg::SmallLU") /
      "differentiates a solve with a constant matrix and a replaced number"_test = []<class T>() {
        // With d = 5 p + 18, the solution is (-10.5, 3 - 1.5 p, 7.5 + 8.5 p) / d.
        const auto f = [](const T& p) {
          SmallMatrix<T, 3, 3> a(constants);
          a[0, 0] = p;
          SmallLU<T, 3> lu;
          SmallVector<T, 3> x;
          if (not core::any_of(lu.factorize(a))) { lu.solve({1, -2, T(0.5)}, x); }
          return x;
        };
        static constexpr std::array factors{52.5, -42.0, 115.5};
        check_along<T>(
            f,
            [](std::size_t i, double p) { return factors[i] / ((5 * p + 18) * (5 * p + 18)); },
            [](std::size_t i, double p) {
              return -10 * factors[i] / ((5 * p + 18) * (5 * p + 18) * (5 * p + 18));
            });
      } | all_types{};

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::linalg::SmallLU") /
      "differentiates a solve by each number of the matrix"_test = []<class T>() {
        check_solve<T, 2>();  // the compiler treats short loops in another way
        check_solve<T, 4>();
      } | all_types{};

  tag("fn:ansatz::core::jvp") / tag("fn:ansatz::linalg::SmallLU") /
      "differentiates a solve twice"_test = []<class T>() {
        // With A = (p 1; 2 3) and b = (1, 0), the first unknown is 3 / d, where d = 3 p - 2.
        const auto first_unknown = [](const T& p) {
          SmallMatrix<T, 2, 2> a({{0, 1}, {2, 3}});
          a[0, 0] = p;
          SmallLU<T, 2> lu;
          SmallVector<T, 2> x;
          if (not core::any_of(lu.factorize(a))) { lu.solve({1, 0}, x); }
          return x[0];
        };
        T p = 0;
        for (int l = 0; l < lanes<T>; ++l) { set_lane(p, l, 1.0 + 2 * l); }  // exchanged in lane 0
        const auto slope = [&](const T& at) { return core::gradient(first_unknown, at); };
        const auto [first, second] = core::jvp(slope, p, T(1));
        for (int l = 0; l < lanes<T>; ++l) {
          const double d = 3 * (1.0 + 2 * l) - 2;
          expect(approx(lane(first, l), -9 / (d * d), 100 * tolerance<T>)) << "lane=" << l;
          expect(approx(lane(second, l), 54 / (d * d * d), 100 * tolerance<T>)) << "lane=" << l;
        }
      } | all_types{};

  // Enzyme's derivatives count as finite for the compiler, which then removes ordinary checks.
  tag("fn:ansatz::linalg::SmallLU::factorize") / tag("fn:ansatz::core::jacobian") /
      "notices a jacobian that is not finite"_test = []<class T>() {
        for (int where = 0; where < lanes<T>; ++where) {
          const auto expect_singular = [&]<std::size_t n>(const auto& f, SmallVector<T, n> x) {
            const SmallMatrix<T, n, n> a = core::jacobian(f, x);
            SmallLU<T, n> lu;
            const auto singular = lu.factorize(a);
            const auto finite = core::is_finite(a);
            for (int l = 0; l < lanes<T>; ++l) {
              expect(that % lane(singular, l) == (l == where)) << "lane=" << l << "n=" << n;
              expect(that % lane(finite, l) == (l != where)) << "lane=" << l << "n=" << n;
            }
          };
          const auto log = [](const auto& x) { return SmallVector<T, 1>{core::log(x[0])}; };
          const auto root = [](const auto& x) { return SmallVector<T, 1>{core::sqrt(x[0])}; };
          expect_singular(log, SmallVector<T, 1>{in_one_lane<T>(0, where, 4)});
          expect_singular(root, SmallVector<T, 1>{in_one_lane<T>(-1, where, 4)});
          const auto first = [](const auto& x) {
            return SmallVector<T, 2>{core::log(x[0]) + x[1], x[0] - x[1]};
          };
          const auto second = [](const auto& x) {
            return SmallVector<T, 2>{x[0] + core::sqrt(x[1]), x[0] - x[1]};
          };
          expect_singular(first, SmallVector<T, 2>{in_one_lane<T>(0, where, 4), 1});
          expect_singular(second, SmallVector<T, 2>{1, in_one_lane<T>(-1, where, 4)});
        }
      } | all_types{};

  tag("fn:ansatz::linalg::SmallVector::weighted_max_norm") / tag("fn:ansatz::core::gradient") /
      "keeps a derivative that is NaN"_test = []<class T>() {
        const auto f = [](const SmallVector<T, 2>& x) { return core::sqrt(x[0]) + 3 * x[1]; };
        for (int where = 0; where < lanes<T>; ++where) {
          const SmallVector<T, 2> x{in_one_lane<T>(-1, where, 4), 1};
          const T norm = core::gradient(f, x).weighted_max_norm({1, 2});
          const auto is_nan = core::is_nan(norm);
          for (int l = 0; l < lanes<T>; ++l) {
            expect(that % lane(is_nan, l) == (l == where)) << "lane=" << l;
          }
        }
      } | all_types{};
};
}  // namespace
