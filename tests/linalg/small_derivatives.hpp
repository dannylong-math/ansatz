// Derivatives of functions that calculate with small vectors and matrices.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/with_derivative.hpp>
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
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using small_support::all_types;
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
};
}  // namespace
