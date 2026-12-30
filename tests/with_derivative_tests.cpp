#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/with_derivative.hpp>

#include <array>
#include <cmath>
#include <tuple>

#include "derivative_error.hpp"

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::gradient;
using core::jvp;
using core::Simd;
using core::WithDerivative;
using derivative_checks::is_single;
using derivative_checks::lane_of;
using derivative_checks::lanes;

constexpr double tolerance = 1e-12;

// States three times its derivative, so that a result tells where it comes from.
struct TripledSquare {
  template <class Real>
  Real operator()(Real x) const { return x * x; }

  template <class Real>
  Real derivative(Real x, Real dx) const { return 3 * (2 * x * dx); }
};
constexpr WithDerivative tripled_square{TripledSquare{}};

// (x y, y^2), with the derivative tripled.
struct TripledProducts {
  template <class Real>
  using Pair = std::array<Real, 2>;

  template <class Real>
  Pair<Real> operator()(const Pair<Real>& x) const { return {x[0] * x[1], x[1] * x[1]}; }

  template <class Real>
  Pair<Real> derivative(const Pair<Real>& x, const Pair<Real>& dx) const {
    return {3 * (dx[0] * x[1] + x[0] * dx[1]), 6 * x[1] * dx[1]};
  }
};
constexpr WithDerivative tripled_products{TripledProducts{}};

// Its derivative uses the value, which is given to it.
struct DoubledExp {
  template <class Real>
  Real operator()(Real x) const { return core::exp(x); }

  template <class Real>
  Real derivative(Real /*x*/, Real dx, Real value) const { return 2 * value * dx; }
};
constexpr WithDerivative doubled_exp{DoubledExp{}};

// (x y, y^2), with the derivative tripled, and its transpose multiplied by 5.
struct ProductsBothWays : TripledProducts {
  template <class Real>
  Pair<Real> transposed_derivative(const Pair<Real>& x, const Pair<Real>& weights) const {
    return {5 * x[1] * weights[0], 5 * (x[0] * weights[0] + 2 * x[1] * weights[1])};
  }
};

// The same, for a derivative that uses the value.
struct ExpBothWays : DoubledExp {
  template <class Real>
  Real transposed_derivative(Real /*x*/, Real weight, Real value) const {
    return 5 * value * weight;
  }
};

// Holds a pointer to its coefficient, as a function that needs a table would.
struct ScaledProduct {
  const double* factor;

  template <class Real>
  Real operator()(const std::array<Real, 2>& x) const { return Real(*factor) * x[0] * x[0] * x[1]; }

  template <class Real>
  Real derivative(const std::array<Real, 2>& x, const std::array<Real, 2>& dx) const {
    return 3 * Real(*factor) * (2 * x[0] * x[1] * dx[0] + x[0] * x[0] * dx[1]);
  }
};
constexpr double global_factor = 2;

struct ScaledSquare {
  double factor;

  double operator()(double x) const { return factor * x * x; }
  double derivative(double x, double dx) const { return 2 * factor * x * dx; }
};

template <class Real, class Want>
void expect_each_lane(Real got, Real x, const Want& want) {
  for (int lane = 0; lane < lanes<Real>; ++lane) {
    const double expected = want(lane_of(x, lane));
    const double relative = is_single<Real> ? 2e-6 : tolerance;
    expect(approx(lane_of(got, lane), expected, relative * (1 + std::abs(expected))))
        << "lane=" << lane;
  }
}

// Different in each lane.
template <class Real>
Real sample() {
  if constexpr (lanes<Real> == 1) {
    return Real(0.5);
  } else {
    return Real([](int lane) { return 0.5 + 0.25 * lane; });
  }
}

using all_types = std::tuple<double, Simd<double, 1>, Simd<double, 2>, Simd<double, 4>,
                             Simd<double, 8>, float, Simd<float, 4>, Simd<float, 8>>;

const suite<"with derivative"> with_derivative_suite = [] {
  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::jvp") /
      "jvp uses the stated derivative"_test = [] {
    const auto [value, derivative] = jvp(tripled_square, 5.0, 2.0);
    expect(approx(value, 25.0, tolerance));
    expect(approx(derivative, 60.0, tolerance));
  };

  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::jvp") /
      tag("fn:ansatz::core::gradient") / "uses the stated derivative in each lane"_test =
      []<class Real>() {
        const auto f = [](Real x) { return x * tripled_square(x); };  // x^3, or 1 + 2 * 3 = 7 x^2
        const Real x = sample<Real>();
        const auto slope = [](double at) { return 7 * at * at; };
        expect_each_lane(jvp(f, x, Real(1)).derivative, x, slope);
        expect_each_lane(gradient(f, x), x, slope);
      } | all_types{};

  // Both ways state other numbers, so the result tells which one was used.
  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      "a gradient uses the transposed derivative"_test = []<class Real>() {
    const WithDerivative products{ProductsBothWays{}};
    // y (x y) + y^2 has the gradient (y^2, 2 x y + 2 y), where 1 x y is not from the products.
    const auto f = [&](const std::array<Real, 2>& x) {
      const auto y = products(x);
      return x[1] * y[0] + y[1];
    };
    const Real y = sample<Real>();
    const std::array<Real, 2> x{y + 1, y};
    const auto slopes = [&](const std::array<Real, 2>& at) { return gradient(f, at); };
    const auto [first, second] = jvp(slopes, x, std::array<Real, 2>{1, 0});
    expect_each_lane(first[0], y, [](double at) { return 5 * at * at; });
    expect_each_lane(first[1], y, [](double at) { return (6 * (at + 1) + 10) * at; });
    expect_each_lane(second[1], y, [](double at) { return (3 + 5) * at; });
    expect_each_lane(jvp(f, x, {1, 0}).derivative, y, [](double at) { return 3 * at * at; });

    const WithDerivative exp{ExpBothWays{}};
    expect_each_lane(gradient(exp, y), y, [](double at) { return 5 * std::exp(at); });
  } | all_types{};

  // The function runs forward through the loop, and its derivative backward.
  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      "remembers the points of all calls in a loop"_test = []<class Real>() {
    const Real x = sample<Real>();
    const auto sum = [](Real y) {
      Real total = 0;
      for (int k = 1; k <= 7; ++k) { total += tripled_square(k * y); }
      return total;
    };
    expect_each_lane(gradient(sum, x), x, [](double at) { return 6 * 140 * at; });
    const auto repeated = [](Real y) {
      for (int k = 0; k < 3; ++k) { y = tripled_square(y); }
      return y;
    };
    expect_each_lane(gradient(repeated, x), x, [](double at) { return 216 * std::pow(at, 7); });
  } | all_types{};

  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::jacobian") /
      tag("fn:ansatz::core::gradient") / "takes and returns small arrays"_test = []<class Real>() {
    const Real x = sample<Real>();
    const std::array<Real, 2> point{x, x + 1};
    const auto matrix = core::jacobian(tripled_products, point);
    expect_each_lane(matrix[0][0], x, [](double at) { return 3 * (at + 1); });
    expect_each_lane(matrix[0][1], x, [](double at) { return 3 * at; });
    expect_each_lane(matrix[1][0], x, [](double) { return 0; });
    expect_each_lane(matrix[1][1], x, [](double at) { return 6 * (at + 1); });
    const auto second = [](const std::array<Real, 2>& y) { return tripled_products(y)[1]; };
    const auto slopes = gradient(second, point);
    expect_each_lane(slopes[0], x, [](double) { return 0; });
    expect_each_lane(slopes[1], x, [](double at) { return 6 * (at + 1); });
  } | all_types{};

  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      "accepts constants among its inputs"_test = []<class Real>() {
    const Real x = sample<Real>();
    const auto one = [](Real y) { return tripled_products(std::array<Real, 2>{y, Real(1.7)})[0]; };
    expect_each_lane(gradient(one, x), x, [](double) { return 3 * 1.7; });
    const auto none = [](Real y) { return y * tripled_square(Real(1.5)); };
    expect_each_lane(gradient(none, x), x, [](double) { return 2.25; });
    expect_each_lane(jvp(none, x, Real(1)).derivative, x, [](double) { return 2.25; });
  } | all_types{};

  tag("fn:ansatz::core::WithDerivative") / "gives the value to a derivative that asks for it"_test =
      []<class Real>() {
        const Real x = sample<Real>();
        const auto slope = [](double at) { return 2 * std::exp(at); };
        expect_each_lane(jvp(doubled_exp, x, Real(1)).derivative, x, slope);
        expect_each_lane(gradient(doubled_exp, x), x, slope);
      } | all_types{};

  // Forward over reverse, and forward over forward. The value inside a stated derivative is
  // differentiated as stated, too.
  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::jvp") /
      tag("fn:ansatz::core::gradient") / "differentiates the stated derivative again"_test =
      []<class Real>() {
        const Real x = sample<Real>();
        const auto sum = [](Real y) {
          Real total = 0;
          for (int k = 1; k <= 3; ++k) { total += doubled_exp(k * y) + tripled_square(y); }
          return total;
        };
        const auto by_gradient = [&](Real y) { return gradient(sum, y); };
        const auto by_jvp = [&](Real y) { return jvp(sum, y, Real(1)).derivative; };
        const auto want = [](double at) {
          return 4 * std::exp(at) + 16 * std::exp(2 * at) + 36 * std::exp(3 * at) + 18;
        };
        expect_each_lane(jvp(by_gradient, x, Real(1)).derivative, x, want);
        expect_each_lane(jvp(by_jvp, x, Real(1)).derivative, x, want);
      } | all_types{};

  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::jacobian") /
      tag("fn:ansatz::core::gradient") / "differentiates small arrays twice"_test =
      []<class Real>() {
        const Real x = sample<Real>();
        const auto sum = [](const std::array<Real, 2>& y) {
          const auto products = tripled_products(y);
          return products[0] + products[1];
        };
        const auto slopes = [&](const std::array<Real, 2>& y) { return gradient(sum, y); };
        const auto matrix = core::jacobian(slopes, std::array<Real, 2>{x, x + 1});
        expect_each_lane(matrix[0][0], x, [](double) { return 0; });
        expect_each_lane(matrix[0][1], x, [](double) { return 3; });
        expect_each_lane(matrix[1][0], x, [](double) { return 3; });
        expect_each_lane(matrix[1][1], x, [](double) { return 6; });
      } | all_types{};

  tag("fn:ansatz::core::WithDerivative") / "holds what the function points to constant"_test =
      []<class Real>() {
        const Real x = sample<Real>();
        const double local_factor = 2;
        for (const double* factor : {&global_factor, &local_factor}) {
          const WithDerivative product{ScaledProduct{factor}};
          const auto f = [&](Real y) { return product(std::array<Real, 2>{y, Real(1.7)}); };
          const auto slope = [&](Real y) { return gradient(f, y); };
          expect_each_lane(slope(x), x, [](double at) { return 3 * 4 * at * 1.7; });
          expect_each_lane(jvp(slope, x, Real(1)).derivative, x, [](double) { return 12 * 1.7; });
        }
      } | all_types{};

  tag("fn:ansatz::core::WithDerivative") / "holds the function itself constant"_test = [] {
    const auto by_factor = [](double factor) {
      return factor * WithDerivative{ScaledSquare{factor}}(5.0);
    };
    expect(approx(jvp(by_factor, 2.0, 1.0).derivative, 50.0, tolerance));
    expect(approx(gradient(by_factor, 2.0), 50.0, tolerance));
  };
};
}  // namespace
