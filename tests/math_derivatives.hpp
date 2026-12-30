// Compares the derivatives of sqrt, exp and log with their formulas, also where they are infinite.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>

#include <cmath>
#include <concepts>
#include <limits>
#include <string_view>
#include <tuple>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::Simd;

struct Sqrt {
  static constexpr std::string_view name = "sqrt";
  template <class Real>
  Real operator()(const Real& x) const { return core::sqrt(x); }
  static double first(double x) { return 0.5 / std::sqrt(x); }
  static double second(double x) { return -0.25 / (x * std::sqrt(x)); }
};

struct Exp {
  static constexpr std::string_view name = "exp";
  template <class Real>
  Real operator()(const Real& x) const { return core::exp(x); }
  static double first(double x) { return std::exp(x); }
  static double second(double x) { return std::exp(x); }
};

struct Log {
  static constexpr std::string_view name = "log";
  template <class Real>
  Real operator()(const Real& x) const { return core::log(x); }
  static double first(double x) { return 1 / x; }
  static double second(double x) { return -1 / (x * x); }
};

// The same number, about which the compiler knows nothing. Otherwise it could calculate results by
// itself, and it assumes that those of fast math are finite, also in std::isfinite.
template <class T>
T hide(T x) {
  volatile T hidden = x;
  return hidden;
}

// `x` in one lane and an ordinary number in the others.
template <class V>
V in_one_lane(typename V::value_type x, int where) {
  return V([&](int lane) { return hide(lane == where ? x : typename V::value_type(2.5)); });
}

// Calls check(derivative in one lane, name) for `x` in each lane, forward and reverse.
template <class V, class F, class Check>
void check_first(const F& f, typename V::value_type x, const Check& check) {
  for (int lane = 0; lane < V::size; ++lane) {
    const V at = in_one_lane<V>(x, lane);
    check(hide(core::jvp(f, at, V(1)).derivative[lane]), "jvp");
    check(hide(core::gradient(f, at)[lane]), "gradient");
  }
}

// The same for the second derivative, forward over reverse and forward over forward.
template <class V, class F, class Check>
void check_second(const F& f, typename V::value_type x, const Check& check) {
  const auto by_gradient = [&](const V& y) { return core::gradient(f, y); };
  const auto by_jvp = [&](const V& y) { return core::jvp(f, y, V(1)).derivative; };
  for (int lane = 0; lane < V::size; ++lane) {
    const V at = in_one_lane<V>(x, lane);
    check(hide(core::jvp(by_gradient, at, V(1)).derivative[lane]), "jvp of gradient");
    check(hide(core::jvp(by_jvp, at, V(1)).derivative[lane]), "jvp of jvp");
  }
}

template <class F>
void for_each_function(const F& f) {
  f(Sqrt{});
  f(Exp{});
  f(Log{});
}

// Not Simd<float, 1>, whose second derivatives do not compile.
using all_types = std::tuple<Simd<double, 1>, Simd<double, 2>, Simd<double, 4>, Simd<double, 8>,
                             Simd<float, 4>, Simd<float, 8>, Simd<float, 16>>;

const suite<"math derivatives"> math_derivatives_suite = [] {
  const auto every_function = tag("fn:ansatz::core::sqrt") / tag("fn:ansatz::core::exp") /
                              tag("fn:ansatz::core::log") / tag("fn:ansatz::core::gradient") /
                              tag("fn:ansatz::core::jvp");

  every_function / "derivatives agree with the formulas"_test = []<class V>() {
    using T = typename V::value_type;
    const double accuracy = std::same_as<T, float> ? 2e-6 : 1e-13;
    for (const T x : {T(1e-3), T(0.2), T(0.7), T(1), T(2.5), T(30)}) {
      for_each_function([&]<class F>(const F& f) {
        const auto expect_near = [&](double want) {
          return [&, want](double got, std::string_view how) {
            expect(approx(got, want, accuracy * std::abs(want))) << how << F::name << "x=" << x;
          };
        };
        check_first<V>(f, x, expect_near(F::first(x)));
        check_second<V>(f, x, expect_near(F::second(x)));
      });
    }
  } | all_types{};

  every_function / "the derivative at NaN is NaN"_test = []<class V>() {
    for_each_function([]<class F>(const F& f) {
      check_first<V>(f, std::numeric_limits<typename V::value_type>::quiet_NaN(),
                     [](double got, std::string_view how) {
                       expect(std::isnan(got)) << how << F::name << "got" << got;
                     });
    });
  } | all_types{};

  // Derivatives are calculated with fast math, which may give NaN or infinity at these points. But
  // a number that looks like a result has to be one.
  every_function / "no derivative at the ends of the range is a wrong number"_test =
      []<class V>() {
        using T = typename V::value_type;
        using Limits = std::numeric_limits<T>;
        const double accuracy = std::same_as<T, float> ? 2e-6 : 1e-13;
        for (const T x : {Limits::infinity(), -Limits::infinity(), Limits::denorm_min(),
                          Limits::min() / 4, Limits::min(), T(-1)}) {
          for_each_function([&]<class F>(const F& f) {
            const auto expect_right = [&](double want) {
              return [&, want](double got, std::string_view how) {
                if (std::isfinite(got)) {
                  // At infinity, sqrt may be taken at the largest number.
                  const double tolerance = accuracy * std::abs(want) + 1e-150;
                  expect(approx(got, want, tolerance)) << how << F::name << "x=" << x;
                }
              };
            };
            check_first<V>(f, x, expect_right(F::first(x)));
            check_second<V>(f, x, expect_right(F::second(x)));
          });
        }
      } | all_types{};

  tag("fn:ansatz::core::log") / tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      "derivatives of log at 0 are not finite"_test = []<class V>() {
    const auto expect_infinite = [](double got, std::string_view how) {
      expect(not std::isfinite(got)) << how << "got" << got;
    };
    check_first<V>(Log{}, 0, expect_infinite);
    check_second<V>(Log{}, 0, expect_infinite);
  } | all_types{};

  // The limit is infinite, but Enzyme defines them as 0.
  tag("fn:ansatz::core::sqrt") / tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      "derivatives of sqrt at 0 are 0"_test = []<class V>() {
    const auto expect_zero = [](double got, std::string_view how) {
      expect(that % got == 0.0) << how;
    };
    check_first<V>(Sqrt{}, 0, expect_zero);
    check_second<V>(Sqrt{}, 0, expect_zero);
  } | all_types{};
};
}  // namespace
