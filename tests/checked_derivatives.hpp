// Checks whether derivatives are infinite or NaN, in the function that takes them. The compiler
// removes ordinary checks there.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/max_over_ranks.hpp>
#include <ansatz/core/simd.hpp>

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <tuple>

#include "derivative_error.hpp"

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::Simd;
using derivative_checks::lane_of;
using derivative_checks::lanes;

using all_types = std::tuple<double, float, Simd<double, 2>, Simd<double, 4>, Simd<double, 8>,
                             Simd<float, 4>, Simd<float, 8>>;

constexpr double nan = std::numeric_limits<double>::quiet_NaN();

// The same number, about which the compiler knows nothing.
template <class T>
T hide(T x) {
  volatile T hidden = x;
  return hidden;
}

// `x` in one lane and 4 in the others.
template <class Real>
Real in_one_lane(double x, int where) {
  if constexpr (std::floating_point<Real>) {
    return hide(static_cast<Real>(x));
  } else {
    return Real([&](int lane) {
      return hide(static_cast<typename Real::value_type>(lane == where ? x : 4));
    });
  }
}

struct Log {
  template <class Real>
  Real operator()(const Real& x) const { return core::log(x); }
};
struct Sqrt {
  template <class Real>
  Real operator()(const Real& x) const { return core::sqrt(x); }
};

// Takes the slope of f and checks it, both in one function.
template <class Real, class F>
void check_slope(const F& f, double x, int where) {
  const Real at = in_one_lane<Real>(x, where);
  const Real slope = core::jvp(f, at, Real(1)).derivative;
  const auto finite = core::is_finite(slope);
  const auto is_nan = core::is_nan(slope);
  const Real gradient = core::gradient(f, at);
  const auto finite_gradient = core::is_finite(gradient);
  for (int lane = 0; lane < lanes<Real>; ++lane) {
    const bool good = lane != where || x > 0;
    expect(that % lane_of(finite, lane) == good) << "x=" << x << "lane=" << lane;
    expect(that % lane_of(finite_gradient, lane) == good) << "x=" << x << "lane=" << lane;
    // A register of floats can give NaN instead of infinity.
    expect(that % lane_of(is_nan, lane) == std::isnan(hide(lane_of(slope, lane))))
        << "x=" << x << "lane=" << lane;
  }
}

const suite<"checked derivatives"> checked_derivatives_suite = [] {
  tag("fn:ansatz::core::is_finite") / tag("fn:ansatz::core::is_nan") /
      "notice an infinite or undefined slope"_test = []<class Real>() {
    for (int where = 0; where < lanes<Real>; ++where) {
      for (const double x : {4.0, 0.0, nan}) { check_slope<Real>(Log{}, x, where); }
      // Enzyme gives a slope of 0 at NaN.
      for (const double x : {4.0, -1.0}) { check_slope<Real>(Sqrt{}, x, where); }
    }
  } | all_types{};

  tag("fn:ansatz::core::is_finite") / "notices one bad number in a gradient"_test =
      []<class Real>() {
        for (int where = 0; where < lanes<Real>; ++where) {
          for (std::size_t bad = 0; bad < 3; ++bad) {
            std::array<Real, 3> x{4, 4, 4};
            const auto f = [](const std::array<Real, 3>& y) {
              return core::log(y[0]) * 2 + core::log(y[1]) + core::log(y[2]);
            };
            expect(core::all_of(core::is_finite(core::gradient(f, x))));
            x[bad] = in_one_lane<Real>(0, where);
            const auto finite = core::is_finite(core::gradient(f, x));
            for (int lane = 0; lane < lanes<Real>; ++lane) {
              expect(that % lane_of(finite, lane) == (lane != where)) << "bad=" << bad;
            }
          }
        }
      } | all_types{};

  // 3 x^2 + 5 from the slope of x^3, or 7 where the slope of log(x) is not finite.
  tag("fn:ansatz::core::is_finite") / tag("fn:ansatz::core::is_nan") /
      "do not change the derivatives of a kernel that calls them"_test = []<class Real>() {
        const auto kernel = [](const Real& x) {
          const Real slope =
              core::jvp([](const Real& y) { return y * y * y; }, x, Real(1)).derivative;
          const Real other = core::jvp(Log{}, x, Real(1)).derivative;
          const Real sum = core::select(core::is_nan(slope), Real(0), slope + 5);
          return core::select(core::is_finite(other), sum, Real(7));
        };
        for (int where = 0; where < lanes<Real>; ++where) {
          const Real x = in_one_lane<Real>(0, where);
          const auto along = core::jvp(kernel, x, Real(1));
          const Real gradient = core::gradient(kernel, x);
          for (int lane = 0; lane < lanes<Real>; ++lane) {
            expect(that % lane_of(along.value, lane) == (lane == where ? 7 : 53));
            expect(that % lane_of(along.derivative, lane) == (lane == where ? 0 : 24));
            expect(that % lane_of(gradient, lane) == (lane == where ? 0 : 24));
          }
        }
      } | all_types{};

  tag("fn:ansatz::core::LocalMaxNorm::of") / "keeps a derivative that is NaN"_test = [] {
    expect(core::LocalMaxNorm<double>::of(core::gradient(Sqrt{}, hide(-1.0))).has_nan);
    const auto part = core::LocalMaxNorm<double>::of(core::gradient(Sqrt{}, hide(0.25)));
    expect(not part.has_nan);
    expect(that % part.largest == 1.0);
  };
};
}  // namespace
