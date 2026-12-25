#include <boost/ut.hpp>
#include <ansatz/core/annotations.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>

#include <cmath>
#include <limits>
#include <numbers>
#include <tuple>

#include "simd_support.hpp"

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::Simd;
using simd_support::all_simd_types;
using simd_support::expect_lanes_agree;
using simd_support::sample;
using simd_support::tolerance;

// One value of each function where the answer is known, for plain numbers and Simd alike.
template <class Real, class Check>
void check_known_values(const Check& check) {
  using std::numbers::e;
  using std::numbers::pi;
  check("sqrt", core::sqrt(Real(6.25)), 2.5);
  check("exp", core::exp(Real(1)), e);
  check("log", core::log(Real(e)), 1.0);
  check("pow", core::pow(Real(4), 1.5F), 8.0);
  check("sin", core::sin(Real(pi / 6)), 0.5);
  check("cos", core::cos(Real(pi / 3)), 0.5);
  check("abs of a negative number", core::abs(Real(-3)), 3.0);
  check("abs of a positive number", core::abs(Real(3)), 3.0);
  check("min", core::min(Real(2), -1), -1.0);
  check("min", core::min(Real(-2), -1), -2.0);
  check("max", core::max(Real(2), -1), 2.0);
  check("max", core::max(Real(-2), -1), -1.0);
}

// A kernel as they are written later: a fit in two ranges, joined with select.
struct TwoRangeFit {
  template <class Real>
  ANSATZ_FUNCTION Real operator()(Real x, Real y) const {
    const Real T = core::max(core::abs(x), Real(0.1));
    const Real low = core::log(T) + core::sqrt(T);
    const Real high = core::exp(-T) * core::sin(y) + core::cos(y);
    return core::min(core::select(T < 1, low, high), core::pow(T, y));
  }
};

const suite<"math"> math_suite = [] {
  const auto every_function =
      tag("fn:ansatz::core::sqrt") / tag("fn:ansatz::core::exp") / tag("fn:ansatz::core::log") /
      tag("fn:ansatz::core::pow") / tag("fn:ansatz::core::sin") / tag("fn:ansatz::core::cos") /
      tag("fn:ansatz::core::abs") / tag("fn:ansatz::core::min") / tag("fn:ansatz::core::max");

  every_function / "known values of plain numbers"_test = []<class T>() {
    check_known_values<T>([](const char* name, T got, double want) {
      expect(approx(got, T(want), tolerance<T>)) << name;
    });
  } | std::tuple<float, double>{};

  every_function / "known values in every lane"_test = []<class V>() {
    using T = typename V::value_type;
    check_known_values<V>([](const char* name, V got, double want) {
      for (int lane = 0; lane < V::size; ++lane) {
        expect(approx(got[lane], T(want), tolerance<T>)) << name << "lane=" << lane;
      }
    });
  } | all_simd_types{};

  tag("fn:ansatz::core::min") / tag("fn:ansatz::core::max") /
      "give the first number if one is NaN"_test = []<class V>() {
    using T = typename V::value_type;
    constexpr T nan = std::numeric_limits<T>::quiet_NaN();
    expect(std::isnan(core::min(nan, T(1))));
    expect(std::isnan(core::max(nan, T(1))));
    expect(that % core::min(T(1), nan) == T(1));
    expect(that % core::max(T(1), nan) == T(1));
    for (int lane = 0; lane < V::size; ++lane) {
      expect(std::isnan(core::min(V(nan), 1)[lane])) << "lane=" << lane;
      expect(std::isnan(core::max(V(nan), 1)[lane])) << "lane=" << lane;
      expect(that % core::min(V(1), nan)[lane] == T(1)) << "lane=" << lane;
      expect(that % core::max(V(1), nan)[lane] == T(1)) << "lane=" << lane;
    }
  } | all_simd_types{};

  tag("fn:ansatz::core::abs") / "removes the sign of zero"_test = []<class V>() {
    using T = typename V::value_type;
    expect(not std::signbit(core::abs(-T(0))));
    for (int lane = 0; lane < V::size; ++lane) {
      expect(not std::signbit(core::abs(V(-T(0)))[lane])) << "lane=" << lane;
    }
  } | all_simd_types{};

  every_function / "a kernel agrees with plain numbers"_test = []<class V>() {
    for (int offset = 0; offset < 17; ++offset) {
      expect_lanes_agree<V>(TwoRangeFit{}, sample<V>(offset), sample<V>());
    }
  } | all_simd_types{};
};
}  // namespace
