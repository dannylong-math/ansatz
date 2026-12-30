#include <boost/ut.hpp>
#include <ansatz/core/annotations.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <tuple>
#include <type_traits>
#include <vector>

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

// Tells 0 from -0, unlike ==.
template <class T>
auto bits(T x) {
  return std::bit_cast<std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>(x);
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

  tag("fn:ansatz::core::is_finite") / tag("fn:ansatz::core::is_nan") /
      "tell numbers from infinity and NaN in each lane"_test = []<class V>() {
    using T = typename V::value_type;
    using Limits = std::numeric_limits<T>;
    struct Case {
      T x;
      bool finite;
      bool nan;
    };
    for (const Case& c : {Case{0, true, false}, Case{-T(0), true, false}, Case{-3, true, false},
                          Case{Limits::max(), true, false}, Case{Limits::lowest(), true, false},
                          Case{Limits::denorm_min(), true, false},
                          Case{Limits::infinity(), false, false},
                          Case{-Limits::infinity(), false, false},
                          Case{Limits::quiet_NaN(), false, true}}) {
      expect(that % core::is_finite(c.x) == c.finite) << "x=" << c.x;
      expect(that % core::is_nan(c.x) == c.nan) << "x=" << c.x;
      for (int where = 0; where < V::size; ++where) {
        const V x([&](int lane) { return lane == where ? c.x : T(1); });
        for (int lane = 0; lane < V::size; ++lane) {
          const bool here = lane == where;
          expect(that % core::is_finite(x)[lane] == (c.finite || !here)) << "x=" << c.x;
          expect(that % core::is_nan(x)[lane] == (c.nan && here)) << "x=" << c.x;
        }
      }
    }
  } | all_simd_types{};

  tag("fn:ansatz::core::abs") / "removes the sign of zero"_test = []<class V>() {
    using T = typename V::value_type;
    expect(not std::signbit(core::abs(-T(0))));
    for (int lane = 0; lane < V::size; ++lane) {
      expect(not std::signbit(core::abs(V(-T(0)))[lane])) << "lane=" << lane;
    }
  } | all_simd_types{};

  tag("fn:ansatz::core::sqrt") / tag("fn:ansatz::core::exp") / tag("fn:ansatz::core::log") /
      "every lane has the same bits as a plain number"_test = []<class V>() {
    using T = typename V::value_type;
    using Limits = std::numeric_limits<T>;
    std::vector<T> values{0,
                          Limits::infinity(),
                          Limits::quiet_NaN(),
                          Limits::denorm_min(),
                          Limits::min() / 4,
                          Limits::min(),
                          Limits::max(),
                          1,
                          Limits::epsilon()};
    for (int i = 1; i <= 200; ++i) { values.push_back(T(i) * T(i) / T(97)); }
    for (std::size_t i = values.size(); i-- > 0;) { values.push_back(-values[i]); }
    const auto check = [&](const char* name, const auto& f) {
      for (std::size_t first = 0; first < values.size(); ++first) {
        const V x([&](int lane) {
          return values[(first + static_cast<std::size_t>(lane)) % values.size()];
        });
        const V together = f(x);
        for (int lane = 0; lane < V::size; ++lane) {
          const T alone = f(x[lane]);
          expect(std::isnan(alone) ? std::isnan(together[lane])
                                   : bits(together[lane]) == bits(alone))
              << name << "of" << x[lane] << "is" << together[lane] << "instead of" << alone;
        }
      }
    };
    check("sqrt", [](auto x) { return core::sqrt(x); });
    check("exp", [](auto x) { return core::exp(x); });
    check("log", [](auto x) { return core::log(x); });
  } | all_simd_types{};

  every_function / "a kernel agrees with plain numbers"_test = []<class V>() {
    for (int offset = 0; offset < 17; ++offset) {
      expect_lanes_agree<V>(TwoRangeFit{}, sample<V>(offset), sample<V>());
    }
  } | all_simd_types{};
};
}  // namespace
