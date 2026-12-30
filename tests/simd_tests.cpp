#include <boost/ut.hpp>
#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>

#include <cmath>
#include <concepts>
#include <limits>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>

#include "simd_support.hpp"

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
using core::Simd;
using core::SimdMask;
using simd_support::all_simd_types;
using simd_support::expect_lanes_agree;
using simd_support::sample;

using Four = Simd<double, 4>;
const Four one_to_four([](int lane) { return lane + 1.0; });

// One digit for each lane, 1 for true.
std::string text(SimdMask<double, 4> mask) {
  std::string digits;
  for (int lane = 0; lane < 4; ++lane) { digits += mask[lane] ? '1' : '0'; }
  return digits;
}

// What `if (condition)` and `condition ? a : b` need.
template <class Condition>
concept can_branch_on = requires(Condition condition) { condition ? 1 : 0; };

template <class... Args>
concept can_select = requires(Args... args) { core::select(args...); };

template <class Left, class Right>
concept can_multiply = requires(Left left, Right right) { left * right; };

// Kernels: one source for double, float and Simd.
struct Polynomial {
  template <class Real>
  ANSATZ_FUNCTION Real operator()(Real x, Real y) const {
    Real sum = 2 * x - y / 4;
    sum += x * y;
    sum -= 1;
    sum *= -y;
    sum /= x * x + 1;
    return +sum;
  }
};

struct Piecewise {
  template <class Real>
  ANSATZ_FUNCTION Real operator()(Real x, Real y) const {
    const auto inside = (x > 0 && y <= 1) || !(x >= -1);
    return core::select(inside, x * y, core::select(x == y, Real(3), y - x));
  }
};

const suite<"simd"> simd_suite = [] {
  tag("fn:ansatz::core::Simd") / "has the lanes the generator gives"_test = [] {
    expect(that % one_to_four[0] == 1.0);
    expect(that % one_to_four[1] == 2.0);
    expect(that % one_to_four[2] == 3.0);
    expect(that % one_to_four[3] == 4.0);
  };

  tag("fn:ansatz::core::Simd") / "copies a plain number to every lane"_test = []<class V>() {
    const V x = 3;
    for (int lane = 0; lane < V::size; ++lane) { expect(that % x[lane] == 3) << "lane=" << lane; }
  } | all_simd_types{};

  tag("fn:ansatz::core::Simd") / "starts at zero"_test = []<class V>() {
    const V x;
    for (int lane = 0; lane < V::size; ++lane) { expect(that % x[lane] == 0) << "lane=" << lane; }
  } | all_simd_types{};

  tag("fn:ansatz::core::Simd") / "fills one register by default"_test = [] {
#if defined(__AVX512F__)
    constexpr int bytes = 64;
#elif defined(__AVX__)
    constexpr int bytes = 32;
#else
    constexpr int bytes = 16;  // SSE2 and NEON, which every x86-64 and 64-bit Arm has
#endif
    expect(that % Simd<double>::size == bytes / 8);
    expect(that % Simd<float>::size == bytes / 4);
    expect(that % sizeof(Simd<double>) == bytes);
    expect(that % sizeof(Simd<float>) == bytes);
  };

  tag("fn:ansatz::core::Simd") / "does not round a plain number silently"_test = [] {
    // 0.1 is a double, so with float it would change its value.
    expect(not std::convertible_to<double, Simd<float>>);
    expect(not can_multiply<double, Simd<float>>);
    expect(std::constructible_from<Simd<float>, double>);
    expect(can_multiply<float, Simd<float>>);
    expect(can_multiply<int, Simd<float>>);
    expect(can_multiply<float, Simd<double>>);
  };

  tag("fn:ansatz::core::Simd") / tag("fn:ansatz::core::SimdMask") /
      "numbers and answers do not mix"_test = [] {
    expect(not std::convertible_to<bool, Four>);
    expect(not std::constructible_from<Four, bool>);
    expect(not std::constructible_from<Four, SimdMask<double, 4>>);
    expect(not std::constructible_from<SimdMask<double, 4>, int>);
    expect(not std::constructible_from<SimdMask<double, 4>, double>);
    expect(not std::convertible_to<bool, SimdMask<double, 4>>);
    expect(std::constructible_from<SimdMask<double, 4>, bool>);
  };

  tag("fn:ansatz::core::Simd") / "calculates in each lane"_test = [] {
    const Four x = 12 / one_to_four - 1;
    expect(that % x[0] == 11.0);
    expect(that % x[1] == 5.0);
    expect(that % x[2] == 3.0);
    expect(that % x[3] == 2.0);
  };

  tag("fn:ansatz::core::Simd") / "arithmetic agrees with plain numbers"_test = []<class V>() {
    expect_lanes_agree<V>(Polynomial{}, sample<V>(), sample<V>(1));
  } | all_simd_types{};

  tag("fn:ansatz::core::SimdMask") / tag("fn:ansatz::core::Simd") /
      "holds the result of a comparison in each lane"_test = [] {
    const Four& x = one_to_four;
    expect(that % text(x < 2) == "1000"sv);
    expect(that % text(x <= 2) == "1100"sv);
    expect(that % text(x > 2) == "0011"sv);
    expect(that % text(x >= 2) == "0111"sv);
    expect(that % text(x == 2) == "0100"sv);
    expect(that % text(x != 2) == "1011"sv);
  };

  tag("fn:ansatz::core::Simd") / "compares NaN like plain numbers"_test = []<class V>() {
    using T = typename V::value_type;
    constexpr T nan = std::numeric_limits<T>::quiet_NaN();
    struct Case {
      T a;
      T b;
    };
    for (const auto& [a, b] : {Case{nan, 1}, Case{1, nan}, Case{nan, nan}}) {
      // The other lanes compare equal numbers, so that lanes differ.
      for (int special = 0; special < V::size; ++special) {
        const V x([&](int lane) { return lane == special ? a : T(1); });
        const V y([&](int lane) { return lane == special ? b : T(1); });
        for (int lane = 0; lane < V::size; ++lane) {
          const T p = x[lane];
          const T q = y[lane];
          expect(that % (x == y)[lane] == (p == q)) << a << b << "lane=" << lane;
          expect(that % (x != y)[lane] == (p != q)) << a << b << "lane=" << lane;
          expect(that % (x < y)[lane] == (p < q)) << a << b << "lane=" << lane;
          expect(that % (x <= y)[lane] == (p <= q)) << a << b << "lane=" << lane;
          expect(that % (x > y)[lane] == (p > q)) << a << b << "lane=" << lane;
          expect(that % (x >= y)[lane] == (p >= q)) << a << b << "lane=" << lane;
        }
      }
    }
  } | all_simd_types{};

  tag("fn:ansatz::core::Simd") / "minus changes the sign of zero"_test = []<class V>() {
    const V x = -V(0);
    for (int lane = 0; lane < V::size; ++lane) {
      expect(std::signbit(x[lane])) << "lane=" << lane;
    }
  } | all_simd_types{};

  tag("fn:ansatz::core::SimdMask") / "combines answers in each lane"_test = [] {
    const Four& x = one_to_four;
    expect(that % text(!(x < 2)) == "0111"sv);
    expect(that % text(x > 1 && x < 4) == "0110"sv);
    expect(that % text(x < 2 || x > 3) == "1001"sv);
    expect(that % text(SimdMask<double, 4>(true)) == "1111"sv);
    expect(that % text(SimdMask<double, 4>(false)) == "0000"sv);
    expect(that % text(SimdMask<double, 4>()) == "0000"sv);
  };

  // The rule that kernels do not branch on a value. If this failed, `if (rho < 0)` would
  // compile and use the answer of some lanes for all of them.
  tag("fn:ansatz::core::SimdMask") / "cannot be branched on"_test = []<class V>() {
    using Mask = decltype(V{} < V{});
    expect(not can_branch_on<Mask>);
    expect(not std::constructible_from<bool, Mask>);
    expect(not can_branch_on<V>);
    expect(can_branch_on<decltype(typename V::value_type{} < typename V::value_type{})>);
  } | all_simd_types{};

  tag("fn:ansatz::core::select") / "takes each lane from one of two values"_test = [] {
    const Four x = core::select(one_to_four > 2, one_to_four, -1);
    expect(that % x[0] == -1.0);
    expect(that % x[1] == -1.0);
    expect(that % x[2] == 3.0);
    expect(that % x[3] == 4.0);
  };

  tag("fn:ansatz::core::select") / "chooses between plain numbers"_test = [] {
    const double x = 2.5;
    expect(that % core::select(x > 0, x, 0) == 2.5);
    expect(that % core::select(x < 0, x, 0) == 0.0);
  };

  tag("fn:ansatz::core::select") / "gives each number back as it is"_test =
      []<std::floating_point T>() {
        constexpr T infinity = std::numeric_limits<T>::infinity();
        for (const T x : {T(0), -T(0), infinity, -infinity, std::numeric_limits<T>::denorm_min()}) {
          for (const bool first : {true, false}) {
            const T chosen = first ? core::select(first, x, T(7)) : core::select(first, T(7), x);
            expect(that % chosen == x);
            expect(that % std::signbit(chosen) == std::signbit(x));
          }
        }
        const T nan = std::numeric_limits<T>::quiet_NaN();
        expect(std::isnan(core::select(true, nan, T(7))));
        expect(std::isnan(core::select(false, T(7), nan)));
        static_assert(core::select(true, T(1), 2) == 1);
        static_assert(core::select(false, 1, T(2)) == 2);
      } | std::tuple<float, double>{};

  // With Simd they would become floating-point numbers, so dividing the result would differ.
  tag("fn:ansatz::core::select") / "rejects two integers for plain numbers"_test = [] {
    expect(not can_select<bool, int, int>);
    expect(can_select<bool, double, int>);
    expect(can_select<bool, int, double>);
    expect(can_select<SimdMask<double, 4>, int, int>);
  };

  tag("fn:ansatz::core::select") / "agrees with plain numbers"_test = []<class V>() {
    for (int offset = 0; offset < 17; ++offset) {
      expect_lanes_agree<V>(Piecewise{}, sample<V>(), sample<V>(offset));
    }
  } | all_simd_types{};

  tag("fn:ansatz::core::any_of") / tag("fn:ansatz::core::all_of") /
      "look at every lane"_test = []<class V>() {
    const V x([](int lane) { return typename V::value_type(lane); });
    expect(core::all_of(x >= 0));
    expect(not core::any_of(x < 0));
    for (int lane = 0; lane < V::size; ++lane) {
      expect(core::any_of(x == lane)) << "lane=" << lane;
      expect(not core::all_of(x != lane)) << "lane=" << lane;
    }
  } | all_simd_types{};

  tag("fn:ansatz::core::any_of") / tag("fn:ansatz::core::all_of") /
      "accept the comparison of plain numbers"_test = [] {
    expect(core::any_of(1.0 < 2.0));
    expect(core::all_of(1.0 < 2.0));
    expect(not core::any_of(2.0 < 1.0));
    expect(not core::all_of(2.0 < 1.0));
  };

  tag("fn:ansatz::core::reduce") / "adds the lanes"_test = [] {
    expect(that % core::reduce(one_to_four) == 10.0);
    expect(that % core::reduce(2.5) == 2.5);
  };

  tag("fn:ansatz::core::reduce") / "adds every lane, for each width"_test = []<class V>() {
    using T = typename V::value_type;
    const V powers([](int lane) { return T(1 << lane); });
    expect(that % core::reduce(powers) == T((1 << V::size) - 1));
  } | all_simd_types{};

  tag("fn:ansatz::core::Simd") / "works in constant expressions"_test = [] {
    constexpr Four x([](int lane) { return lane + 1.0; });
    constexpr double sum = core::reduce(2 * x);
    expect(that % sum == 20.0);
    static_assert(core::any_of(x > 3) && !core::all_of(x > 3));
  };
};

#define ANSATZ_TEST_TEXT_OF(...) #__VA_ARGS__
#define ANSATZ_TEST_EXPANDED(macro) ANSATZ_TEST_TEXT_OF(macro)

const suite<"annotations"> annotations_suite = [] {
  tag("fn:ANSATZ_FUNCTION") / "is empty in a CPU build"_test = [] {
    expect(that % std::string_view(ANSATZ_TEST_EXPANDED(ANSATZ_FUNCTION)) == ""sv);
  };
};
}  // namespace
