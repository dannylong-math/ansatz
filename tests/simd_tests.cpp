#include <boost/ut.hpp>
#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>

#include <concepts>
#include <string>
#include <string_view>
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

  tag("fn:ansatz::core::Simd") / "works in constant expressions"_test = [] {
    constexpr Four x([](int lane) { return lane + 1.0; });
    constexpr double last = (2 * x)[3];
    expect(that % last == 8.0);
    static_assert((x > 3)[3] && !(x > 3)[2]);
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
