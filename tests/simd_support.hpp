// Shared by the tests of Simd: the types to test, and a comparison lane by lane.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>

#include <concepts>
#include <tuple>

namespace simd_support {

using ansatz::core::Simd;

// Every width has to work on every machine, also those wider than its registers.
using all_simd_types =
    std::tuple<Simd<double>, Simd<double, 1>, Simd<double, 2>, Simd<double, 4>, Simd<double, 8>,
               Simd<float>, Simd<float, 1>, Simd<float, 4>, Simd<float, 8>, Simd<float, 16>>;

// Room for a rounding error or two: with -march=native the compiler may contract a*b + c to
// one instruction for plain numbers and not for Simd.
template <std::floating_point T>
constexpr T tolerance = std::same_as<T, float> ? T(2e-6) : T(4e-15);

// Different in every lane, of both signs, and at most 1.6 in size.
template <class V>
V sample(int offset = 0) {
  using T = typename V::value_type;
  return V([offset](int lane) { return T((lane * 7 + offset * 5) % 17 - 8) / T(5); });
}

// Runs `kernel` once for all lanes together and once for each lane as a plain number.
template <class V, class Kernel, class... Args>
void expect_lanes_agree(const Kernel& kernel, const Args&... args) {
  using T = typename V::value_type;
  const V together = kernel(args...);
  for (int lane = 0; lane < V::size; ++lane) {
    const T alone = kernel(args[lane]...);
    boost::ut::expect(boost::ut::approx(together[lane], alone, tolerance<T>)) << "lane=" << lane;
  }
}

}  // namespace simd_support
