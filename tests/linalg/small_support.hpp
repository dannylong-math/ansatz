// Shared by the tests of small vectors and matrices.
#pragma once

#include <ansatz/core/simd.hpp>

#include <concepts>
#include <tuple>

namespace small_support {

using ansatz::core::Simd;

using all_types = std::tuple<double, float, Simd<double, 2>, Simd<double, 4>, Simd<float, 8>>;

template <class T>
constexpr int lanes = 1;
template <class T, int N>
constexpr int lanes<Simd<T, N>> = N;

// One lane of a number or of a comparison. A plain number has only one.
template <class T>
auto lane(const T& number, [[maybe_unused]] int l) {
  if constexpr (std::floating_point<T> || std::same_as<T, bool>) {
    return number;
  } else {
    return number[l];
  }
}

// Changes one lane of a number. Every value has to fit into a float.
template <class T>
void set_lane(T& number, int l, double value) {
  if constexpr (std::floating_point<T>) {
    number = static_cast<T>(value);
  } else {
    number = T([&](int other) { return other == l ? value : double{number[other]}; });
  }
}

// `bad` in one lane and `good` in the others, about which the compiler knows nothing.
template <class T>
T in_one_lane(double bad, int where, double good) {
  T x = 0;
  for (int l = 0; l < lanes<T>; ++l) {
    const volatile double hidden = l == where ? bad : good;
    set_lane(x, l, hidden);
  }
  return x;
}

}  // namespace small_support
