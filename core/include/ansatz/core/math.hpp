/// @file
/// Math functions for kernels, which work in the same way for `float`, `double` and `Simd`.
///
/// A second argument is converted to the type of the first, so `max(x, 0)` works for each of
/// them.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <type_traits>

// TODO(benchmarks): replace the loops over the lanes by faster functions where it pays off.
// `sqrt` comes first: the target has an instruction for all lanes, but the loop takes one lane
// at a time, because `std::sqrt` may have to set `errno`.

namespace ansatz::core {

/// Square root.
/// @param x Number to take the root of.
/// @return Square root, or NaN if `x` is negative.
template <std::floating_point T> ANSATZ_FUNCTION T sqrt(T x) { return std::sqrt(x); }

/// Square root in each lane.
/// @param x Number to take the root of.
/// @return Square root in each lane, or NaN where `x` is negative.
template <class T, int N> Simd<T, N> sqrt(Simd<T, N> x) {
  return Simd<T, N>([&](int lane) { return std::sqrt(x[lane]); });
}

/// Exponential function \f$e^x\f$.
/// @param x Exponent.
/// @return Exponential.
template <std::floating_point T> ANSATZ_FUNCTION T exp(T x) { return std::exp(x); }

/// Exponential function \f$e^x\f$ in each lane.
/// @param x Exponent.
/// @return Exponential in each lane.
template <class T, int N> Simd<T, N> exp(Simd<T, N> x) {
  return Simd<T, N>([&](int lane) { return std::exp(x[lane]); });
}

/// Natural logarithm.
/// @param x Number to take the logarithm of.
/// @return Logarithm, or NaN if `x` is negative.
template <std::floating_point T> ANSATZ_FUNCTION T log(T x) { return std::log(x); }

/// Natural logarithm in each lane.
/// @param x Number to take the logarithm of.
/// @return Logarithm in each lane, or NaN where `x` is negative.
template <class T, int N> Simd<T, N> log(Simd<T, N> x) {
  return Simd<T, N>([&](int lane) { return std::log(x[lane]); });
}

/// Sine.
/// @param x Angle [rad].
/// @return Sine.
template <std::floating_point T> ANSATZ_FUNCTION T sin(T x) { return std::sin(x); }

/// Sine in each lane.
/// @param x Angle [rad].
/// @return Sine in each lane.
template <class T, int N> Simd<T, N> sin(Simd<T, N> x) {
  return Simd<T, N>([&](int lane) { return std::sin(x[lane]); });
}

/// Cosine.
/// @param x Angle [rad].
/// @return Cosine.
template <std::floating_point T> ANSATZ_FUNCTION T cos(T x) { return std::cos(x); }

/// Cosine in each lane.
/// @param x Angle [rad].
/// @return Cosine in each lane.
template <class T, int N> Simd<T, N> cos(Simd<T, N> x) {
  return Simd<T, N>([&](int lane) { return std::cos(x[lane]); });
}

/// Absolute value.
/// @param x Number of either sign.
/// @return Absolute value.
template <std::floating_point T> ANSATZ_FUNCTION T abs(T x) { return std::abs(x); }

/// Absolute value in each lane.
/// @param x Number of either sign.
/// @return Absolute value in each lane.
template <class T, int N> Simd<T, N> abs(Simd<T, N> x) {
  return Simd<T, N>([&](int lane) { return std::abs(x[lane]); });
}

/// Power \f$a^b\f$.
/// @param a Base.
/// @param b Exponent.
/// @return Power.
template <std::floating_point T> ANSATZ_FUNCTION T pow(T a, std::type_identity_t<T> b) {
  return std::pow(a, b);
}

/// Power \f$a^b\f$ in each lane.
/// @param a Base.
/// @param b Exponent.
/// @return Power in each lane.
template <class T, int N> Simd<T, N> pow(Simd<T, N> a, std::type_identity_t<Simd<T, N>> b) {
  return Simd<T, N>([&](int lane) { return std::pow(a[lane], b[lane]); });
}

/// Smaller of two numbers.
/// @param a First number.
/// @param b Second number.
/// @return Smaller number, or `a` if one of them is NaN.
template <std::floating_point T> ANSATZ_FUNCTION T min(T a, std::type_identity_t<T> b) {
  return std::min(a, b);
}

/// Smaller of two numbers in each lane.
/// @param a First number.
/// @param b Second number.
/// @return Smaller number in each lane, or that of `a` where one of them is NaN.
template <class T, int N> Simd<T, N> min(Simd<T, N> a, std::type_identity_t<Simd<T, N>> b) {
  return Simd<T, N>([&](int lane) { return std::min(a[lane], b[lane]); });
}

/// Larger of two numbers.
/// @param a First number.
/// @param b Second number.
/// @return Larger number, or `a` if one of them is NaN.
template <std::floating_point T> ANSATZ_FUNCTION T max(T a, std::type_identity_t<T> b) {
  return std::max(a, b);
}

/// Larger of two numbers in each lane.
/// @param a First number.
/// @param b Second number.
/// @return Larger number in each lane, or that of `a` where one of them is NaN.
template <class T, int N> Simd<T, N> max(Simd<T, N> a, std::type_identity_t<Simd<T, N>> b) {
  return Simd<T, N>([&](int lane) { return std::max(a[lane], b[lane]); });
}

} // namespace ansatz::core
