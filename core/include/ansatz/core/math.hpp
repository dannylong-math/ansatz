/// @file
/// Math functions for kernels, which work in the same way for `float`, `double` and `Simd`.
///
/// A second argument is converted to the type of the first, so `max(x, 0)` works for each of
/// them.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <type_traits>

namespace ansatz::core {

// `sqrt`, `exp` and `log` of a `Simd` call functions of Clang for whole registers. For `sqrt` that
// is one instruction for all lanes. For `exp` and `log`, Clang calls those of the standard library
// for each lane, so the results have the same bits as those of plain numbers. But as it knows that
// these functions have no side effects, it can move them out of loops and leave out repeated ones.
//
// `__builtin_bit_cast` and not `std::bit_cast`, as passing a bare vector wider than a register to a
// function gives a warning.
//
// TODO(benchmarks): calculate `exp` and `log` for all lanes at once. Not with -fveclib=libmvec:
// Clang 22 gives wrong numbers with it if a `Simd` is wider than a register, such as 4 doubles
// without AVX2.

namespace detail {

template <class T, int N> using Register = T __attribute__((ext_vector_type(N)));

// The same number, about which the compiler knows nothing. Enzyme marks its results as finite, and
// comparisons with them, such as x != x for NaN, then become constants.
//
// The empty assembly code could change `zero`, so x + zero can be anything, but it costs no more
// than a 0 in a register. It does not get x itself, as Enzyme cannot differentiate assembly code
// that does. This works inside functions that Enzyme differentiates, and does not change their
// derivatives.
//
// For `gradient` of a function that calls this, Enzyme prints "caching call" with the assembly code
// while it compiles, which is harmless.
template <Number T> ANSATZ_FUNCTION T with_unknown_origin(const T& x) {
  using Lane = decltype(reduce(x));
  std::conditional_t<sizeof(Lane) == sizeof(std::int32_t), std::int32_t, std::int64_t> zero = 0;
  asm("" : "+r"(zero));
  return x + T(std::bit_cast<Lane>(zero));
}

} // namespace detail

/// Square root.
/// @param x Number to take the root of.
/// @return Square root, or NaN if `x` is negative.
template <std::floating_point T> ANSATZ_FUNCTION T sqrt(T x) { return std::sqrt(x); }

/// Square root in each lane.
/// @param x Number to take the root of.
/// @return Square root in each lane, or NaN where `x` is negative.
template <class T, int N> Simd<T, N> sqrt(Simd<T, N> x) {
  return __builtin_bit_cast(
      Simd<T, N>, __builtin_elementwise_sqrt(__builtin_bit_cast(detail::Register<T, N>, x)));
}

/// Exponential function \f$e^x\f$.
/// @param x Exponent.
/// @return Exponential.
template <std::floating_point T> ANSATZ_FUNCTION T exp(T x) { return std::exp(x); }

/// Exponential function \f$e^x\f$ in each lane.
/// @param x Exponent.
/// @return Exponential in each lane.
template <class T, int N> Simd<T, N> exp(Simd<T, N> x) {
  return __builtin_bit_cast(
      Simd<T, N>, __builtin_elementwise_exp(__builtin_bit_cast(detail::Register<T, N>, x)));
}

/// Natural logarithm.
/// @param x Number to take the logarithm of.
/// @return Logarithm, or NaN if `x` is negative.
template <std::floating_point T> ANSATZ_FUNCTION T log(T x) { return std::log(x); }

/// Natural logarithm in each lane.
/// @param x Number to take the logarithm of.
/// @return Logarithm in each lane, or NaN where `x` is negative.
template <class T, int N> Simd<T, N> log(Simd<T, N> x) {
  return __builtin_bit_cast(
      Simd<T, N>, __builtin_elementwise_log(__builtin_bit_cast(detail::Register<T, N>, x)));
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

/// Whether a number is neither infinite nor NaN. It also works for derivatives.
///
/// The compiler takes for granted that a derivative from Enzyme is finite. In the function that
/// takes it, `std::isfinite(slope)` and `slope - slope == 0` can therefore be true for any slope.
///
/// If the whole program is compiled with `-ffast-math` or `-ffinite-math-only`, the answer means
/// nothing, as for `std::isfinite`.
///
/// @param x Number to check, for example a derivative.
/// @return `true` if `x` is finite. For a `Simd`, a `SimdMask` with one answer for each lane.
template <Number T> ANSATZ_FUNCTION auto is_finite(const T& x) {
  const T y = detail::with_unknown_origin(x);
  // For infinity, the difference is NaN.
  return y - y == 0;
}

/// Whether a number is NaN. It also works for derivatives.
///
/// `std::isnan(slope)` and `slope != slope` can be false for any derivative from Enzyme, see
/// `ansatz::core::is_finite`. With `-ffast-math` or `-ffinite-math-only` for the whole program,
/// this answer means nothing either.
///
/// @param x Number to check, for example a derivative.
/// @return `true` if `x` is NaN. For a `Simd`, a `SimdMask` with one answer for each lane.
template <Number T> ANSATZ_FUNCTION auto is_nan(const T& x) {
  const T y = detail::with_unknown_origin(x);
  return y != y;
}

} // namespace ansatz::core
