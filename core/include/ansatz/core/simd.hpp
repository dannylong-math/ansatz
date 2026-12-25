/// @file
/// Several numbers that are calculated with at once.
///
/// The names are those of `std::simd` in C++26 where it has them.
#pragma once

#include <ansatz/core/annotations.hpp>

#include <bit>
#include <cassert>
#include <concepts>
#include <limits>
#include <type_traits>
#include <utility>

namespace ansatz::core {

/// Number of lanes of type `T` that fit in the widest register of the target.
///
/// It depends on the options of the compiler, such as `-march`. Without any, it is 2 `double`s
/// or 4 `float`s on x86-64 and on 64-bit Arm.
///
/// @tparam T Type of one lane.
#if defined(__AVX512F__)
template <std::floating_point T> inline constexpr int default_simd_size = 64 / sizeof(T);
#elif defined(__AVX__)
template <std::floating_point T> inline constexpr int default_simd_size = 32 / sizeof(T);
#elif defined(__SSE2__) || defined(__ARM_NEON)
template <std::floating_point T> inline constexpr int default_simd_size = 16 / sizeof(T);
#else
template <std::floating_point T> inline constexpr int default_simd_size = 1;
#endif

template <class T, int N = default_simd_size<T>>
  requires(std::same_as<T, float> || std::same_as<T, double>) && (N > 0) &&
          (std::has_single_bit(static_cast<unsigned>(N)))
class Simd;

/// The answer to a comparison of two `Simd`, one `bool` for each lane.
///
/// It does not convert to `bool`, because the lanes may differ: `if (x < 0)` does not compile.
///
/// `&&` and `||` always evaluate both sides, unlike those of `bool`.
///
/// @tparam T Type of the lanes that were compared.
/// @tparam N Number of lanes.
template <class T, int N> class SimdMask {
public:
  /// Type of one lane.
  using value_type = bool;

  /// Number of lanes.
  static constexpr int size = N;

  /// All lanes false.
  constexpr SimdMask() = default;

  /// The same answer in every lane.
  /// @param value Answer to copy.
  constexpr explicit SimdMask(std::same_as<bool> auto value) : bits_(value ? -1 : 0) {}

  /// Answer of one lane.
  /// @param lane Number of the lane.
  /// @return Whether the comparison holds there.
  /// @pre `lane` is at least 0 and less than `size`.
  constexpr bool operator[](int lane) const {
    assert(lane >= 0 && lane < N);
    return bits_[lane] != 0;
  }

  /// Opposite answer in each lane.
  /// @param a Mask to negate.
  /// @return Mask that is true where `a` is false.
  friend constexpr SimdMask operator!(SimdMask a) { return SimdMask(~a.bits_); }

  /// Whether both hold, in each lane.
  /// @param a First mask.
  /// @param b Second mask, evaluated in any case.
  /// @return Mask that is true where `a` and `b` are.
  friend constexpr SimdMask operator&&(SimdMask a, SimdMask b) {
    return SimdMask(a.bits_ & b.bits_);
  }

  /// Whether at least one holds, in each lane.
  /// @param a First mask.
  /// @param b Second mask, evaluated in any case.
  /// @return Mask that is true where `a` or `b` is.
  friend constexpr SimdMask operator||(SimdMask a, SimdMask b) {
    return SimdMask(a.bits_ | b.bits_);
  }

private:
  friend class Simd<T, N>;

  // What Clang makes of a comparison: integers as wide as T, -1 for true and 0 for false.
  using Lanes = T __attribute__((ext_vector_type(N)));
  using Bits = decltype(Lanes{} < Lanes{});

  // By reference, as passing a bare vector wider than a register gives a warning.
  constexpr explicit SimdMask(const Bits& bits) : bits_(bits) {}

  Bits bits_{};
};

/// Numbers that are calculated with at once, each in its own lane.
///
/// It behaves like a `T`: arithmetic and comparisons act on each lane separately. A comparison
/// gives a `SimdMask`.
///
/// Plain numbers convert to it, so `2 * x` works. Integers do so even if `T` has to round them.
/// Only a `double` does not convert to `Simd<float>`: write `Real(0.1)` in a kernel, where
/// `Real` is its number type.
///
/// It starts at zero. Kernels should still write `Real x = 0;`, as a `double` does not.
///
/// @tparam T Type of one lane, `float` or `double`.
/// @tparam N Number of lanes, a power of two. Any works on every target; more than fit in one
///           register are spread over several.
///
/// Files that pass these to each other must be compiled for the same target, because that
/// decides how a function receives them.
template <class T, int N>
  requires(std::same_as<T, float> || std::same_as<T, double>) && (N > 0) &&
          (std::has_single_bit(static_cast<unsigned>(N)))
class Simd {
public:
  /// Type of one lane.
  using value_type = T;

  /// Type of the answer to a comparison.
  using mask_type = SimdMask<T, N>;

  /// Number of lanes.
  static constexpr int size = N;

  /// Zero in every lane.
  constexpr Simd() = default;

  /// The same number in every lane.
  ///
  /// It is implicit unless `U` is a floating-point type with more digits than `T`.
  ///
  /// @tparam U Type of the plain number.
  /// @param value Number to copy.
  template <class U>
    requires std::is_arithmetic_v<U> && (!std::same_as<U, bool>)
  constexpr explicit(std::floating_point<U> &&
                     std::numeric_limits<U>::digits > std::numeric_limits<T>::digits)
      Simd(U value)
      : lanes_(static_cast<T>(value)) {}

  /// A number for each lane.
  /// @param generator Function that takes the number of a lane and returns its value, which is
  ///                  rounded to `T` without a warning. Called once for each lane, in order.
  template <class Generator>
    requires std::is_invocable_r_v<T, const Generator&, int>
  constexpr explicit Simd(const Generator& generator)
      : Simd(generator, std::make_integer_sequence<int, N>{}) {}

  /// Number in one lane.
  /// @param lane Number of the lane.
  /// @return Its value.
  /// @pre `lane` is at least 0 and less than `size`.
  constexpr T operator[](int lane) const {
    assert(lane >= 0 && lane < N);
    return lanes_[lane];
  }

  /// @name Arithmetic
  /// Calculates in each lane.
  /// @{

  /// Same value.
  /// @param a Operand.
  /// @return `a`.
  friend constexpr Simd operator+(Simd a) { return a; }

  /// Opposite sign.
  /// @param a Operand.
  /// @return Negated lanes.
  friend constexpr Simd operator-(Simd a) { return Simd(-a.lanes_); }

  /// Sum.
  /// @param a First term.
  /// @param b Second term.
  /// @return Sum in each lane.
  friend constexpr Simd operator+(Simd a, Simd b) { return Simd(a.lanes_ + b.lanes_); }

  /// Difference.
  /// @param a Number to subtract from.
  /// @param b Number to subtract.
  /// @return Difference in each lane.
  friend constexpr Simd operator-(Simd a, Simd b) { return Simd(a.lanes_ - b.lanes_); }

  /// Product.
  /// @param a First factor.
  /// @param b Second factor.
  /// @return Product in each lane.
  friend constexpr Simd operator*(Simd a, Simd b) { return Simd(a.lanes_ * b.lanes_); }

  /// Quotient.
  /// @param a Numerator.
  /// @param b Denominator.
  /// @return Quotient in each lane.
  friend constexpr Simd operator/(Simd a, Simd b) { return Simd(a.lanes_ / b.lanes_); }

  /// Adds to each lane.
  /// @param b Term to add.
  /// @return This object.
  constexpr Simd& operator+=(Simd b) { return *this = *this + b; }

  /// Subtracts from each lane.
  /// @param b Number to subtract.
  /// @return This object.
  constexpr Simd& operator-=(Simd b) { return *this = *this - b; }

  /// Multiplies each lane.
  /// @param b Factor.
  /// @return This object.
  constexpr Simd& operator*=(Simd b) { return *this = *this * b; }

  /// Divides each lane.
  /// @param b Denominator.
  /// @return This object.
  constexpr Simd& operator/=(Simd b) { return *this = *this / b; }

  /// @}

  /// @name Comparisons
  /// Compares in each lane.
  /// @{

  /// Whether the lanes are equal.
  /// @param a Left side.
  /// @param b Right side.
  /// @return Answer for each lane.
  friend constexpr mask_type operator==(Simd a, Simd b) { return mask_type(a.lanes_ == b.lanes_); }

  /// Whether the lanes differ.
  /// @param a Left side.
  /// @param b Right side.
  /// @return Answer for each lane.
  friend constexpr mask_type operator!=(Simd a, Simd b) { return mask_type(a.lanes_ != b.lanes_); }

  /// Whether the left side is less.
  /// @param a Left side.
  /// @param b Right side.
  /// @return Answer for each lane.
  friend constexpr mask_type operator<(Simd a, Simd b) { return mask_type(a.lanes_ < b.lanes_); }

  /// Whether the left side is less or equal.
  /// @param a Left side.
  /// @param b Right side.
  /// @return Answer for each lane.
  friend constexpr mask_type operator<=(Simd a, Simd b) { return mask_type(a.lanes_ <= b.lanes_); }

  /// Whether the left side is greater.
  /// @param a Left side.
  /// @param b Right side.
  /// @return Answer for each lane.
  friend constexpr mask_type operator>(Simd a, Simd b) { return mask_type(a.lanes_ > b.lanes_); }

  /// Whether the left side is greater or equal.
  /// @param a Left side.
  /// @param b Right side.
  /// @return Answer for each lane.
  friend constexpr mask_type operator>=(Simd a, Simd b) { return mask_type(a.lanes_ >= b.lanes_); }

  /// @}

private:
  using Lanes = T __attribute__((ext_vector_type(N)));

  // By reference, as passing a bare vector wider than a register gives a warning.
  constexpr explicit Simd(const Lanes& lanes) : lanes_(lanes) {}

  template <class Generator, int... Lane>
  constexpr Simd(const Generator& generator, std::integer_sequence<int, Lane...> /*lanes*/)
      : lanes_{static_cast<T>(generator(Lane))...} {}

  Lanes lanes_{};
};

} // namespace ansatz::core
