/// @file
/// Several numbers that are calculated with at once.
///
/// The same kernel source works for `double`, `float` and `Simd` when it follows four rules:
///
/// | Rule | Instead of | Write |
/// | --- | --- | --- |
/// | No branch on a value | `if (T > T_mid) a = low; else a = high;` | `a = core::select(T > T_mid, low, high);` |
/// | Ask about all lanes explicitly | `if (rho < 0)` | `if (core::any_of(rho < 0))` |
/// | Math functions from `core` | `std::exp(x)` | `core::exp(x)` |
/// | Name a branch that is worth keeping | `if (core::any_of(m)) { ... }` | `core::if_any(m, [&] { ... });` |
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
/// Use `select` to choose a value in each lane, or `any_of` and `all_of` to ask about all lanes.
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
  template <class U, int M> friend constexpr bool any_of(SimdMask<U, M> mask);
  template <class U, int M> friend constexpr bool all_of(SimdMask<U, M> mask);

  // What Clang makes of a comparison: integers as wide as T, -1 for true and 0 for false.
  using Lanes = T __attribute__((ext_vector_type(N)));
  using Bits = decltype(Lanes{} < Lanes{});

  // By reference, as passing a bare vector wider than a register gives a warning.
  constexpr explicit SimdMask(const Bits& bits) : bits_(bits) {}

  Bits bits_{};
};

/// Numbers that are calculated with at once, each in its own lane.
///
/// It behaves like a `T`: arithmetic, comparisons and the functions of `core` act on each lane
/// separately. A comparison gives a `SimdMask`.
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

  // TODO(benchmarks): let these use fused multiply-add. Clang fuses `a * b + c` for plain numbers,
  // but not across these operators. `#pragma clang fp contract(fast)` inside them allows it.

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
  template <class U, int M>
  friend Simd<U, M> select(SimdMask<U, M> mask, std::type_identity_t<Simd<U, M>> if_true,
                           std::type_identity_t<Simd<U, M>> if_false);

  using Lanes = T __attribute__((ext_vector_type(N)));

  // By reference, as passing a bare vector wider than a register gives a warning.
  constexpr explicit Simd(const Lanes& lanes) : lanes_(lanes) {}

  template <class Generator, int... Lane>
  constexpr Simd(const Generator& generator, std::integer_sequence<int, Lane...> /*lanes*/)
      : lanes_{static_cast<T>(generator(Lane))...} {}

  // Not constexpr, as Clang 22 cannot evaluate this choice at compile time.
  // Here, as only this class sees the inside of both a mask and a Simd.
  static Simd choose(mask_type mask, Simd if_true, Simd if_false) {
    return Simd(mask.bits_ ? if_true.lanes_ : if_false.lanes_);
  }

  Lanes lanes_{};
};

namespace detail {

template <class T> inline constexpr bool is_simd = false;
template <class T, int N> inline constexpr bool is_simd<Simd<T, N>> = true;

} // namespace detail

/// A number that kernels calculate with: `float`, `double` or a `Simd` of them.
template <class T>
concept Number = std::same_as<T, float> || std::same_as<T, double> || detail::is_simd<T>;

/// Chooses between two values in each lane, where a kernel for plain numbers would branch.
///
/// Both values are calculated in any case.
///
/// @param mask Which value to take.
/// @param if_true Value for the lanes where `mask` is true.
/// @param if_false Value for the other lanes.
/// @return Chosen values.
template <class T, int N>
Simd<T, N> select(SimdMask<T, N> mask, std::type_identity_t<Simd<T, N>> if_true,
                  std::type_identity_t<Simd<T, N>> if_false) {
  return Simd<T, N>::choose(mask, if_true, if_false);
}

/// Chooses between two values, so that a kernel also works for plain numbers.
///
/// At least one value has to be a floating-point number. Kernels write
/// `select(x > 1, Real(1), 0)`, where `Real` is their number type: two integers would give an
/// integer here, and dividing that would round, unlike with `Simd`.
///
/// In a function that is differentiated, use it instead of `?:` for plain numbers too, see
/// derivatives.hpp.
///
/// @param condition Which value to take.
/// @param if_true Value to take if `condition` is true.
/// @param if_false Value to take otherwise.
/// @return Chosen value, in the common type of both.
template <std::same_as<bool> Bool, class A, class B>
  requires std::floating_point<std::common_type_t<A, B>>
ANSATZ_FUNCTION constexpr std::common_type_t<A, B> select(Bool condition, const A& if_true,
                                                          const B& if_false) {
  using T = std::common_type_t<A, B>;
  if (std::is_constant_evaluated()) return condition ? T(if_true) : T(if_false);
  // Like a `Simd` with one lane. `?:` on numbers can become a choice between two places in memory,
  // and `jvp` is then wrong if one of them holds a constant.
  using Lane = T __attribute__((ext_vector_type(1)));
  using Mask = decltype(Lane() == Lane());
  const Lane chosen = Mask(condition ? -1 : 0) ? Lane(T(if_true)) : Lane(T(if_false));
  return chosen[0];
}

/// Whether a comparison holds in at least one lane.
/// @param mask Result of the comparison.
/// @return `true` if any lane is true.
template <class T, int N> constexpr bool any_of(SimdMask<T, N> mask) {
  return __builtin_reduce_or(mask.bits_) != 0;
}

/// The comparison itself, so that a kernel also works for plain numbers.
/// @param condition Result of the comparison.
/// @return `condition`.
ANSATZ_FUNCTION constexpr bool any_of(std::same_as<bool> auto condition) { return condition; }

/// Whether a comparison holds in every lane.
/// @param mask Result of the comparison.
/// @return `true` if all lanes are true.
template <class T, int N> constexpr bool all_of(SimdMask<T, N> mask) {
  return __builtin_reduce_and(mask.bits_) != 0;
}

/// The comparison itself, so that a kernel also works for plain numbers.
/// @param condition Result of the comparison.
/// @return `condition`.
ANSATZ_FUNCTION constexpr bool all_of(std::same_as<bool> auto condition) { return condition; }

/// Sum of all lanes.
/// @param x Numbers to add.
/// @return Their sum.
template <class T, int N> constexpr T reduce(Simd<T, N> x) {
  T sum = x[0];
  for (int lane = 1; lane < N; ++lane) {
    sum += x[lane];
  }
  return sum;
}

/// The number itself, so that a kernel also works for plain numbers.
/// @param x Plain number.
/// @return `x`.
template <std::floating_point T> ANSATZ_FUNCTION constexpr T reduce(T x) { return x; }

} // namespace ansatz::core
