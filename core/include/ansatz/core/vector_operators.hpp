/// @file
/// The syntax `y = a * x + b * z` for vectors, on top of a few named functions.
#pragma once

#include <ansatz/core/annotations.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <utility>

namespace ansatz::core {

namespace detail {

template <class T, std::size_t N, std::size_t M>
ANSATZ_FUNCTION constexpr std::array<T, N + M> join(const std::array<T, N>& a,
                                                    const std::array<T, M>& b) {
  return [&]<std::size_t... I, std::size_t... J>(std::index_sequence<I...>,
                                                 std::index_sequence<J...>) {
    return std::array<T, N + M>{a[I]..., b[J]...};
  }(std::make_index_sequence<N>(), std::make_index_sequence<M>());
}

} // namespace detail

/// The sum \f$c_1 v_1 + \dots + c_N v_N\f$, written down but not computed.
///
/// `VectorOperators` creates it, and computes it when it is assigned to a vector. It can be kept
/// in a variable: it holds the coefficients, and points to the vectors. These have to exist until
/// it is assigned, and it uses the values they have then.
///
/// @warning Do not keep or return a sum of vectors that are temporary or local, as small vectors
/// often are. `y = 2 * f(x) + z` is fine, but after `auto sum = 2 * f(x) + z;` the vector from
/// `f` is gone. Compilers notice this only in simple cases.
///
/// @tparam V Type of the vectors.
/// @tparam N Number of terms.
template <class V, std::size_t N>
struct LinearCombination {
  std::array<typename V::value_type, N> coefficients; ///< What the vectors are multiplied by.
  std::array<const V*, N> vectors;                    ///< The vectors, none of them null.

  /// The same sum with all signs changed.
  /// @param a Sum to negate.
  /// @return Sum with as many terms.
  ANSATZ_FUNCTION friend constexpr LinearCombination operator-(LinearCombination a) {
    for (auto& coefficient : a.coefficients) coefficient = -coefficient;
    return a;
  }

  /// All terms of two sums.
  /// @tparam M Number of terms of the second.
  /// @param a First terms.
  /// @param b Last terms.
  /// @return Sum of both.
  template <std::size_t M>
  ANSATZ_FUNCTION friend constexpr LinearCombination<V, N + M>
  operator+(const LinearCombination& a, const LinearCombination<V, M>& b) {
    return {detail::join(a.coefficients, b.coefficients), detail::join(a.vectors, b.vectors)};
  }

  /// All terms of two sums, those of the second with changed signs.
  /// @tparam M Number of terms of the second.
  /// @param a First terms.
  /// @param b Last terms.
  /// @return Difference of both.
  template <std::size_t M>
  ANSATZ_FUNCTION friend constexpr LinearCombination<V, N + M>
  operator-(const LinearCombination& a, const LinearCombination<V, M>& b) {
    return a + (-b);
  }

  /// Adds a vector as the last term.
  /// @param a First terms.
  /// @param x Vector to add.
  /// @return Sum with one more term.
  ANSATZ_FUNCTION friend constexpr LinearCombination<V, N + 1>
  operator+(const LinearCombination& a, const V& x [[clang::lifetimebound]]) {
    return a + 1 * x;
  }

  /// Subtracts a vector as the last term.
  /// @param a First terms.
  /// @param x Vector to subtract.
  /// @return Sum with one more term.
  ANSATZ_FUNCTION friend constexpr LinearCombination<V, N + 1>
  operator-(const LinearCombination& a, const V& x [[clang::lifetimebound]]) {
    return a + (-x);
  }

  /// Adds a sum to a vector, which becomes the first term.
  /// @param x Vector.
  /// @param a Last terms.
  /// @return Sum with one more term.
  ANSATZ_FUNCTION friend constexpr LinearCombination<V, N + 1>
  operator+(const V& x [[clang::lifetimebound]], const LinearCombination& a) {
    return 1 * x + a;
  }

  /// Subtracts a sum from a vector, which becomes the first term.
  /// @param x Vector.
  /// @param a Last terms, whose signs change.
  /// @return Sum with one more term.
  ANSATZ_FUNCTION friend constexpr LinearCombination<V, N + 1>
  operator-(const V& x [[clang::lifetimebound]], const LinearCombination& a) {
    return 1 * x + (-a);
  }
};

/// Base class that gives a vector its operators.
///
/// A vector type inherits it, implements the named functions listed at `ansatz::core::Vector`,
/// and names the assignment, which C++ would hide otherwise:
///
/// ```cpp
/// class MyVector : public core::VectorOperators<MyVector> {
/// public:
///   using value_type = double;
///   using core::VectorOperators<MyVector>::operator=;
///   void scale(double a);
///   // ... and the other named functions
/// };
/// ```
///
/// Sums and differences of vectors, each with or without a number in front, can then be assigned,
/// added and subtracted. Such a statement calls one named function, so it runs one loop however
/// many terms it has, and creates no temporary vector:
///
/// | Statement | Calls |
/// | --- | --- |
/// | `y = a * x + b * z` | `y.set_linear_combination(...)` |
/// | `y += a * x` | `y.add_scaled(a, x)` |
/// | `y += a * x + b * z` | `y.set_linear_combination(...)`, with `y` as the first term |
/// | `y *= a` | `y.scale(a)` |
///
/// The vector on the left may also appear on the right.
///
/// @tparam Derived Type of the vector.
template <class Derived>
class VectorOperators {
public:
  /// Computes a sum in one loop.
  ///
  /// @tparam N Number of terms.
  /// @param sum What to compute. It may contain this vector.
  /// @return This vector.
  template <std::size_t N>
  ANSATZ_FUNCTION constexpr Derived& operator=(const LinearCombination<Derived, N>& sum) {
    using T = typename Derived::value_type;
    self().set_linear_combination(std::span<const T, N>(sum.coefficients),
                                  std::span<const Derived* const, N>(sum.vectors));
    return self();
  }

  /// Adds a sum in one loop.
  ///
  /// @tparam N Number of terms.
  /// @param sum What to add. It may contain this vector.
  /// @return This vector.
  template <std::size_t N>
  ANSATZ_FUNCTION constexpr Derived& operator+=(const LinearCombination<Derived, N>& sum) {
    if constexpr (N == 1) {
      self().add_scaled(sum.coefficients[0], *sum.vectors[0]);
      return self();
    } else {
      return *this = self() + sum;
    }
  }

  /// Subtracts a sum in one loop.
  ///
  /// @tparam N Number of terms.
  /// @param sum What to subtract. It may contain this vector.
  /// @return This vector.
  template <std::size_t N>
  ANSATZ_FUNCTION constexpr Derived& operator-=(const LinearCombination<Derived, N>& sum) {
    return *this += -sum;
  }

  /// Adds a vector.
  ///
  /// @param x Vector to add.
  /// @return This vector.
  ANSATZ_FUNCTION constexpr Derived& operator+=(const Derived& x) { return *this += 1 * x; }

  /// Subtracts a vector.
  ///
  /// @param x Vector to subtract.
  /// @return This vector.
  ANSATZ_FUNCTION constexpr Derived& operator-=(const Derived& x) { return *this += -x; }

  /// Multiplies every value by a number.
  ///
  /// @tparam V The type of the vector. It is a parameter only because `Derived` is not complete
  ///   yet when it inherits this class.
  /// @param a The number.
  /// @return This vector.
  template <std::same_as<Derived> V = Derived>
  ANSATZ_FUNCTION constexpr V& operator*=(const typename V::value_type& a) {
    self().scale(a);
    return self();
  }

  /// A vector times a number.
  ///
  /// @tparam V The type of the vector.
  /// @param a The number.
  /// @param x The vector.
  /// @return Sum with one term.
  template <std::same_as<Derived> V>
  ANSATZ_FUNCTION friend constexpr LinearCombination<V, 1>
  operator*(const typename V::value_type& a, const V& x [[clang::lifetimebound]]) {
    return {{a}, {&x}};
  }

  /// A vector with changed signs.
  ///
  /// @param x The vector.
  /// @return Sum with one term.
  ANSATZ_FUNCTION friend constexpr LinearCombination<Derived, 1>
  operator-(const Derived& x [[clang::lifetimebound]]) {
    return -(1 * x);
  }

  /// The sum of two vectors.
  ///
  /// @param x First vector.
  /// @param y Second vector.
  /// @return Sum with two terms.
  ANSATZ_FUNCTION friend constexpr LinearCombination<Derived, 2>
  operator+(const Derived& x [[clang::lifetimebound]], const Derived& y [[clang::lifetimebound]]) {
    return 1 * x + 1 * y;
  }

  /// The difference of two vectors.
  ///
  /// @param x First vector.
  /// @param y Vector to subtract.
  /// @return Sum with two terms.
  ANSATZ_FUNCTION friend constexpr LinearCombination<Derived, 2>
  operator-(const Derived& x [[clang::lifetimebound]], const Derived& y [[clang::lifetimebound]]) {
    return 1 * x + (-y);
  }

private:
  friend Derived;

  /// Private, so that a class cannot inherit the operators of another one by mistake.
  /// Explicit, so that `y = {}` can only mean the assignment of a vector.
  explicit VectorOperators() = default;

  /// This object as what it is.
  ///
  /// @return The vector.
  ANSATZ_FUNCTION constexpr Derived& self() { return static_cast<Derived&>(*this); }
};

} // namespace ansatz::core
