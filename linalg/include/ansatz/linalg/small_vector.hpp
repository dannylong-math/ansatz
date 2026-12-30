/// @file
/// Vectors with a few numbers, for use inside kernels.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/vector_operators.hpp>

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

namespace ansatz::linalg {

namespace detail {

// Whether a kernel may write a number of type U where it needs a T. As for Simd, a double does not
// silently become a float.
template <class U, class T>
concept NumberFor =
    std::convertible_to<U, T> && !(std::floating_point<U> && std::floating_point<T> &&
                                   std::numeric_limits<U>::digits > std::numeric_limits<T>::digits);

} // namespace detail

/// A vector with a size known at compile time, which is used like a number.
///
/// It lives where it is declared and never allocates memory. Copies are independent of each
/// other. It has the same functions and operators as a large vector, see `ansatz::core::Vector`:
///
/// ```cpp
/// linalg::SmallVector<Real, 3> x{1, 2, 3};
/// linalg::SmallVector<Real, 3> y = 2 * x + z;
/// Real length = y.norm();
/// ```
///
/// If `T` is a `Simd`, each lane is a separate vector, and `dot` and the norms have a result for
/// each lane.
///
/// Declare the type of a sum, as above. With `auto`, it stays a `ansatz::core::LinearCombination`,
/// which refers to its vectors.
///
/// @tparam T Type of the numbers: `float`, `double` or a `Simd` of them.
/// @tparam N Number of values.
template <core::Number T, std::size_t N>
  requires(N > 0)
class SmallVector : public core::VectorOperators<SmallVector<T, N>> {
public:
  /// Type of the numbers.
  using value_type = T;

  using core::VectorOperators<SmallVector>::operator=;

  /// All values 0.
  constexpr SmallVector() = default;

  /// The given values.
  ///
  /// A `double` is not accepted where `T` is made of `float`: write `Real(0.1)`.
  ///
  /// @param values One number for each value of the vector.
  template <class... U>
    requires(sizeof...(U) == N) && (detail::NumberFor<U, T> && ...)
  ANSATZ_FUNCTION constexpr explicit(N == 1) SmallVector(const U&... values)
      : values_{static_cast<T>(values)...} {}

  /// The result of a sum.
  ///
  /// @tparam Terms Number of terms.
  /// @param sum What to compute.
  template <std::size_t Terms>
  ANSATZ_FUNCTION constexpr SmallVector(const core::LinearCombination<SmallVector, Terms>& sum) {
    *this = sum;
  }

  /// The values of a vector with another type of number, rounded if necessary.
  ///
  /// @tparam U Its type of number. Plain numbers can become a `Simd`, but not the reverse.
  /// @param x The vector to convert.
  template <class U>
    requires(!std::same_as<U, T>) && std::constructible_from<T, U>
  ANSATZ_FUNCTION constexpr explicit SmallVector(const SmallVector<U, N>& x) {
    // No loop, as Enzyme 0.0.263 can then give wrong derivatives if a value is replaced later.
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      ((values_[I] = static_cast<T>(x[I])), ...);
    }(std::make_index_sequence<N>());
  }

  /// Number of values.
  ///
  /// @return `N`.
  ANSATZ_FUNCTION static constexpr std::size_t size() { return N; }

  /// One of the values.
  ///
  /// @param i Its index.
  /// @return The value, to read or change.
  /// @pre `i` is less than `N`.
  ANSATZ_FUNCTION constexpr T& operator[](std::size_t i) {
    assert(i < N);
    return values_[i];
  }

  /// One of the values, to read only.
  ///
  /// @param i Its index.
  /// @return The value.
  /// @pre `i` is less than `N`.
  ANSATZ_FUNCTION constexpr const T& operator[](std::size_t i) const {
    assert(i < N);
    return values_[i];
  }

  /// @name Algebra
  /// The named functions behind the operators, and reductions.
  /// @{

  /// Sets all values to 0.
  ANSATZ_FUNCTION constexpr void zero() { *this = SmallVector(); }

  /// Copies all values, like `y = x`.
  ///
  /// @param x The vector to copy.
  ANSATZ_FUNCTION constexpr void copy(const SmallVector& x) { *this = x; }

  /// Multiplies all values by a number, like `y *= a`.
  ///
  /// @param a The number.
  // TODO(blas): scal.
  ANSATZ_FUNCTION constexpr void scale(const T& a) {
    const T factor = a; // a copy, as `a` may be one of the values
    for (T& value : values_) value *= factor;
  }

  /// Adds a multiple of a vector, like `y += a * x`.
  ///
  /// @param a What `x` is multiplied by.
  /// @param x The vector to add. It may be this one.
  // TODO(blas): axpy.
  ANSATZ_FUNCTION constexpr void add_scaled(const T& a, const SmallVector& x) {
    const T factor = a; // a copy, as `a` may be one of the values
    for (std::size_t i = 0; i < N; ++i) values_[i] += factor * x.values_[i];
  }

  /// Computes a sum of vectors in one loop, like `y = a * x + b * z`.
  ///
  /// @tparam Terms Number of terms, or `std::dynamic_extent`.
  /// @param coefficients What each vector is multiplied by. Without any, the result is 0.
  /// @param vectors The vectors to add. This one may be among them.
  /// @pre There are as many vectors as coefficients, and no coefficient is a value of this vector.
  template <std::size_t Terms>
  ANSATZ_FUNCTION constexpr void
  set_linear_combination(std::span<const T, Terms> coefficients,
                         std::span<const SmallVector* const, Terms> vectors) {
    assert(coefficients.size() == vectors.size() && "each vector needs one coefficient");
    if constexpr (Terms == std::dynamic_extent) {
      for (std::size_t i = 0; i < N; ++i) {
        T sum = 0;
        for (std::size_t k = 0; k < vectors.size(); ++k) {
          sum += coefficients[k] * vectors[k]->values_[i];
        }
        values_[i] = sum;
      }
    } else {
      // Without a loop over the terms, so that the compiler always removes the array of pointers.
      // If Enzyme finds pointers to constant vectors and to others in one array, `jvp` is wrong.
      [&]<std::size_t... Term>(std::index_sequence<Term...>) {
        for (std::size_t i = 0; i < N; ++i) {
          values_[i] = (T(0) + ... + (coefficients[Term] * vectors[Term]->values_[i]));
        }
      }(std::make_index_sequence<Terms>());
    }
  }

  /// The sum of the products of the values.
  ///
  /// @param x The other vector. It may be this one.
  /// @return The dot product.
  // TODO(blas): dot.
  [[nodiscard]] ANSATZ_FUNCTION constexpr T dot(const SmallVector& x) const {
    T sum = 0;
    for (std::size_t i = 0; i < N; ++i) sum += values_[i] * x.values_[i];
    return sum;
  }

  /// The 2-norm.
  ///
  /// Its derivative at a vector of zeros is NaN.
  ///
  /// @return The square root of the sum of the squares.
  // TODO(blas): nrm2.
  [[nodiscard]] ANSATZ_FUNCTION T norm() const { return core::sqrt(dot(*this)); }

  /// The weighted root mean square norm: that of the values times their weights.
  ///
  /// With the weights 1 / (tolerance of the value), a norm below 1 means that an error is within
  /// its tolerance on average.
  ///
  /// @param weights What each value is multiplied by.
  /// @return The norm.
  [[nodiscard]] ANSATZ_FUNCTION T wrms_norm(const SmallVector& weights) const {
    T sum = 0;
    for (std::size_t i = 0; i < N; ++i) {
      const T scaled = values_[i] * weights.values_[i];
      sum += scaled * scaled;
    }
    return core::sqrt(sum / static_cast<T>(N));
  }

  /// The largest absolute value after multiplication with the weights.
  ///
  /// @param weights What each value is multiplied by.
  /// @return The norm. NaN if one of the products is.
  [[nodiscard]] ANSATZ_FUNCTION T weighted_max_norm(const SmallVector& weights) const {
    T largest = 0;
    for (std::size_t i = 0; i < N; ++i) {
      // Enzyme marks derivatives as never NaN. Both comparisons need a number without that mark, or
      // Clang 23 replaces a NaN in `largest` by the next value.
      const T scaled = core::detail::with_unknown_origin(core::abs(values_[i] * weights[i]));
      // A comparison with NaN is false, so core::max would lose one.
      largest = core::select(scaled > largest || scaled != scaled, scaled, largest);
    }
    return largest;
  }

  /// @}

private:
  std::array<T, N> values_{}; ///< The numbers.
};

/// A vector with the size and the type of the given numbers, such as `SmallVector{1.0, 2.0}`.
template <core::Number T, std::same_as<T>... More>
SmallVector(T, More...) -> SmallVector<T, 1 + sizeof...(More)>;

/// Chooses between two vectors in each lane, where a kernel for plain numbers would branch.
///
/// @tparam T Type of the numbers: `float`, `double` or a `Simd` of them.
/// @tparam N Number of values.
/// @param mask Which vector to take: a `bool`, or a `ansatz::core::SimdMask` with one answer for
///   each lane.
/// @param if_true Vector for the lanes where `mask` is true.
/// @param if_false Vector for the other lanes.
/// @return The chosen values.
template <core::Number T, std::size_t N>
[[nodiscard]] ANSATZ_FUNCTION SmallVector<T, N>
select(const decltype(T() == T())& mask, const SmallVector<T, N>& if_true,
       const SmallVector<T, N>& if_false) {
  SmallVector<T, N> chosen;
  for (std::size_t i = 0; i < N; ++i) chosen[i] = core::select(mask, if_true[i], if_false[i]);
  return chosen;
}

} // namespace ansatz::linalg
