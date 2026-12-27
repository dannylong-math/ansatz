/// @file
/// The largest absolute value on any rank, for maximum norms.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/ranks_in_step.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <limits>

namespace ansatz::core {

/// The part of this rank in a maximum norm.
///
/// NaN is kept apart from the other values, as a maximum could lose it.
///
/// @tparam T Type of the norm.
template <std::floating_point T>
struct LocalMaxNorm {
  double largest = 0;   ///< The largest absolute value on this rank, or 0 without any.
  bool has_nan = false; ///< Whether one of the values is NaN. The norm is then NaN.

  /// The part for a rank whose largest absolute value is known.
  ///
  /// @param number The value, which can be NaN.
  /// @return The part.
  [[nodiscard]] static LocalMaxNorm of(double number) {
    const bool has_nan = is_nan(number);
    return {.largest = has_nan ? 0.0 : number, .has_nan = has_nan};
  }

  /// Takes the values of another part into account, for the norm of several vectors together.
  ///
  /// @param other The part of another vector on this rank.
  void include(const LocalMaxNorm& other) {
    largest = std::max(largest, other.largest);
    has_nan = has_nan || other.has_nan;
  }
};

/// Finds the largest absolute value on any rank, with one message.
///
/// ```cpp
/// auto part = x.local_max_norm();
/// part.include(y.local_max_norm());
/// const double largest = core::max_over_ranks(context, part); // of both vectors
/// ```
///
/// All ranks call it together, and all get the same result.
///
/// @param context Connects the ranks.
/// @param part What this rank found.
/// @return The norm, or 0 if no rank has a value. NaN if one of the values is.
// TODO: with several parts, once a solver needs more than one norm at a time.
template <Backend B, Communication C, std::floating_point T>
[[nodiscard]] T max_over_ranks(const Context<B, C>& context, const LocalMaxNorm<T>& part) {
  std::array<double, 2> numbers{part.largest, part.has_nan ? 1.0 : 0.0};
  detail::check_in_step(context.communication(), detail::Step::maximum);
  context.communication().max(numbers);
  return numbers[1] > 0 ? std::numeric_limits<T>::quiet_NaN() : static_cast<T>(numbers[0]);
}

} // namespace ansatz::core
