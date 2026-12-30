/// @file
/// The ways to combine numbers that several cells or ranks computed for the same place.
#pragma once

#include <ansatz/core/annotations.hpp>

#include <concepts>
#include <cstdint>
#include <limits>

namespace ansatz::core {

/// How several results for the same value of a field are combined.
enum class Combine : std::uint8_t {
  add, ///< Their sum, added to what the field held before.
  max, ///< The largest of them and of what the field held before. NaN if any of them is.
};

/// The number that changes nothing when it is combined with another one.
///
/// @tparam T Type of the number.
/// @param combine How the numbers are combined.
/// @return 0 for `Combine::add`, and minus infinity for `Combine::max`.
template <std::floating_point T>
[[nodiscard]] ANSATZ_FUNCTION constexpr T neutral_value(Combine combine) noexcept {
  return combine == Combine::add ? T(0) : -std::numeric_limits<T>::infinity();
}

} // namespace ansatz::core
