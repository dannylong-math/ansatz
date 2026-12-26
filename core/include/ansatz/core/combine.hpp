/// @file
/// The ways to combine numbers that several cells or ranks computed for the same place.
#pragma once

#include <cstdint>

namespace ansatz::core {

/// How several results for the same value of a field are combined.
enum class Combine : std::uint8_t {
  add, ///< Their sum, added to what the field held before.
  max, ///< The largest of them and of what the field held before. NaN if any of them is.
};

} // namespace ansatz::core
