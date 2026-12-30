/// @file
/// Integer types that number unknowns, cells and other entities.
///
/// Their sizes are settings of the build: the CMake variables `ANSATZ_GLOBAL_INDEX_BITS` and
/// `ANSATZ_LOCAL_INDEX_BITS`, which are 32 or 64.
#pragma once

#include <cstdint>
#include <type_traits>

namespace ansatz::core {

/// Index that is unique across all ranks, 64 bits wide by default.
///
/// It is never smaller than `LocalIndex`, so converting a local index to a global one is always
/// safe. It is signed, so that differences and loops that count down work as expected.
using GlobalIndex =
    std::conditional_t<ANSATZ_GLOBAL_INDEX_BITS == 64, std::int64_t, std::int32_t>;

/// Index within one rank, or within the ranks that share a node, 32 bits wide by default.
///
/// The smaller type keeps index maps compact and fits more indices into a SIMD register.
/// It is signed, like `GlobalIndex`.
using LocalIndex = std::conditional_t<ANSATZ_LOCAL_INDEX_BITS == 64, std::int64_t, std::int32_t>;

/// The local indices `begin`, `begin + 1`, ..., `end - 1`. Empty if both are the same.
struct IndexRange {
  LocalIndex begin = 0; ///< The first index.
  LocalIndex end = 0;   ///< One past the last index, not less than `begin`.
};

} // namespace ansatz::core
