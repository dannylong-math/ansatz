/// @file
/// Input for the kernels: arrays of random numbers.
#pragma once

#include <ansatz/linalg/random.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

namespace ansatz::benchmarks {

/// Length of the arrays: few enough that those of one kernel fit together in the first cache.
inline constexpr std::size_t value_count = 512;

/// One array, aligned for the widest registers.
template <class T> struct alignas(64) Values : std::array<T, value_count> {};

/// Where the values of an input are.
struct Range {
  double low;  ///< Smallest value.
  double high; ///< Largest value.
};

/// Fills arrays with the same random numbers in every run.
/// @param arrays Arrays to fill.
/// @param ranges Range of the values, for each array.
/// @param seed Which numbers to take.
template <class T, std::size_t Count>
void fill_random(std::array<Values<T>, Count>& arrays, const std::array<Range, Count>& ranges,
                 std::uint64_t seed) {
  for (std::size_t j = 0; j < Count; ++j) {
    const std::uint64_t own_seed = linalg::detail::random_seed(seed, j);
    for (std::size_t i = 0; i < value_count; ++i) {
      const double between_0_and_1 = (linalg::detail::random_number(own_seed, i) + 1) / 2;
      arrays[j][i] =
          static_cast<T>(ranges[j].low + (ranges[j].high - ranges[j].low) * between_0_and_1);
    }
  }
}

} // namespace ansatz::benchmarks
