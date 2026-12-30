/// @file
/// Random numbers that are the same in every run, on every computer.
#pragma once

#include <ansatz/core/annotations.hpp>

#include <cstdint>

namespace ansatz::linalg::detail {

// The generator SplitMix64 of Steele, Lea and Flood, "Fast splittable pseudorandom number
// generators", 2014. Number i follows from the seed and i alone, so a loop can run in any order.
// Those of the standard library would need one state for all, and its distributions give other
// numbers with each implementation.
ANSATZ_FUNCTION constexpr std::uint64_t random_bits(std::uint64_t seed, std::uint64_t i) {
  std::uint64_t bits = seed + (i + 1) * 0x9e3779b97f4a7c15;
  bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9;
  bits = (bits ^ (bits >> 27)) * 0x94d049bb133111eb;
  return bits ^ (bits >> 31);
}

// A seed for one of several parts, such as that of a rank. Its numbers have nothing in common with
// those of the other parts, nor with those of another seed.
constexpr std::uint64_t random_seed(std::uint64_t seed, std::uint64_t part) {
  return random_bits(random_bits(seed, 0), part);
}

// The same bits as a number between -1 and 1, each equally likely.
ANSATZ_FUNCTION constexpr double random_number(std::uint64_t seed, std::uint64_t i) {
  return static_cast<double>(static_cast<std::int64_t>(random_bits(seed, i)) >> 11) * 0x1p-52;
}

} // namespace ansatz::linalg::detail
