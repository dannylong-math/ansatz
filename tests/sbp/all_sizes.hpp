// Shared by the tests of sbp.
#pragma once

#include <ansatz/sbp/quadrature.hpp>

#include <cstddef>
#include <utility>

namespace sbp_support {

// The documentation promises that this many nodes work at compile time.
inline constexpr std::size_t largest_size = 16;

// Calls check.operator()<Rule, N>(name of the rule) for each rule and each number of nodes.
template <class Check>
void for_each_size(const Check& check) {
  using namespace ansatz::sbp;
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (check.template operator()<Gauss, I + 1>("Gauss"), ...);
    (check.template operator()<Radau, I + 1>("Radau"), ...);
  }(std::make_index_sequence<largest_size>());
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (check.template operator()<Lobatto, I + 2>("Lobatto"), ...);
  }(std::make_index_sequence<largest_size - 1>());
}

// Value and slope of the Chebyshev polynomial of a degree, on the interval from 0 to 1. The library
// does not use them. All values are between -1 and 1, and unlike powers of x they differ much from
// each other, so that a small error in a matrix shows.
struct Sample {
  double value;
  double slope;
};
inline Sample polynomial(int degree, double x) {
  const double z = 2 * x - 1;
  Sample before{z, 2};  // degree -1
  Sample p{1, 0};
  for (int k = 0; k < degree; ++k) {
    const Sample next{2 * z * p.value - before.value, 4 * p.value + 2 * z * p.slope - before.slope};
    before = p;
    p = next;
  }
  return p;
}

}  // namespace sbp_support
