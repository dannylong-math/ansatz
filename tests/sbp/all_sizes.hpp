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

}  // namespace sbp_support
