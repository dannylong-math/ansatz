// The same linear problems for one long vector and for a vector of blocks.
#pragma once

#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/vector.hpp>

#include "krylov_problems.hpp"

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

// The values of all blocks behind each other.
template <class V>
std::vector<double> numbers_of(const V& x) {
  std::vector<double> numbers;
  if constexpr (requires { x.blocks(); }) {
    for (const auto& block : x.blocks()) { numbers.append_range(numbers_of(block)); }
  } else {
    numbers.append_range(x.owned_values());
  }
  return numbers;
}

template <class V>
void set_numbers(V& x, std::span<const double> numbers) {
  if constexpr (requires { x.blocks(); }) {
    for (auto& block : x.blocks()) {
      const std::size_t size = block.owned_values().size();
      set_numbers(block, numbers.first(size));
      numbers = numbers.subspan(size);
    }
  } else {
    for (std::size_t i = 0; i < numbers.size(); ++i) {
      x.owned_values()[i] = static_cast<typename V::value_type>(numbers[i]);
    }
  }
}

inline std::vector<double> product(const Matrix& a, const std::vector<double>& x) {
  std::vector<double> y;
  for (const std::vector<double>& row : a.rows) {
    double sum = 0;
    for (std::size_t j = 0; j < x.size(); ++j) { sum += row[j] * x[j]; }
    y.push_back(sum);
  }
  return y;
}

// A dense matrix for the values of all blocks together.
struct BlockMatrix {
  Matrix matrix;

  template <class In, class Out>
  Evaluation apply(const In& x, Out& y) const {
    set_numbers(y, product(matrix, numbers_of(x)));
    return ansatz::core::ok();
  }
};

// Calls a function with a registry and a layout, first for vectors of 12 values, then for vectors
// with a block of 5 and one of 7. Returns both results.
template <class Body>
auto with_and_without_blocks(const Body& body) {
  const ansatz::core::Context context;
  ansatz::core::MemoryRegistry registry(context);
  const ansatz::linalg::Layout all(registry.create_layout({.owned = 12}));
  const ansatz::linalg::BlockLayout blocks(
      std::vector{ansatz::linalg::Layout(registry.create_layout({.owned = 5})),
                  ansatz::linalg::Layout(registry.create_layout({.owned = 7}))});
  registry.allocate();
  auto first = body(registry, all);
  return std::pair(std::move(first), body(registry, blocks));
}
