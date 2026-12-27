/// @file
/// The loops of `ansatz::linalg::Basis`, which work on many vectors at once.
///
/// They go through the values in chunks that fit into the fastest cache, and finish one chunk for
/// all vectors before the next. The vector that is combined with the block is then read from main
/// memory once, and not once for each vector of the block.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/simd.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <span>
#include <type_traits>

namespace ansatz::linalg::detail {

// Vectors of the same size in one piece of memory.
template <class T>
struct Block {
  T* first;             // the first number of the first vector
  std::size_t distance; // from a vector to the next

  [[nodiscard]] T* vector(std::size_t j) const { return first + j * distance; }
};

// How many values of each vector are in a chunk, and how many vectors one pass over a chunk
// combines. Measured on a CPU with an L1 cache of 48 KiB, where the first is best from 512 to 2048.
// TODO(benchmarks): measure on other computers. A GPU needs another order of the loops.
inline constexpr core::LocalIndex chunk_size = 1024;
inline constexpr std::size_t group_size = 4;

// The chunks that `size` values are divided into.
inline core::IndexRange chunks_of(core::LocalIndex size) {
  return {.begin = 0, .end = size / chunk_size + (size % chunk_size == 0 ? 0 : 1)};
}

// The values of one chunk. All chunks but the last are full.
inline core::IndexRange values_of(core::LocalIndex chunk, core::LocalIndex size) {
  const core::LocalIndex begin = chunk * chunk_size;
  return {.begin = begin, .end = begin + std::min(chunk_size, size - begin)};
}

// Calls `body.operator()<Count>(j)` for groups of `Count` vectors that start at j, where Count is
// `group_size` as long as there are enough, and then 1.
template <class Body>
void for_each_group(std::size_t vectors, const Body& body) {
  std::size_t j = 0;
  for (; j + group_size <= vectors; j += group_size) body.template operator()<group_size>(j);
  for (; j < vectors; ++j) body.template operator()<1>(j);
}

// The dot products of x with `Count` vectors, over some of the values.
//
// It adds up in 8 lanes on every computer. The compiler may not change the order of a sum, so a
// plain loop would add one number at a time.
template <std::size_t Count, class S, class T>
std::array<double, Count> dot_products(const S* x, const std::array<const T*, Count>& vectors,
                                       core::IndexRange range) {
  constexpr int lanes = 8;
  using Lanes = core::Simd<double, lanes>;
  const auto load = [](const auto* values) {
    return Lanes([values](int lane) { return static_cast<double>(values[lane]); });
  };
  std::array<Lanes, Count> in_lanes{};
  core::LocalIndex i = range.begin;
  for (; range.end - i >= lanes; i += lanes) {
    const Lanes here = load(x + i);
    for (std::size_t k = 0; k < Count; ++k) in_lanes[k] += here * load(vectors[k] + i);
  }
  std::array<double, Count> sums{};
  for (std::size_t k = 0; k < Count; ++k) {
    sums[k] = core::reduce(in_lanes[k]);
    for (core::LocalIndex rest = i; rest < range.end; ++rest) {
      sums[k] += static_cast<double>(x[rest]) * static_cast<double>(vectors[k][rest]);
    }
  }
  return sums;
}

// The dot products of x with the first vectors of a block, one for each number in `products`.
// TODO(blas): gemv, with the block as a transposed matrix. BLAS needs equal precisions.
template <core::Backend B, class S, class T>
void multiply_transposed(const B& backend, Block<const T> block, std::span<const S> x,
                         std::span<double> products) {
  // The most products that one reduction computes. A basis rarely has more vectors.
  constexpr std::size_t most = 32;
  using Sums = std::array<double, most>;
  const auto size = static_cast<core::LocalIndex>(x.size());
  for (std::size_t first = 0; first < products.size(); first += most) {
    const std::size_t count = std::min(most, products.size() - first);
    const auto add = [](Sums a, const Sums& b) {
      std::ranges::transform(a, b, a.begin(), std::plus<>());
      return a;
    };
    const auto sums_of_chunk = [=, x = x.data()](core::LocalIndex chunk) {
      Sums sums{};
      for_each_group(count, [&]<std::size_t Count>(std::size_t j) {
        std::array<const T*, Count> vectors;
        for (std::size_t k = 0; k < Count; ++k) vectors[k] = block.vector(first + j + k);
        const auto group = dot_products(x, vectors, values_of(chunk, size));
        std::ranges::copy(group, sums.begin() + static_cast<std::ptrdiff_t>(j));
      });
      return sums;
    };
    const Sums sums = backend.reduce(chunks_of(size), Sums{}, add, sums_of_chunk);
    std::copy_n(sums.begin(), count, products.begin() + static_cast<std::ptrdiff_t>(first));
  }
}

// Sets each number of y to a multiple of that of x. It computes in `double`, and rounds once.
template <core::Backend B, class S, class T>
void set_multiple(const B& backend, double a, std::span<const S> x, std::span<T> y) {
  backend.for_each({.begin = 0, .end = static_cast<core::LocalIndex>(x.size())},
                   [a, from = x.data(), to = y.data()](core::LocalIndex i) {
                     to[i] = static_cast<T>(a * static_cast<double>(from[i]));
                   });
  backend.wait();
}

// Adds multiples of the first vectors of a block to y, one for each coefficient, in one loop.
// After each group of vectors, y is rounded to its own type.
// TODO(blas): gemv. BLAS needs equal precisions.
template <core::Backend B, class S, class T>
void add_multiplied(const B& backend, std::span<const double> coefficients, Block<const T> block,
                    std::span<S> y) {
  using Number = std::common_type_t<S, T>; // the more precise one
  const auto size = static_cast<core::LocalIndex>(y.size());
  // TODO: a GPU cannot run it, as the coefficients are in the memory of the host.
  backend.for_each(chunks_of(size), [=, y = y.data()](core::LocalIndex chunk) {
    const core::IndexRange range = values_of(chunk, size);
    for_each_group(coefficients.size(), [&]<std::size_t Count>(std::size_t j) {
      std::array<Number, Count> c;
      std::array<const T*, Count> vectors;
      for (std::size_t k = 0; k < Count; ++k) {
        c[k] = static_cast<Number>(coefficients[j + k]);
        vectors[k] = block.vector(j + k);
      }
      for (core::LocalIndex i = range.begin; i < range.end; ++i) {
        Number sum = y[i];
        for (std::size_t k = 0; k < Count; ++k) sum += c[k] * static_cast<Number>(vectors[k][i]);
        y[i] = static_cast<S>(sum);
      }
    });
  });
  backend.wait();
}

} // namespace ansatz::linalg::detail
