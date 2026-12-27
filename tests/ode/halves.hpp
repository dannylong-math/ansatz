// A state whose size can change without any loss, for the tests of resize events.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

// Any even number of unknowns. In every vector, all entries of the first half are equal, and all of
// the second half. For equations such as u' = sin(t) - k u^2 for each entry, it stays so.
struct Halves {
  using Vector = ansatz::linalg::Vector<double>;

  // Allocates, and sets the values at the start.
  void start() {
    registry.allocate();
    set(u, 1, 2);
    set(k, 0.5, 3);
  }
  static void set(Vector& vector, double first, double second) {
    const auto values = vector.owned_values();
    std::ranges::fill(values.first(values.size() / 2), first);
    std::ranges::fill(values.last(values.size() / 2), second);
  }
  void resize(ansatz::core::LocalIndex size) {
    registry.resize(layout, {.owned = size}, []<class T>(std::span<const T> from, std::span<T> to) {
      for (std::size_t i = 0; i < to.size(); ++i) { to[i] = from[i * from.size() / to.size()]; }
    });
  }
  // One number of each half, after a check that the others are the same.
  [[nodiscard]] std::array<double, 2> values() const {
    const auto all = u.owned_values();
    const std::array result{all.front(), all.back()};
    for (std::size_t i = 0; i < all.size(); ++i) {
      boost::ut::expect(boost::ut::that % all[i] == result.at(2 * i / all.size())) << "i=" << i;
    }
    return result;
  }

  ansatz::core::Context<> context;
  ansatz::core::MemoryRegistry<> registry{context};
  ansatz::linalg::Layout<> layout{registry.create_layout({.owned = 10})};
  Vector u = layout.create_vector<double>(ansatz::core::Lifetime::persistent);
  Vector k = layout.create_vector<double>(ansatz::core::Lifetime::persistent);
};
