// The nodes of a continuous space on a periodic box, numbered in the simplest way: as one large
// regular grid. Function spaces are compared with it.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/mesh/cartesian.hpp>

#include "cartesian_checks.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <string>
#include <vector>

template <int D>
class NodeGrid {
public:
  // Each cell adds `order` nodes along a direction and shares `shared` more with the next one.
  NodeGrid(const Position<D>& cells, int order, int shared = 1)
      : cells_(cells), order_(order), line_nodes_(order + shared) {}

  // Number of different points. The last ones in each direction are the first ones again.
  [[nodiscard]] std::size_t size() const {
    std::size_t points = 1;
    for (const auto count : cells_) { points *= static_cast<std::size_t>(count * order_); }
    return points;
  }

  [[nodiscard]] std::size_t nodes_per_cell() const {
    std::size_t nodes = 1;
    for (int d = 0; d < D; ++d) { nodes *= static_cast<std::size_t>(line_nodes_); }
    return nodes;
  }

  // Number of the point at which a cell has its node `i`. Both count first along x.
  [[nodiscard]] std::size_t point(const Position<D>& cell, int i) const {
    std::size_t number = 0;
    std::size_t stride = 1;
    for (std::size_t d = 0; d < D; ++d) {
      const auto along = cells_[d] * order_;
      number += stride * static_cast<std::size_t>((cell[d] * order_ + i % line_nodes_) % along);
      stride *= static_cast<std::size_t>(along);
      i /= line_nodes_;
    }
    return number;
  }

private:
  Position<D> cells_;
  int order_;
  int line_nodes_;
};

// All boxes with one to three cells in each direction.
template <int D>
std::vector<ansatz::mesh::CartesianBox<D>> small_boxes() {
  Position<D> three{};
  three.fill(3);
  std::vector<ansatz::mesh::CartesianBox<D>> boxes;
  for (auto cells : all_positions<D>(three)) {
    for (auto& count : cells) { ++count; }
    boxes.push_back({.cells = cells});
  }
  return boxes;
}

// Checks that the numbers are 0, 1, 2, ... in any order.
inline void expect_each_once(std::vector<ansatz::core::LocalIndex> numbers, const std::string& what) {
  using namespace boost::ut;
  std::ranges::sort(numbers);
  std::vector<ansatz::core::LocalIndex> all(numbers.size());
  std::iota(all.begin(), all.end(), 0);
  expect(that % (numbers == all)) << what;
}
