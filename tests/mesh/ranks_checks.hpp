// Shared by the tests of fields on meshes that are split between ranks.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>

#include "../pretended_nodes.hpp"
#include "../ways_to_share.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Calls a function for each value that this rank owns, once for each of its cells. It gets the
// place of the value on this rank, and that among the values of all ranks: they are in the order of
// the points of the grid, with the components of a point next to each other.
void for_each_owned_value(const auto& cells, const auto& space, const auto& grid,
                          const auto& body) {
  const auto map = space.index_map();
  const auto components = static_cast<int>(space.shape().components);
  const int nodes = map.size / components;
  for (ansatz::core::LocalIndex cell = 0; cell < cells.owned_cells().end; ++cell) {
    for (int i = 0; i < map.size; ++i) {
      const ansatz::core::LocalIndex place = map(cell, i);
      if (place >= space.shape().owned * components) { continue; }
      const std::size_t point = grid.point(cells.position(cell), i % nodes);
      body(static_cast<std::size_t>(place),
           (point * static_cast<std::size_t>(components)) + static_cast<std::size_t>(i / nodes));
    }
  }
}

// Calls `run(options, communication)` for each way to share memory, on real and pretended nodes.
// All have to return the same bits as with messages. Returns these results.
template <class Run>
std::vector<double> run_with_every_sharing(const Run& run, const std::string& what) {
  using namespace boost::ut;
  const auto bits = [](double value) { return std::bit_cast<std::uint64_t>(value); };
  const std::vector<double> sent = run(ansatz::core::LayoutOptions(), ansatz::core::comm::Mpi());
  int way = 0;
  for (const ansatz::core::LayoutOptions& options : ways_with_shared_memory) {
    ++way;
    expect(std::ranges::equal(run(options, ansatz::core::comm::Mpi()), sent, {}, bits, bits))
        << what << "way to share" << way;
    for (const int nodes : {1, 2, 3}) {
      expect(std::ranges::equal(run(options, PretendedNodes(nodes)), sent, {}, bits, bits))
          << what << "way to share" << way << "on" << nodes << "nodes";
    }
  }
  return sent;
}
