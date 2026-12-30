// The numbering of a space on a mesh that is split between ranks. One process plays all of them.
#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/ghost_neighbor.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>

#include "cartesian_checks.hpp"
#include "function_space_checks.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace mesh = ansatz::mesh;
using core::LocalIndex;

template <int End, int Inner>
struct NodeCounts {
  static constexpr int end_nodes = End;
  static constexpr int inner_nodes = Inner;
};

constexpr std::size_t nowhere = std::numeric_limits<std::size_t>::max();

// What one rank knows: the point on the regular grid of each of its unknowns, and its neighbors.
struct RankPart {
  LocalIndex owned = 0;
  std::vector<std::size_t> points;
  std::vector<core::GhostNeighbor> neighbors;

  [[nodiscard]] std::vector<std::size_t> sent_to(int rank) const {
    std::vector<std::size_t> sent;
    for (const auto& neighbor : neighbors) {
      if (neighbor.rank != rank) { continue; }
      for (const LocalIndex entry : neighbor.send) {
        expect(entry >= 0 and entry < owned) << "sends an entry of another rank";
        sent.push_back(points.at(static_cast<std::size_t>(entry)));
      }
    }
    return sent;
  }
};

template <int D, class Nodes>
RankPart part_of(const mesh::CartesianMesh<D>& cells, const NodeGrid<D>& grid,
                 const std::string& what) {
  const mesh::FunctionSpace<D, Nodes> space(cells);
  const auto map = space.index_map();
  const core::Shape shape = space.shape();
  RankPart part{.owned = shape.owned,
                .points = std::vector(static_cast<std::size_t>(shape.owned + shape.ghost), nowhere),
                .neighbors = space.ghost_neighbors()};
  for (LocalIndex cell = 0; cell < cells.owned_cells().end; ++cell) {
    for (int i = 0; i < map.size; ++i) {
      const std::size_t point = grid.point(cells.position(cell), i);
      std::size_t& known = part.points.at(static_cast<std::size_t>(map(cell, i)));
      expect(known == nowhere or known == point) << what << "cell" << cell << "node" << i;
      known = point;
    }
  }
  return part;
}

// Whether the ranks number all points of the grid, each its own first, and agree on what to send.
template <int D, class Nodes>
void check_ranks(const mesh::CartesianBox<D>& box, int ranks) {
  const NodeGrid<D> grid(box.cells, Nodes::end_nodes + Nodes::inner_nodes, Nodes::end_nodes);
  const std::string what = describe(box) + " on " + std::to_string(ranks);
  std::vector<RankPart> parts;
  for (const auto& cells : meshes_of_all_ranks<D>(box, ranks)) {
    parts.push_back(part_of<D, Nodes>(cells, grid, what));
  }

  std::vector<LocalIndex> owned;
  for (const RankPart& part : parts) {
    for (const std::size_t point : std::span(part.points).first(static_cast<std::size_t>(part.owned))) {
      owned.push_back(static_cast<LocalIndex>(point));
    }
    std::vector<std::size_t> different = part.points;
    std::ranges::sort(different);
    expect(std::ranges::adjacent_find(different) == different.end()) << what << "a point twice";
    expect(not std::ranges::contains(different, nowhere)) << what << "an unknown without a cell";
  }
  expect(that % owned.size() == grid.size()) << what;
  expect_each_once(owned, what);

  for (int rank = 0; rank < ranks; ++rank) {
    const RankPart& part = parts[static_cast<std::size_t>(rank)];
    LocalIndex next = part.owned;
    int previous = -1;
    for (const auto& [other, send, receive] : part.neighbors) {
      expect(other > previous and other < ranks and other != rank) << what << "rank" << other;
      expect(not send.empty() or receive.begin != receive.end) << what << "nothing to exchange";
      previous = other;
      expect(that % receive.begin == next) << what;
      next = receive.end;
      // The points that the other rank sends, in this order. If it sends nothing, none are expected.
      const std::vector<std::size_t> received(part.points.begin() + receive.begin,
                                              part.points.begin() + receive.end);
      expect(that % received == parts.at(static_cast<std::size_t>(other)).sent_to(rank)) << what;
    }
    expect(that % static_cast<std::size_t>(next) == part.points.size()) << what;
    // Nobody sends to a rank that does not expect it.
    for (int other = 0; other < ranks; ++other) {
      const bool is_neighbor = std::ranges::contains(part.neighbors, other, &core::GhostNeighbor::rank);
      expect(is_neighbor or parts[static_cast<std::size_t>(other)].sent_to(rank).empty()) << what;
    }
  }
}

// Whether each cell appears once, and those that touch no cell of another rank come first.
template <int D>
void check_order(const mesh::CartesianBox<D>& box, int ranks) {
  for (const auto& cells : meshes_of_all_ranks<D>(box, ranks)) {
    // Its cells share nothing, but another field in the same pass may.
    const mesh::FunctionSpace<D, NodeCounts<0, 1>> space(cells);
    const auto batches = space.template batches<1>();
    const LocalIndex owned = cells.owned_cells().end;
    expect(that % batches.size() == owned) << fatal;
    std::vector<LocalIndex> order;
    for (LocalIndex i = 0; i < owned; ++i) {
      const LocalIndex cell = batches[i][0];
      order.push_back(cell);
      Position<D> three{};
      three.fill(3);
      const bool is_interior = std::ranges::all_of(all_positions<D>(three), [&](const auto& step) {
        mesh::PerDirection<int, D> offset{};
        for (std::size_t d = 0; d < D; ++d) { offset[d] = static_cast<int>(step[d]) - 1; }
        return cells.neighbor(cell, offset) < owned;
      });
      expect(is_interior == (i < batches.interior_size())) << describe(box) << "cell" << cell;
    }
    // Within both kinds, the order is that of the mesh.
    const auto border = order.begin() + batches.interior_size();
    expect(std::ranges::is_sorted(order.begin(), border));
    expect(std::ranges::is_sorted(border, order.end()));
    expect_each_once(order, describe(box));
  }
}

const suite<"function space on several ranks"> function_space_ranks_suite = [] {
  tag("fn:ansatz::mesh::FunctionSpace::index_map") /
      tag("fn:ansatz::mesh::FunctionSpace::ghost_neighbors") /
      "ranks share the unknowns on their borders"_test = []<class Nodes>() {
    // Boxes in which a neighbor is on both sides, a rank is its own neighbor, or has no cells.
    for (const int ranks : {2, 3, 4, 8}) {
      for (const auto& box : small_boxes<1>()) { check_ranks<1, Nodes>(box, ranks); }
      for (const auto& box : small_boxes<2>()) { check_ranks<2, Nodes>(box, ranks); }
      for (const auto& box : small_boxes<3>()) { check_ranks<3, Nodes>(box, ranks); }
      check_ranks<1, Nodes>({.cells = {11}}, ranks);
      check_ranks<2, Nodes>({.cells = {7, 5}}, ranks);
      check_ranks<3, Nodes>({.cells = {5, 4, 3}}, ranks);
    }
    check_ranks<3, Nodes>({.cells = {5, 4, 3}, .ranks = {2, 2, 2}}, 8);
    check_ranks<3, Nodes>({.cells = {2, 5, 2}, .ranks = {3, 3, 2}}, 18);
  } | std::tuple<mesh::ContinuousNodes<1>, mesh::ContinuousNodes<2>, mesh::ContinuousNodes<3>,
                 NodeCounts<2, 1>, NodeCounts<0, 2>>{};

  tag("fn:ansatz::mesh::FunctionSpace::ghost_neighbors") /
      "ghosts follow the owned unknowns, by rank"_test = [] {
    // Five cells on three ranks: two, two and one. Rank 1 has the cells 2 and 3, whose upper end
    // belongs to rank 2, while its lower end is the upper one of rank 0.
    const auto cells = meshes_of_all_ranks<1>({.cells = {5}}, 3);
    const mesh::FunctionSpace<1, mesh::ContinuousNodes<2>, 3> space(cells[1]);
    expect(that % space.shape().owned == 4);
    expect(that % space.shape().ghost == 1);
    expect(that % space.shape().components == 3);
    const auto map = space.index_map();
    expect(that % map(1, 2) == 12) << "the first component of the ghost";
    expect(that % map(1, 5) == 13) << "the second one";
    const auto& neighbors = space.ghost_neighbors();
    expect(that % neighbors.size() == std::size_t{2}) << fatal;
    expect(that % neighbors[0].rank == 0);
    expect(that % neighbors[0].send == std::vector<LocalIndex>{0});
    expect(that % neighbors[0].receive.begin == neighbors[0].receive.end);
    expect(that % neighbors[1].rank == 2);
    expect(neighbors[1].send.empty());
    expect(that % neighbors[1].receive.begin == 4);
    expect(that % neighbors[1].receive.end == 5);
  };

  tag("fn:ansatz::mesh::FunctionSpace::batches") /
      "cells that touch no other rank come first"_test = [](int ranks) {
    check_order<1>({.cells = {11}}, ranks);
    check_order<2>({.cells = {9, 7}}, ranks);
    check_order<3>({.cells = {7, 6, 5}}, ranks);
    for (const auto& box : small_boxes<2>()) { check_order<2>(box, ranks); }
  } | std::vector{1, 2, 3, 4};

  tag("fn:ansatz::mesh::FunctionSpace::batches") /
      "a batch with cells of both kinds is not interior"_test = [] {
    // The second of two ranks has the cells 6 to 11, of which all but the first and last are inside.
    const auto cells = meshes_of_all_ranks<1>({.cells = {12}}, 2);
    const mesh::FunctionSpace<1, mesh::ContinuousNodes<1>> space(cells[1]);
    expect(that % space.batches<4>().interior_size() == 1);
    expect(that % space.batches<4>().size() == 2);
    expect(that % space.batches<8>().interior_size() == 0);
  };

  tag("fn:ansatz::mesh::FunctionSpace") / "counts ghost values as well"_test = [] {
    // Two cells on each rank, so each has two unknowns of its own and one of the other rank.
    const auto cells = meshes_of_all_ranks<1>({.cells = {4}}, 2);
    using Nodes = mesh::ContinuousNodes<1>;
    constexpr int most = std::numeric_limits<int>::max() / 3;  // components of three unknowns
    expect(that % mesh::FunctionSpace<1, Nodes, most>(cells[0]).shape().ghost == 1);
    using Large = mesh::FunctionSpace<1, Nodes, most + 1>;
    if constexpr (std::numeric_limits<LocalIndex>::digits == 31) {
      expect(throws<core::FatalError>([&] { const Large refused(cells[0]); }));
    } else {
      expect(that % Large(cells[0]).shape().ghost == 1);
    }
  };
};
}  // namespace
