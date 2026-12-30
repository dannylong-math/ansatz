// What a Cartesian mesh has to do on every rank, checked against the definition of a neighbor.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/mesh/cartesian.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

// One of several ranks, all of which a single process plays in turn. A mesh only asks for the
// first two numbers, so nothing is sent.
class PretendedRank {
public:
  using Done = ansatz::core::comm::Single::Done;

  PretendedRank(int number, int count) : number_(number), count_(count) {}
  [[nodiscard]] int rank() const { return number_; }
  [[nodiscard]] int size() const { return count_; }

  static void sum(const auto& /*numbers*/) { std::abort(); }
  static void max(const auto& /*numbers*/) { std::abort(); }
  static Done start_sum(const auto& /*numbers*/) { std::abort(); }
  static Done start_max(const auto& /*numbers*/) { std::abort(); }
  static Done start_exchange(const auto& /*neighbors*/) { std::abort(); }
  static void end_run() noexcept { std::abort(); }

private:
  int number_;
  int count_;
};

template <int D>
using Position = ansatz::mesh::PerDirection<ansatz::core::GlobalIndex, D>;

template <int D>
std::vector<ansatz::mesh::CartesianMesh<D>> meshes_of_all_ranks(
    const ansatz::mesh::CartesianBox<D>& box, int ranks) {
  std::vector<ansatz::mesh::CartesianMesh<D>> meshes;
  meshes.reserve(static_cast<std::size_t>(ranks));
  for (int rank = 0; rank < ranks; ++rank) { meshes.emplace_back(PretendedRank(rank, ranks), box); }
  return meshes;
}

// Names a box in the message of a failed check.
template <int D>
std::string describe(const ansatz::mesh::CartesianBox<D>& box) {
  std::string cells = "cells:";
  std::string ranks = ", ranks:";
  for (std::size_t d = 0; d < box.cells.size(); ++d) {
    cells += " " + std::to_string(box.cells[d]);
    ranks += " " + std::to_string(box.ranks[d]);
  }
  return cells + ranks;
}

// The positions of all cells, in the order of their global numbers.
template <int D>
std::vector<Position<D>> all_positions(const Position<D>& cells) {
  std::vector<Position<D>> positions{Position<D>{}};
  for (std::size_t d = D; d-- > 0;) {
    std::vector<Position<D>> longer;
    for (const auto& position : positions) {
      for (ansatz::core::GlobalIndex i = 0; i < cells[d]; ++i) {
        longer.push_back(position);
        longer.back()[d] = i;
      }
    }
    positions = longer;
  }
  return positions;
}

// Adds 1 for each cell that the rank owns to `owners`, and the number of the rank to `ranks`.
template <int D>
void add_owned_cells(const ansatz::mesh::CartesianMesh<D>& mesh, int rank,
                     std::vector<std::int32_t>& owners, std::vector<std::int32_t>& ranks) {
  const auto [begin, end] = mesh.owned_cells();
  for (auto cell = begin; cell < end; ++cell) {
    const auto global = static_cast<std::size_t>(mesh.global_index(cell));
    ++owners.at(global);
    ranks.at(global) += rank;
  }
}

// Whether two cells of a periodic box touch, at least at a corner, or are the same.
template <int D>
bool touch(const Position<D>& a, const Position<D>& b, const Position<D>& cells) {
  for (std::size_t d = 0; d < cells.size(); ++d) {
    const auto apart = (a[d] - b[d] + cells[d]) % cells[d];
    if (apart > 1 && apart != cells[d] - 1) { return false; }
  }
  return true;
}

// The ghost cells of a rank by definition: cells of other ranks that touch one of its own.
// `ranks` holds the owner of every cell.
template <int D>
std::vector<ansatz::core::GlobalIndex> expected_ghosts(const Position<D>& cells, int rank,
                                                       const std::vector<std::int32_t>& ranks) {
  const auto positions = all_positions<D>(cells);
  std::vector<ansatz::core::GlobalIndex> ghosts;
  for (std::size_t i = 0; i < positions.size(); ++i) {
    if (ranks[i] == rank) { continue; }
    for (std::size_t j = 0; j < positions.size(); ++j) {
      if (ranks[j] == rank && touch<D>(positions[i], positions[j], cells)) {
        ghosts.push_back(static_cast<ansatz::core::GlobalIndex>(i));
        break;
      }
    }
  }
  return ghosts;
}

// Checks the ghost cells of one rank and the neighbors of its cells, given the owner of every cell.
template <int D>
void check_neighbors(const ansatz::mesh::CartesianMesh<D>& mesh, int rank,
                     const std::vector<std::int32_t>& ranks) {
  using namespace boost::ut;
  const auto& cells = mesh.box().cells;
  const auto positions = all_positions<D>(cells);
  const auto owned = mesh.owned_cells();
  const auto ghost = mesh.ghost_cells();
  expect(that % ghost.begin == owned.end) << describe(mesh.box());

  std::vector<ansatz::core::GlobalIndex> ghosts;
  for (auto cell = ghost.begin; cell < ghost.end; ++cell) {
    ghosts.push_back(mesh.global_index(cell));
    expect(that % mesh.position(cell) == positions.at(static_cast<std::size_t>(ghosts.back())));
  }
  std::ranges::sort(ghosts);
  expect(that % ghosts == expected_ghosts<D>(cells, rank, ranks)) << describe(mesh.box());

  for (auto cell = owned.begin; cell < ghost.end; ++cell) {
    expect(that % mesh.owner(cell) == ranks.at(static_cast<std::size_t>(mesh.global_index(cell))));
  }

  Position<D> three{};
  three.fill(3);
  for (auto cell = owned.begin; cell < owned.end; ++cell) {
    for (const auto& step : all_positions<D>(three)) {
      ansatz::mesh::PerDirection<int, D> offset{};
      Position<D> expected = mesh.position(cell);
      for (std::size_t d = 0; d < cells.size(); ++d) {
        offset[d] = static_cast<int>(step[d]) - 1;
        expected[d] = (expected[d] + offset[d] + cells[d]) % cells[d];
      }
      expect(that % mesh.position(mesh.neighbor(cell, offset)) == expected) << describe(mesh.box());
    }
  }
}
