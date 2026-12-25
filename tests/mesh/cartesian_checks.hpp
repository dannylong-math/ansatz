// What a Cartesian mesh has to do on every rank, checked against the definition of a neighbor.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/mesh/cartesian.hpp>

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
