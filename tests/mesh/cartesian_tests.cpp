#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/mesh/cartesian.hpp>

#include "cartesian_checks.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
namespace mesh = ansatz::mesh;
using core::GlobalIndex;
using core::LocalIndex;

// Calls `check(box, ranks)` for many small boxes, most with one or two cells in some direction,
// on every arrangement of up to 8 ranks.
template <int D, class Check>
void for_each_small_box(const Check& check) {
  constexpr std::array most_cells{7, 5, 3};
  const auto most = static_cast<GlobalIndex>(most_cells.at(D - 1));
  Position<D> sizes{};
  sizes.fill(most);
  for (auto cells : all_positions<D>(sizes)) {
    for (auto& count : cells) { ++count; }
    for (const int ranks : {1, 2, 3, 4, 8}) {
      Position<D> up_to_ranks{};
      up_to_ranks.fill(ranks);
      for (const auto& arrangement : all_positions<D>(up_to_ranks)) {
        mesh::CartesianBox<D> box{.cells = cells};
        int product = 1;
        for (std::size_t d = 0; d < D; ++d) {
          box.ranks[d] = static_cast<int>(arrangement[d]) + 1;
          product *= box.ranks[d];
        }
        if (product == ranks) { check(box, ranks); }
      }
    }
  }
}

template <int D>
void check_owners() {
  for_each_small_box<D>([](const mesh::CartesianBox<D>& box, int ranks) {
    const auto positions = all_positions<D>(box.cells);
    std::vector<std::int32_t> owners(positions.size());
    std::vector<std::int32_t> numbers(positions.size());
    int rank = 0;
    for (const auto& part : meshes_of_all_ranks(box, ranks)) {
      add_owned_cells(part, rank++, owners, numbers);
      const auto [begin, end] = part.owned_cells();
      expect(that % begin == 0);
      for (auto cell = begin; cell < end; ++cell) {
        const auto global = static_cast<std::size_t>(part.global_index(cell));
        expect(that % part.position(cell) == positions.at(global));
      }
    }
    expect(that % owners == std::vector<std::int32_t>(positions.size(), 1))
        << describe(box);
  });
}

// What each rank receives from another one, as global numbers.
template <int D>
void check_neighbor_ranks() {
  using Cells = std::vector<GlobalIndex>;
  for_each_small_box<D>([](const mesh::CartesianBox<D>& box, int ranks) {
    const auto meshes = meshes_of_all_ranks(box, ranks);
    const auto count = static_cast<std::size_t>(ranks);
    std::vector sent(count, std::vector<Cells>(count));  // from, to
    std::vector received(count, std::vector<Cells>(count));
    for (std::size_t rank = 0; rank < count; ++rank) {
      const auto& part = meshes[rank];
      int last_rank = -1;
      LocalIndex next_ghost = part.ghost_cells().begin;
      for (const auto& neighbor : part.neighbor_ranks()) {
        expect(that % neighbor.rank > last_rank) << describe(box);  // so none appears twice
        last_rank = neighbor.rank;
        expect(that % neighbor.receive.begin == next_ghost) << describe(box);
        next_ghost = neighbor.receive.end;
        const auto other = static_cast<std::size_t>(neighbor.rank);
        for (const auto cell : neighbor.send) {
          expect(that % part.owner(cell) == static_cast<int>(rank)) << describe(box);
          sent.at(rank).at(other).push_back(part.global_index(cell));
        }
        for (auto cell = neighbor.receive.begin; cell < neighbor.receive.end; ++cell) {
          expect(that % part.owner(cell) == neighbor.rank) << describe(box);
          received.at(other).at(rank).push_back(part.global_index(cell));
        }
      }
      expect(that % next_ghost == part.ghost_cells().end) << describe(box);
    }
    expect(that % (sent == received)) << describe(box);
  });
}

template <int D>
void check_all_neighbors() {
  for_each_small_box<D>([](const mesh::CartesianBox<D>& box, int ranks) {
    const auto meshes = meshes_of_all_ranks(box, ranks);
    std::vector<std::int32_t> owners(all_positions<D>(box.cells).size());
    std::vector<std::int32_t> numbers(owners.size());
    for (int rank = 0; const auto& part : meshes) { add_owned_cells(part, rank++, owners, numbers); }
    for (int rank = 0; const auto& part : meshes) { check_neighbors(part, rank++, numbers); }
  });
}

template <int D>
mesh::PerDirection<int, D> chosen_ranks(const mesh::CartesianBox<D>& box, int ranks) {
  return mesh::CartesianMesh<D>(PretendedRank(0, ranks), box).box().ranks;
}

template <int D>
void expect_fatal(const mesh::CartesianBox<D>& box, int ranks, std::string_view message) {
  try {
    const mesh::CartesianMesh<D> refused(PretendedRank(0, ranks), box);
    expect(false) << "nothing was thrown";
  } catch (const core::FatalError& error) {
    expect(that % error.message() == message);
  }
}

const suite<"cells of a Cartesian mesh"> cells_suite = [] {
  tag("fn:ansatz::mesh::CartesianMesh::owned_cells") / "every cell has one owner"_test = [] {
    check_owners<1>();
    check_owners<2>();
    check_owners<3>();
  };

  tag("fn:ansatz::mesh::CartesianMesh::position") / "the first direction runs fastest"_test = [] {
    const mesh::CartesianBox<2> box{.cells = {5, 4}, .ranks = {2, 2}};
    const mesh::CartesianMesh<2> part(PretendedRank(1, 4), box);  // the last 2 x 2 of the lower half
    expect(that % part.owned_cells().end == 4);
    expect(that % part.position(0) == Position<2>{3, 0});
    expect(that % part.position(1) == Position<2>{4, 0});
    expect(that % part.position(2) == Position<2>{3, 1});
    expect(that % part.global_index(2) == 8);
  };

  tag("fn:ansatz::mesh::CartesianMesh::owned_cells") /
      "the first ranks get the cells that are left over"_test = [] {
    std::vector<LocalIndex> sizes;
    for (const auto& part : meshes_of_all_ranks<1>({.cells = {11}}, 4)) {
      sizes.push_back(part.owned_cells().end);
    }
    expect(that % sizes == std::vector<LocalIndex>{3, 3, 3, 2});
  };

  tag("fn:ansatz::mesh::CartesianMesh::owned_cells") /
      "ranks without a cell are allowed"_test = [] {
    std::vector<LocalIndex> sizes;
    for (const auto& part : meshes_of_all_ranks<1>({.cells = {2}}, 4)) {
      sizes.push_back(part.owned_cells().end);
    }
    expect(that % sizes == std::vector<LocalIndex>{1, 1, 0, 0});
  };

  tag("fn:ansatz::mesh::CartesianMesh::box") / "chooses blocks with few ghost cells"_test = [] {
    expect(that % chosen_ranks<3>({.cells = {64, 64, 64}}, 64) == std::array{4, 4, 4});
    // Periodic borders need no ghost cells where a direction is not split: a block of 64 x 32 x 16
    // cells has 64 * (34 * 18 - 32 * 16) of them, one of 32 x 32 x 32 has 34^3 - 32^3, which is more.
    expect(that % chosen_ranks<3>({.cells = {64, 64, 64}}, 8) == std::array{1, 2, 4});
    expect(that % chosen_ranks<3>({.cells = {64, 64, 64}}, 2) == std::array{1, 1, 2});
    expect(that % chosen_ranks<2>({.cells = {100, 10}}, 4) == std::array{4, 1});
  };

  tag("fn:ansatz::mesh::CartesianMesh::box") /
      "few ghost cells matter more than equal blocks"_test = [] {
    // The larger block has 8 cells and 4 ghost cells. Equal blocks have 7 of each.
    expect(that % chosen_ranks<2>({.cells = {2, 7}}, 2) == std::array{1, 2});
    // Slices of 127 x 127 x 2 cells would be the most equal, but have as many ghost cells as cells.
    expect(that % chosen_ranks<3>({.cells = {127, 127, 127}}, 64) == std::array{4, 4, 4});
  };

  tag("fn:ansatz::mesh::CartesianMesh::box") /
      "blocks with as many cells and ghost cells together are the more equal ones"_test = [] {
    // Both blocks have 10 of them: 5 + 5, or 6 + 4 with ghost cells on two sides.
    expect(that % chosen_ranks<2>({.cells = {2, 5}}, 2) == std::array{2, 1});
    expect(that % chosen_ranks<3>({.cells = {1, 2, 4}}, 8) == std::array{1, 2, 4});
  };

  tag("fn:ansatz::mesh::CartesianMesh::box") / "chooses only the ranks that are not given"_test = [] {
    expect(that % chosen_ranks<3>({.cells = {64, 64, 64}, .ranks = {2, 0, 0}}, 32) ==
           std::array{2, 4, 4});
    expect(that % chosen_ranks<2>({.cells = {100, 10}, .ranks = {1, 4}}, 4) == std::array{1, 4});
  };

  tag("fn:ansatz::mesh::CartesianMesh::lower_corner") / "places the cells in the box"_test = [] {
    const mesh::CartesianBox<2> box{.cells = {4, 5}, .lower = {-1, 10}, .upper = {1, 20}};
    const mesh::CartesianMesh<2> whole(core::comm::Single(), box);
    expect(that % whole.cell_size() == std::array{0.5, 2.0});
    expect(that % whole.lower_corner(0) == std::array{-1.0, 10.0});
    expect(that % whole.lower_corner(4 + 3) == std::array{0.5, 12.0});
  };

  tag("fn:ansatz::mesh::CartesianMesh") / "refuses boxes that make no sense"_test = [] {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double infinity = std::numeric_limits<double>::infinity();
    const auto no_cells = "a mesh needs at least one cell in every direction"sv;
    expect_fatal<2>({.cells = {4, 0}}, 1, no_cells);
    expect_fatal<1>({.cells = {-1}}, 1, no_cells);
    const auto no_length = "the box of a mesh needs a finite, positive length in every direction"sv;
    expect_fatal<1>({.cells = {4}, .lower = {1}}, 1, no_length);
    expect_fatal<1>({.cells = {4}, .lower = {nan}}, 1, no_length);
    expect_fatal<1>({.cells = {4}, .upper = {infinity}}, 1, no_length);
  };

  tag("fn:ansatz::mesh::CartesianMesh") / "refuses ranks that do not fit the run"_test = [] {
    expect_fatal<3>({.cells = {4, 4, 4}, .ranks = {4, 0, 1}}, 6,
                    "6 ranks cannot be arranged as 4 x ? x 1"sv);
    expect_fatal<2>({.cells = {4, 4}, .ranks = {2, 2}}, 1, "1 ranks cannot be arranged as 2 x 2"sv);
    expect_fatal<1>({.cells = {4}, .ranks = {-1}}, 1, "1 ranks cannot be arranged as -1"sv);
  };

  tag("fn:ansatz::mesh::CartesianMesh") / "refuses more cells than an index can count"_test = [] {
    constexpr GlobalIndex most = std::numeric_limits<GlobalIndex>::max();
    const auto too_many = "the mesh has too many cells for a GlobalIndex"sv;
    expect_fatal<2>({.cells = {most / 2, 3}}, 1, too_many);
    expect_fatal<1>({.cells = {most}}, 1, too_many);  // the position beyond the last cell must fit
    // One rank can only have too many if a global index counts further than a local one.
    constexpr auto largest_block = static_cast<GlobalIndex>(std::numeric_limits<LocalIndex>::max());
    if constexpr (most > largest_block) {
      const auto message = "a rank has more cells than a LocalIndex can count"sv;
      expect_fatal<2>({.cells = {largest_block, 2}, .ranks = {1, 1}}, 1, message);
      // Only with its ghost cells does each block have too many.
      expect_fatal<2>({.cells = {largest_block, 2}, .ranks = {1, 2}}, 2, message);
    }
  };
};

const suite<"neighbors in a Cartesian mesh"> neighbors_suite = [] {
  tag("fn:ansatz::mesh::CartesianMesh::ghost_cells") / tag("fn:ansatz::mesh::CartesianMesh::owner") /
      tag("fn:ansatz::mesh::CartesianMesh::neighbor") / tag("slow") /
      "agree with the definition on every rank"_test = [] {
    check_all_neighbors<1>();
    check_all_neighbors<2>();
    check_all_neighbors<3>();
  };

  tag("fn:ansatz::mesh::CartesianMesh::ghost_cells") / "one rank needs none"_test = [] {
    const mesh::CartesianMesh<3> whole(core::comm::Single(), {.cells = {2, 1, 3}});
    expect(that % whole.owned_cells().end == 6);
    expect(that % whole.ghost_cells().begin == 6);
    expect(that % whole.ghost_cells().end == 6);
  };

  tag("fn:ansatz::mesh::CartesianMesh::neighbor") / "a single cell is its own neighbor"_test = [] {
    const mesh::CartesianMesh<1> one(core::comm::Single(), {.cells = {1}});
    expect(that % one.neighbor(0, {-1}) == 0);
    expect(that % one.neighbor(0, {1}) == 0);
  };

  tag("fn:ansatz::mesh::CartesianMesh::ghost_cells") /
      "a ghost cell on both sides appears once"_test = [] {
    const mesh::CartesianMesh<1> left(PretendedRank(0, 2), {.cells = {2}});
    expect(that % left.ghost_cells().begin == 1);
    expect(that % left.ghost_cells().end == 2);
    expect(that % left.neighbor(0, {-1}) == 1);
    expect(that % left.neighbor(0, {1}) == 1);
    expect(that % left.owner(1) == 1);
  };

  tag("fn:ansatz::mesh::CartesianMesh::neighbor_ranks") / tag("slow") /
      "each rank sends what the other one expects"_test = [] {
    check_neighbor_ranks<1>();
    check_neighbor_ranks<2>();
    check_neighbor_ranks<3>();
  };

  tag("fn:ansatz::mesh::CartesianMesh::neighbor_ranks") /
      "a rank on both sides is listed once"_test = [] {
    const mesh::CartesianMesh<1> left(PretendedRank(0, 2), {.cells = {6}});
    expect(that % left.neighbor_ranks().size() == 1U) << fatal;
    const auto& right = left.neighbor_ranks()[0];
    expect(that % right.rank == 1);
    expect(that % right.send == std::vector<LocalIndex>{0, 2});
    expect(that % right.receive.begin == 3);
    expect(that % right.receive.end == 5);
    expect(that % left.position(3) == Position<1>{3});  // to the right of this rank
    expect(that % left.position(4) == Position<1>{5});  // to the left, across the border
  };
};
}  // namespace
