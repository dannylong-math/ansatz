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
    for (const auto& part : meshes_of_all_ranks<1>({.cells = {11}, .ranks = {4}}, 4)) {
      sizes.push_back(part.owned_cells().end);
    }
    expect(that % sizes == std::vector<LocalIndex>{3, 3, 3, 2});
  };

  tag("fn:ansatz::mesh::CartesianMesh::owned_cells") /
      "ranks without a cell are allowed"_test = [] {
    std::vector<LocalIndex> sizes;
    for (const auto& part : meshes_of_all_ranks<1>({.cells = {2}, .ranks = {4}}, 4)) {
      sizes.push_back(part.owned_cells().end);
    }
    expect(that % sizes == std::vector<LocalIndex>{1, 1, 0, 0});
  };

  tag("fn:ansatz::mesh::CartesianMesh") / "refuses a box without cells"_test = [] {
    const auto no_cells = "a mesh needs at least one cell in every direction"sv;
    expect_fatal<2>({.cells = {4, 0}}, 1, no_cells);
    expect_fatal<1>({.cells = {-1}}, 1, no_cells);
  };

  tag("fn:ansatz::mesh::CartesianMesh") / "refuses ranks that do not fit the run"_test = [] {
    expect_fatal<3>({.cells = {4, 4, 4}, .ranks = {4, 1, 1}}, 6,
                    "6 ranks cannot be arranged as 4 x 1 x 1"sv);
    expect_fatal<2>({.cells = {4, 4}, .ranks = {2, 2}}, 1, "1 ranks cannot be arranged as 2 x 2"sv);
    expect_fatal<1>({.cells = {4}, .ranks = {-1}}, 1, "1 ranks cannot be arranged as -1"sv);
  };

  tag("fn:ansatz::mesh::CartesianMesh") / "refuses more cells than an index can count"_test = [] {
    constexpr GlobalIndex most = std::numeric_limits<GlobalIndex>::max();
    expect_fatal<2>({.cells = {most / 2, 3}}, 1, "the mesh has too many cells for a GlobalIndex"sv);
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
}  // namespace
