/// @file
/// A periodic box of uniform cells, split between ranks.
#pragma once

#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace ansatz::mesh {

/// One value for each direction in space: x, y and z.
///
/// @tparam T Type of the values.
/// @tparam Dimension Number of directions.
template <class T, int Dimension>
using PerDirection = std::array<T, static_cast<std::size_t>(Dimension)>;

/// What a `CartesianMesh` covers, and how it is split between ranks.
///
/// ```cpp
/// const mesh::CartesianBox<2> box{.cells = {64, 32}, .upper = {2, 1}}; // square cells
/// ```
///
/// @tparam Dimension Number of directions, from 1 to 3.
template <int Dimension>
  requires(Dimension >= 1 && Dimension <= 3)
struct CartesianBox {
  PerDirection<core::GlobalIndex, Dimension> cells; ///< Number of cells, over all ranks.
  PerDirection<double, Dimension> lower{};          ///< The corner with the smallest coordinates.
  /// The corner with the largest coordinates. By default, 1 in every direction.
  PerDirection<double, Dimension> upper = [] {
    PerDirection<double, Dimension> ones{};
    ones.fill(1);
    return ones;
  }();
  /// Number of ranks. The mesh chooses it in each direction where it is 0.
  PerDirection<int, Dimension> ranks{};
};

namespace detail {

// Splits the cells in one direction into blocks. Those at the start get one more if the cells do
// not divide evenly.
struct Split {
  core::GlobalIndex cells;
  int blocks;

  // The first cell of a block, or the end of the one before it.
  [[nodiscard]] core::GlobalIndex begin(int block) const noexcept {
    return block * (cells / blocks) + std::min<core::GlobalIndex>(block, cells % blocks);
  }
};

// The sizes of the largest block. No other one has more cells, with or without ghost cells. They
// are floating-point numbers, as they may be too large for an index.
struct BlockSize {
  double owned = 1;
  double with_ghosts = 1; // or slightly more
};

template <int Dimension>
[[nodiscard]] BlockSize largest_block(const PerDirection<core::GlobalIndex, Dimension>& cells,
                                      const PerDirection<int, Dimension>& ranks) noexcept {
  BlockSize size;
  for (std::size_t d = 0; d < cells.size(); ++d) {
    const auto all = static_cast<double>(cells[d]);
    const double owned = std::ceil(all / ranks[d]);
    size.owned *= owned;
    size.with_ghosts *= std::min(owned + 2, all); // no cell appears twice
  }
  return size;
}

// Finds how to arrange the ranks so that the largest block has as few cells as possible, its ghost
// cells included. If that is the same, the one with fewer cells of its own is better. Of equal
// ones it takes the first, which splits x the least, as cells that follow each other in x also do
// so in memory.
//
// TODO(benchmarks): a weighted sum of both may be better. For 35 x 17 x 8 cells on 64 ranks, the
// largest block has 1.48 times as many cells of its own as with the most equal blocks.
template <int Dimension>
class RankArrangement {
public:
  using Ranks = PerDirection<int, Dimension>;

  // `given` is 0 in each direction that is free. The result is empty if nothing fits.
  [[nodiscard]] static std::optional<Ranks>
  best(const PerDirection<core::GlobalIndex, Dimension>& cells, const Ranks& given, int ranks) {
    RankArrangement search(cells, given);
    search.try_all(0, ranks);
    return search.best_;
  }

private:
  RankArrangement(const PerDirection<core::GlobalIndex, Dimension>& cells, const Ranks& given)
      : cells_(cells), given_(given) {}

  // Tries everything in the directions from d on, with a product of `ranks`.
  void try_all(std::size_t d, int ranks) {
    if (d == cells_.size()) {
      if (ranks == 1) compare();
      return;
    }
    for (int count = 1; count <= ranks; ++count) {
      if (ranks % count != 0 || (given_[d] != 0 && given_[d] != count)) continue;
      current_[d] = count;
      try_all(d + 1, ranks / count);
    }
  }

  void compare() {
    const BlockSize size = largest_block<Dimension>(cells_, current_);
    const std::pair cost{size.with_ghosts, size.owned};
    if (best_.has_value() && cost >= best_cost_) return;
    best_ = current_;
    best_cost_ = cost;
  }

  PerDirection<core::GlobalIndex, Dimension> cells_;
  Ranks given_;
  Ranks current_{};
  std::optional<Ranks> best_;
  std::pair<double, double> best_cost_;
};

template <std::size_t Dimension>
[[nodiscard]] std::string to_string(const std::array<int, Dimension>& ranks) {
  std::string text;
  for (const int count : ranks) {
    if (!text.empty()) text += " x ";
    text += count == 0 ? "?" : std::to_string(count);
  }
  return text;
}

} // namespace detail

/// A periodic box of cells that all have the same size, split between ranks in blocks.
///
/// What leaves the box on one side comes back on the other, in every direction. A direction may
/// have any number of cells, also one, which is then its own neighbor.
///
/// ```cpp
/// const mesh::CartesianMesh<3> box(context.communication(), {.cells = {64, 64, 64}});
/// ```
///
/// Every cell belongs to one rank. A rank numbers its cells from 0, first along x, then y, then z.
/// If there are more ranks than cells in a direction, some ranks have no cells.
///
/// All ranks create the mesh with the same box. They do not communicate for it.
///
/// @tparam Dimension Number of directions, from 1 to 3.
template <int Dimension>
class CartesianMesh {
public:
  /// Number of directions.
  static constexpr int dimension = Dimension;
  /// All cells have the same size.
  static constexpr bool is_uniform = true;
  /// The edges of every cell are parallel to the axes.
  static constexpr bool is_axis_aligned = true;
  /// Neighboring cells always share whole faces.
  static constexpr bool has_hanging_nodes = false;

  /// Where a cell is, counted in cells from the lower corner of the box.
  using Position = PerDirection<core::GlobalIndex, Dimension>;

  /// Splits a box between the ranks of a run.
  ///
  /// @param communication Connects the ranks. It is only asked for their number.
  /// @param box What the mesh covers. Must be the same on all ranks.
  /// @throws FatalError if a direction has no cells or no length, if the ranks cannot be arranged
  /// as the box says, or if there are more cells than an index can count.
  CartesianMesh(const core::Communication auto& communication,
                const CartesianBox<Dimension>& box)
      : box_(box), rank_(communication.rank()) {
    check_box();
    const auto ranks =
        detail::RankArrangement<Dimension>::best(box.cells, box.ranks, communication.size());
    if (!ranks) {
      core::fatal(std::to_string(communication.size()) + " ranks cannot be arranged as " +
                  detail::to_string(box.ranks));
    }
    box_.ranks = *ranks;
    if (detail::largest_block<Dimension>(box_.cells, box_.ranks).with_ghosts >
        static_cast<double>(std::numeric_limits<core::LocalIndex>::max())) {
      core::fatal("a rank has more cells than a LocalIndex can count");
    }

    int rest = rank_;
    owned_count_ = 1;
    for (std::size_t d = 0; d < directions; ++d) {
      const int block = rest % box_.ranks[d];
      rest /= box_.ranks[d];
      first_[d] = split(d).begin(block);
      extent_[d] = static_cast<core::LocalIndex>(split(d).begin(block + 1) - first_[d]);
      owned_count_ *= extent_[d];
    }
  }

  /// The box of the mesh.
  ///
  /// @return The box, with the number of ranks that was chosen in each direction. Ranks are
  /// numbered first along x, then y, then z.
  [[nodiscard]] const CartesianBox<Dimension>& box() const noexcept { return box_; }

  /// The size of every cell.
  ///
  /// @return The length of the edges in each direction.
  [[nodiscard]] PerDirection<double, Dimension> cell_size() const noexcept {
    PerDirection<double, Dimension> size{};
    for (std::size_t d = 0; d < directions; ++d) {
      size[d] = (box_.upper[d] - box_.lower[d]) / static_cast<double>(box_.cells[d]);
    }
    return size;
  }

  /// The cells of this rank.
  ///
  /// @return Their numbers, which start at 0.
  [[nodiscard]] core::IndexRange owned_cells() const noexcept { return {0, owned_count_}; }

  /// Where a cell is in the box.
  ///
  /// @param cell Number of the cell on this rank.
  /// @return Its position, at least 0 and less than the number of cells in each direction.
  /// @pre The cell exists on this rank.
  [[nodiscard]] Position position(core::LocalIndex cell) const {
    assert(cell >= 0 && cell < owned_count_);
    Position position{};
    for (std::size_t d = 0; d < directions; ++d) {
      position[d] = first_[d] + cell % extent_[d];
      cell /= extent_[d];
    }
    return position;
  }

  /// The number of a cell among those of all ranks. It does not depend on how the box is split.
  ///
  /// @param cell Number of the cell on this rank.
  /// @return The global number. It grows first along x, then y, then z.
  /// @pre The cell exists on this rank.
  [[nodiscard]] core::GlobalIndex global_index(core::LocalIndex cell) const {
    return global_index_at(position(cell));
  }

  /// The corner of a cell with the smallest coordinates.
  ///
  /// @param cell Number of the cell on this rank.
  /// @return The coordinates of the corner.
  /// @pre The cell exists on this rank.
  [[nodiscard]] PerDirection<double, Dimension> lower_corner(core::LocalIndex cell) const {
    const Position place = position(cell);
    PerDirection<double, Dimension> corner{};
    for (std::size_t d = 0; d < directions; ++d) {
      const double fraction = static_cast<double>(place[d]) / static_cast<double>(box_.cells[d]);
      corner[d] = box_.lower[d] + fraction * (box_.upper[d] - box_.lower[d]);
    }
    return corner;
  }

private:
  static constexpr auto directions = static_cast<std::size_t>(Dimension);

  /// Stops the run if the box makes no sense.
  void check_box() const {
    core::GlobalIndex room = std::numeric_limits<core::GlobalIndex>::max();
    for (std::size_t d = 0; d < directions; ++d) {
      if (box_.cells[d] < 1) {
        core::fatal("a mesh needs at least one cell in every direction");
      }
      room /= box_.cells[d];
      const double length = box_.upper[d] - box_.lower[d];
      if (!(length > 0) || !std::isfinite(length)) {
        core::fatal("the box of a mesh needs a finite, positive length in every direction");
      }
    }
    if (room == 0) core::fatal("the mesh has too many cells for a GlobalIndex");
  }

  /// How the cells in one direction are split.
  ///
  /// @param d The direction.
  /// @return The blocks.
  [[nodiscard]] detail::Split split(std::size_t d) const noexcept {
    return {.cells = box_.cells[d], .blocks = box_.ranks[d]};
  }

  /// The global number of the cell at a position.
  ///
  /// @param place A position in the box.
  /// @return The number.
  [[nodiscard]] core::GlobalIndex global_index_at(const Position& place) const noexcept {
    core::GlobalIndex index = 0;
    for (std::size_t d = directions; d-- > 0;) index = index * box_.cells[d] + place[d];
    return index;
  }

  CartesianBox<Dimension> box_;                       ///< What the mesh covers.
  int rank_;                                          ///< The number of this rank.
  Position first_{};                                  ///< Position of the first cell of this rank.
  PerDirection<core::LocalIndex, Dimension> extent_{}; ///< Size of the block of this rank.
  core::LocalIndex owned_count_ = 0;                  ///< Number of cells of this rank.
};

} // namespace ansatz::mesh
