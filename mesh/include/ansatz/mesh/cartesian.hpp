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
#include <compare>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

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

  [[nodiscard]] int block_of(core::GlobalIndex cell) const noexcept {
    const core::GlobalIndex size = cells / blocks;
    const core::GlobalIndex longer = cells % blocks; // how many blocks have one more
    const core::GlobalIndex in_longer = longer * (size + 1);
    // If there are fewer cells than blocks, all of them are in the longer ones.
    if (cell < in_longer) return static_cast<int>(cell / (size + 1));
    return static_cast<int>(longer + (cell - in_longer) / size);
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

/// Another rank that owns ghost cells of this one.
///
/// The cells touch in both directions, so the other rank has ghost cells of this one too. Its
/// `receive` lists the cells of `send` here, in the same order.
struct NeighborRank {
  int rank;                           ///< The other rank.
  std::vector<core::LocalIndex> send; ///< Owned cells that are ghost cells of the other rank.
  core::IndexRange receive;           ///< Ghost cells that the other rank owns.
};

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
/// After its own cells, a rank numbers its ghost cells: those of other ranks that touch one of its
/// own, at least at a corner. Each appears once, also if it touches the block on both sides.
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
    find_neighbors();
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

  /// The cells of other ranks that touch a cell of this rank, at least at a corner.
  ///
  /// @return Their numbers, which follow those of the owned cells. They are sorted by owner, and
  /// those of one owner by global number.
  [[nodiscard]] core::IndexRange ghost_cells() const noexcept {
    return {owned_count_, owned_count_ + static_cast<core::LocalIndex>(ghosts_.size())};
  }

  /// The rank that a cell belongs to.
  ///
  /// @param cell Number of an owned cell or a ghost cell.
  /// @return The number of the rank.
  /// @pre The cell exists on this rank.
  [[nodiscard]] int owner(core::LocalIndex cell) const {
    assert(cell >= 0 && cell < ghost_cells().end);
    return cell < owned_count_ ? rank_ : ghost(cell).rank;
  }

  /// The ranks that share borders with this one, for the exchange of values on cells.
  ///
  /// @return Each rank once, in increasing order, also if it is a neighbor on several sides. This
  /// rank is never among them. Valid as long as the mesh.
  [[nodiscard]] const std::vector<NeighborRank>& neighbor_ranks() const noexcept {
    return neighbor_ranks_;
  }

  /// The cell next to one of this rank.
  ///
  /// @param cell Number of the cell on this rank.
  /// @param offset How many cells to go in each direction: -1, 0 or 1. With several that are not
  /// 0, the cells share an edge or only a corner.
  /// @return Number of the neighbor, which is an owned cell or a ghost cell. It is the cell itself
  /// if the box has only one in the direction of the offset.
  /// @pre The cell belongs to this rank.
  [[nodiscard]] core::LocalIndex neighbor(core::LocalIndex cell,
                                          const PerDirection<int, Dimension>& offset) const {
    assert(cell >= 0 && cell < owned_count_);
    Position place = position(cell);
    for (std::size_t d = 0; d < directions; ++d) {
      assert(offset[d] >= -1 && offset[d] <= 1);
      place[d] += offset[d];
    }
    place = wrapped(place);
    if (in_block(place)) return local_index_at(place);
    const Ghost wanted{.rank = owner_at(place), .cell = global_index_at(place)};
    const auto found = std::ranges::lower_bound(ghosts_, wanted);
    assert(found != ghosts_.end() && *found == wanted);
    return ghost_number(found);
  }

  /// Where a cell is in the box.
  ///
  /// @param cell Number of an owned cell or a ghost cell.
  /// @return Its position, at least 0 and less than the number of cells in each direction.
  /// @pre The cell exists on this rank.
  [[nodiscard]] Position position(core::LocalIndex cell) const {
    assert(cell >= 0 && cell < ghost_cells().end);
    Position position{};
    if (cell < owned_count_) {
      for (std::size_t d = 0; d < directions; ++d) {
        position[d] = first_[d] + cell % extent_[d];
        cell /= extent_[d];
      }
    } else {
      core::GlobalIndex rest = ghost(cell).cell;
      for (std::size_t d = 0; d < directions; ++d) {
        position[d] = rest % box_.cells[d];
        rest /= box_.cells[d];
      }
    }
    return position;
  }

  /// The number of a cell among those of all ranks. It does not depend on how the box is split.
  ///
  /// @param cell Number of an owned cell or a ghost cell.
  /// @return The global number. It grows first along x, then y, then z.
  /// @pre The cell exists on this rank.
  [[nodiscard]] core::GlobalIndex global_index(core::LocalIndex cell) const {
    return global_index_at(position(cell));
  }

  /// The corner of a cell with the smallest coordinates.
  ///
  /// @param cell Number of an owned cell or a ghost cell.
  /// @return The coordinates of the corner. It is always in the box, so a ghost cell beyond a
  /// periodic border is not placed next to the cells that it touches.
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

  /// A cell of another rank. The order is that of the ghost cells.
  struct Ghost {
    int rank;               ///< The rank that it belongs to.
    core::GlobalIndex cell; ///< Its global number.
    /// Compares the ranks, then the global numbers.
    ///
    /// @return The order.
    auto operator<=>(const Ghost&) const = default;
  };

  /// Stops the run if the box makes no sense.
  void check_box() const {
    constexpr core::GlobalIndex most = std::numeric_limits<core::GlobalIndex>::max();
    core::GlobalIndex room = most;
    for (std::size_t d = 0; d < directions; ++d) {
      if (box_.cells[d] < 1) {
        core::fatal("a mesh needs at least one cell in every direction");
      }
      // find_neighbors counts to one more than the number of cells.
      room = box_.cells[d] == most ? 0 : room / box_.cells[d];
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

  /// Calls a function for each position in a block.
  ///
  /// @param begin The first position.
  /// @param end One past the last position in each direction.
  /// @param body The function.
  /// @pre The block is not empty: `begin` is less than `end` in each direction.
  template <class Body>
  static void for_each_position(const Position& begin, const Position& end, const Body& body) {
    for (std::size_t i = 0; i < directions; ++i) assert(begin[i] < end[i]);
    Position place = begin;
    std::size_t d = 0;
    while (d < directions) {
      body(std::as_const(place));
      // Like the digits of a number: at the end of one, start it again and go on with the next.
      for (d = 0; d < directions && ++place[d] >= end[d]; ++d) place[d] = begin[d];
    }
  }

  /// Finds the ghost cells, which are in a layer of one cell around the block, and which owned
  /// cells touch those of each other rank.
  void find_neighbors() {
    if (owned_count_ == 0) return;
    Position end{};
    for (std::size_t d = 0; d < directions; ++d) end[d] = first_[d] + extent_[d];

    // TODO(benchmarks): this and the last loop go through the whole block, but only its surface matters.
    for_each_position(moved(first_, -1), moved(end, 1), [&](const Position& around) {
      const Position place = wrapped(around);
      if (in_block(place)) return; // inside, or beyond a border that leads back to this rank
      ghosts_.push_back({.rank = owner_at(place), .cell = global_index_at(place)});
    });
    std::ranges::sort(ghosts_);
    const auto repeated = std::ranges::unique(ghosts_);
    ghosts_.erase(repeated.begin(), repeated.end());

    for (auto ghost = ghosts_.cbegin(); ghost != ghosts_.cend();) {
      const auto next = std::ranges::upper_bound(ghost, ghosts_.cend(), ghost->rank, {}, &Ghost::rank);
      neighbor_ranks_.push_back(
          {.rank = ghost->rank,
           .send = {},
           .receive = {.begin = ghost_number(ghost), .end = ghost_number(next)}});
      ghost = next;
    }

    // Local numbers of owned cells grow with the global ones, so each list ends up in the order in
    // which the other rank sorts its ghost cells.
    for_each_position(first_, end, [&](const Position& owned) {
      if (in_block(moved(owned, -1)) && in_block(moved(owned, 1))) return; // touches no other rank
      const core::LocalIndex cell = local_index_at(owned);
      for_each_position(moved(owned, -1), moved(owned, 2), [&](const Position& around) {
        const Position place = wrapped(around);
        if (in_block(place)) return;
        auto& send =
            std::ranges::lower_bound(neighbor_ranks_, owner_at(place), {}, &NeighborRank::rank)->send;
        if (send.empty() || send.back() != cell) send.push_back(cell);
      });
    });
  }

  /// Moves a position by the same number of cells in every direction.
  ///
  /// @param place The position.
  /// @param by How many cells to go.
  /// @return The new position, which may be outside of the box.
  [[nodiscard]] static Position moved(Position place, int by) noexcept {
    for (auto& i : place) i += by;
    return place;
  }

  /// Takes a position at most one cell outside of the box back into it.
  ///
  /// @param place The position.
  /// @return The position in the box.
  [[nodiscard]] Position wrapped(Position place) const noexcept {
    for (std::size_t d = 0; d < directions; ++d) {
      if (place[d] < 0) place[d] += box_.cells[d];
      if (place[d] >= box_.cells[d]) place[d] -= box_.cells[d];
    }
    return place;
  }

  /// Whether a position is in the block of this rank.
  ///
  /// @param place A position in the box.
  /// @return True if the cell there belongs to this rank.
  [[nodiscard]] bool in_block(const Position& place) const noexcept {
    for (std::size_t d = 0; d < directions; ++d) {
      if (place[d] < first_[d] || place[d] >= first_[d] + extent_[d]) return false;
    }
    return true;
  }

  /// The rank that the cell at a position belongs to.
  ///
  /// @param place A position in the box.
  /// @return The number of the rank.
  [[nodiscard]] int owner_at(const Position& place) const noexcept {
    int rank = 0;
    for (std::size_t d = directions; d-- > 0;) {
      rank = rank * box_.ranks[d] + split(d).block_of(place[d]);
    }
    return rank;
  }

  /// The number of an owned cell.
  ///
  /// @param place A position in the block of this rank.
  /// @return The number on this rank.
  [[nodiscard]] core::LocalIndex local_index_at(const Position& place) const noexcept {
    core::LocalIndex index = 0;
    for (std::size_t d = directions; d-- > 0;) {
      index = index * extent_[d] + static_cast<core::LocalIndex>(place[d] - first_[d]);
    }
    return index;
  }

  /// The number of a ghost cell.
  ///
  /// @param place Its place in the list of ghost cells, or the end of the list.
  /// @return The number on this rank.
  [[nodiscard]] core::LocalIndex
  ghost_number(std::vector<Ghost>::const_iterator place) const noexcept {
    return owned_count_ + static_cast<core::LocalIndex>(place - ghosts_.begin());
  }

  /// Looks up a ghost cell.
  ///
  /// @param cell Number of the ghost cell on this rank.
  /// @return The cell.
  [[nodiscard]] const Ghost& ghost(core::LocalIndex cell) const noexcept {
    return ghosts_[static_cast<std::size_t>(cell - owned_count_)];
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
  std::vector<Ghost> ghosts_;                         ///< The ghost cells, sorted.
  std::vector<NeighborRank> neighbor_ranks_;          ///< The ranks that own them, in order.
};

} // namespace ansatz::mesh
