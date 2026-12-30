/// @file
/// The numbering of the unknowns of fields on a mesh.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/ghost_neighbor.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/mesh/cartesian.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <compare>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace ansatz::mesh {

/// Where the nodes of a field are along one direction of a cell. This is all that the numbering
/// needs to know about a basis.
///
/// - `end_nodes` is the number of nodes at each end, which neighboring cells share. It is 1 for a
///   continuous field and 0 for a discontinuous one.
/// - `inner_nodes` is the number of nodes between the ends, which belong to one cell.
///
/// Both are known at compile time and not negative, and there is at least one node.
///
/// Corners, edges, faces and the inside get the products of these counts. Fields with nodes only on
/// faces, and others that do not follow from a line, cannot be described yet.
// TODO: with refined cells, add the matrix that interpolates from an edge to its two halves.
template <class N>
concept LineNodes = requires {
  { N::end_nodes } -> std::convertible_to<int>;
  { N::inner_nodes } -> std::convertible_to<int>;
  requires std::bool_constant<(N::end_nodes >= 0 && N::inner_nodes >= 0)>::value;
  requires std::bool_constant<(N::end_nodes + N::inner_nodes > 0)>::value;
};

/// The nodes of a continuous field that is a polynomial in each cell. It satisfies `LineNodes`.
///
/// @tparam Order Degree of the polynomials in each direction, at least 1.
template <int Order>
  requires(Order >= 1)
struct ContinuousNodes {
  static constexpr int end_nodes = 1;           ///< Neighboring cells have the same value.
  static constexpr int inner_nodes = Order - 1; ///< The rest of the `Order + 1` nodes.
};

namespace detail {

[[nodiscard]] constexpr int power(int base, int exponent) noexcept {
  int result = 1;
  for (int i = 0; i < exponent; ++i) result *= base;
  return result;
}

// The nodes of a cell in groups: one for each corner, edge and face, and one for the inside, as far
// as they have nodes. The nodes of a group belong to the same cells, so they get consecutive
// unknowns, and a cell only has to store the first one of each group.
//
// Everything is counted first along x, then y, then z.
template <int Dimension, LineNodes Nodes>
class CellNodes {
  static constexpr auto directions = static_cast<std::size_t>(Dimension);

  // The same along one direction: the lower end, the inside and the upper end.
  struct LineGroup {
    int nodes = 0;  // how many
    int offset = 0; // 1 if they are the first nodes of the next cell
    int there = 0;  // the number of the group in that cell
  };
  static constexpr int line_group_count =
      (Nodes::end_nodes > 0 ? 2 : 0) + (Nodes::inner_nodes > 0 ? 1 : 0);
  static constexpr auto line_groups = [] {
    std::array<LineGroup, static_cast<std::size_t>(line_group_count)> groups{};
    std::size_t next = 0;
    if (Nodes::end_nodes > 0) groups[next++] = {.nodes = Nodes::end_nodes};
    if (Nodes::inner_nodes > 0) {
      groups[next] = {.nodes = Nodes::inner_nodes, .there = static_cast<int>(next)};
      ++next;
    }
    if (Nodes::end_nodes > 0) groups[next] = {.nodes = Nodes::end_nodes, .offset = 1};
    return groups;
  }();

public:
  static constexpr int line_nodes = 2 * Nodes::end_nodes + Nodes::inner_nodes;
  static constexpr int node_count = power(line_nodes, Dimension);
  static constexpr int group_count = power(line_group_count, Dimension);
  // Each cell numbers the nodes inside and at its lower ends. The others belong to its neighbors.
  static constexpr int numbered_by_cell =
      power(Nodes::end_nodes + Nodes::inner_nodes, Dimension);

  struct Group {
    PerDirection<int, Dimension> offset{}; // where the cell is that numbers the nodes
    int there = 0;                         // the number of the group in that cell
    int first = 0;                         // the first of them among all that this cell numbers
    int nodes = 1;                         // how many
  };
  static constexpr auto groups = [] {
    std::array<Group, static_cast<std::size_t>(group_count)> all{};
    int numbered = 0;
    for (std::size_t g = 0; g != all.size(); ++g) {
      int rest = static_cast<int>(g);
      int stride = 1;
      for (std::size_t d = 0; d < directions; ++d) {
        const LineGroup& line = line_groups[static_cast<std::size_t>(rest % line_group_count)];
        rest /= line_group_count;
        all[g].nodes *= line.nodes;
        all[g].offset[d] = line.offset;
        all[g].there += stride * line.there;
        stride *= line_group_count;
      }
      if (all[g].there != static_cast<int>(g)) continue;
      all[g].first = numbered;
      numbered += all[g].nodes;
    }
    // The upper ends are lower ends of a neighbor, where they have the same number as here.
    for (Group& group : all) group.first = all[static_cast<std::size_t>(group.there)].first;
    return all;
  }();

  struct Node {
    int group = 0;
    int place = 0; // within the group
  };
  static constexpr auto nodes = [] {
    std::array<Node, static_cast<std::size_t>(node_count)> all{};
    for (std::size_t i = 0; i != all.size(); ++i) {
      int rest = static_cast<int>(i);
      int group_stride = 1;
      int place_stride = 1;
      for (std::size_t d = 0; d < directions; ++d) {
        int place = rest % line_nodes;
        rest /= line_nodes;
        std::size_t line = 0;
        while (place >= line_groups[line].nodes) place -= line_groups[line++].nodes;
        all[i].group += group_stride * static_cast<int>(line);
        all[i].place += place_stride * place;
        group_stride *= line_group_count;
        place_stride *= line_groups[line].nodes;
      }
    }
    return all;
  }();

  // Where the nodes that a cell numbers are on the line in each direction, in the order of their
  // unknowns.
  static constexpr auto numbered_nodes = [] {
    std::array<PerDirection<int, Dimension>, static_cast<std::size_t>(numbered_by_cell)> all{};
    for (std::size_t i = 0; i != nodes.size(); ++i) {
      const auto g = static_cast<std::size_t>(nodes[i].group);
      if (groups[g].there != nodes[i].group) continue; // numbered by a neighbor
      const int number = groups[g].first + nodes[i].place;
      int rest = static_cast<int>(i);
      for (int& place : all[static_cast<std::size_t>(number)]) {
        place = rest % line_nodes;
        rest /= line_nodes;
      }
    }
    return all;
  }();
};

// A group of nodes that several ranks use. The order is that in which ranks send their unknowns:
// the owner numbers its cells in the same order as others number their ghost cells of this owner.
struct SharedGroup {
  int rank;              // the other rank
  core::LocalIndex cell; // the cell that numbers the nodes, by its number on this rank
  int group;             // the number of the group in that cell
  auto operator<=>(const SharedGroup&) const = default;
};

// The groups that this rank shares with others. They are on the cells that touch other ranks.
struct SharedGroups {
  std::vector<SharedGroup> from_others; // those that this rank uses, on its ghost cells
  std::vector<SharedGroup> to_others;   // those of its own cells that others use
};

template <class Cell, int Dimension>
[[nodiscard]] SharedGroups find_shared_groups(const CartesianMesh<Dimension>& mesh,
                                              std::span<const core::LocalIndex> border_cells) {
  SharedGroups shared;
  const core::LocalIndex owned = mesh.owned_cells().end;
  for (const core::LocalIndex cell : border_cells) {
    for (const auto& group : Cell::groups) {
      PerDirection<int, Dimension> back = group.offset;
      for (int& offset : back) offset = -offset;
      const core::LocalIndex owner = mesh.neighbor(cell, group.offset);
      if (owner >= owned) shared.from_others.push_back({mesh.owner(owner), owner, group.there});
      const core::LocalIndex user = mesh.neighbor(cell, back);
      if (user >= owned) shared.to_others.push_back({mesh.owner(user), cell, group.there});
    }
  }
  // Several cells of a rank can use the same group.
  for (auto* const groups : {&shared.from_others, &shared.to_others}) {
    std::ranges::sort(*groups);
    const auto repeated = std::ranges::unique(*groups);
    groups->erase(repeated.begin(), repeated.end());
  }
  return shared;
}

} // namespace detail

/// Numbers the unknowns of a field on a mesh, and tells which ones belong to each cell.
///
/// Neighboring cells share the nodes between them, also across the periodic borders. Each node has
/// one unknown, whatever number of cells it belongs to. An unknown can have several components,
/// such as density, momentum and energy, which are next to each other in a field.
///
/// ```cpp
/// const mesh::CartesianMesh<3> box(context.communication(), {.cells = {64, 64, 64}});
/// const mesh::FunctionSpace<3, mesh::ContinuousNodes<2>, 5> space(box); // five components
/// const linalg::Layout layout(registry.create_layout(space.shape()), space.ghost_neighbors());
/// // In a pass over the cells:
/// core::run_pass(context, space.batches<4>(), kernel,
///                std::tuple{core::gather_from(u, space.index_map())},
///                core::scatter_into<core::Combine::add>(residual, space.index_map()));
/// ```
///
/// If the mesh is split between ranks, each unknown belongs to one of them. A rank numbers its own
/// unknowns first. The unknowns of other ranks on its cells follow, sorted by rank: they are the
/// ghosts. How their values get here is not decided by the space but by the layout, which gets
/// `ghost_neighbors()`.
///
/// Any number of spaces can use the same mesh. A space does not refer to it after its construction.
///
/// All cells have the same nodes so far. Code that uses a space should not rely on it: take the
/// number of values of a cell from `IndexMap`, and compute unknowns only with the map.
///
/// @tparam Dimension Number of directions, from 1 to 3.
/// @tparam Nodes Where the nodes are along each direction, such as `ContinuousNodes`.
/// @tparam Components How many numbers each unknown consists of, at least 1.
template <int Dimension, LineNodes Nodes, int Components = 1>
  requires(Components >= 1)
class FunctionSpace {
  /// The nodes of every cell.
  using Cell = detail::CellNodes<Dimension, Nodes>;

public:
  /// Tells a pass where the values of a cell are. It is an `ansatz::core::CellMap`.
  ///
  /// It refers to a table in the space, so it is only valid as long as the space.
  class IndexMap {
  public:
    /// Number of values of a cell.
    static constexpr int size = Cell::node_count * Components;

    /// The place of a value in a field.
    ///
    /// @param cell Number of the cell.
    /// @param i Number of the value in the cell. All nodes of the first component come first, then
    ///   those of the next one. Nodes are counted first along x, then y, then z.
    /// @return The place among the values of the field.
    /// @pre The cell is one of the mesh of the space, and `i` is at least 0 and less than `size`.
    [[nodiscard]] ANSATZ_FUNCTION core::LocalIndex operator()(core::LocalIndex cell, int i) const {
      assert(cell >= 0 && i >= 0 && i < size);
      assert(static_cast<std::size_t>(cell) < first_.size() / Cell::groups.size() &&
             "the space has no such cell");
      const Value value = values[static_cast<std::size_t>(i)];
      return first_[static_cast<std::size_t>(cell) * Cell::groups.size() + value.group] +
             value.offset;
    }

  private:
    friend class FunctionSpace;

    /// Where the table leads for one value of a cell.
    struct Value {
      std::size_t group;       ///< Its group of nodes.
      core::LocalIndex offset; ///< How far it is behind the first value of the group.
    };
    /// All values of a cell. Computing them for each lookup would take a good part of a pass.
    static constexpr auto values = [] {
      std::array<Value, static_cast<std::size_t>(size)> all{};
      for (std::size_t i = 0; i != all.size(); ++i) {
        const auto node = Cell::nodes[i % Cell::nodes.size()];
        const auto component = static_cast<core::LocalIndex>(i / Cell::nodes.size());
        all[i] = {.group = static_cast<std::size_t>(node.group),
                  .offset = node.place * Components + component};
      }
      return all;
    }();

    /// Refers to the table of a space.
    ///
    /// @param first The table.
    explicit IndexMap(std::span<const core::LocalIndex> first) noexcept : first_(first) {}

    std::span<const core::LocalIndex> first_; ///< The first value of each group of each cell.
  };

  /// Tells where the nodes of this rank are. A loop on a backend can copy and call it.
  ///
  /// It does not refer to the space or the mesh, so it can live longer than both.
  class NodeCoordinates {
  public:
    /// The place of a node.
    ///
    /// @param unknown Number of an unknown that this rank owns. In a field with several components,
    ///   its first value is number `unknown * Components`.
    /// @return The coordinates. Nodes at the upper end of the periodic box are those at its lower
    ///   end, and have the coordinates of the latter. They do not depend on the number of ranks.
    /// @pre This rank owns the unknown.
    [[nodiscard]] ANSATZ_FUNCTION PerDirection<double, Dimension>
    operator()(core::LocalIndex unknown) const {
      assert(unknown >= 0 && unknown < owned_ && "only owned unknowns have coordinates");
      core::LocalIndex cell = unknown / Cell::numbered_by_cell;
      const auto& places =
          Cell::numbered_nodes[static_cast<std::size_t>(unknown % Cell::numbered_by_cell)];
      PerDirection<double, Dimension> x{};
      for (std::size_t d = 0; d < x.size(); ++d) {
        const auto position = static_cast<double>(first_[d] + cell % extent_[d]);
        cell /= extent_[d];
        const double cells = position + line_[static_cast<std::size_t>(places[d])];
        x[d] = box_.lower[d] +
               cells / static_cast<double>(box_.cells[d]) * (box_.upper[d] - box_.lower[d]);
      }
      return x;
    }

  private:
    friend class FunctionSpace;

    /// Copies what it needs.
    ///
    /// @param mesh The cells.
    /// @param nodes Where the nodes are on a line from 0 to 1.
    NodeCoordinates(const CartesianMesh<Dimension>& mesh, const auto& nodes)
        : box_(mesh.box()), owned_(mesh.owned_cells().end * Cell::numbered_by_cell) {
      for (std::size_t i = 0; i < line_.size(); ++i) line_[i] = nodes[i];
      extent_.fill(1);
      if (owned_ == 0) return;
      // The cells of a rank are a block, whose corners are its first and last cell.
      first_ = mesh.position(0);
      const auto last = mesh.position(mesh.owned_cells().end - 1);
      for (std::size_t d = 0; d < first_.size(); ++d) {
        extent_[d] = static_cast<core::LocalIndex>(last[d] - first_[d] + 1);
      }
    }

    CartesianBox<Dimension> box_;                                ///< What the mesh covers.
    core::LocalIndex owned_;                                     ///< Number of unknowns.
    PerDirection<core::GlobalIndex, Dimension> first_{};         ///< The first cell of this rank.
    PerDirection<core::LocalIndex, Dimension> extent_{};         ///< How many cells it has.
    std::array<double, std::size_t{Cell::line_nodes}> line_{};   ///< The nodes on a line.
  };

  /// Numbers the unknowns.
  ///
  /// All ranks create the space with the same mesh. They do not communicate for it.
  ///
  /// @param mesh The cells.
  /// @throws FatalError if a `LocalIndex` cannot count the values, those of ghosts included.
  explicit FunctionSpace(const CartesianMesh<Dimension>& mesh)
      : cell_count_(mesh.owned_cells().end) {
    if (cell_count_ > most_unknowns / Cell::numbered_by_cell) fail_too_many();
    order_cells(mesh);
    const auto border_cells =
        std::span<const core::LocalIndex>(cells_).subspan(static_cast<std::size_t>(interior_cells_));
    const auto shared = detail::find_shared_groups<Cell>(mesh, border_cells);
    const std::vector<core::LocalIndex> first_ghosts = number_ghosts(shared.from_others);
    list_neighbors(mesh, shared);

    // TODO: a GPU needs this table in its own memory.
    first_.reserve(static_cast<std::size_t>(cell_count_) * Cell::groups.size());
    for (core::LocalIndex cell = 0; cell < cell_count_; ++cell) {
      for (const auto& group : Cell::groups) {
        const core::LocalIndex neighbor = mesh.neighbor(cell, group.offset);
        core::LocalIndex unknown = 0;
        if (neighbor < cell_count_) {
          unknown = neighbor * Cell::numbered_by_cell + group.first;
        } else {
          const detail::SharedGroup wanted{mesh.owner(neighbor), neighbor, group.there};
          const auto found = std::ranges::lower_bound(shared.from_others, wanted);
          unknown = first_ghosts[static_cast<std::size_t>(found - shared.from_others.begin())];
        }
        first_.push_back(unknown * Components);
      }
    }
  }

  /// How much of a field this rank holds, for `ansatz::core::MemoryRegistry::create_layout`.
  ///
  /// @return The number of unknowns, those of other ranks that it uses, and the components of each.
  [[nodiscard]] core::Shape shape() const noexcept {
    return {.owned = cell_count_ * Cell::numbered_by_cell,
            .ghost = ghost_count_,
            .components = Components};
  }

  /// What this rank exchanges with others, for `ansatz::linalg::Layout`.
  ///
  /// If a space for another mesh takes the place of this one, give its list to
  /// `ansatz::linalg::Layout::replace_neighbors` after the change of the size.
  ///
  /// @return Each rank with which it exchanges anything, once and in increasing order. Empty if the
  ///   mesh is on one rank. Valid as long as this space.
  [[nodiscard]] const std::vector<core::GhostNeighbor>& ghost_neighbors() const noexcept {
    return neighbors_;
  }

  /// Where the values of each cell are, for `ansatz::core::gather_from` and
  /// `ansatz::core::scatter_into`.
  ///
  /// @return The map. It is valid as long as this space, and until another one is assigned to it.
  [[nodiscard]] IndexMap index_map() const& noexcept { return IndexMap(first_); }

  /// Not possible for a space that ends at once, as the map refers to it.
  void index_map() const&& = delete;

  /// Where the nodes are, for example to start with a function of the position.
  ///
  /// ```cpp
  /// const auto coordinates = space.node_coordinates(mesh, std::array{0.0, 0.5, 1.0});
  /// for (core::LocalIndex i = 0; i < space.shape().owned; ++i) {
  ///   const auto [x, y] = coordinates(i);
  ///   values[i] = std::sin(x) * y;
  /// }
  /// ```
  ///
  /// The space knows how many nodes there are, but not where, as this depends on the basis. The
  /// bases of `ansatz::tensor` have a function `nodes()` for this.
  ///
  /// Each node appears once, on the rank that owns it. For ghosts, refresh the field afterwards.
  ///
  /// @param mesh The mesh with which this space was created.
  /// @param nodes The nodes along one direction of a cell that goes from 0 to 1, in increasing
  ///   order, those at the ends included. It has `size()` and `[]`, like a `std::array`.
  /// @return A function object that takes the number of an unknown.
  /// @throws FatalError if the number of nodes is wrong, or if the mesh has another number of cells
  ///   on this rank.
  [[nodiscard]] NodeCoordinates node_coordinates(const CartesianMesh<Dimension>& mesh,
                                                 const auto& nodes) const {
    if (nodes.size() != std::size_t{Cell::line_nodes}) {
      core::fatal("the coordinates of nodes need as many nodes on a line as the space has");
    }
    if (mesh.owned_cells().end != cell_count_) {
      core::fatal("the coordinates of nodes need the mesh with which the space was created");
    }
    return NodeCoordinates(mesh, nodes);
  }

  /// Cells to compute at once, for `ansatz::core::run_pass`.
  ///
  /// The cells that touch no cell of another rank come first, so a pass can compute them while ghost
  /// values are on their way. This depends only on the mesh: all its spaces have the same cells in
  /// the same order, and a pass that uses several of them can take the batches of any. On one rank,
  /// the cells are in the order of their numbers.
  ///
  /// @tparam Lanes Number of cells in a batch, a power of two.
  /// @return All cells of this rank, as an `ansatz::core::InteriorFirstBatchList`. It is valid as
  ///   long as this space, and until another one is assigned to it. Its type can change, so store it
  ///   with `auto`.
  template <int Lanes>
  [[nodiscard]] core::InteriorFirstBatchList auto batches() const& {
    return core::ListedCellBatches<Lanes>(cells_, interior_cells_);
  }

  /// Not possible for a space that ends at once, as the batches refer to it.
  ///
  /// @tparam Lanes Number of cells in a batch.
  template <int Lanes>
  void batches() const&& = delete;

private:
  /// How many unknowns a rank can have.
  static constexpr core::LocalIndex most_unknowns =
      std::numeric_limits<core::LocalIndex>::max() / Components;

  /// Stops the run.
  ///
  /// @throws FatalError always.
  [[noreturn]] static void fail_too_many() {
    core::fatal("a rank has more values of a field than a LocalIndex can count");
  }

  /// Lists the cells, first those that touch no other rank.
  ///
  /// Whether a cell reads ghosts of this space does not matter, as other fields can have more of
  /// them.
  ///
  /// @param mesh The cells.
  // TODO(benchmarks): only cells with another rank on an upper side use ghosts, as a shared node
  // belongs to the cell at its lower side. If just these came last, more cells would not have to
  // wait: 67% instead of 42% of a block of 8^3 cells, 91% instead of 82% of 32^3. The present rule
  // also holds for passes that read values of neighboring cells on all sides, such as fluxes.
  void order_cells(const CartesianMesh<Dimension>& mesh) {
    std::vector<bool> is_at_border(static_cast<std::size_t>(cell_count_));
    for (const NeighborRank& other : mesh.neighbor_ranks()) {
      for (const core::LocalIndex cell : other.send) {
        is_at_border[static_cast<std::size_t>(cell)] = true;
      }
    }
    cells_.reserve(is_at_border.size());
    for (const bool border : {false, true}) {
      for (core::LocalIndex cell = 0; cell < cell_count_; ++cell) {
        if (is_at_border[static_cast<std::size_t>(cell)] == border) cells_.push_back(cell);
      }
      if (!border) interior_cells_ = static_cast<core::LocalIndex>(cells_.size());
    }
  }

  /// Numbers the unknowns of other ranks that this rank uses.
  ///
  /// @param groups Their groups, sorted.
  /// @return The first unknown of each group.
  /// @throws FatalError if there are too many.
  std::vector<core::LocalIndex> number_ghosts(const std::vector<detail::SharedGroup>& groups) {
    const core::LocalIndex owned = cell_count_ * Cell::numbered_by_cell;
    std::vector<core::LocalIndex> first;
    first.reserve(groups.size());
    for (const auto& [rank, cell, group] : groups) {
      const int nodes = Cell::groups[static_cast<std::size_t>(group)].nodes;
      if (nodes > most_unknowns - owned - ghost_count_) fail_too_many();
      first.push_back(owned + ghost_count_);
      ghost_count_ += nodes;
    }
    return first;
  }

  /// Lists what to exchange with each rank.
  ///
  /// @param mesh The cells.
  /// @param shared The groups that several ranks use.
  void list_neighbors(const CartesianMesh<Dimension>& mesh, const detail::SharedGroups& shared) {
    core::LocalIndex next = cell_count_ * Cell::numbered_by_cell;
    for (const NeighborRank& other : mesh.neighbor_ranks()) {
      core::GhostNeighbor neighbor{.rank = other.rank, .send = {}, .receive = {next, next}};
      const auto of_other = [&](const std::vector<detail::SharedGroup>& groups) {
        return std::ranges::equal_range(groups, other.rank, {}, &detail::SharedGroup::rank);
      };
      for (const auto& [rank, cell, group] : of_other(shared.to_others)) {
        const auto& nodes = Cell::groups[static_cast<std::size_t>(group)];
        for (int i = 0; i < nodes.nodes; ++i) {
          neighbor.send.push_back(cell * Cell::numbered_by_cell + nodes.first + i);
        }
      }
      for (const auto& [rank, cell, group] : of_other(shared.from_others)) {
        next += Cell::groups[static_cast<std::size_t>(group)].nodes;
      }
      neighbor.receive.end = next;
      if (!neighbor.send.empty() || neighbor.receive.begin != next) neighbors_.push_back(std::move(neighbor));
    }
  }

  core::LocalIndex cell_count_ = 0;            ///< Number of cells.
  core::LocalIndex ghost_count_ = 0;           ///< Number of unknowns of other ranks.
  core::LocalIndex interior_cells_ = 0;        ///< How many of `cells_` touch no other rank.
  std::vector<core::LocalIndex> cells_;        ///< All cells, in the order of the batches.
  std::vector<core::GhostNeighbor> neighbors_; ///< What to exchange with other ranks.
  std::vector<core::LocalIndex> first_;        ///< The table of the index map.
};

} // namespace ansatz::mesh
