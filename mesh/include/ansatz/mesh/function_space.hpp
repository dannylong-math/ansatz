/// @file
/// The numbering of the unknowns of fields on a mesh.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/mesh/cartesian.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>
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
  static constexpr int line_nodes = 2 * Nodes::end_nodes + Nodes::inner_nodes;

public:
  static constexpr int node_count = power(line_nodes, Dimension);
  static constexpr int group_count = power(line_group_count, Dimension);
  // Each cell numbers the nodes inside and at its lower ends. The others belong to its neighbors.
  static constexpr int numbered_by_cell =
      power(Nodes::end_nodes + Nodes::inner_nodes, Dimension);

  struct Group {
    PerDirection<int, Dimension> offset{}; // where the cell is that numbers the nodes
    int first = 0;                         // the first of them among all that this cell numbers
  };
  static constexpr auto groups = [] {
    std::array<Group, static_cast<std::size_t>(group_count)> all{};
    std::array<int, static_cast<std::size_t>(group_count)> there{};
    int numbered = 0;
    for (std::size_t g = 0; g != all.size(); ++g) {
      int rest = static_cast<int>(g);
      int nodes = 1;
      int stride = 1;
      for (std::size_t d = 0; d < directions; ++d) {
        const LineGroup& line = line_groups[static_cast<std::size_t>(rest % line_group_count)];
        rest /= line_group_count;
        nodes *= line.nodes;
        all[g].offset[d] = line.offset;
        there[g] += stride * line.there;
        stride *= line_group_count;
      }
      if (there[g] != static_cast<int>(g)) continue;
      all[g].first = numbered;
      numbered += nodes;
    }
    // The upper ends are lower ends of a neighbor, where they have the same number as here.
    for (std::size_t g = 0; g != all.size(); ++g) {
      all[g].first = all[static_cast<std::size_t>(there[g])].first;
    }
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
};

} // namespace detail

/// Numbers the unknowns of a field on a mesh, and tells which ones belong to each cell.
///
/// Neighboring cells share the nodes between them, also across the periodic borders. Each node has
/// one unknown, whatever number of cells it belongs to.
///
/// ```cpp
/// const mesh::CartesianMesh<3> box(context.communication(), {.cells = {64, 64, 64}});
/// const mesh::FunctionSpace<3, mesh::ContinuousNodes<2>> space(box);
/// const linalg::Layout layout(registry.create_layout(space.shape()));
/// ```
///
/// Any number of spaces can use the same mesh. A space does not refer to it after its construction.
///
/// All cells have the same nodes so far. Code that uses a space should not rely on it: take the
/// number of values of a cell from `IndexMap`, and compute unknowns only with the map.
///
/// @tparam Dimension Number of directions, from 1 to 3.
/// @tparam Nodes Where the nodes are along each direction, such as `ContinuousNodes`.
template <int Dimension, LineNodes Nodes>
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
    static constexpr int size = Cell::node_count;

    /// The place of a value in a field.
    ///
    /// @param cell Number of the cell.
    /// @param i Number of the node in the cell. It grows first along x, then y, then z.
    /// @return The place among the values of the field.
    /// @pre The cell is one of the mesh of the space, and `i` is at least 0 and less than `size`.
    [[nodiscard]] ANSATZ_FUNCTION core::LocalIndex operator()(core::LocalIndex cell, int i) const {
      assert(cell >= 0 && i >= 0 && i < size);
      assert(static_cast<std::size_t>(cell) < first_.size() / Cell::groups.size() &&
             "the space has no such cell");
      const auto node = Cell::nodes[static_cast<std::size_t>(i)];
      return first_[static_cast<std::size_t>(cell) * Cell::groups.size() +
                    static_cast<std::size_t>(node.group)] +
             node.place;
    }

  private:
    friend class FunctionSpace;

    /// Refers to the table of a space.
    ///
    /// @param first The table.
    explicit IndexMap(std::span<const core::LocalIndex> first) noexcept : first_(first) {}

    std::span<const core::LocalIndex> first_; ///< The first unknown of each group of each cell.
  };

  /// Numbers the unknowns.
  ///
  /// @param mesh The cells.
  /// @throws FatalError if the mesh is split between several ranks, which is not supported yet,
  /// or if a `LocalIndex` cannot count the values.
  // TODO: with several ranks, number the unknowns of neighbors that this rank uses after its own.
  explicit FunctionSpace(const CartesianMesh<Dimension>& mesh) {
    if (std::ranges::any_of(mesh.box().ranks, [](int ranks) { return ranks != 1; })) {
      core::fatal("a FunctionSpace does not support meshes that are split between ranks yet");
    }
    const auto cells = mesh.owned_cells();
    if (cells.end > std::numeric_limits<core::LocalIndex>::max() / Cell::numbered_by_cell) {
      core::fatal("a rank has more values of a field than a LocalIndex can count");
    }
    unknown_count_ = cells.end * Cell::numbered_by_cell;
    // TODO: a GPU needs this table in its own memory.
    first_.reserve(static_cast<std::size_t>(cells.end) * Cell::groups.size());
    for (core::LocalIndex cell = cells.begin; cell < cells.end; ++cell) {
      for (const auto& group : Cell::groups) {
        first_.push_back(mesh.neighbor(cell, group.offset) * Cell::numbered_by_cell + group.first);
      }
    }
  }

  /// How much of a field this rank holds, for `ansatz::core::MemoryRegistry::create_layout`.
  ///
  /// @return The number of unknowns.
  [[nodiscard]] core::Shape shape() const noexcept { return {.owned = unknown_count_}; }

  /// Where the values of each cell are, for `ansatz::core::gather_from` and
  /// `ansatz::core::scatter_into`.
  ///
  /// @return The map. It is valid as long as this space.
  [[nodiscard]] IndexMap index_map() const noexcept { return IndexMap(first_); }

private:
  core::LocalIndex unknown_count_ = 0;  ///< Number of unknowns.
  std::vector<core::LocalIndex> first_; ///< The table of the index map.
};

} // namespace ansatz::mesh
