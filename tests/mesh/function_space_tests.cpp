#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>

#include "../child_process.hpp"
#include "cartesian_checks.hpp"
#include "function_space_checks.hpp"

#include <cstddef>
#include <limits>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace core = ansatz::core;
namespace mesh = ansatz::mesh;
using core::LocalIndex;

template <int Order>
using OrderIs = std::integral_constant<int, Order>;
constexpr std::tuple<OrderIs<1>, OrderIs<2>, OrderIs<3>, OrderIs<4>> orders;

template <int End, int Inner>
struct NodeCounts {
  static constexpr int end_nodes = End;
  static constexpr int inner_nodes = Inner;
};

static_assert(mesh::LineNodes<mesh::ContinuousNodes<1>>);
static_assert(mesh::LineNodes<NodeCounts<0, 2>>);
static_assert(not mesh::LineNodes<NodeCounts<0, 0>>);
static_assert(not mesh::LineNodes<NodeCounts<-1, 3>>);
static_assert(not mesh::LineNodes<NodeCounts<2, -1>>);

template <int Order>
concept HasNodes = requires { typename mesh::ContinuousNodes<Order>; };
static_assert(HasNodes<1> and not HasNodes<0>);
static_assert(core::CellMap<mesh::FunctionSpace<3, mesh::ContinuousNodes<2>>::IndexMap>);

// The unknown of each node of a cell.
template <class Space>
std::vector<LocalIndex> unknowns(const Space& space, LocalIndex cell) {
  const auto map = space.index_map();
  std::vector<LocalIndex> places;
  places.reserve(static_cast<std::size_t>(map.size));
  for (int i = 0; i < map.size; ++i) { places.push_back(map(cell, i)); }
  return places;
}

// Whether cells use the same unknown exactly where their nodes are at the same point, and all
// unknowns are used.
template <int D, int Order>
void check_numbering(const mesh::CartesianBox<D>& box) {
  const mesh::CartesianMesh<D> whole(core::comm::Single(), box);
  const mesh::FunctionSpace<D, mesh::ContinuousNodes<Order>> space(whole);
  const auto map = space.index_map();
  const NodeGrid<D> grid(box.cells, Order);
  expect(that % static_cast<std::size_t>(map.size) == grid.nodes_per_cell()) << describe(box);
  expect(that % static_cast<std::size_t>(space.shape().owned) == grid.size()) << describe(box);
  expect(that % space.shape().ghost == 0);
  expect(that % space.shape().components == 1);

  std::vector<LocalIndex> unknown_at(grid.size(), -1);
  for (LocalIndex cell = 0; cell < whole.owned_cells().end; ++cell) {
    for (int i = 0; i < map.size; ++i) {
      LocalIndex& unknown = unknown_at.at(grid.point(whole.position(cell), i));
      if (unknown == -1) { unknown = map(cell, i); }
      expect(that % map(cell, i) == unknown) << describe(box) << "cell" << cell << "node" << i;
    }
  }
  expect_each_once(unknown_at, describe(box));
}

template <class Space>
void expect_refused(const auto& mesh, std::string_view message) {
  try {
    const Space refused(mesh);
    expect(false) << "nothing was thrown";
  } catch (const core::FatalError& error) {
    expect(that % error.message() == message);
  }
}

const suite<"function space"> function_space_suite = [] {
  tag("fn:ansatz::mesh::FunctionSpace::index_map") / tag("fn:ansatz::mesh::FunctionSpace::shape") /
      "nodes at the same point share one unknown"_test = []<class Order>() {
    // From one cell in a direction, whose two sides are the same, to three, where all differ.
    for (const auto& box : small_boxes<1>()) { check_numbering<1, Order::value>(box); }
    for (const auto& box : small_boxes<2>()) { check_numbering<2, Order::value>(box); }
    for (const auto& box : small_boxes<3>()) { check_numbering<3, Order::value>(box); }
  } | orders;

  tag("fn:ansatz::mesh::FunctionSpace::index_map") /
      "the unknowns of a cell follow each other"_test = [] {
    const mesh::CartesianMesh<1> line(core::comm::Single(), {.cells = {3}});
    const mesh::FunctionSpace<1, mesh::ContinuousNodes<3>> cubic(line);
    expect(that % unknowns(cubic, 0) == std::vector<LocalIndex>{0, 1, 2, 3});
    expect(that % unknowns(cubic, 1) == std::vector<LocalIndex>{3, 4, 5, 6});
    expect(that % unknowns(cubic, 2) == std::vector<LocalIndex>{6, 7, 8, 0});

    // In 2D: first the lower corner, then the lower edge, the left edge and the inside.
    const mesh::CartesianMesh<2> two(core::comm::Single(), {.cells = {2, 1}});
    const mesh::FunctionSpace<2, mesh::ContinuousNodes<2>> square(two);
    expect(that % unknowns(square, 0) == std::vector<LocalIndex>{0, 1, 4, 2, 3, 6, 0, 1, 4});
    expect(that % unknowns(square, 1) == std::vector<LocalIndex>{4, 5, 0, 6, 7, 2, 4, 5, 0});
  };

  tag("fn:ansatz::mesh::FunctionSpace::index_map") /
      "nodes inside of cells are not shared"_test = [] {
    const mesh::CartesianMesh<2> two(core::comm::Single(), {.cells = {2, 1}});
    const mesh::FunctionSpace<2, NodeCounts<0, 2>> space(two);
    expect(that % space.shape().owned == 8);
    expect(that % unknowns(space, 0) == std::vector<LocalIndex>{0, 1, 2, 3});
    expect(that % unknowns(space, 1) == std::vector<LocalIndex>{4, 5, 6, 7});
  };

  tag("fn:ansatz::mesh::FunctionSpace::index_map") / "cells can share several nodes"_test = [] {
    using TwoAtEachEnd = NodeCounts<2, 1>;
    const mesh::CartesianMesh<1> line(core::comm::Single(), {.cells = {2}});
    const mesh::FunctionSpace<1, TwoAtEachEnd> on_line(line);
    expect(that % on_line.shape().owned == 6);
    expect(that % unknowns(on_line, 0) == std::vector<LocalIndex>{0, 1, 2, 3, 4});
    expect(that % unknowns(on_line, 1) == std::vector<LocalIndex>{3, 4, 5, 0, 1});

    // The corner has 2 x 2 nodes, the lower edge 1 x 2, the left edge 2 x 1 and the inside one.
    const mesh::CartesianMesh<2> one(core::comm::Single(), {.cells = {1, 1}});
    const mesh::FunctionSpace<2, TwoAtEachEnd> in_plane(one);
    expect(that % unknowns(in_plane, 0) ==
           std::vector<LocalIndex>{0, 1, 4, 0, 1, 2, 3, 5, 2, 3, 6, 7, 8,
                                   6, 7, 0, 1, 4, 0, 1, 2, 3, 5, 2, 3});
  };

  tag("fn:ansatz::mesh::FunctionSpace::index_map") / "catches cells of a larger mesh"_test = [] {
    const mesh::CartesianMesh<1> line(core::comm::Single(), {.cells = {3}});
    const mesh::FunctionSpace<1, mesh::ContinuousNodes<2>> space(line);
    const auto map = space.index_map();
    expect(that % map(2, 0) == 4);
    expect_asserts("the space has no such cell", [&] { expect(map(3, 0) >= 0); });
  };

  tag("fn:ansatz::mesh::FunctionSpace") / "refuses a mesh that is split between ranks"_test = [] {
    // Ranks without cells or ghost cells refuse as well.
    for (const auto& part : meshes_of_all_ranks<1>({.cells = {1}}, 2)) {
      expect_refused<mesh::FunctionSpace<1, mesh::ContinuousNodes<1>>>(
          part, "a FunctionSpace does not support meshes that are split between ranks yet"sv);
    }
  };

  tag("fn:ansatz::mesh::FunctionSpace") /
      "refuses more unknowns than an index can count"_test = [] {
    const mesh::CartesianMesh<1> fine(core::comm::Single(), {.cells = {1 << 20}}); // 2^31 unknowns
    if constexpr (std::numeric_limits<LocalIndex>::digits == 31) {
      expect_refused<mesh::FunctionSpace<1, NodeCounts<0, 2048>>>(
          fine, "a rank has more values of a field than a LocalIndex can count"sv);
    } else {
      expect(that % mesh::FunctionSpace<1, NodeCounts<0, 2048>>(fine).shape().owned == LocalIndex{1} << 31);
    }
  };
};
}  // namespace
