#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>

#include "../child_process.hpp"
#include "cartesian_checks.hpp"
#include "function_space_checks.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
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

template <int Components>
concept HasComponents =
    requires { typename mesh::FunctionSpace<1, mesh::ContinuousNodes<1>, Components>; };
static_assert(HasComponents<1> and not HasComponents<0>);
static_assert(core::CellMap<mesh::FunctionSpace<3, mesh::ContinuousNodes<2>>::IndexMap>);

// Maps and batches refer to the space, so none can be taken from one that ends at once.
template <class Space>
concept GivesMap = requires { std::declval<Space>().index_map(); };
template <class Space>
concept GivesBatches = requires { std::declval<Space>().template batches<4>(); };
using LinearLine = mesh::FunctionSpace<1, mesh::ContinuousNodes<1>>;
static_assert(GivesMap<LinearLine&> and GivesMap<const LinearLine&>);
static_assert(not GivesMap<LinearLine> and not GivesMap<const LinearLine>);
static_assert(GivesBatches<LinearLine&> and GivesBatches<const LinearLine&>);
static_assert(not GivesBatches<LinearLine> and not GivesBatches<const LinearLine>);

// The unknown of each node of a cell.
template <class Space>
std::vector<LocalIndex> unknowns(const Space& space, LocalIndex cell) {
  const auto map = space.index_map();
  std::vector<LocalIndex> places;
  places.reserve(static_cast<std::size_t>(map.size));
  for (int i = 0; i < map.size; ++i) { places.push_back(map(cell, i)); }
  return places;
}

// Whether a pass over all cells reads and adds up the same values as loops over a regular grid. The
// kernel multiplies the values of a cell with a full matrix that also mixes the components.
template <int D, int Order>
void check_pass(const mesh::CartesianBox<D>& box) {
  constexpr int components = 2;
  const core::Context context;
  core::MemoryRegistry registry(context);
  const mesh::CartesianMesh<D> whole(core::comm::Single(), box);
  const mesh::FunctionSpace<D, mesh::ContinuousNodes<Order>, components> space(whole);
  const auto map = space.index_map();
  const core::Layout layout = registry.create_layout(space.shape());
  core::Array u = layout.template create_array<double>(core::Lifetime::persistent);
  core::Array out = layout.template create_array<double>(core::Lifetime::scratch);
  registry.allocate();

  const NodeGrid<D> grid(box.cells, Order);
  const int nodes = map.size / components;
  expect(that % static_cast<std::size_t>(nodes) == grid.nodes_per_cell());
  expect(that % u.values().size() == grid.size() * components) << describe(box);
  const auto point_value = [](std::size_t point, int component) {
    return static_cast<double>((7 * point + 3 * static_cast<std::size_t>(component)) % 11);
  };
  const auto entry = [](int row, int column) { return (5 * row + 2 * column + 1) % 7; };

  std::vector<double> want(grid.size() * components, 100.0);
  for (LocalIndex cell = 0; cell < whole.owned_cells().end; ++cell) {
    const auto position = whole.position(cell);
    for (int i = 0; i < map.size; ++i) {
      const std::size_t point = grid.point(position, i % nodes);
      u.values()[static_cast<std::size_t>(map(cell, i))] = point_value(point, i / nodes);
      for (int j = 0; j < map.size; ++j) {
        want[point * components + static_cast<std::size_t>(i / nodes)] +=
            entry(i, j) * point_value(grid.point(position, j % nodes), j / nodes);
      }
    }
  }

  std::ranges::fill(out.values(), 100.0);
  const auto result = core::run_pass(
      context, space.template batches<4>(),
      [entry](const auto& /*batch*/, const auto& in, auto& local) {
        const auto& [v] = in;
        for (std::size_t i = 0; i < v.size(); ++i) {
          for (std::size_t j = 0; j < v.size(); ++j) {
            local[i] += static_cast<double>(entry(static_cast<int>(i), static_cast<int>(j))) * v[j];
          }
        }
        return core::EvaluationError::none;
      },
      std::tuple{core::gather_from(u, map)}, core::scatter_into<core::Combine::add>(out, map));
  expect(static_cast<bool>(result));

  // All numbers are small integers, so sums do not depend on the order.
  std::vector<double> got(want.size());
  for (LocalIndex cell = 0; cell < whole.owned_cells().end; ++cell) {
    for (int i = 0; i < map.size; ++i) {
      got[grid.point(whole.position(cell), i % nodes) * components +
          static_cast<std::size_t>(i / nodes)] = out.values()[static_cast<std::size_t>(map(cell, i))];
    }
  }
  expect(that % (got == want)) << describe(box);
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

// Finds the largest density in each cell, and adds the difference of the two velocity components.
struct LargestInCell {
  core::EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& corners) const {
    const auto& [density, velocity] = in;
    auto largest = density[0];
    for (const auto& value : density) { largest = core::max(largest, value); }
    // The components of a node are one after the other in the field, but apart in the kernel.
    for (auto& corner : corners) { corner = largest + velocity[0] - velocity[velocity.size() / 2]; }
    return core::EvaluationError::none;
  }
};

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

  tag("fn:ansatz::mesh::FunctionSpace::index_map") /
      "the components of a node are next to each other"_test = [] {
    const mesh::CartesianMesh<1> line(core::comm::Single(), {.cells = {2}});
    const mesh::FunctionSpace<1, mesh::ContinuousNodes<2>, 3> space(line);
    expect(that % space.shape().owned == 4);
    expect(that % space.shape().components == 3);
    // A cell lists all nodes for the first component, then for the next ones.
    expect(that % unknowns(space, 0) == std::vector<LocalIndex>{0, 3, 6, 1, 4, 7, 2, 5, 8});
    expect(that % unknowns(space, 1) == std::vector<LocalIndex>{6, 9, 0, 7, 10, 1, 8, 11, 2});
  };

  tag("fn:ansatz::mesh::FunctionSpace::batches") / tag("fn:ansatz::mesh::FunctionSpace::index_map") /
      tag("slow") / "a pass agrees with loops over a regular grid"_test = []<class Order>() {
    for (const auto& box : small_boxes<1>()) { check_pass<1, Order::value>(box); }
    for (const auto& box : small_boxes<2>()) { check_pass<2, Order::value>(box); }
    // The matrix has up to 250 x 250 entries, so only the boxes with one and two cells.
    for (const auto& box : small_boxes<3>()) {
      if (std::ranges::max(box.cells) < 3) { check_pass<3, Order::value>(box); }
    }
  } | orders;

  tag("fn:ansatz::mesh::FunctionSpace::batches") / "a pass uses several spaces on one mesh"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const mesh::CartesianMesh<1> line(core::comm::Single(), {.cells = {5}});
    const mesh::FunctionSpace<1, mesh::ContinuousNodes<3>> cubic(line);
    const mesh::FunctionSpace<1, mesh::ContinuousNodes<2>, 2> quadratic(line);
    const mesh::FunctionSpace<1, mesh::ContinuousNodes<1>> linear(line);
    core::Array density = registry.create_layout(cubic.shape()).create_array<double>(
        core::Lifetime::persistent);
    core::Array velocity = registry.create_layout(quadratic.shape()).create_array<double>(
        core::Lifetime::persistent);
    core::Array bound = registry.create_layout(linear.shape()).create_array<double>(
        core::Lifetime::scratch);
    registry.allocate();
    // Largest in the cells: 3, 6, 9 and 12 at the upper end, and 14 at the last inner node.
    for (std::size_t i = 0; i < 15; ++i) { density.values()[i] = static_cast<double>(i); }
    // The first component is 30 larger than the second one.
    for (std::size_t i = 0; i < 20; i += 2) { velocity.values()[i] = 30; }
    const auto result = core::run_pass(
        context, linear.batches<4>(), LargestInCell(),
        std::tuple{core::gather_from(density, cubic.index_map()),
                   core::gather_from(velocity, quadratic.index_map())},
        core::scatter_into<core::Combine::max>(bound, linear.index_map()));
    expect(static_cast<bool>(result));
    const std::vector<double> bounds(bound.values().begin(), bound.values().end());
    // Each corner has the larger value of its two cells, the first one of the first and last cell.
    expect(that % bounds == std::vector<double>{44, 36, 39, 42, 44});
  };

  tag("fn:ansatz::mesh::FunctionSpace") / "counts components as values"_test = [] {
    const mesh::CartesianMesh<1> line(core::comm::Single(), {.cells = {4}});
    if constexpr (std::numeric_limits<LocalIndex>::digits == 31) {
      expect_refused<mesh::FunctionSpace<1, mesh::ContinuousNodes<1>, 1 << 29>>(
          line, "a rank has more values of a field than a LocalIndex can count"sv);
    } else {
      expect(that % mesh::FunctionSpace<1, mesh::ContinuousNodes<1>, 1 << 29>(line).shape().owned == 4);
    }
  };
};
}  // namespace
