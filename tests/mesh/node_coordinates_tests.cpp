// Where the nodes of a space are. One process plays all ranks.
#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/for_each.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>

#include "cartesian_checks.hpp"
#include "function_space_checks.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace mesh = ansatz::mesh;
using core::LocalIndex;

// The nodes on a line, not evenly spaced from order 3 on.
template <int Order>
constexpr auto line_nodes = [] {
  if constexpr (Order == 1) {
    return std::array{0.0, 1.0};
  } else if constexpr (Order == 2) {
    return std::array{0.0, 0.5, 1.0};
  } else if constexpr (Order == 3) {
    return std::array{0.0, 0.25, 0.8, 1.0};
  } else {
    return std::array{0.0, 0.1, 0.4, 0.7, 1.0};
  }
}();

struct Jumping {
  static constexpr int end_nodes = 0;
  static constexpr int inner_nodes = 2;
};

template <int D>
using Point = mesh::PerDirection<double, D>;

template <int D>
mesh::CartesianBox<D> box_of(const std::array<core::GlobalIndex, 3>& cells) {
  constexpr std::array lower{-1.0, 2.0, 0.5};
  constexpr std::array upper{2.0, 2.5, 1.5};
  mesh::CartesianBox<D> box{};
  for (std::size_t d = 0; d < std::size_t{D}; ++d) {
    box.cells[d] = cells[d];
    box.lower[d] = lower[d];
    box.upper[d] = upper[d];
  }
  return box;
}

// The coordinates of all nodes, in the order of a regular grid, from what each rank owns. Compares
// them with the definition: the corner of a cell plus a part of its size.
template <int D, int Order>
std::vector<Point<D>> coordinates_on(const mesh::CartesianBox<D>& box, int ranks) {
  constexpr double tolerance = 1e-14;
  constexpr int components = 2;
  const std::size_t in_line = line_nodes<Order>.size();
  const NodeGrid<D> grid(box.cells, Order);
  std::vector<Point<D>> all(grid.size());
  std::vector<int> has_owner(grid.size());
  for (const auto& cells : meshes_of_all_ranks<D>(box, ranks)) {
    const mesh::FunctionSpace<D, mesh::ContinuousNodes<Order>, components> space(cells);
    const auto coordinates = space.node_coordinates(cells, line_nodes<Order>);
    const auto map = space.index_map();
    for (LocalIndex cell = 0; cell < cells.owned_cells().end; ++cell) {
      for (int i = 0; i < map.size / components; ++i) {
        const LocalIndex node = map(cell, i) / components;
        if (node >= space.shape().owned) { continue; }
        const Point<D> got = coordinates(node);
        auto rest = static_cast<std::size_t>(i);
        for (std::size_t d = 0; d < got.size(); ++d) {
          const double along = line_nodes<Order>[rest % in_line];
          rest /= in_line;
          double want = cells.lower_corner(cell)[d] + along * cells.cell_size()[d];
          // The upper end of the box is the lower one.
          if (want > box.upper[d] - tolerance) { want = box.lower[d]; }
          expect(approx(got[d], want, tolerance)) << describe(box) << "node" << i << "of" << cell;
        }
        all.at(grid.point(cells.position(cell), i)) = got;
        has_owner.at(grid.point(cells.position(cell), i)) = 1;
      }
    }
  }
  expect(std::ranges::count(has_owner, 1) == std::ssize(all)) << describe(box) << "misses nodes";
  return all;
}

template <int Dimension, int Order>
struct Case {
  static constexpr int dimension = Dimension;
  static constexpr int order = Order;
};

const suite<"coordinates of nodes"> node_coordinates_suite = [] {
  tag("fn:ansatz::mesh::FunctionSpace::node_coordinates") /
      "gives the place of each node on all ranks"_test = []<class C>() {
        for (const std::array<core::GlobalIndex, 3>& cells :
             {std::array<core::GlobalIndex, 3>{7, 3, 2}, {2, 1, 2}}) {
          const auto box = box_of<C::dimension>(cells);
          const auto alone = coordinates_on<C::dimension, C::order>(box, 1);
          for (const int ranks : {2, 3, 4}) {
            // The same bits, so that a field starts in the same way on any number of ranks.
            expect(coordinates_on<C::dimension, C::order>(box, ranks) == alone)
                << describe(box) << "on" << ranks << "ranks";
          }
        }
      } | std::tuple<Case<1, 1>, Case<1, 2>, Case<1, 3>, Case<1, 4>, Case<2, 1>, Case<2, 2>,
                     Case<2, 3>, Case<2, 4>, Case<3, 1>, Case<3, 2>, Case<3, 3>, Case<3, 4>>{};

  tag("fn:ansatz::mesh::FunctionSpace::node_coordinates") /
      "can be called in a loop on the backend"_test = [] {
    const core::Context context;
    const mesh::CartesianMesh<2> cells(context.communication(), {.cells = {2, 1}, .upper = {4, 1}});
    const mesh::FunctionSpace<2, mesh::ContinuousNodes<1>> space(cells);
    const auto coordinates = space.node_coordinates(cells, std::array{0.0, 1.0});
    static_assert(std::is_trivially_copyable_v<decltype(coordinates)>, "a GPU gets a copy");
    std::vector<double> x(2);
    const std::span<double> values = x;
    const auto result =
        core::for_each(context, {0, space.shape().owned}, [=](LocalIndex node) {
          values[static_cast<std::size_t>(node)] = coordinates(node)[0];
          return core::EvaluationError::none;
        });
    expect(static_cast<bool>(result));
    expect(that % x == std::vector<double>{0, 2});
  };

  tag("fn:ansatz::mesh::FunctionSpace::node_coordinates") /
      "nodes of a discontinuous field stay in their cell"_test = [] {
    const mesh::CartesianMesh<1> cells(core::comm::Single(), {.cells = {2}, .upper = {8}});
    const mesh::FunctionSpace<1, Jumping> space(cells);
    const auto coordinates = space.node_coordinates(cells, std::array{0.25, 0.75});
    std::vector<double> x;
    for (const LocalIndex node : {0, 1, 2, 3}) { x.push_back(coordinates(node)[0]); }
    expect(that % x == std::vector<double>{1, 3, 5, 7});
  };

  tag("fn:ansatz::mesh::FunctionSpace::node_coordinates") / "refuses what does not fit"_test = [] {
    const mesh::CartesianMesh<1> cells(core::comm::Single(), {.cells = {2}});
    const mesh::CartesianMesh<1> other(core::comm::Single(), {.cells = {3}});
    const mesh::FunctionSpace<1, mesh::ContinuousNodes<2>> space(cells);
    const auto create = [&](const auto& mesh, const auto& nodes) {
      return [&] { [[maybe_unused]] const auto coordinates = space.node_coordinates(mesh, nodes); };
    };
    const std::array right{0.0, 0.5, 1.0};
    const std::array too_few{0.0, 1.0};
    expect(nothrow(create(cells, right)));
    expect(throws<core::FatalError>(create(cells, too_few)));
    expect(throws<core::FatalError>(create(other, right)));
  };
};
}  // namespace
