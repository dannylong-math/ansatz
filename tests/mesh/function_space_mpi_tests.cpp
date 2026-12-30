// Passes on a mesh that is split between ranks, compared with loops over a regular grid of nodes.
#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>

#include "cartesian_checks.hpp"
#include "function_space_checks.hpp"
#include "ranks_checks.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
using core::comm::Mpi;

constexpr int components = 2;
constexpr int steps = 2; // so that the second one reads what the first one changed

template <int Order>
using OrderIs = std::integral_constant<int, Order>;
constexpr std::tuple<OrderIs<1>, OrderIs<2>, OrderIs<3>, OrderIs<4>> orders;

double start_value(std::size_t value) { return std::sin(1.0 + (1.7 * static_cast<double>(value))); }

// The result of a cell is this matrix times its values. It mixes nodes and components without any
// symmetry, so nodes in another order are noticed. The sum of a row is at most 1.
double entry(std::size_t row, std::size_t column, std::size_t size) {
  return std::cos(static_cast<double>((3 * row) + (5 * column))) / static_cast<double>(size);
}

// u += matrix * u in all cells, on this rank's part. Returns the values of all ranks by point.
template <int D, int Order, core::Communication C>
std::vector<double> run_passes(const mesh::CartesianBox<D>& box, const core::LayoutOptions& options,
                               C communication) {
  const core::Context<core::backend::Serial, C> context(core::backend::Serial(),
                                                        std::move(communication));
  const mesh::CartesianMesh<D> cells(context.communication(), box);
  const mesh::FunctionSpace<D, mesh::ContinuousNodes<Order>, components> space(cells);
  core::MemoryRegistry registry(context);
  const linalg::Layout layout(registry.create_layout(space.shape(), options),
                              space.ghost_neighbors());
  auto u = layout.template create_vector<double>(core::Lifetime::persistent);
  auto change = layout.template create_vector<double>(core::Lifetime::scratch);
  registry.allocate();

  const NodeGrid<D> grid(box.cells, Order);
  const auto map = space.index_map();
  std::ranges::fill(u.values(), 1000.0); // ghosts are wrong until a pass refreshes them
  for_each_owned_value(cells, space, grid, [&](std::size_t here, std::size_t global) {
    u.values()[here] = start_value(global);
  });

  for (int step = 0; step < steps; ++step) {
    change.zero();
    const auto result = core::run_pass(
        context, space.template batches<4>(),
        [](const auto& /*batch*/, const auto& in, auto& out) {
          const auto& [v] = in;
          for (std::size_t i = 0; i < v.size(); ++i) {
            for (std::size_t j = 0; j < v.size(); ++j) { out[i] += entry(i, j, v.size()) * v[j]; }
          }
          return core::EvaluationError::none;
        },
        std::tuple{core::gather_from(u, map)},
        core::scatter_into<core::Combine::add>(change, map));
    expect(static_cast<bool>(result));
    u += change;
  }

  std::vector<double> all(grid.size() * components);
  for_each_owned_value(cells, space, grid, [&](std::size_t here, std::size_t global) {
    all.at(global) = std::as_const(u).values()[here];
  });
  context.communication().sum(all);
  return all;
}

// The same on one rank, without a function space.
template <int D, int Order>
std::vector<double> expected(const mesh::CartesianBox<D>& box) {
  const NodeGrid<D> grid(box.cells, Order);
  const std::size_t nodes = grid.nodes_per_cell();
  const std::size_t size = nodes * components;
  std::vector<double> u(grid.size() * components);
  for (std::size_t i = 0; i < u.size(); ++i) { u[i] = start_value(i); }
  for (int step = 0; step < steps; ++step) {
    std::vector<double> next = u;
    for (const auto& cell : all_positions<D>(box.cells)) {
      const auto global = [&](std::size_t i) {
        return (grid.point(cell, static_cast<int>(i % nodes)) * components) + (i / nodes);
      };
      for (std::size_t i = 0; i < size; ++i) {
        for (std::size_t j = 0; j < size; ++j) { next[global(i)] += entry(i, j, size) * u[global(j)]; }
      }
    }
    u = next;
  }
  return u;
}

template <int D, int Order>
void check_passes(const mesh::CartesianBox<D>& box) {
  const std::vector<double> want = expected<D, Order>(box);
  const std::vector<double> got = run_with_every_sharing(
      [&](const core::LayoutOptions& options, auto communication) {
        return run_passes<D, Order>(box, options, std::move(communication));
      },
      describe(box));
  expect(that % got.size() == want.size()) << fatal;
  constexpr double tolerance = 1e-13;
  for (std::size_t i = 0; i < want.size(); ++i) {
    expect(approx(got[i], want[i], tolerance)) << describe(box) << "value" << i;
  }
}

// Nodes that no other cell uses.
struct Inside {
  static constexpr int end_nodes = 0;
  static constexpr int inner_nodes = 1;
};

// Adds up the values at the corners of each cell. The batches come from the space of the result.
std::vector<double> add_corners(const mesh::CartesianBox<2>& box,
                                const core::LayoutOptions& options, auto communication) {
  const core::Context context(core::backend::Serial(), std::move(communication));
  const mesh::CartesianMesh<2> cells(context.communication(), box);
  const mesh::FunctionSpace<2, mesh::ContinuousNodes<1>> corners(cells);
  const mesh::FunctionSpace<2, Inside> per_cell(cells);
  core::MemoryRegistry registry(context);
  const linalg::Layout on_corners(registry.create_layout(corners.shape(), options),
                                  corners.ghost_neighbors());
  const linalg::Layout on_cells(registry.create_layout(per_cell.shape(), options),
                                per_cell.ghost_neighbors());
  auto u = on_corners.template create_vector<double>(core::Lifetime::persistent);
  auto sums = on_cells.template create_vector<double>(core::Lifetime::scratch);
  registry.allocate();
  std::ranges::fill(u.values(), 1000.0);
  for_each_owned_value(cells, corners, NodeGrid<2>(box.cells, 1),
                       [&](std::size_t here, std::size_t global) {
                         u.values()[here] = static_cast<double>(global);
                       });
  expect(static_cast<bool>(core::run_pass(
      context, per_cell.batches<2>(),
      [](const auto& /*batch*/, const auto& in, auto& out) {
        const auto& [v] = in;
        out[0] = v[0] + v[1] + v[2] + v[3];
        return core::EvaluationError::none;
      },
      std::tuple{core::gather_from(u, corners.index_map())},
      core::scatter_into<core::Combine::add>(sums, per_cell.index_map()))));
  std::vector<double> all(static_cast<std::size_t>(box.cells[0] * box.cells[1]));
  for_each_owned_value(cells, per_cell, NodeGrid<2>(box.cells, 1, 0),
                       [&](std::size_t here, std::size_t global) {
                         all.at(global) = std::as_const(sums).values()[here];
                       });
  context.communication().sum(all);
  return all;
}

const suite<"function space with MPI"> function_space_mpi_suite = [] {
  tag("fn:ansatz::mesh::FunctionSpace::batches") /
      "a pass reads ghosts of another space than that of its cells"_test = [] {
    const mesh::CartesianBox<2> box{.cells = {9, 8}};
    const std::vector<double> got = run_with_every_sharing(
        [&](const core::LayoutOptions& options, auto communication) {
          return add_corners(box, options, std::move(communication));
        },
        "corners");
    expect(that % got.size() == std::size_t{72}) << fatal;
    for (const std::size_t cell : std::views::iota(std::size_t{0}, got.size())) {
      const std::size_t right = cell % 9 == 8 ? cell - 8 : cell + 1;
      const std::size_t up = (cell + 9) % 72;
      const std::size_t both = (right + 9) % 72;
      expect(that % got[cell] == static_cast<double>(cell + right + up + both)) << "cell" << cell;
    }
  };

  tag("fn:ansatz::mesh::FunctionSpace") / tag("fn:ansatz::mesh::FunctionSpace::ghost_neighbors") /
      tag("slow") / "a pass agrees with loops over a regular grid, however ranks share"_test =
      []<class Order>() {
        const int size = Mpi().size();
        // Uneven splits, neighbors on both sides, and ranks without cells.
        const std::vector<mesh::CartesianBox<1>> lines{
            {.cells = {1}}, {.cells = {2}}, {.cells = {3}}, {.cells = {7}}};
        const std::vector<mesh::CartesianBox<2>> squares{{.cells = {5, 3}},
                                                         {.cells = {2, 2}},
                                                         {.cells = {1, 3}, .ranks = {1, size}},
                                                         {.cells = {3, 1}, .ranks = {size, 1}}};
        const std::vector<mesh::CartesianBox<3>> cubes{{.cells = {3, 2, 2}},
                                                       {.cells = {1, 2, 1}},
                                                       {.cells = {1, 1, 3}, .ranks = {1, 1, size}}};
        for (const auto& box : lines) { check_passes<1, Order::value>(box); }
        for (const auto& box : squares) { check_passes<2, Order::value>(box); }
        for (const auto& box : cubes) { check_passes<3, Order::value>(box); }
      } | orders;
};
}  // namespace
