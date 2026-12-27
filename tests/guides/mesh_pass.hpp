// Code shown in website/src/content/docs/guides/mesh.mdx, between the markers //! [tag]. The tests
// on one rank and on several ranks run it.
#pragma once

//! [types]
#include <ansatz/core/context.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>

namespace core = ansatz::core;
namespace mesh = ansatz::mesh;

using Mesh = mesh::CartesianMesh<2>;
//! [types]

//! [space]
// Quadratic functions in each cell, with one component.
using Space = mesh::FunctionSpace<2, mesh::ContinuousNodes<2>>;
//! [space]

//! [pass]
#include <ansatz/core/run_pass.hpp>
#include <ansatz/core/vector.hpp>

#include <tuple>

// Adds the difference to the mean of the cell, for each node of each cell.
template <core::DistributedVector V>
core::Result<void, core::EvaluationError> add_differences(const Space& space, const V& u,
                                                          V& differences) {
  return core::run_pass(
      u.layout().context(), space.batches<4>(),
      [](const auto& /*batch*/, const auto& in, auto& out) {
        const auto& [nodes] = in; // 9 values, each a Simd with one lane for each of 4 cells
        auto mean = nodes[0];
        for (std::size_t i = 1; i < nodes.size(); ++i) mean += nodes[i];
        mean *= 1.0 / 9;
        for (std::size_t i = 0; i < nodes.size(); ++i) out[i] = nodes[i] - mean;
        return core::EvaluationError::none;
      },
      std::tuple{core::gather_from(u, space.index_map())},
      core::scatter_into<core::Combine::add>(differences, space.index_map()));
}
//! [pass]

//! [initial]
#include <array>

// Sets a field to the values of a function of x and y at the nodes.
template <class V, class Function>
void set_values(const Mesh& cells, const Space& space, V& u, const Function& function) {
  // Quadratic functions have nodes at both ends of a cell and in the middle.
  const auto coordinates = space.node_coordinates(cells, std::array{0.0, 0.5, 1.0});
  const auto values = u.owned_values();
  for (std::size_t node = 0; node < values.size(); ++node) {
    const auto [x, y] = coordinates(static_cast<core::LocalIndex>(node));
    values[node] = function(x, y);
  }
}
//! [initial]
