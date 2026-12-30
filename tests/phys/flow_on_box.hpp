// A flow on a periodic box, with fields given as functions of the position.
#pragma once

#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include <array>
#include <cstddef>

namespace flow_on_box {

namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;

template <int D>
using Point = std::array<double, std::size_t{D}>;

// Density, momentum and total energy.
template <int D>
using State = std::array<double, std::size_t{D + 2}>;

template <int D>
mesh::CartesianMesh<D> box(core::GlobalIndex cells_per_side) {
  mesh::CartesianBox<D> sides{};
  sides.cells.fill(cells_per_side);
  return mesh::CartesianMesh<D>(core::comm::Single(), sides);
}

// The state, its time derivative, and the residual between them. The mesh has to outlive it.
template <class Physics, int D, int Order>
class Flow {
public:
  using T = Physics::value_type;
  static constexpr std::size_t components = D + 2;

  Flow(const mesh::CartesianMesh<D>& cells, const Physics& physics)
      : cells_(&cells), space_(cells), residual_(physics, space_, layout_) {
    registry_.connect(residual_);
    registry_.allocate();
  }

  void set(const auto& state) {
    for_each_node([&](std::size_t node, const Point<D>& x) {
      const State<D> values = state(x);
      for (std::size_t c = 0; c < components; ++c) {
        u_.values()[node * components + c] = static_cast<T>(values[c]);
      }
    });
  }

  // Calls residual(t, u, u_dot).
  auto compute(double t) { return residual_(t, u_, u_dot_); }

  // Calls function(node, position), more than once for nodes that several cells share.
  void for_each_node(const auto& function) const {
    for (core::LocalIndex cell = 0; cell < cells_->owned_cells().end; ++cell) {
      for (int i = 0; i < cell_nodes; ++i) {
        Point<D> x = cells_->lower_corner(cell);
        auto rest = static_cast<std::size_t>(i);
        for (std::size_t d = 0; d < x.size(); ++d) {
          x[d] += Line::nodes()[rest % (Order + 1)] * cells_->cell_size()[d];
          rest /= Order + 1;
        }
        function(static_cast<std::size_t>(space_.index_map()(cell, i)) / components, x);
      }
    }
  }

  [[nodiscard]] double value(std::size_t node, std::size_t c) const {
    return u_.values()[node * components + c];
  }
  [[nodiscard]] double derivative(std::size_t node, std::size_t c) const {
    return u_dot_.values()[node * components + c];
  }

private:
  using Space = mesh::FunctionSpace<D, mesh::ContinuousNodes<Order>, D + 2>;
  using Line = sbp::PolynomialOperator<sbp::Lobatto, Order + 1>;
  static constexpr int cell_nodes = Space::IndexMap::size / (D + 2);

  const mesh::CartesianMesh<D>* cells_;
  Space space_;
  core::Context<> context_;
  core::MemoryRegistry<> registry_{context_};
  linalg::Layout<> layout_{registry_.create_layout(space_.shape())};
  linalg::Vector<T> u_ = layout_.template create_vector<T>(core::Lifetime::persistent);
  linalg::Vector<T> u_dot_ = layout_.template create_vector<T>(core::Lifetime::scratch);
  phys::CellResidual<Physics, Space> residual_;
};

}  // namespace flow_on_box
