// A flow on a periodic box, with fields given as functions of the position.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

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
template <class Physics, int D, int Order, class C = core::comm::Single>
class Flow {
public:
  using T = Physics::value_type;
  using Vector = linalg::Vector<T, core::backend::Serial, C>;
  static constexpr std::size_t components = D + 2;

  Flow(const mesh::CartesianMesh<D>& cells, const Physics& physics, C communication = {},
       const core::LayoutOptions& options = {})
      : cells_(&cells), space_(cells),
        context_(core::backend::Serial(), std::move(communication)),
        layout_(registry_.create_layout(space_.shape(), options), space_.ghost_neighbors()),
        residual_(physics, space_, layout_) {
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

  // For a stepper that is created elsewhere, such as an implicit one.
  [[nodiscard]] const auto& context() const { return context_; }
  [[nodiscard]] const auto& space() const { return space_; }
  [[nodiscard]] auto& registry() { return registry_; }
  [[nodiscard]] const auto& layout() const { return layout_; }
  [[nodiscard]] auto& residual() { return residual_; }
  [[nodiscard]] auto& state() { return u_; }

  // Calls residual(t, u, u_dot).
  auto compute(double t) { return residual_(t, u_, u_dot_); }

  // Advances the state with SSPRK3 in steps of the same size.
  void run(double end_time, int steps) {
    ansatz::ode::TimeStepper stepper({.end_time = end_time, .time_step = end_time / steps},
                                     layout_);
    stepper.template add_explicit_residual<ansatz::ode::Overwrite>(std::ref(residual_));
    registry_.connect(stepper);
    const auto result = stepper.solve(u_);
    boost::ut::expect(static_cast<bool>(result)) << "the simulation failed";
    boost::ut::expect(stepper.statistics().step == static_cast<std::size_t>(steps));
  }

  // On one rank, the square root of the integral of the squared error, with two points more than
  // nodes in each direction.
  [[nodiscard]] State<D> error(const auto& exact) const {
    using Rule = ansatz::tensor::LagrangeBasis<sbp::Lobatto, Order + 1, sbp::Gauss, Order + 3>;
    const ansatz::tensor::CellEvaluator<Rule, D, D + 2, double> evaluator(cells_->cell_size());
    State<D> sum{};
    for (core::LocalIndex cell = 0; cell < cells_->owned_cells().end; ++cell) {
      typename decltype(evaluator)::CellValues u{};
      for (std::size_t i = 0; i < u.size(); ++i) {
        const auto place = space_.index_map()(cell, static_cast<int>(i));
        u[i] = u_.values()[static_cast<std::size_t>(place)];
      }
      const auto at_points = evaluator.evaluate(ansatz::tensor::eval::value, u);
      for (std::size_t q = 0; q < evaluator.point_count; ++q) {
        const State<D> want = exact(position(cell, q));
        for (std::size_t c = 0; c < components; ++c) {
          const double difference = at_points.value(q)[c] - want[c];
          sum[c] += evaluator.weight(q) * difference * difference;
        }
      }
    }
    for (double& component : sum) { component = std::sqrt(component); }
    return sum;
  }

  // The sum of each component over the nodes of all ranks, times the diagonal mass matrix. That is
  // its integral.
  [[nodiscard]] State<D> totals() {
    Vector one = layout_.template create_vector<T>(core::Lifetime::persistent);
    Vector inverse_mass = layout_.template create_vector<T>(core::Lifetime::persistent);
    std::ranges::fill(one.values(), T(1));
    boost::ut::expect(static_cast<bool>(residual_.divide_by_mass(one, inverse_mass)));
    State<D> sum{};
    for (std::size_t i = 0; i < u_.owned_values().size(); ++i) {
      sum[i % components] += u_.owned_values()[i] / inverse_mass.owned_values()[i];
    }
    context_.communication().sum(sum);
    return sum;
  }

  // Calls function(node, position) for each node.
  void for_each_node(const auto& function) const {
    const auto coordinates = space_.node_coordinates(*cells_, Line::nodes());
    for (core::LocalIndex node = 0; node < space_.shape().owned; ++node) {
      function(static_cast<std::size_t>(node), coordinates(node));
    }
  }

  [[nodiscard]] std::vector<T> values() const { return {u_.values().begin(), u_.values().end()}; }
  [[nodiscard]] double derivative(std::size_t node, std::size_t c) const {
    return u_dot_.values()[node * components + c];
  }

private:
  using Space = mesh::FunctionSpace<D, mesh::ContinuousNodes<Order>, D + 2>;
  using Line = sbp::PolynomialOperator<sbp::Lobatto, Order + 1>;
  static constexpr int cell_nodes = Space::IndexMap::size / (D + 2);

  // Where a quadrature point of the error is.
  [[nodiscard]] Point<D> position(core::LocalIndex cell, std::size_t point) const {
    constexpr std::size_t N = Order + 3;
    constexpr auto on_line = sbp::Gauss::quadrature<N>().nodes;
    Point<D> x = cells_->lower_corner(cell);
    for (std::size_t d = 0; d < x.size(); ++d) {
      x[d] += on_line[point % N] * cells_->cell_size()[d];
      point /= N;
    }
    return x;
  }

  const mesh::CartesianMesh<D>* cells_;
  Space space_;
  core::Context<core::backend::Serial, C> context_;
  core::MemoryRegistry<core::backend::Serial, C> registry_{context_};
  linalg::Layout<core::backend::Serial, C> layout_;
  Vector u_ = layout_.template create_vector<T>(core::Lifetime::persistent);
  Vector u_dot_ = layout_.template create_vector<T>(core::Lifetime::scratch);
  phys::CellResidual<Physics, Space, core::backend::Serial, C> residual_;
};

}  // namespace flow_on_box
