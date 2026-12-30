// A simulation of advection and diffusion on a periodic box for every time stepping method. The
// physics, the residual and what is added to the stepper are the same for all, only the settings of
// the stepper differ.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>
#include <ansatz/phys/advection_diffusion.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/conjugate_gradient_preconditioner.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include <cstddef>
#include <functional>
#include <utility>

namespace implicit_simulation {
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace nonlin = ansatz::nonlin;
namespace ode = ansatz::ode;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;

// The same settings for backward Euler (0 nodes) and slabs.
inline ode::TimeStepperSettings implicit_steps(int nodes, double end_time, double time_step) {
  return {.end_time = end_time,
          .time_step = time_step,
          .method = nodes == 0 ? ode::Method::backward_euler : ode::Method::radau_slab,
          .slab_nodes = nodes == 0 ? 2 : nodes,
          .relative_tolerance = 1e-6,
          .absolute_tolerance = 1e-6};
}

template <int Order>
using LineBasis = sbp::PolynomialOperator<sbp::Lobatto, std::size_t{Order} + 1>;

// `Method` is the physics, or a class derived from it.
template <int Dimension, int Order, class C = core::comm::Single,
          class Method = phys::AdvectionDiffusion<LineBasis<Order>, Dimension>>
class Simulation {
public:
  using Basis = LineBasis<Order>;
  using Physics = phys::AdvectionDiffusion<Basis, Dimension>;
  using Space = mesh::FunctionSpace<Dimension, mesh::ContinuousNodes<Order>>;
  using Vector = linalg::Vector<double, core::backend::Serial, C>;
  using Diffusion = phys::CellResidual<Physics, Space, core::backend::Serial, C>;
  using Residual = phys::CellResidual<Method, Space, core::backend::Serial, C>;

  Simulation(const mesh::CartesianBox<Dimension>& box,
             const phys::AdvectionDiffusionParameters<Dimension>& parameters,
             const ode::TimeStepperSettings& settings, bool has_preconditioner = true,
             C communication = {}, const core::LayoutOptions& options = {})
      : context(core::backend::Serial(), std::move(communication)),
        cells(context.communication(), box),
        layout(registry.create_layout(space.shape(), options), space.ghost_neighbors()),
        physics(parameters, cells.cell_size()),
        residual(physics, space, layout, settings.slab_nodes),
        stepper(settings, layout) {
    newton.add_linear_solver(gmres);
    stepper.template add_explicit_residual<ode::Overwrite>(std::ref(residual))
        .template add_implicit_residual<ode::Overwrite>(std::ref(residual))
        .add_jvp_setup(residual.jvp_setup())
        .template add_jvp<ode::Overwrite>(residual.jvp())
        .add_nonlinear_solver(newton);
    if (has_preconditioner) { stepper.add_preconditioner(preconditioner); }
    registry.connect(residual);
    registry.connect(diffusion);
    registry.connect(preconditioner);
    registry.connect(gmres);
    registry.connect(newton);
    registry.connect(stepper);
    registry.allocate();
  }

  // Sets the state to a function of the position.
  void set(const auto& function) {
    for_each_node([&](double& value, const auto& x) { value = function(x); });
  }
  // Calls function(value, position) for each node of this rank.
  void for_each_node(const auto& function) {
    const auto coordinates = space.node_coordinates(cells, Basis::nodes());
    for (core::LocalIndex node = 0; node < space.shape().owned; ++node) {
      function(u.owned_values()[static_cast<std::size_t>(node)], coordinates(node));
    }
  }
  void run() {
    boost::ut::expect(static_cast<bool>(stepper.solve(u))) << "the simulation failed";
  }

  core::Context<core::backend::Serial, C> context;
  mesh::CartesianMesh<Dimension> cells;
  Space space{cells};
  core::MemoryRegistry<core::backend::Serial, C> registry{context};
  linalg::Layout<core::backend::Serial, C> layout;
  Method physics;
  Residual residual;
  Diffusion diffusion{physics.without_advection(), space, layout};
  phys::ConjugateGradientPreconditioner<Diffusion> preconditioner{{}, diffusion, layout};
  ode::TimeStepper<Vector> stepper;
  linalg::Gmres<linalg::BlockVector<Vector>> gmres{{.start_from_zero = true},
                                                   stepper.slab_layout()};
  nonlin::NewtonSolver<linalg::BlockVector<Vector>> newton{{}, stepper.slab_layout()};
  Vector u = layout.template create_vector<double>(core::Lifetime::persistent);
};
}  // namespace implicit_simulation
