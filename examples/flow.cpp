// A vortex of Taylor and Green that a wind carries through a periodic box: a smooth flow of an
// ideal gas in 3D, with friction and heat conduction, on any number of processes.
// `flow --help` lists the settings.

#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/ode/time_stepper.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/compressible_flow.hpp>
#include <ansatz/phys/flow_error_weights.hpp>
#include <ansatz/phys/pure_fluid.hpp>
#include <ansatz/phys/valid_states.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>
#ifdef FLOW_WITH_MPI
#include <ansatz/core/mpi.hpp>
#endif

#include "settings.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <numbers>
#include <print>
#include <span>
#include <stdexcept>
#include <string>

namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace nonlin = ansatz::nonlin;
namespace ode = ansatz::ode;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;

using Point = std::array<double, 3>;
using State = std::array<double, 5>; // density, momentum and total energy, all per volume

//! [gas]
using Gas = eos::EquationOfState<eos::ConstantHeatCapacity<1>>; // of one species
using Fluid = phys::PureFluid<eos::ConstantHeatCapacity<1>, eos::NoResidual<1>>;

// Data of an ideal gas with constant heat capacities, in SI units.
eos::ConstantHeatCapacitySpecies find_gas(const std::string& name) {
  // Molecules of two atoms, as in air, store more heat than single atoms.
  const double heat_capacity = (name == "air" ? 3.5 : 2.5) * eos::gas_constant;
  const double molar_mass = name == "air" ? 0.028965 : name == "argon" ? 0.039948 : 0.0040026;
  return {.molar_mass = molar_mass,
          .heat_capacity = heat_capacity,
          .reference_temperature = 298.15,
          .reference_enthalpy = heat_capacity * 298.15}; // so the energy is 0 at 0 K
}
//! [gas]

struct Vortex {
  Gas gas;
  double temperature = 300;                  // [K]
  double pressure = 1e5;                     // [Pa], the mean
  double speed = 100;                        // [m/s], the largest without the wind
  std::array<double, 3> wind = {50, 30, 20}; // [m/s]
  double wave_number = 2 * std::numbers::pi; // one vortex in the box, which is 1 m wide

  double mean_density() const {
    return pressure * gas.molar_masses()[0] / (eos::gas_constant * temperature);
  }
  auto mean_properties() const {
    const linalg::SmallVector<double, 1> moles{mean_density() / gas.molar_masses()[0]};
    return gas.evaluate(eos::prop::heat_capacity_p + eos::prop::sound_speed, moles, temperature);
  }

  State operator()(const Point& position) const {
    const auto [x, y, z] = position;
    const double k = wave_number;
    const double M = gas.molar_masses()[0];
    const double p = pressure + mean_density() * speed * speed / 16 *
                                    (std::cos(2 * k * x) + std::cos(2 * k * y)) *
                                    (std::cos(2 * k * z) + 2);
    const double density = mean_density() * p / pressure;
    const double u = wind[0] + speed * std::sin(k * x) * std::cos(k * y) * std::cos(k * z);
    const double v = wind[1] - speed * std::cos(k * x) * std::sin(k * y) * std::cos(k * z);
    const double w = wind[2];
    const double internal_energy =
        gas.evaluate(eos::prop::internal_energy, linalg::SmallVector<double, 1>{density / M},
                     temperature)
            .internal_energy();
    return {density, density * u, density * v, density * w,
            internal_energy + density * (u * u + v * v + w * w) / 2};
  }

  // So much friction that the vortex stays smooth: its Reynolds number is 50.
  phys::CompressibleFlowParameters friction() const {
    const double viscosity = mean_density() * speed / (wave_number * 50);
    const double heat_capacity = mean_properties().heat_capacity_p() / mean_density(); // of a mass
    return {.viscosity = viscosity, .conductivity = viscosity * heat_capacity / 0.7};
  }

  // At least the speed of sound and of the gas together [m/s].
  double fastest_wave() const { return mean_properties().sound_speed() + 2 * speed; }
};

//! [preconditioner]
// The volumes that belong to the nodes differ a lot: at a corner of a cell, inside, and more so for
// high degrees. GMRES needs far fewer iterations if each entry is divided by its volume first.
template <class Residual> struct DivideByMass {
  using Vector = Residual::vector_type;
  Residual& residual;

  ode::EvaluationResult apply(const Vector& r, Vector& z) { return residual.divide_by_mass(r, z); }
};
//! [preconditioner]

// Runs a simulation with polynomials of the degree `Order`. Returns the exit code of the program.
template <int Order, class C>
int run(const Settings& settings, const core::Context<core::backend::Serial, C>& context) {
  const bool prints = context.communication().rank() == 0;

  //! [physics]
  using Basis = sbp::PolynomialOperator<sbp::Lobatto, Order + 1>; // quadrature points at the nodes
  using Space = mesh::FunctionSpace<3, mesh::ContinuousNodes<Order>, 5>; // 5 unknowns at each node
  using Physics = phys::CompressibleFlow<Basis, 3, Fluid>;

  const Vortex vortex{.gas = Gas(eos::ConstantHeatCapacity(std::array{find_gas(settings.gas)}))};
  const Fluid fluid(vortex.gas, {.lower = 100, .upper = 1000}); // temperatures that may occur [K]

  const core::GlobalIndex side = settings.cells;
  const mesh::CartesianMesh<3> cells(context.communication(), {.cells = {side, side, side}});
  const Space space(cells);
  const Physics physics(fluid, vortex.friction(), cells.cell_size());
  //! [physics]

  //! [memory]
  core::MemoryRegistry registry(context);
  const linalg::Layout layout(
      registry.create_layout(space.shape(), {.sharing = settings.sharing}),
      space.ghost_neighbors());
  auto u = layout.template create_vector<double>(core::Lifetime::persistent);
  auto mass = layout.template create_vector<double>(core::Lifetime::persistent);
  phys::CellResidual residual(physics, space, layout);
  registry.connect(residual, "residual"); // the name is for the report
  //! [memory]

  //! [stepper]
  // The time in which the fastest wave gets from a node to the next one, on average.
  const double node_time = cells.cell_size()[0] / Order / vortex.fastest_wave();
  ode::TimeStepper stepper({.end_time = settings.end_time,
                            .time_step = settings.courant * node_time,
                            .method = settings.method,
                            .slab_nodes = settings.nodes},
                           layout);
  stepper.add_step_postprocessor(phys::RequireValidStates(fluid));
  //! [stepper]

  //! [solvers]
  linalg::Gmres gmres({.start_from_zero = true, .flexible = false}, stepper.slab_layout());
  // Relative to the errors that FlowErrorWeights accepts. The default of 6e-6 is for equations
  // without such weights, and would ask for a state that is far more accurate than --tolerance.
  nonlin::NewtonSolver newton({.residual_tolerance = 0.1}, stepper.slab_layout());
  DivideByMass preconditioner{residual};
  if (settings.method == ode::Method::ssprk3) {
    stepper.template add_explicit_residual<ode::Overwrite>(std::ref(residual));
  } else {
    stepper.template add_implicit_residual<ode::Overwrite>(std::ref(residual))
        .template add_jvp<ode::Overwrite>(residual.jvp())
        .add_error_weights(phys::FlowErrorWeights(fluid, settings.tolerance))
        .add_preconditioner(preconditioner)
        .add_nonlinear_solver(newton);
    newton.add_linear_solver(gmres);
    registry.connect(gmres, "GMRES");
    registry.connect(newton, "Newton's method");
  }
  registry.connect(stepper, "time stepper");
  const core::MemoryReport memory = registry.allocate();
  //! [solvers]

  //! [mass]
  // The entries of the diagonal mass matrix: how much volume belongs to each node.
  std::ranges::fill(u.values(), 1.0);
  if (auto result = residual.divide_by_mass(u, mass); !result) core::fatal("no mass matrix");
  for (double& m : mass.owned_values()) m = 1 / m;

  // Mass, momentum and energy in the box, which stay constant, and the kinetic energy.
  const auto find_totals = [&](const auto& state) {
    std::array<double, 6> totals{};
    const auto values = state.owned_values();
    for (std::size_t i = 0; i < values.size(); i += 5) {
      const double volume = mass.owned_values()[i];
      for (std::size_t c = 0; c < 5; ++c) totals[c] += volume * values[i + c];
      for (std::size_t c = 1; c < 4; ++c) {
        totals[5] += volume * values[i + c] * values[i + c] / (2 * values[i]);
      }
    }
    context.communication().sum(totals);
    return totals;
  };
  //! [mass]

  //! [start]
  const auto coordinates = space.node_coordinates(cells, Basis::nodes());
  for (core::LocalIndex node = 0; node < space.shape().owned; ++node) {
    std::ranges::copy(vortex(coordinates(node)),
                      u.owned_values().begin() + std::ptrdiff_t{node} * 5);
  }
  const auto start = find_totals(u);
  //! [start]

  if (prints) {
    const std::array ways{"messages", "shared_copy", "in_place"}; // as in core::Sharing
    std::println("{} with polynomials of degree {}, {} cells, ranks: {}, sharing: {}, gas: {}",
                 to_string(settings.method), Order, side * side * side,
                 context.communication().size(),
                 ways[static_cast<std::size_t>(layout.options().sharing)], settings.gas);
    std::println("\nMemory of rank 0: {}\n", to_string(memory));
  }

  //! [output]
  // This runs only after steps that were accepted. All ranks compute the sums, and one prints.
  stepper.add_postprocessor(
      [&](double t, const auto& state) -> core::Result<void, core::EvaluationError> {
        const double kinetic_energy = find_totals(state)[5];
        if (prints) std::println("t = {:.4e} s, kinetic energy {:.6e} J", t, kinetic_energy);
        return core::ok();
      },
      core::AnyOf(core::EverySteps(10), core::AtTimes{settings.end_time}));
  //! [output]

  //! [solve]
  if (auto result = stepper.solve(u); !result) {
    if (prints) std::println(stderr, "the run stopped: {}", result.error().message);
    return 1;
  }
  //! [solve]

  const auto end = find_totals(u);
  if (!prints) return 0;
  const ode::StepStatistics& statistics = stepper.statistics();
  std::println("\nsteps: {}, repeated after a failure: {}", statistics.step,
               statistics.rejected_steps);
  if (settings.method == ode::Method::ssprk3) {
    std::println("residuals: {}", statistics.explicit_residual_evaluations);
  } else {
    std::println("residuals: {}", statistics.implicit_residual_evaluations);
    std::println("Newton iterations: {}", statistics.nonlinear_iterations);
    std::println("GMRES iterations: {}", statistics.linear_iterations);
  }

  const std::array names{"mass",       "x-momentum", "y-momentum",
                         "z-momentum", "energy",     "kinetic energy"};
  std::println("\n{:16}{:>16}{:>18}", "", "total [SI units]", "relative change");
  for (std::size_t c = 0; c < names.size(); ++c) {
    std::println("{:16}{:16.6e}{:18.1e}", names[c], start[c], (end[c] - start[c]) / start[c]);
  }
  return 0;
}

int main(int argc, const char** argv) {
  //! [context]
#ifdef FLOW_WITH_MPI // set in CMakeLists.txt
  const core::Context context{core::backend::Serial(), core::comm::Mpi()};
#else
  const core::Context context;
#endif
  //! [context]
  const std::span arguments(argv + 1, static_cast<std::size_t>(std::max(argc - 1, 0)));
  const bool prints = context.communication().rank() == 0;
  if (!arguments.empty() && std::string(arguments[0]) == "--help") {
    if (prints) std::print("{}", usage);
    return 0;
  }
  Settings settings;
  try {
    settings = read_settings(arguments);
  } catch (const std::invalid_argument& error) { // the same on all ranks
    if (prints) std::println(stderr, "{}", error.what());
    return 2;
  }
  // The degree is part of the types, so that the compiler can unroll the loops over the nodes.
  switch (settings.degree) {
  case 1: return run<1>(settings, context);
  case 2: return run<2>(settings, context);
  case 3: return run<3>(settings, context);
  default: return run<4>(settings, context);
  }
}
