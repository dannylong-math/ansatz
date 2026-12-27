// Residuals on meshes that are split between ranks.
#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>
#include <ansatz/phys/advection_diffusion.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include "../mesh/cartesian_checks.hpp"
#include "../mesh/function_space_checks.hpp"
#include "../mesh/ranks_checks.hpp"
#include "../pretended_nodes.hpp"
#include "../tested_backend.hpp"
#include "continuous_viscosity.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace ode = ansatz::ode;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;
using continuous_viscosity::LinearSpace;
using continuous_viscosity::QuadraticSpace;

// Values of all ranks, in the order of the nodes on a regular grid.
struct Results {
  std::vector<double> rate;   // the residual at the first state
  std::vector<double> state;  // after some steps with SSPRK3
  std::size_t messages = 0;   // that the communication counted during the residual
};

template <class Space, core::Backend B = TestedBackend, int D, core::Communication C>
Results solve(const mesh::CartesianBox<D>& box, int order, const core::LayoutOptions& options,
              C communication, const auto& create_method, const auto& first_state, int steps = 0) {
  const core::Context<B, C> context(B(), std::move(communication));
  const mesh::CartesianMesh<D> cells(context.communication(), box);
  const Space space(cells);
  core::MemoryRegistry registry(context);
  const linalg::Layout layout(registry.create_layout(space.shape(), options),
                              space.ghost_neighbors());
  auto u = layout.template create_vector<double>(core::Lifetime::persistent);
  auto u_dot = layout.template create_vector<double>(core::Lifetime::scratch);
  phys::CellResidual residual(create_method(cells), space, layout);
  registry.connect(residual);
  constexpr double time_step = 1e-4;
  ode::TimeStepper stepper({.end_time = steps * time_step, .time_step = time_step}, layout);
  stepper.template add_explicit_residual<ode::Overwrite>(std::ref(residual));
  registry.connect(stepper);
  registry.allocate();

  const NodeGrid<D> grid(box.cells, order);
  std::ranges::fill(u.values(), 1000.0);  // ghosts are wrong until a pass refreshes them
  for_each_owned_value(cells, space, grid, [&](std::size_t here, std::size_t global) {
    u.values()[here] = first_state(global);
  });
  const auto collect = [&](const auto& v) {
    std::vector<double> all(grid.size());
    for_each_owned_value(cells, space, grid, [&](std::size_t here, std::size_t global) {
      all.at(global) = v.values()[here];
    });
    context.communication().sum(all);
    return all;
  };
  const auto count_messages = [&] {
    if constexpr (std::same_as<C, PretendedNodes>) { return *context.communication().messages; }
    return std::size_t{0};
  };

  Results results;
  const std::size_t before = count_messages();
  expect(static_cast<bool>(residual(0.0, u, u_dot)));
  results.messages = count_messages() - before;
  results.rate = collect(u_dot);
  if (steps > 0) {
    expect(static_cast<bool>(stepper.solve(u)));
    results.state = collect(u);
  }
  return results;
}

template <int Dimension, int Order>
struct Case {
  static constexpr int dimension = Dimension;
  static constexpr int order = Order;
};

// Sizes of boxes. The last ones leave some ranks without cells, or have a neighbor on both sides.
using Sizes = std::array<core::GlobalIndex, 3>;
#ifdef ON_ALPAKA  // each loop takes longer there on a busy machine, and the kernels are the same
using Cases = std::tuple<Case<2, 2>>;
constexpr std::array<Sizes, 1> boxes{Sizes{7, 5, 3}};
constexpr std::array<core::GlobalIndex, 1> lines{7};
#else
using Cases = std::tuple<Case<1, 1>, Case<1, 4>, Case<2, 2>, Case<3, 1>, Case<3, 2>>;
constexpr std::array boxes{Sizes{7, 5, 3}, Sizes{2, 2, 2}, Sizes{1, 2, 1}};
constexpr std::array<core::GlobalIndex, 5> lines{1, 2, 3, 7, 11};
#endif

// The residual, followed by the state after two steps.
template <class Case, core::Backend B = TestedBackend, core::Communication C>
std::vector<double> advection_diffusion(const mesh::CartesianBox<Case::dimension>& box,
                                        const core::LayoutOptions& options, C communication) {
  constexpr int D = Case::dimension;
  using Method = phys::AdvectionDiffusion<sbp::PolynomialOperator<sbp::Lobatto, Case::order + 1>, D>;
  using Space = mesh::FunctionSpace<D, mesh::ContinuousNodes<Case::order>>;
  phys::AdvectionDiffusionParameters<D> parameters{.velocity = {}, .diffusivity = 0.02};
  for (std::size_t d = 0; d < parameters.velocity.size(); ++d) {
    parameters.velocity[d] = 1.0 - (0.7 * static_cast<double>(d));
  }
  Results results = solve<Space, B>(
      box, Case::order, options, std::move(communication),
      [&](const auto& cells) { return Method(parameters, cells.cell_size()); },
      [](std::size_t i) { return std::sin(1.7 * static_cast<double>(i)); }, 2);
  results.rate.append_range(results.state);
  return results.rate;
}

std::vector<double> viscosity_state(std::size_t cells) {
  std::vector<double> u(2 * cells);
  for (std::size_t i = 0; i < u.size(); ++i) { u[i] = std::sin(1.7 * static_cast<double>(i)) - 0.3; }
  return u;
}

template <core::Communication C>
Results viscous_residual(core::GlobalIndex cells, const core::LayoutOptions& options,
                         C communication) {
  const std::vector<double> u = viscosity_state(static_cast<std::size_t>(cells));
  return solve<QuadraticSpace>(
      mesh::CartesianBox<1>{.cells = {cells}}, 2, options, std::move(communication),
      [](const mesh::CartesianMesh<1>& line) {
        return continuous_viscosity::Method(line.cell_size(), LinearSpace(line));
      },
      [&](std::size_t i) { return u.at(i); });
}

const suite<"cell residual on several ranks"> cell_residual_mpi_suite = [] {
  tag("fn:ansatz::phys::CellResidual") / tag("fn:ansatz::phys::AdvectionDiffusion") /
      "advection and diffusion agree with one rank"_test = []<class Case>() {
        constexpr int D = Case::dimension;
        for (const Sizes& sizes : boxes) {
          mesh::CartesianBox<D> box{};
          std::copy_n(sizes.begin(), D, box.cells.begin());
          const std::vector<double> want =
              advection_diffusion<Case>(box, {}, core::comm::Single());
          const std::vector<double> got = run_with_every_sharing(
              [&](const core::LayoutOptions& options, auto communication) {
                return advection_diffusion<Case>(box, options, std::move(communication));
              },
              describe(box));
          // Also with other loops than those of the serial backend.
          using Serial = core::backend::Serial;
          expect(got == advection_diffusion<Case, Serial>(box, {}, core::comm::Mpi()))
              << describe(box);
          expect(that % got.size() == want.size()) << fatal;
          double largest = 1;
          for (const double value : want) { largest = std::max(largest, std::abs(value)); }
          expect(largest < 1e5) << "the steps are too long";
          const double tolerance = 1e-13 * largest;
          for (std::size_t i = 0; i < want.size(); ++i) {
            expect(approx(got[i], want[i], tolerance)) << describe(box) << "value" << i;
          }
        }
      } | Cases{};

  tag("fn:ansatz::phys::CellResidual") / tag("fn:ansatz::phys::auxiliary_field") /
      "auxiliary fields on another space have ghosts as well"_test = [] {
        for (const core::GlobalIndex cells : lines) {
          const std::vector<double> got = run_with_every_sharing(
              [&](const core::LayoutOptions& options, auto communication) {
                return viscous_residual(cells, options, std::move(communication)).rate;
              },
              "viscosity");
          const std::vector<double> want =
              continuous_viscosity::expected(viscosity_state(static_cast<std::size_t>(cells)),
                                             1.0 / static_cast<double>(cells));
          expect(that % got.size() == want.size()) << fatal;
          constexpr double tolerance = 1e-12;
          for (std::size_t i = 0; i < want.size(); ++i) {
            expect(approx(got[i], want[i], tolerance)) << cells << "cells, node" << i;
          }
        }
      };

  tag("fn:ansatz::phys::CellResidual") / tag("fn:ansatz::core::Sharing") /
      "auxiliary fields share memory as the state does"_test = [](core::Sharing sharing) {
        // Ranks of one node that share all fields have nothing to send.
        const Results results = viscous_residual(11, {.sharing = sharing}, PretendedNodes(1));
        expect(that % results.messages == std::size_t{0});
      } | std::vector{core::Sharing::shared_copy, core::Sharing::in_place};
};
}  // namespace
