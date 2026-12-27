#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/phys/advection_diffusion.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <ranges>
#include <span>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;

using Linear = sbp::PolynomialOperator<sbp::Lobatto, 2>;

// Neighboring cells share the nodes at their ends.
template <class Basis>
constexpr bool fits = phys::detail::has_nodes_at_both_ends<Basis>;
static_assert(fits<Linear>);
static_assert(fits<ansatz::tensor::LagrangeBasis<sbp::Lobatto, 3, sbp::Gauss, 4>>);
static_assert(not fits<sbp::PolynomialOperator<sbp::Gauss, 3>>);

template <int D, std::floating_point T>
struct Case {
  static constexpr int dimension = D;
  using Number = T;
};

const suite<"advection-diffusion"> advection_diffusion_suite = [] {
  // With linear functions and the points at the nodes, the method is the one of central
  // differences: -a (u[i+1] - u[i-1]) / 2h + k (u[i+1] - 2 u[i] + u[i-1]) / h^2 in each direction.
  tag("fn:ansatz::phys::AdvectionDiffusion") /
      "equals central differences for order 1"_test = []<class C>() {
        constexpr int D = C::dimension;
        using T = C::Number;
        constexpr std::array<core::GlobalIndex, 3> all_cells{5, 3, 4};
        constexpr std::array all_upper{2.5, 0.6, 1.0};
        constexpr std::array all_velocities{0.7, -1.3, 0.4};
        mesh::CartesianBox<D> box{};
        std::array<double, std::size_t{D}> velocity{};
        std::copy_n(all_cells.begin(), D, box.cells.begin());
        std::copy_n(all_upper.begin(), D, box.upper.begin());
        std::copy_n(all_velocities.begin(), D, velocity.begin());
        constexpr double diffusivity = 0.3;

        const core::Context context;
        const mesh::CartesianMesh<D> cells(context.communication(), box);
        const mesh::FunctionSpace<D, mesh::ContinuousNodes<1>> space(cells);
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout(space.shape()));
        linalg::Vector u = layout.template create_vector<T>(core::Lifetime::persistent);
        linalg::Vector u_dot = layout.template create_vector<T>(core::Lifetime::scratch);
        const phys::AdvectionDiffusion<Linear, D, T> physics(
            {.velocity = velocity, .diffusivity = diffusivity}, cells.cell_size());
        phys::CellResidual residual(physics, space, layout);
        registry.connect(residual);
        registry.allocate();

        // Each cell has the number of the node at its lower corner.
        const auto value = [](core::LocalIndex i) { return std::sin(1.0 + 2.7 * i); };
        for (core::LocalIndex i = 0; i < cells.owned_cells().end; ++i) {
          u.values()[static_cast<std::size_t>(i)] = static_cast<T>(value(i));
        }
        expect(static_cast<bool>(residual(0.0, u, u_dot)));
        const double tolerance = std::same_as<T, float> ? 1e-4 : 1e-12;
        for (core::LocalIndex i = 0; i < cells.owned_cells().end; ++i) {
          double want = 0;
          for (std::size_t d = 0; d < velocity.size(); ++d) {
            const double h = all_upper[d] / static_cast<double>(all_cells[d]);
            std::array<int, std::size_t{D}> offset{};
            offset[d] = 1;
            const double next = value(cells.neighbor(i, offset));
            offset[d] = -1;
            const double before = value(cells.neighbor(i, offset));
            want -= velocity[d] * (next - before) / (2 * h);
            want += diffusivity * (next - 2 * value(i) + before) / (h * h);
          }
          const double got = u_dot.values()[static_cast<std::size_t>(i)];
          expect(approx(got, want, tolerance)) << "node" << i;
        }
      } | std::tuple<Case<1, double>, Case<2, double>, Case<3, double>, Case<3, float>>{};

  tag("fn:ansatz::phys::AdvectionDiffusion") / tag("fn:ansatz::phys::CellResidual") /
      "after a refinement, equals a residual created for the finer mesh"_test = [] {
        const auto line = [](core::GlobalIndex cells) {
          return mesh::CartesianMesh<1>(core::comm::Single(), {.cells = {cells}});
        };
        const auto physics = [](const mesh::CartesianMesh<1>& cells) {
          return phys::AdvectionDiffusion<Linear, 1>({.velocity = {1}, .diffusivity = 0.1},
                                                     cells.cell_size());
        };
        const auto compute = [&](core::GlobalIndex cells_at_start) {
          const core::Context context;
          mesh::CartesianMesh<1> cells = line(cells_at_start);
          mesh::FunctionSpace<1, mesh::ContinuousNodes<1>> space(cells);
          core::MemoryRegistry registry(context);
          const linalg::Layout layout(registry.create_layout(space.shape()));
          linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
          linalg::Vector u_dot = layout.create_vector<double>(core::Lifetime::scratch);
          phys::CellResidual residual(physics(cells), space, layout);
          registry.connect(residual);
          registry.allocate();
          if (cells_at_start != 16) {
            expect(static_cast<bool>(residual(0.0, u, u_dot))); // prepares for the coarse mesh
            cells = line(16);
            space = mesh::FunctionSpace<1, mesh::ContinuousNodes<1>>(cells);
            residual.replace_physics(physics(cells));
            registry.resize(layout, space.shape(),
                            []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {});
          }
          for (std::size_t i = 0; i < 16; ++i) {
            u.values()[i] = std::sin(2 * std::numbers::pi * static_cast<double>(i) / 16);
          }
          expect(static_cast<bool>(residual(0.0, u, u_dot)));
          return std::vector<double>(u_dot.values().begin(), u_dot.values().end());
        };
        // Exactly equal, as both do the same operations.
        expect(that % compute(8) == compute(16));
      };

  // The equation of node i in finite elements with linear functions and exact integrals, on cells
  // of length h: h (u'[i-1] + 4 u'[i] + u'[i+1]) / 6 + a (u[i+1] - u[i-1]) / 2
  // - k (u[i+1] - 2 u[i] + u[i-1]) / h = 0.
  tag("fn:ansatz::phys::AdvectionDiffusion") / tag("fn:ansatz::phys::CellResidual") /
      "the implicit residual has the full mass matrix of its quadrature"_test = []<class Points>() {
        constexpr bool is_exact = std::same_as<Points, sbp::Gauss>;
        constexpr std::size_t size = 7;
        constexpr double h = 2.0 / size;
        const core::Context context;
        const mesh::CartesianMesh<1> cells(context.communication(),
                                           {.cells = {size}, .upper = {2}});
        const mesh::FunctionSpace<1, mesh::ContinuousNodes<1>> space(cells);
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout(space.shape()));
        linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
        linalg::Vector u_dot = layout.create_vector<double>(core::Lifetime::persistent);
        linalg::Vector out = layout.create_vector<double>(core::Lifetime::scratch);
        phys::CellResidual residual(
            phys::AdvectionDiffusion<ansatz::tensor::LagrangeBasis<sbp::Lobatto, 2, Points, 2>, 1>(
                {.velocity = {0.7}, .diffusivity = 0.3}, cells.cell_size()),
            space, layout);
        registry.connect(residual);
        registry.allocate();
        const auto x = [](std::size_t i) {
          return std::sin(1 + 2.7 * static_cast<double>(i % size));
        };
        const auto x_dot = [](std::size_t i) {
          return std::cos(5.1 * static_cast<double>(i % size));
        };
        for (std::size_t i = 0; i < size; ++i) {
          u.values()[i] = x(i);
          u_dot.values()[i] = x_dot(i);
        }
        expect(static_cast<bool>(residual(0.0, u, u_dot, out)));
        for (std::size_t i = 0; i < size; ++i) {
          const std::size_t before = i + size - 1;
          const double mass =
              is_exact ? (x_dot(before) + 4 * x_dot(i) + x_dot(i + 1)) / 6 : x_dot(i);
          const double want = h * mass + 0.7 * (x(i + 1) - x(before)) / 2 -
                              0.3 * (x(i + 1) - 2 * x(i) + x(before)) / h;
          constexpr double tolerance = 1e-14;
          expect(approx(out.values()[i], want, tolerance)) << "node" << i;
        }
      } | std::tuple<sbp::Lobatto, sbp::Gauss>{};

  // An error e in the time derivative of node i changes the residual by m[i] e, where m is the size
  // of the part of the line that belongs to the node: 1 / 6 or 4 / 6 of a cell for each of its
  // cells.
  tag("fn:ansatz::phys::CellResidual::residual_scale") /
      tag("fn:ansatz::phys::AdvectionDiffusion") /
      "the scale of the residual divides by the mass of each node"_test = [] {
        const core::Context context;
        const mesh::CartesianMesh<1> cells(context.communication(), {.cells = {4}, .upper = {2}});
        const mesh::FunctionSpace<1, mesh::ContinuousNodes<2>> space(cells);
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout(space.shape()));
        const linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
        linalg::Vector weights = layout.create_vector<double>(core::Lifetime::persistent);
        linalg::Vector scale = layout.create_vector<double>(core::Lifetime::persistent);
        using Basis = sbp::PolynomialOperator<sbp::Lobatto, 3>;
        phys::CellResidual residual(phys::AdvectionDiffusion<Basis, 1>(
                                        {.velocity = {1}, .diffusivity = 1}, cells.cell_size()),
                                    space, layout);
        static_assert(ansatz::ode::ResidualScale<decltype(residual.residual_scale()),
                                                 linalg::Vector<double>>);
        registry.connect(residual);
        registry.allocate();
        std::ranges::fill(weights.values(), 3.0);
        constexpr double dt = 0.1;
        expect(static_cast<bool>(residual.residual_scale()(dt, u, weights, scale)));
        const auto coordinate = space.node_coordinates(cells, Basis::nodes());
        for (const auto i : std::views::iota(core::LocalIndex{0}, space.shape().owned)) {
          const bool is_end = std::abs(std::remainder(coordinate(i)[0], 0.5)) < 0.1;
          const double mass = 0.5 * (is_end ? 2.0 / 6 : 4.0 / 6);
          constexpr double tolerance = 1e-13;
          const double got = scale.values()[static_cast<std::size_t>(i)];
          expect(approx(got, 3 * dt / mass, tolerance)) << "node" << i;
        }
      };

  tag("fn:ansatz::phys::AdvectionDiffusion") / "rejects parameters that make no sense"_test = [] {
    const auto create = []<class T = double>(double velocity, double diffusivity, T /*number*/ = 0) {
      const phys::AdvectionDiffusion<Linear, 1, T> physics(
          {.velocity = {velocity}, .diffusivity = diffusivity}, {0.1});
    };
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double infinity = std::numeric_limits<double>::infinity();
    expect(nothrow([&] { create(-1, 0); }));
    expect(throws<core::FatalError>([&] { create(1, -0.1); }));
    expect(throws<core::FatalError>([&] { create(1, nan); }));
    expect(throws<core::FatalError>([&] { create(1, infinity); }));
    expect(throws<core::FatalError>([&] { create(nan, 1); }));

    // Finite, but not as a float.
    expect(nothrow([&] { create(1e300, 1e300); }));
    expect(nothrow([&] { create(-1e30, 1e30, 0.0F); }));
    expect(throws<core::FatalError>([&] { create(-1e300, 1, 0.0F); }));
    expect(throws<core::FatalError>([&] { create(1, 1e300, 0.0F); }));
  };
};
}  // namespace
