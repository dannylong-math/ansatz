// The Jacobian of a compressible flow, compared with differences of its residual.
#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/compressible_flow.hpp>
#include <ansatz/phys/pure_fluid.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>

#include "perfect_gas.hpp"
#include "pure_fluids.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace phys = ansatz::phys;
namespace prop = ansatz::eos::prop;
namespace sbp = ansatz::sbp;

// A gas at rest: its thermodynamics, and the size of density and pressure.
struct Perfect {
  static auto fluid() { return test_fluids::PerfectGas(); }
  static constexpr double density = 1.25;
  static constexpr double temperature = 1;
  static double pressure() { return fluid().pressure(density, temperature); }
  static double energy(double rho, double T) { return rho * fluid().heat_capacity * T; }
};
template <class Gas>
struct Real {
  static auto fluid() { return phys::PureFluid(Gas::gas(), pure_fluids::range); }
  static inline const double density = Gas::concentration * Gas::gas().molar_masses()[0];
  static constexpr double temperature = 500;
  static auto at(double rho, double T) {
    return Gas::gas().evaluate(prop::pressure + prop::internal_energy,
                               linalg::SmallVector<double, 1>{rho / Gas::gas().molar_masses()[0]},
                               T);
  }
  static double pressure() { return at(density, temperature).pressure(); }
  static double energy(double rho, double T) { return at(rho, T).internal_energy(); }
};

template <class Gas, int Dimension, int Order, class Points = sbp::Lobatto>
struct Case {
  using Fluid = Gas;
  static constexpr int dimension = Dimension;
  static constexpr int order = Order;
  static constexpr std::size_t nodes = std::size_t{Order} + 1;
  using Physics =
      phys::CompressibleFlow<ansatz::tensor::LagrangeBasis<sbp::Lobatto, nodes, Points, nodes>,
                             Dimension, decltype(Gas::fluid())>;
};

const suite<"Jacobian of compressible flow"> flow_jacobian_suite = [] {
  // The quotient (8 (F(h) - F(-h)) - (F(2 h) - F(-2 h))) / (12 h) for the residual F(s) at
  // (u + s v, u' + s v') has an error proportional to h^4 from the higher derivatives, and one of
  // about 1e-16 / h from rounding. Each v is as large as its unknown can be, so h is a relative
  // change. Measured relative to the largest entry, the difference to the product falls with h^4,
  // to 6e-12 or less at h = 1e-4 for all gases, and grows again below that.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("fn:ansatz::phys::CellResidual::jvp") /
      "agrees with differences of the residual"_test = []<class C>() {
        constexpr int D = C::dimension;
        constexpr std::size_t components = D + 2;
        using Gas = C::Fluid;
        mesh::CartesianBox<D> box{};
        std::copy_n(std::array<core::GlobalIndex, 3>{3, 2, 1}.begin(), D, box.cells.begin());
        std::copy_n(std::array{1.5, 1.4, 0.8}.begin(), D, box.upper.begin());
        const core::Context context;
        const mesh::CartesianMesh<D> cells(context.communication(), box);
        const mesh::FunctionSpace<D, mesh::ContinuousNodes<C::order>, D + 2> space(cells);
        core::MemoryRegistry registry(context);
        const linalg::Layout layout(registry.create_layout(space.shape()));
        const auto create = [&] {
          return layout.template create_vector<double>(core::Lifetime::persistent);
        };
        linalg::Vector u = create();
        linalg::Vector u_dot = create();
        linalg::Vector v = create();
        linalg::Vector v_dot = create();
        linalg::Vector out = create();
        // Of the size of the momentum of sound. Friction and heat are as large as the pressure.
        const double momentum = std::sqrt(Gas::density * Gas::pressure());
        const double speed = momentum / Gas::density;
        const typename C::Physics physics(
            Gas::fluid(),
            {.viscosity = 0.1 * momentum,
             .conductivity = 0.1 * speed * Gas::pressure() / Gas::temperature},
            cells.cell_size());
        phys::CellResidual residual(physics, space, layout);
        registry.connect(residual);
        registry.allocate();

        const auto size_of = [&](std::size_t c) {
          return c == 0 ? Gas::density : c <= std::size_t{D} ? momentum : Gas::pressure();
        };
        const auto wave = [](std::size_t i, double phase) {
          return std::sin(phase + 1.7 * static_cast<double>(i));
        };
        const std::size_t node_count = u.owned_values().size() / components;
        const auto set = [&](double step) {
          for (std::size_t node = 0; node < node_count; ++node) {
            const std::size_t first = node * components;
            const double rho = Gas::density * (1 + 0.1 * wave(first, 0));
            double kinetic = 0;
            for (std::size_t d = 0; d < std::size_t{D}; ++d) {
              const double velocity = 0.5 * speed * wave(first + d, 1);
              u.values()[first + 1 + d] = rho * velocity;
              kinetic += rho * velocity * velocity / 2;
            }
            u.values()[first] = rho;
            u.values()[first + components - 1] =
                Gas::energy(rho, Gas::temperature * (1 + 0.1 * wave(first, 2))) + kinetic;
          }
          for (std::size_t i = 0; i < u.values().size(); ++i) {
            const double size = size_of(i % components);
            v.values()[i] = size * wave(i, 3);
            v_dot.values()[i] = speed * size * wave(i, 4);
            u.values()[i] += step * v.values()[i];
            u_dot.values()[i] = speed * size * wave(i, 5) + step * v_dot.values()[i];
          }
        };

        constexpr double h = 1e-4;
        std::vector<double> want(out.values().size());
        for (const auto& [step, factor] :
             {std::pair(h, 8.0), std::pair(-h, -8.0), std::pair(2 * h, -1.0),
              std::pair(-2 * h, 1.0)}) {
          set(step);
          expect(static_cast<bool>(residual(0.0, u, u_dot, out))) << fatal;
          for (std::size_t i = 0; i < want.size(); ++i) {
            want[i] += factor / (12 * h) * out.values()[i];
          }
        }
        set(0);
        std::ranges::fill(out.values(), 100.0);
        expect(static_cast<bool>(residual.jvp()(0.0, u, u_dot, v, v_dot, out)));
        std::array<double, components> largest{};
        for (std::size_t i = 0; i < want.size(); ++i) {
          double& component = largest[i % components];
          component = std::max(component, std::abs(want[i]));
        }
        constexpr double tolerance = 1e-10;
        for (std::size_t i = 0; i < want.size(); ++i) {
          expect(approx(out.values()[i], want[i], tolerance * largest[i % components]))
              << "component" << i % components << "of node" << i / components;
        }
      } | std::tuple<Case<Perfect, 1, 4>, Case<Perfect, 2, 3>, Case<Perfect, 3, 2>,
                     Case<Perfect, 2, 2, sbp::Gauss>, Case<Real<pure_fluids::Nitrogen>, 2, 2>,
                     Case<Real<pure_fluids::PengRobinson>, 3, 1>>{};
};
}  // namespace
