#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/phys/compressible_flow.hpp>
#include <ansatz/phys/compressible_flux.hpp>
#include <ansatz/phys/concepts.hpp>
#include <ansatz/phys/flux_kernels.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <tuple>

#include "flow_on_box.hpp"
#include "perfect_gas.hpp"

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;
using flow_on_box::Flow;
using flow_on_box::Point;
using flow_on_box::State;
using test_fluids::PerfectGas;

constexpr PerfectGas gas;
constexpr double conductivity = 0.4;
constexpr double wave_number = 2 * std::numbers::pi;

template <int D, std::floating_point T, class PointRule, int Lanes>
struct Case {
  static constexpr int dimension = D;
  static constexpr int order = 8;
  using Number = T;
  using Basis = ansatz::tensor::LagrangeBasis<sbp::Lobatto, order + 1, PointRule, order + 1>;
  using Physics = phys::CompressibleFlow<Basis, D, PerfectGas, T, Lanes>;
};

const suite<"compressible flow"> compressible_flow_suite = [] {
  // Without velocity, mass does not move, momentum follows the slope of the pressure, and energy
  // flows down the slope of the temperature. The density varies too, which must not add to the
  // heat. The polynomials are of a high degree, so that their error is small.
  tag("fn:ansatz::phys::CompressibleFlow") / "at rest, conducts heat and accelerates"_test =
      []<class C>() {
        constexpr int D = C::dimension;
        const auto cells = flow_on_box::box<D>(D == 1 ? 4 : 2);  // both waves share the only side
        Flow<typename C::Physics, D, C::order> flow(
            cells, typename C::Physics(gas, {.viscosity = 0.3, .conductivity = conductivity},
                                       cells.cell_size()));
        const auto density = [](const Point<D>& x) {
          return 1.2 + 0.3 * std::cos(wave_number * x[0]);
        };
        // Along the last direction.
        const auto temperature = [](const Point<D>& x) {
          return 1 + 0.2 * std::sin(wave_number * x[D - 1]);
        };
        flow.set([&](const Point<D>& x) {
          State<D> u{};
          u[0] = density(x);
          u[D + 1] = density(x) * gas.heat_capacity * temperature(x);
          return u;
        });
        expect(static_cast<bool>(flow.compute(0)));

        const double tolerance = std::same_as<typename C::Number, float> ? 1e-2 : 2e-4;
        flow.for_each_node([&](std::size_t node, const Point<D>& x) {
          expect(that % flow.derivative(node, 0) == 0.0);
          std::array<double, std::size_t{D}> force{};
          force[0] +=
              gas.pressure(0.3 * wave_number * std::sin(wave_number * x[0]), temperature(x));
          force[D - 1] -=
              gas.pressure(density(x), 0.2 * wave_number * std::cos(wave_number * x[D - 1]));
          for (std::size_t d = 0; d < force.size(); ++d) {
            expect(approx(flow.derivative(node, 1 + d), force[d], tolerance)) << "direction" << d;
          }
          const double heating =
              conductivity * wave_number * wave_number * (1 - temperature(x));
          expect(approx(flow.derivative(node, D + 1), heating, tolerance));
        });
      } | std::tuple<Case<1, double, sbp::Lobatto, 1>, Case<2, double, sbp::Lobatto, 4>,
                     Case<2, double, sbp::Gauss, 4>, Case<2, float, sbp::Lobatto, 8>,
                     Case<3, double, sbp::Lobatto, 4>>{};

  using Linear = sbp::PolynomialOperator<sbp::Lobatto, 2>;
  using Quadratic =
      phys::CompressibleFlow<sbp::PolynomialOperator<sbp::Lobatto, 3>, 1, PerfectGas>;

  tag("fn:ansatz::phys::CompressibleFlow") / "reports an impossible state as recoverable"_test =
      [] {
        const auto cells = flow_on_box::box<1>(6);
        Flow<Quadratic, 1, 2> flow(
            cells, Quadratic(gas, {.viscosity = 0, .conductivity = 0}, cells.cell_size()));
        // Only in the middle of one of six cells, so that the first batch is good, and so are the
        // first and last point of the bad cell.
        const auto compute = [&](double density, double energy) {
          flow.set([&](const Point<1>& x) {
            return x[0] > 0.7 and x[0] < 0.8 ? State<1>{density, 1, energy} : State<1>{1, 1, 2};
          });
          return flow.compute(0);
        };
        expect(static_cast<bool>(compute(1, 0.51)));
        for (const auto& [density, energy] :
             {std::array{-0.1, 2.0}, {1.0, -2.0}, {1.0, 0.49}, {0.0, 2.0}}) {
          const auto result = compute(density, energy);
          expect(not result) << "density" << density << "energy" << energy << fatal;
          expect(result.error().error_code == core::EvaluationError::invalid_state);
        }
        expect(static_cast<bool>(compute(1, 0.51))) << "after a failure";
      };

  // With the mass matrix M of the quadrature, the implicit residual is M u' minus the explicit one.
  tag("fn:ansatz::phys::ImplicitFluxKernel") / tag("fn:ansatz::phys::FluxKernel") /
      "both kernels compute the same flux, and notice an impossible state"_test = [] {
        using Flux = phys::CompressibleFlux<PerfectGas, double, 1>;
        using Evaluator = ansatz::tensor::CellEvaluator<Linear, 1, 3, double>;
        const Evaluator evaluator(std::array{2.0});
        const Flux flux{.fluid = gas, .viscosity = 0.1, .conductivity = conductivity};
        const phys::FluxKernel<Evaluator, Flux> explicit_kernel{evaluator, flux};
        const phys::ImplicitFluxKernel<Evaluator, Flux> implicit_kernel{evaluator, flux};
        // Density, momentum and energy at both nodes, which are the points. Half of the cell belongs
        // to each.
        std::array<double, 6> u{1, 1.5, 0.3, -0.2, 2, 3};
        const std::array<double, 6> u_dot{1, 2, 3, 4, 5, 6};
        for (const auto want : {core::EvaluationError::none, core::EvaluationError::invalid_state}) {
          decltype(explicit_kernel)::Scratch fields;
          decltype(implicit_kernel)::Scratch scratch;
          std::array<double, 6> increase{};
          std::array<double, 6> residual{};
          expect(explicit_kernel(0, std::tuple(u), fields, increase) == want);
          expect(implicit_kernel(0, std::tuple(u, u_dot), scratch, residual) == want);
          for (std::size_t i = 0; i < u.size() and want == core::EvaluationError::none; ++i) {
            constexpr double tolerance = 1e-14;
            expect(approx(residual[i], u_dot[i] - increase[i], tolerance)) << "value" << i;
          }
          u[1] = -1;  // the density at the second node
        }
      };

  tag("fn:ansatz::phys::CompressibleFlow") / "rejects parameters that make no sense"_test = [] {
    const auto create = []<class T = double>(phys::CompressibleFlowParameters parameters,
                                             T /*number*/ = 0) {
      const phys::CompressibleFlow<Linear, 1, PerfectGas, T> flow(gas, parameters, {0.1});
    };
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    expect(nothrow([&] { create({.viscosity = 0, .conductivity = 0}); }));
    expect(nothrow([&] { create({.viscosity = 1e300, .conductivity = 1e300}); }));
    for (const double bad : {-0.1, nan, std::numeric_limits<double>::infinity()}) {
      expect(throws<core::FatalError>([&] { create({.viscosity = bad, .conductivity = 1}); }));
      expect(throws<core::FatalError>([&] { create({.viscosity = 1, .conductivity = bad}); }));
    }
    expect(throws<core::FatalError>([&] { create({.viscosity = 1}); })) << "not set";
    expect(throws<core::FatalError>([&] { create({.conductivity = 1}); })) << "not set";
    expect(throws<core::FatalError>([&] {
      create({.viscosity = 1e300, .conductivity = 1}, 0.0F);
    })) << "infinite as a float";
  };
};
}  // namespace
