// The flux of a flow with an equation of state, and its derivative.
#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/phys/compressible_flux.hpp>
#include <ansatz/phys/pure_fluid.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>

#include "flow_point.hpp"
#include "pure_fluids.hpp"

namespace {
using namespace boost::ut;
using namespace flow_point;
namespace core = ansatz::core;
namespace phys = ansatz::phys;
namespace prop = ansatz::eos::prop;
using ansatz::linalg::SmallVector;

// Of the size that they have in air, but larger, so that no term is small.
constexpr double viscosity = 40;
constexpr double conductivity = 5e4;

template <class Real, int D, class Gas>
auto create_flux(const Gas& gas) {
  using Fluid = decltype(phys::PureFluid(gas, pure_fluids::range));
  return phys::CompressibleFlux<Fluid, Real, D>{.fluid = Fluid(gas, pure_fluids::range),
                                                .viscosity = Real(viscosity),
                                                .conductivity = Real(conductivity)};
}

// A point with numbers of the size that they have in a fast flow, on a length of 1 m.
template <int D>
Primitive<D> fast_flow(double density, double T) {
  Primitive<D> at;
  at.density_slope[0] *= density;
  at.density = density;
  at.temperature = T;
  for (std::size_t i = 0; i < std::size_t{D}; ++i) {
    at.velocity[i] *= 500;
    if (i > 0) { at.density_slope[i] *= density; }
    at.temperature_slope[i] *= T;
    for (double& slope : at.velocity_slope[i]) { slope *= 500; }
  }
  return at;
}

// The derivative of f by a step, from four values.
double difference(const auto& f, double step) {
  return (8 * (f(step) - f(-step)) - (f(2 * step) - f(-2 * step))) / (12 * step);
}

// The state and its slopes for a gas, with derivatives of the energy from differences.
template <int D>
auto conserved_of(const auto& gas, const Primitive<D>& at) {
  const auto energy = [&](double density, double T) {
    return gas
        .evaluate(prop::internal_energy, SmallVector<double, 1>{density / gas.molar_masses()[0]}, T)
        .internal_energy();
  };
  const double by_density = difference(
      [&](double step) { return energy(at.density + step, at.temperature); }, 1e-3 * at.density);
  const double by_temperature = difference(
      [&](double step) { return energy(at.density, at.temperature + step); }, 1e-2);
  return conserved(at, energy(at.density, at.temperature), by_density, by_temperature);
}

template <class F, core::Number T, int D>
struct Case {
  using Fluid = F;
  using Real = T;
  static constexpr int dimension = D;
};
using cases = std::tuple<
    Case<pure_fluids::IdealGas, double, 3>, Case<pure_fluids::IdealGas, core::Simd<double, 4>, 3>,
    Case<pure_fluids::IdealGas, core::Simd<float, 8>, 2>,
    Case<pure_fluids::Nitrogen, core::Simd<double, 4>, 2>,
    Case<pure_fluids::VanDerWaals, core::Simd<double, 4>, 2>,
    Case<pure_fluids::PengRobinson, core::Simd<double, 4>, 2>>;

const suite<"flux of real gases"> real_gas_flux_suite = [] {
  // The heat flows down the slope of the temperature, also if that of the density changes the
  // energy of the gas.
  tag("fn:ansatz::phys::CompressibleFlux") / tag("fn:ansatz::phys::PureFluid") /
      "is that of the primitive variables"_test = []<class Fluid>() {
        const auto gas = Fluid::gas();
        const auto flux = create_flux<double, 3>(gas);
        const double M = gas.molar_masses()[0];
        const auto at = fast_flow<3>(Fluid::concentration * M, 500);
        const auto numbers = conserved_of(gas, at);
        typename decltype(flux)::Input in;
        std::ranges::copy(numbers, &in[0]);
        bool is_valid = false;
        const auto got = flux(in, is_valid);
        expect(is_valid);
        const auto values = gas.evaluate(prop::pressure + prop::internal_energy,
                                         SmallVector<double, 1>{Fluid::concentration}, 500);
        const auto want = flow_point::flux(at, values.internal_energy(), values.pressure(),
                                           viscosity, conductivity);
        for (std::size_t i = 0; i < want.size(); ++i) {
          expect(approx(got[i], want[i], 1e-9 * std::abs(want[i]))) << "number" << i;
        }
        // A fault in the heat would be seen.
        expect(that % std::abs(conductivity * at.temperature_slope[2]) > 1e-5 * std::abs(want[14]));
      } | pure_fluids::all{};

  tag("fn:ansatz::phys::CompressibleFlux") / tag("fn:ansatz::phys::PureFluid") /
      tag("fn:ansatz::core::jvp") / "its derivative agrees with differences"_test =
      []<class C>() {
        using Real = C::Real;
        constexpr int D = C::dimension;
        const auto gas = C::Fluid::gas();
        const double density = C::Fluid::concentration * gas.molar_masses()[0];
        const auto point = [&](int lane) {
          return conserved_of(gas, fast_flow<D>(density * (1 + 0.02 * lane), 500 + 40 * lane));
        };
        // Changes each number by another part of itself.
        const auto direction = [&](int lane, std::size_t i) {
          return point(lane)[i] * std::sin(1.0 + 2.0 * static_cast<double>(i));
        };
        const auto flux = create_flux<Real, D>(gas);
        typename decltype(flux)::Input in;
        typename decltype(flux)::Input along;
        for (std::size_t i = 0; i < in.size(); ++i) {
          in[i] = per_lane<Real>([&](int lane) { return point(lane)[i]; });
          along[i] = per_lane<Real>([&](int lane) { return direction(lane, i); });
        }
        const auto got = core::jvp(flux, in, along);
        const auto value = flux(in);

        const auto exact_flux = create_flux<double, D>(gas);
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          const auto at = [&](double step) {
            typename decltype(exact_flux)::Input shifted;
            for (std::size_t i = 0; i < shifted.size(); ++i) {
              shifted[i] = lane_of(in[i], lane) + step * lane_of(along[i], lane);
            }
            return exact_flux(shifted);
          };
          for (std::size_t i = 0; i < value.size(); ++i) {
            const double want = difference([&](double step) { return at(step)[i]; }, 1e-3);
            const double size = std::abs(want) + std::abs(lane_of(value[i], lane));
            const double tolerance = (is_single<Real> ? 1e-3 : 1e-8) * size;
            expect(approx(lane_of(got.derivative[i], lane), want, tolerance)) << "number" << i;
            expect(approx(lane_of(got.value[i], lane), lane_of(value[i], lane),
                          (is_single<Real> ? 1e-5 : 1e-13) * size));
          }
        }
      } | cases{};
};
}  // namespace
