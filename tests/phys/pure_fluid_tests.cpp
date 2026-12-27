#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/phys/fluid.hpp>
#include <ansatz/phys/pure_fluid.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <tuple>

#include "flow_point.hpp"
#include "perfect_gas.hpp"
#include "pure_fluids.hpp"

namespace {
using namespace boost::ut;
using namespace flow_point;
namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace phys = ansatz::phys;
namespace prop = ansatz::eos::prop;
using ansatz::linalg::SmallVector;

using numbers = std::tuple<double, core::Simd<double, 4>, core::Simd<float, 8>>;

const suite<"pure fluid"> pure_fluid_suite = [] {
  // In units of mass, with the formulas of a perfect gas.
  tag("fn:ansatz::phys::PureFluid") / "agrees with the formulas for an ideal gas"_test =
      []<class Real>() {
        constexpr double M = 0.029;
        constexpr double cp = 29.1;
        const double cv = cp - eos::gas_constant;
        // The energy is 0 at 0 K with this enthalpy.
        const phys::PureFluid fluid(
            eos::EquationOfState{eos::ConstantHeatCapacity{std::array{
                eos::ConstantHeatCapacitySpecies{.molar_mass = M,
                                                 .heat_capacity = cp,
                                                 .reference_temperature = 300,
                                                 .reference_enthalpy = 300 * cp}}}},
            pure_fluids::range);
        const test_fluids::PerfectGas formulas{.gamma = cp / cv, .heat_capacity = cv / M};
        const Real density = per_lane<Real>([](int lane) { return 1.2 + 0.3 * lane; });
        const Real energy = density * per_lane<Real>([&](int lane) {
          return cv / M * (300 + 100 * lane);
        });
        const phys::FluidState<Real> got = fluid.state(density, energy);
        expect(core::all_of(got.is_valid));
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          const auto want = formulas.state(lane_of(density, lane), lane_of(energy, lane));
          const double relative = is_single<Real> ? 5e-6 : 1e-12;
          const auto close = [&](const Real& x, double y) {
            return approx(lane_of(x, lane), y, relative * std::abs(y));
          };
          expect(close(got.pressure, want.pressure));
          expect(close(got.temperature, want.temperature));
          expect(close(got.temperature_by_density, want.temperature_by_density));
          expect(close(got.temperature_by_energy, want.temperature_by_energy));
        }
      } | numbers{};

  tag("fn:ansatz::phys::PureFluid") / "gives the temperature that belongs to an energy"_test =
      []<class Fluid>() {
        const auto gas = Fluid::gas();
        const phys::PureFluid fluid(gas, pure_fluids::range);
        const double M = gas.molar_masses()[0];
        for (const double T : {350.0, 900.0, 2100.0}) {
          const SmallVector<double, 1> c{Fluid::concentration};
          const auto want = gas.evaluate(prop::pressure + prop::internal_energy, c, T);
          const double density = c[0] * M;
          const double energy = want.internal_energy();
          const auto got = fluid.state(density, energy);
          expect(got.is_valid);
          expect(approx(got.temperature, T, 1e-10 * T));
          expect(approx(got.pressure, want.pressure(), 1e-10 * want.pressure()));

          const auto temperature = [&](double rho, double e) {
            return fluid.state(rho, e).temperature;
          };
          const double step = 1e-4 * density;
          const double by_density =
              (temperature(density + step, energy) - temperature(density - step, energy)) /
              (2 * step);
          const double heat = 1e-3 * density * 1000;
          const double by_energy =
              (temperature(density, energy + heat) - temperature(density, energy - heat)) /
              (2 * heat);
          expect(approx(got.temperature_by_density, by_density, 1e-5 * std::abs(by_density)));
          expect(approx(got.temperature_by_energy, by_energy, 1e-5 * by_energy));
        }
      } | pure_fluids::all{};

  tag("fn:ansatz::phys::PureFluid") / "notices states that the fluid cannot have"_test =
      []<class Real>() {
        const auto gas = pure_fluids::VanDerWaals::gas();
        const phys::PureFluid fluid(gas, pure_fluids::range);
        const double M = gas.molar_masses()[0];
        const auto energy = [&](double c, double T) {
          return gas.evaluate(prop::internal_energy, SmallVector<double, 1>{c}, T)
              .internal_energy();
        };
        for (int bad_lane = 0; bad_lane < lanes<Real>; ++bad_lane) {
          const auto is_valid = [&](double density, double e) {
            const auto pick = [&](double bad, double good) {
              return per_lane<Real>([&](int lane) { return lane == bad_lane ? bad : good; });
            };
            return core::all_of(
                fluid.state(pick(density, 40 * M), pick(e, energy(40, 400))).is_valid);
          };
          expect(is_valid(3000 * M, energy(3000, 230)));
          expect(not is_valid(3000 * M, energy(3000, 210))) << "colder than the range";
          expect(not is_valid(3000 * M, energy(3000, 3100))) << "hotter than the range";
          expect(not is_valid(-1, energy(40, 400)));
          expect(not is_valid(-40 * M, -energy(40, 400))) << "both have the wrong sign";
          expect(not is_valid(0, energy(40, 400)));
          expect(not is_valid(0, 0));
          expect(not is_valid(std::numeric_limits<double>::quiet_NaN(), energy(40, 400)));
          expect(not is_valid(40 * M, std::numeric_limits<double>::quiet_NaN()));
          // The molecules of carbon dioxide take up 4.3e-5 m^3/mol.
          expect(not is_valid(24000 * M, energy(24000, 400))) << "too dense";
        }
      } | numbers{};

  tag("fn:ansatz::phys::PureFluid") / "rejects a range that makes no sense"_test = [] {
    const auto create = [](const eos::TemperatureRange& range) {
      const phys::PureFluid fluid(pure_fluids::IdealGas::gas(), range);
    };
    expect(nothrow([&] { create({.lower = 200, .upper = 300}); }));
    expect(throws<core::FatalError>([&] { create({}); }));
    expect(throws<core::FatalError>([&] { create({.lower = 200}); }));
    expect(throws<core::FatalError>([&] { create({.upper = 300}); }));
    expect(throws<core::FatalError>([&] { create({.lower = 300, .upper = 300}); }));
    expect(throws<core::FatalError>([&] { create({.lower = 0, .upper = 300}); }));
    expect(throws<core::FatalError>([&] {
      create({.lower = 200, .upper = std::numeric_limits<double>::infinity()});
    }));
  };
};
}  // namespace
