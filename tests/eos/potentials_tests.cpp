// The chemical potentials in the parts that rates of reactions need.

#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/eos/van_der_waals.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <array>
#include <boost/ut.hpp>
#include <cmath>
#include <cstddef>
#include <tuple>

#include "fluids.hpp"
#include "property_checks.hpp"

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace prop = ansatz::eos::prop;
using ansatz::linalg::SmallVector;
using property_checks::lane_of;

constexpr double R = eos::gas_constant;
constexpr std::array temperatures{400.0, 1300.0, 3000.0};

const suite<"potentials"> potentials_suite = [] {
  tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "a chemical potential is its part without logarithm and R T ln c"_test = []<class Fluid>() {
    const auto gas = Fluid::gas();
    for (const auto& rho : Fluid::concentrations) {
      for (const double T : temperatures) {
        const auto fluid =
            gas.evaluate(prop::chemical_potential + prop::chemical_potential_without_log, rho, T);
        const auto alone = gas.evaluate(prop::chemical_potential_without_log, rho, T);
        for (std::size_t i = 0; i < rho.size(); ++i) {
          const double part = fluid.chemical_potential_without_log()[i];
          expect(that % alone.chemical_potential_without_log()[i] == part);
          if (rho[i] == 0) continue;
          const double tolerance = 1e-13 * (std::abs(part) + 100 * R * T);
          expect(approx(part + R * T * std::log(rho[i]), fluid.chemical_potential()[i], tolerance))
              << "species" << i << "T=" << T;
        }
      }
    }
  } | fluids::all{};

  tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "an absent species has the part without logarithm of a trace"_test = []<class Fluid>() {
    const auto gas = Fluid::gas();
    for (auto rho : Fluid::concentrations) {
      rho[0] = 1e-9;
      rho[1] += 1;
      const auto trace = gas.evaluate(prop::chemical_potential_without_log, rho, 1300);
      rho[0] = 0;
      const auto absent = gas.evaluate(prop::chemical_potential_without_log, rho, 1300);
      const double part = absent.chemical_potential_without_log()[0];
      expect(approx(part, trace.chemical_potential_without_log()[0], 1e-6));
    }
  } | std::tuple<fluids::Mixture, fluids::VanDerWaalsMixture, fluids::PengRobinsonMixture>{};

  tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "the residual chemical potential is what interactions add"_test = [] {
    const SmallVector<double, 3> rho{3000, 1500, 0};
    const auto ideal = eos::EquationOfState{eos::ConstantHeatCapacity{fugacity_reference::species}};
    const auto real = fluids::VanDerWaalsMixture::gas();
    constexpr auto wanted = prop::chemical_potential + prop::residual_chemical_potential;
    for (const double T : temperatures) {
      const auto without = ideal.evaluate(wanted, rho, T);
      const auto with = real.evaluate(wanted, rho, T);
      for (std::size_t i = 0; i < 3; ++i) {
        expect(that % without.residual_chemical_potential()[i] == 0.0);
        const double added = with.chemical_potential()[i] - without.chemical_potential()[i];
        expect(that % std::abs(added) > 10.0) << "or this checks nothing";
        expect(approx(with.residual_chemical_potential()[i], added, 1e-6));
      }
    }
  };

  // For one species, mu_res / (R T) = -ln(1 - b c) + b c / (1 - b c) - 2 a c / (R T).
  tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "the residual chemical potential of nitrogen after van der Waals"_test = []<class Real>() {
    constexpr double Tc = 126.192;
    constexpr double pc = 3.3958e6;
    const eos::EquationOfState gas{
        eos::ConstantHeatCapacity{std::array{fugacity_reference::species[0]}},
        eos::VanDerWaals{std::array{
            eos::VanDerWaalsSpecies{.critical_temperature = Tc, .critical_pressure = pc}}}};
    const double T = 500;
    const double c = 9000;
    const double bc = R * Tc / (8 * pc) * c;
    const double ac = 27 * R * Tc * R * Tc / (64 * pc) * c;
    const double want = R * T * (-std::log(1 - bc) + bc / (1 - bc)) - 2 * ac;
    const auto fluid =
        gas.evaluate(prop::residual_chemical_potential, SmallVector<Real, 1>{Real(c)}, Real(T));
    const double tolerance = property_checks::is_single<Real> ? 0.02 : 1e-9;
    expect(approx(lane_of(fluid.residual_chemical_potential()[0], 0), want, tolerance));
  } | property_checks::all_types{};

  tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "the parts of chemical potentials have derivatives where a species is absent"_test =
      []<class Fluid>() {
        const auto gas = Fluid::gas();
        using Point = SmallVector<double, 4>;  // three concentrations and the temperature
        constexpr auto wanted =
            prop::chemical_potential_without_log + prop::residual_chemical_potential;
        const auto parts = [&](const Point& x) {
          const auto fluid = gas.evaluate(wanted, SmallVector<double, 3>{x[0], x[1], x[2]}, x[3]);
          SmallVector<double, 6> all;
          for (std::size_t i = 0; i < 3; ++i) {
            all[i] = fluid.chemical_potential_without_log()[i];
            all[3 + i] = fluid.residual_chemical_potential()[i];
          }
          return all;
        };
        const Point x{3000, 0, 1500, 1300};
        for (std::size_t j = 0; j < 4; ++j) {
          Point direction;
          direction[j] = 1;
          const auto slope = core::jvp(parts, x, direction).derivative;
          const double step = 1;
          const Point up = x + step * direction;
          const Point down = x - step * direction;  // the formulas also hold for -1 mol/m^3
          const auto above = parts(up);
          const auto below = parts(down);
          for (std::size_t k = 0; k < 6; ++k) {
            const double difference = (above[k] - below[k]) / (2 * step);
            expect(approx(slope[k], difference, 1e-5 * (1 + std::abs(difference))))
                << "part" << k << "by" << j;
          }
        }
      } |
      std::tuple<fluids::Mixture, fluids::VanDerWaalsMixture>{};
};
}  // namespace
