// Properties of fluids with a cubic equation of state, with derivatives from Enzyme.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/peng_robinson.hpp>
#include <ansatz/eos/van_der_waals.hpp>

#include <array>
#include <cmath>
#include <cstddef>

#include "cubic_fluids.hpp"
#include "fugacity_reference.hpp"
#include "peng_robinson_reference.hpp"
#include "property_checks.hpp"
#include "real_molecules.hpp"
#include "van_der_waals_reference.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;
using cubic_fluids::peng_robinson;
using cubic_fluids::van_der_waals;
using real_molecules::Molecule;

// Expects that the pressure of one species has its critical value at this density and temperature,
// and does not change with the density there.
template <class Real, class Fluid>
void expect_critical_point(const Fluid& fluid, const Molecule& molecule, double density) {
  const auto pressure = [&](const Real& rho) {
    return fluid
        .evaluate(prop::pressure, SmallVector<Real, 1>{rho}, Real(molecule.critical_temperature))
        .pressure();
  };
  const auto at = core::jvp(pressure, Real(density), Real(density));
  const double tolerance = (is_single<Real> ? 1e-5 : 1e-13) * molecule.critical_pressure;
  for (int lane = 0; lane < lanes<Real>; ++lane) {
    expect(approx(lane_of(at.value, lane), molecule.critical_pressure, tolerance));
    expect(approx(lane_of(at.derivative, lane), 0, 10 * tolerance));
  }
}

const suite<"cubic equations of state"> cubic_properties_suite = [] {
  tag("fn:ansatz::eos::VanDerWaals") / tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "van der Waals: all properties match Fugacity"_test = []<class Real>() {
    namespace reference = van_der_waals_reference;
    check_properties<Real>(van_der_waals(real_molecules::carbon_dioxide),
                           reference::carbon_dioxide);
    check_properties<Real>(van_der_waals(real_molecules::mixture, real_molecules::pairs),
                           reference::mixture<Real>);
  } | all_types{};

  // At the density 1 / (3 b).
  tag("fn:ansatz::eos::VanDerWaals") / tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "van der Waals: the critical point is where it should be"_test = []<class Real>() {
    for (const Molecule& molecule : {real_molecules::nitrogen, real_molecules::carbon_dioxide}) {
      const double density = 8 * molecule.critical_pressure /
                             (3 * eos::gas_constant * molecule.critical_temperature);
      expect_critical_point<Real>(van_der_waals(molecule), molecule, density);
    }
  } | all_types{};

  tag("fn:ansatz::eos::PengRobinson") / tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "Peng-Robinson: all properties match Fugacity"_test = []<class Real>() {
    namespace reference = peng_robinson_reference;
    check_properties<Real>(peng_robinson(real_molecules::carbon_dioxide),
                           reference::carbon_dioxide);
    check_properties<Real>(peng_robinson(real_molecules::heavy), reference::heavy);
    check_properties<Real>(peng_robinson(real_molecules::mixture, real_molecules::pairs),
                           reference::mixture<Real>);
  } | all_types{};

  // At a compressibility p / (c R T) of 0.3074013, for every species.
  tag("fn:ansatz::eos::PengRobinson") / tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "Peng-Robinson: the critical point is where it should be"_test = []<class Real>() {
    for (const Molecule& molecule : {real_molecules::carbon_dioxide, real_molecules::heavy}) {
      const double density =
          molecule.critical_pressure /
          (0.30740130869870386 * eos::gas_constant * molecule.critical_temperature);
      expect_critical_point<Real>(peng_robinson(molecule), molecule, density);
    }
  } | all_types{};

  // The formula divides by the volume that the molecules take up.
  tag("fn:ansatz::eos::PengRobinson") / tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "Peng-Robinson: a vacuum with a few molecules is an ideal gas"_test = []<class Real>() {
    constexpr double RT = eos::gas_constant * 300;
    constexpr double cp = 37.1;
    constexpr double cv = cp - eos::gas_constant;
    for (const double c : {1e-3, 1e-5, 1e-10, 1e-15, 1e-20}) {
      const auto fluid = peng_robinson(real_molecules::carbon_dioxide)
                             .evaluate(everything, SmallVector<Real, 1>{Real(c)}, 300);
      const auto expect_near = [&](const Real& got, double want, const char* name) {
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          expect(approx(lane_of(got, lane), want, 1e-5 * want)) << name << "c=" << c;
        }
      };
      expect_near(fluid.pressure(), c * RT, "pressure");
      expect_near(fluid.heat_capacity_v(), c * cv, "c_v");
      expect_near(fluid.heat_capacity_p(), c * cp, "c_p");
      expect_near(fluid.sound_speed(), std::sqrt(cp / cv * RT / 0.044), "sound");

      const auto heat_capacity = [](const Real& rho) {
        return peng_robinson(real_molecules::carbon_dioxide)
            .evaluate(prop::heat_capacity_p, SmallVector<Real, 1>{rho}, 300)
            .heat_capacity_p();
      };
      expect_near(core::jvp(heat_capacity, Real(c), Real(1)).derivative, cp, "slope of c_p");
    }
  } | all_types{};
};
}  // namespace
