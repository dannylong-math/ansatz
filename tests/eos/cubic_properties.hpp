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
#include <ansatz/eos/van_der_waals.hpp>

#include <array>
#include <cstddef>

#include "cubic_fluids.hpp"
#include "fugacity_reference.hpp"
#include "property_checks.hpp"
#include "real_molecules.hpp"
#include "van_der_waals_reference.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;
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
};
}  // namespace
