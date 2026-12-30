// Properties of an ideal gas with constant heat capacities, with derivatives from Enzyme.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/gas_constant.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>

#include "fugacity_reference.hpp"
#include "property_checks.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;
namespace reference = fugacity_reference;

// Equal amounts of argon, counted as N species, at 300 K and 40 mol/m^3 in total.
template <std::size_t N>
std::array<State<N>, 1> argon_state() {
  constexpr double R = eos::gas_constant;
  constexpr double c = 40;
  constexpr double T = 300;
  // Per mole, with zero at 298.15 K and 1 bar.
  const double enthalpy = 20.8 * (T - 298.15);
  const double entropy = 20.8 * std::log(T / 298.15) - R * std::log(c / N * R * T / 1e5);
  State<N> state{.rho = {}, .T = T, .values = {}};
  state.rho.fill(c / N);
  auto& v = state.values;
  v.pressure = c * R * T;
  v.helmholtz_energy = c * (enthalpy - R * T - T * entropy);
  v.entropy = c * entropy;
  v.internal_energy = c * (enthalpy - R * T);
  v.enthalpy = c * enthalpy;
  for (std::size_t i = 0; i < N; ++i) { v.chemical_potential[i] = enthalpy - T * entropy; }
  v.heat_capacity_v = c * (20.8 - R);
  v.heat_capacity_p = c * 20.8;
  v.sound_speed = std::sqrt(20.8 / (20.8 - R) * R * T / 0.04);
  return {state};
}

const suite<"ideal gas properties"> ideal_gas_properties_suite = [] {
  tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "all properties match Fugacity, also with an absent species"_test = []<class Real>() {
        check_properties<Real>(eos::EquationOfState{eos::ConstantHeatCapacity{reference::species}},
                               reference::states<Real>);
      } | all_types{};

  tag("fn:ansatz::eos::EquationOfState::evaluate") / "works for one and for many species"_test =
      []<class Real>() {
        const auto check = []<std::size_t N>(std::integral_constant<std::size_t, N>) {
          std::array<eos::ConstantHeatCapacitySpecies, N> species;
          species.fill({.molar_mass = 0.04, .heat_capacity = 20.8});
          check_properties<Real>(eos::EquationOfState{eos::ConstantHeatCapacity{species}},
                                 argon_state<N>());
        };
        check(std::integral_constant<std::size_t, 1>{});
        check(std::integral_constant<std::size_t, 9>{});
      } | all_types{};
};
}  // namespace
