// An ideal gas of three species, and its properties at four states.
#pragma once

#include <ansatz/eos/constant_heat_capacity.hpp>

#include <array>
#include <cmath>
#include <cstddef>

#include "state.hpp"

namespace fugacity_reference {

namespace eos = ansatz::eos;
using property_checks::State;

inline constexpr std::array<eos::ConstantHeatCapacitySpecies, 3> species{{
    {.molar_mass = 0.028,
     .heat_capacity = 29.1,
     .reference_temperature = 300,
     .reference_pressure = 1e5,
     .reference_enthalpy = 1500,
     .reference_entropy = 191},
    {.molar_mass = 0.032,
     .heat_capacity = 33.6,
     .reference_temperature = 320,
     .reference_pressure = 9e4,
     .reference_enthalpy = -2200,
     .reference_entropy = 189},
    {.molar_mass = 0.044,
     .heat_capacity = 37.1,
     .reference_temperature = 298.15,
     .reference_pressure = 1e5,
     .reference_enthalpy = -393500,
     .reference_entropy = 213.8},
}};

// The chemical potential of an absent species is minus infinity. With concentrations limited to
// a smallest one [mol/m^3], it is that of this amount, up to R T.
template <class Real>
double limited_potential(std::size_t i, double T) {
  constexpr double smallest = property_checks::is_single<Real> ? 1e-18 : 1e-30;
  constexpr double R = 8.31446261815324;
  const auto& s = species[i];
  const double h = s.reference_enthalpy + s.heat_capacity * (T - s.reference_temperature);
  const double entropy = s.reference_entropy +
                         s.heat_capacity * std::log(T / s.reference_temperature) -
                         R * std::log(smallest * R * T / s.reference_pressure);
  return h - T * entropy - R * T;
}

// The same for any ideal gas, from the chemical potential at 1e-30 mol/m^3 without the last R T.
template <class Real>
double absent_potential(double at_smallest, double T) {
  constexpr double R = 8.31446261815324;
  return at_smallest + (property_checks::is_single<Real> ? 12 * std::log(10) * R * T : 0);
}

// Calculated with the library Fugacity (commit 5d25e4d), except for absent species.
template <class Real>
const std::array<State<3>, 4> states{{
    {.rho = {20, 20, 5},
     .T = 280,
     .values = {.pressure = 104762.22898873081,
                .helmholtz_energy = -4607150.6193591952,
                .entropy = 8853.577019180233,
                .internal_energy = -2128149.0539887296,
                .enthalpy = -2023386.824999999,
                .chemical_potential = {-53779.423688620023, -56742.02976440161,
                                       -458391.86426200648},
                .heat_capacity_v = 1065.3491821831021,
                .heat_capacity_p = 1439.499999999998,
                .sound_speed = 315.73159175439434}},
    {.rho = {40, 60, 0},
     .T = 330,
     .values = {.pressure = 274377.26639905688,
                .helmholtz_energy = -6502155.3001777111,
                .entropy = 18820.781920541376,
                .internal_energy = -291297.26639905642,
                .enthalpy = -16919.999999999469,
                .chemical_potential = {-61316.974470537956, -62918.31758261894,
                                       limited_potential<Real>(2, 330)},
                .heat_capacity_v = 2348.553738184678,
                .heat_capacity_p = 3180.0000000000018,
                .sound_speed = 349.58322111848565}},
    {.rho = {0, 75, 175},
     .T = 425,
     .values = {.pressure = 883411.65317878174,
                .helmholtz_energy = -90617661.558590412,
                .entropy = 51282.173012733256,
                .internal_energy = -68822738.028178751,
                .enthalpy = -67939326.37499997,
                .chemical_potential = {limited_potential<Real>(0, 425), -79232.840018999457,
                                       -478810.21087992383},
                .heat_capacity_v = 6933.8843454615671,
                .heat_capacity_p = 9012.4999999998763,
                .sound_speed = 337.17488426695758}},
    {.rho = {3, 0, 2},
     .T = 1500,
     .values = {.pressure = 62358.469636149304,
                .helmholtz_energy = -2613814.0635508779,
                .entropy = 1308.5952426098195,
                .internal_energy = -650921.19963614875,
                .enthalpy = -588562.7299999994,
                .chemical_potential = {-332592.841115385, limited_potential<Real>(1, 1500),
                                       -776838.53528428671},
                .heat_capacity_v = 119.92768690923262,
                .heat_capacity_p = 161.49999999999861,
                .sound_speed = 698.73103825054204}},
}};

}  // namespace fugacity_reference
