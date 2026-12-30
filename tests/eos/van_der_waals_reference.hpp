// Properties of fluids after van der Waals, calculated with the library Fugacity (commit
// 5d25e4d). The ideal part is that of fugacity_reference.hpp, and real_molecules.hpp describes the
// molecules.
#pragma once

#include <ansatz/linalg/small_vector.hpp>

#include <array>

#include "fugacity_reference.hpp"
#include "state.hpp"

namespace van_der_waals_reference {

using ansatz::linalg::SmallVector;
using fugacity_reference::limited_potential;
using property_checks::State;

// Carbon dioxide: a gas, one near its critical point, and one that is dense and hot.
constexpr std::array<State<1>, 3> carbon_dioxide{{
    {.rho = {100},
     .T = 320,
     .values = {.pressure = 263551.14248338476,
                .helmholtz_energy = -46202718.284229189,
                .entropy = 20825.195185068209,
                .internal_energy = -39538655.825007364,
                .enthalpy = -39275104.682523981,
                .chemical_potential = SmallVector<double, 1>{-459391.6714174581},
                .heat_capacity_v = 2878.5537381846461,
                .heat_capacity_p = 3733.2925955725864,
                .sound_speed = 277.38929848273608}},
    {.rho = {8000},
     .T = 340,
     .values = {.pressure = 11007959.063841799,
                .helmholtz_energy = -3644292214.720758,
                .entropy = 1360871.2369118456,
                .internal_energy = -3181595994.1707306,
                .enthalpy = -3170588035.1068883,
                .chemical_potential = SmallVector<double, 1>{-454160.53195711452},
                .heat_capacity_v = 230284.29905477061,
                .heat_capacity_p = 857571.57858036365,
                .sound_speed = 242.34821027060585}},
    {.rho = {15000},
     .T = 450,
     .values = {.pressure = 74793658.835585892,
                .helmholtz_energy = -7089607235.1147461,
                .entropy = 2518260.9107707259,
                .internal_energy = -5956389825.2679195,
                .enthalpy = -5881596166.432333,
                .chemical_potential = SmallVector<double, 1>{-467654.23841861059},
                .heat_capacity_v = 431783.0607277049,
                .heat_capacity_p = 631117.29152043303,
                .sound_speed = 780.42928853553008}},
}};

// Nitrogen, oxygen and carbon dioxide. The potential of an absent species has two parts, as its
// ideal one is limited.
template <class Real>
const std::array<State<3>, 4> mixture{{
    {.rho = {40, 60, 25},
     .T = 330,
     .values = {.pressure = 341903.55128516548,
                .helmholtz_energy = -18200553.027505044,
                .entropy = 24333.558896923354,
                .internal_energy = -10170478.591520339,
                .enthalpy = -9828575.040235173,
                .chemical_potential = {-61329.230220379417,
                                       -62932.145027363447,
                                       -465182.06263051589},
                .heat_capacity_v = 3068.1921727308418,
                .heat_capacity_p = 4123.5260472255823,
                .sound_speed = 332.63647161227777}},
    {.rho = {3000, 1500, 2500},
     .T = 420,
     .values = {.pressure = 23672202.219989944,
                .helmholtz_energy = -1488930731.9228752,
                .entropy = 1187869.5615224792,
                .internal_energy = -990025516.08343375,
                .enthalpy = -966353313.86344373,
                .chemical_potential = {-63026.597395125675,
                                       -67910.499296240218,
                                       -469725.19542925921},
                .heat_capacity_v = 172248.76167292611,
                .heat_capacity_p = 274089.26716576196,
                .sound_speed = 415.6134072447943}},
    {.rho = {0, 500, 800},
     .T = 400,
     .values = {.pressure = 4123443.2330647772,
                .helmholtz_energy = -413687103.2896173,
                .entropy = 243504.69353069417,
                .internal_energy = -316285225.8773396,
                .enthalpy = -312161782.64427483,
                .chemical_potential = {-140.45605528383749 + limited_potential<Real>(0, 400),
                                       -68553.344831238501,
                                       -469108.73455116648},
                .heat_capacity_v = 35671.198596401118,
                .heat_capacity_p = 48834.39447915995,
                .sound_speed = 324.3889505162004}},
    {.rho = {300, 100, 200},
     .T = 2600,
     .values = {.pressure = 13209661.171788884,
                .helmholtz_energy = -414564572.95582408,
                .entropy = 141489.48127109779,
                .internal_energy = -46691921.650969744,
                .enthalpy = -33482260.479180865,
                .chemical_potential = {-500539.13781867735,
                                       -530540.96448980283,
                                       -990695.36994725873},
                .heat_capacity_v = 14521.322429108086,
                .heat_capacity_p = 19562.560608898995,
                .sound_speed = 942.66069730916161}},
}};

}  // namespace van_der_waals_reference
