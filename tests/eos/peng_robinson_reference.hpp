// Properties of fluids after Peng-Robinson, calculated with the library Fugacity (commit
// 5d25e4d). The ideal part is that of fugacity_reference.hpp, and real_molecules.hpp describes the
// molecules.
#pragma once

#include <ansatz/linalg/small_vector.hpp>

#include <array>

#include "fugacity_reference.hpp"
#include "state.hpp"

namespace peng_robinson_reference {

using ansatz::linalg::SmallVector;
using fugacity_reference::limited_potential;
using property_checks::State;

// Carbon dioxide: a gas, one near its critical point, and one that is dense and hot.
constexpr std::array<State<1>, 3> carbon_dioxide{{
    {.rho = {100},
     .T = 320,
     .values = {.pressure = 262974.35186849668,
                .helmholtz_energy = -46203303.664551787,
                .entropy = 20817.757184257487,
                .internal_energy = -39541621.365589388,
                .enthalpy = -39278647.013720885,
                .chemical_potential = SmallVector<double, 1>{-459403.29312683293},
                .heat_capacity_v = 2886.1909586103579,
                .heat_capacity_p = 3759.9711846140153,
                .sound_speed = 277.40426507010278}},
    {.rho = {8000},
     .T = 340,
     .values = {.pressure = 11841526.653472761,
                .helmholtz_energy = -3644612872.7484717,
                .entropy = 1327819.6742884908,
                .internal_energy = -3193154183.4903851,
                .enthalpy = -3181312656.8369122,
                .chemical_potential = SmallVector<double, 1>{-454096.41826187482},
                .heat_capacity_v = 270308.94699079159,
                .heat_capacity_p = 1025660.1098431539,
                .sound_speed = 271.52069332289506}},
    {.rho = {15000},
     .T = 450,
     .values = {.pressure = 54518237.928782068,
                .helmholtz_energy = -7084894229.1375256,
                .entropy = 2473638.7609400395,
                .internal_energy = -5971756786.714509,
                .enthalpy = -5917238548.7857265,
                .chemical_potential = SmallVector<double, 1>{-468691.73274724954},
                .heat_capacity_v = 541838.90647965716,
                .heat_capacity_p = 982928.61640609789,
                .sound_speed = 495.35330458510805}},
}};

// real_molecules::heavy, with the ideal part of carbon dioxide.
constexpr std::array<State<1>, 1> heavy{{
    {.rho = {200},
     .T = 700,
     .values = {.pressure = 940806.50381137221,
                .helmholtz_energy = -108630649.87307654,
                .entropy = 44334.71612524645,
                .internal_energy = -77596348.585404038,
                .enthalpy = -76655542.081592634,
                .chemical_potential = SmallVector<double, 1>{-538449.2168463259},
                .heat_capacity_v = 6431.1467987444412,
                .heat_capacity_p = 11429.667885537889,
                .sound_speed = 389.08462736855307}},
}};

// Nitrogen, oxygen and carbon dioxide. At 1600 K, only nitrogen is above the temperature where its
// attraction is 0. The potential of an absent species has two parts, as its
// ideal one is limited.
template <class Real>
const std::array<State<3>, 4> mixture{{
    {.rho = {40, 60, 25},
     .T = 330,
     .values = {.pressure = 341968.68885804788,
                .helmholtz_energy = -18200491.256059516,
                .entropy = 24330.558853523155,
                .internal_energy = -10171406.834396875,
                .enthalpy = -9829438.1455388255,
                .chemical_potential = {-61326.097202845478,
                                       -62930.899993278123,
                                       -465184.98717963841},
                .heat_capacity_v = 3072.4930844938749,
                .heat_capacity_p = 4133.4339662328202,
                .sound_speed = 332.86953022915276}},
    {.rho = {3000, 1500, 2500},
     .T = 420,
     .values = {.pressure = 24559829.911795765,
                .helmholtz_energy = -1487785804.1354783,
                .entropy = 1182105.725146964,
                .internal_energy = -991301399.573753,
                .enthalpy = -966741569.66195726,
                .chemical_potential = {-62737.741199722492,
                                       -67734.480655702268,
                                       -469364.41185638472},
                .heat_capacity_v = 185810.40680948997,
                .heat_capacity_p = 290992.27799056878,
                .sound_speed = 415.79459710089651}},
    {.rho = {0, 500, 800},
     .T = 400,
     .values = {.pressure = 4141106.651173051,
                .helmholtz_energy = -413675456.76194805,
                .entropy = 242974.65371092517,
                .internal_energy = -316485595.277578,
                .enthalpy = -312344488.626405,
                .chemical_potential = {-70.991023540293099 + limited_potential<Real>(0, 400),
                                       -68519.856955634808,
                                       -469093.027041197},
                .heat_capacity_v = 36376.684681353996,
                .heat_capacity_p = 50554.219718934808,
                .sound_speed = 328.74418491577961}},
    {.rho = {300, 100, 200},
     .T = 1600,
     .values = {.pressure = 8098870.2453155927,
                .helmholtz_energy = -276317581.64300567,
                .entropy = 134482.90797853956,
                .internal_energy = -61144928.877342351,
                .enthalpy = -53046058.632026754,
                .chemical_potential = {-294779.55587714526,
                                       -311931.74585740105,
                                       -742958.35024403199},
                .heat_capacity_v = 14523.443530228187,
                .heat_capacity_p = 19515.221863445844,
                .sound_speed = 735.71500925477085}},
}};

}  // namespace peng_robinson_reference
