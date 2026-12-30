// A mixture of gases with NASA-7 polynomials, and its properties at several states.
#pragma once

#include <ansatz/eos/nasa_7.hpp>

#include <array>

#include "fugacity_reference.hpp"
#include "state.hpp"

namespace nasa_7_reference {

namespace eos = ansatz::eos;
using fugacity_reference::absent_potential;
using property_checks::State;

// Nitrogen, carbon dioxide and oxygen. The ranges of oxygen meet at another temperature.
//
// For tests only: these are our own fits to the NASA-9 polynomials in B. J. McBride, M. J. Zehe and
// S. Gordon, NASA/TP-2002-211556, 2002, https://ntrs.nasa.gov/citations/20020085330. Heat
// capacities are least squares fits in each range. Enthalpies and entropies are those of the report
// at 298.15 K, and continuous where two ranges meet, up to rounding. Heat capacities are at most
// 0.5 % off, enthalpies 0.1 % of c_p T, and entropies 0.03 J/(mol K).
inline constexpr std::array<eos::Nasa7Species, 3> species{{
    // N2
    {.molar_mass = 0.0280134,
     .reference_pressure = 1e5,
     .temperatures = {300, 1000, 5000},
     .coefficients = {{{3.7381613, -1.6249225e-3, 3.2942428e-6, -1.5752448e-9,
                        9.8431628e-14, -1068.3479, 2.0984589},
                       {2.9302102, 1.4863944e-3, -5.6950778e-7, 1.0148901e-10,
                        -6.8089048e-15, -926.27374, 5.9675446}}}},
    // CO2
    {.molar_mass = 0.0440095,
     .reference_pressure = 1e5,
     .temperatures = {200, 1000, 3500},
     .coefficients = {{{2.2546452, 9.7887107e-3, -9.2693079e-6, 4.8019592e-9,
                        -1.0420308e-12, -48362.509, 10.31963},
                       {4.0236993, 4.1032903e-3, -2.0102001e-6, 4.6673465e-10,
                        -4.1561367e-14, -48824.843, 1.3502612}}}},
    // O2
    {.molar_mass = 0.0319988,
     .reference_pressure = 1e5,
     .temperatures = {200, 1478, 5000},
     .coefficients = {{{3.5691444, -1.2559121e-3, 5.0990015e-6, -4.4485066e-9,
                        1.2402407e-12, -1045.1628, 4.5227902},
                       {3.9519492, 2.6861751e-4, 3.599182e-8, -1.303783e-11,
                        9.7036526e-16, -1370.5524, 1.7105767}}}},
}};

// Calculated with the library Fugacity (commit 5d25e4d), which has one range for each species. It
// got the one that holds at the temperature. The states next to a boundary are 2^-13 K away from
// it, which `float` can hold, too.
template <class Real>
const std::array<State<3>, 9> states{{
    {.rho = {20, 15, 5},
     .T = 350,
     .values = {.pressure = 116402.47665414536,
                .helmholtz_energy = -8942942.7801660374,
                .entropy = 8547.4157530992088,
                .internal_energy = -5951347.2665813137,
                .enthalpy = -5834944.7899271687,
                .chemical_potential = {-68762.506032525052,
                                       -470906.91653354157,
                                       -77537.286971653346},
                .heat_capacity_v = 990.09133432457725,
                .heat_capacity_p = 1322.669839050714,
                .sound_speed = 335.63405711489304}},
    {.rho = {10, 5, 2},
     .T = 999.9998779296875,
     .values = {.pressure = 141345.84725447121,
                .helmholtz_energy = -5878871.3167706747,
                .entropy = 4197.0250928945024,
                .internal_energy = -1681846.7362083369,
                .enthalpy = -1540500.8889538655,
                .chemical_potential = {-208242.07444010221,
                                       -636699.05968218599,
                                       -235804.7133521256},
                .heat_capacity_v = 527.00805802225477,
                .heat_capacity_p = 668.35392253085979,
                .sound_speed = 563.67354523170297}},
    {.rho = {10, 5, 2},
     .T = 1000,
     .values = {.pressure = 141345.86450860507,
                .helmholtz_energy = -5878871.8291028431,
                .entropy = 4197.0251572265452,
                .internal_energy = -1681846.6718762983,
                .enthalpy = -1540500.8073676932,
                .chemical_potential = {-208242.10146522769,
                                       -636699.09243063862,
                                       -235804.74389438436},
                .heat_capacity_v = 527.00807311441679,
                .heat_capacity_p = 668.35393762302181,
                .sound_speed = 563.67357792870757}},
    {.rho = {10, 5, 2},
     .T = 1000.0001220703125,
     .values = {.pressure = 141345.88176273892,
                .helmholtz_energy = -5878872.3292369181,
                .entropy = 4197.0252195318517,
                .internal_energy = -1681846.5973728858,
                .enthalpy = -1540500.7156101468,
                .chemical_potential = {-208242.1282797945,
                                       -636699.12316058937,
                                       -235804.77443664349},
                .heat_capacity_v = 528.26371152997274,
                .heat_capacity_p = 669.60957603857685,
                .sound_speed = 563.53192118824506}},
    {.rho = {0, 8, 1},
     .T = 1200,
     .values = {.pressure = 89796.196276054994,
                .helmholtz_energy = -5875405.4026415115,
                .entropy = 2519.2921027313027,
                .internal_energy = -2852254.879363948,
                .enthalpy = -2762458.6830878933,
                .chemical_potential = {absent_potential<Real>(-975147.90784007474, 1200),
                                       -686542.86226933496,
                                       -293266.30821077852},
                .heat_capacity_v = 411.36401177024021,
                .heat_capacity_p = 486.19417533361877,
                .sound_speed = 525.66951543998846}},
    {.rho = {4, 0, 6},
     .T = 1477.9998779296875,
     .values = {.pressure = 122887.74734681439,
                .helmholtz_energy = -3501814.1998605207,
                .entropy = 2549.6274312542391,
                .internal_energy = 266534.83229942736,
                .enthalpy = 389422.57964624173,
                .chemical_potential = {-327827.51886334887,
                                       absent_potential<Real>(-1650602.0084212953,
                                                             1477.9998779296875),
                                       -344602.72951005178},
                .heat_capacity_v = 275.67627382752198,
                .heat_capacity_p = 358.82090000905436,
                .sound_speed = 725.30977319740032}},
    {.rho = {4, 0, 6},
     .T = 1478,
     .values = {.pressure = 122887.7574963049,
                .helmholtz_energy = -3501814.5110943392,
                .entropy = 2549.6274540227714,
                .internal_energy = 266534.86595131748,
                .enthalpy = 389422.62344762241,
                .chemical_potential = {-327827.54803264432,
                                       absent_potential<Real>(-1650602.116221888, 1478),
                                       -344602.7602445762},
                .heat_capacity_v = 275.67627951748267,
                .heat_capacity_p = 358.82090569901504,
                .sound_speed = 725.30980141518944}},
    {.rho = {4, 0, 6},
     .T = 1478.0001220703125,
     .values = {.pressure = 122887.76764579539,
                .helmholtz_energy = -3501814.8228861718,
                .entropy = 2549.6274771938524,
                .internal_energy = 266534.89964016463,
                .enthalpy = 389422.66728595999,
                .chemical_potential = {-327827.57720193977,
                                       absent_potential<Real>(-1650602.2240224811,
                                                             1478.0001220703125),
                                       -344602.79107210279},
                .heat_capacity_v = 274.82261270757709,
                .heat_capacity_p = 357.96723888910947,
                .sound_speed = 725.57081172473738}},
    {.rho = {3, 2, 1},
     .T = 2500,
     .values = {.pressure = 124716.93927229859,
                .helmholtz_energy = -4724292.2535085557,
                .entropy = 1743.0615661661031,
                .internal_energy = -366638.33809329878,
                .enthalpy = -241921.39882100018,
                .chemical_potential = {-585957.97493479366,
                                       -1097042.4298820463,
                                       -647616.52966778376},
                .heat_capacity_v = 221.80618349800258,
                .heat_capacity_p = 271.69295920692156,
                .sound_speed = 865.2433628816492}},
}};

}  // namespace nasa_7_reference
