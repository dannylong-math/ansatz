// The first eight reactions of a mechanism for hydrogen, and data of the species.
//
// Everything is from two reports of NASA, whose works are free to use:
//
// - The rate constants and the efficiencies of M: reactions 1 to 8 in table I of C. J. Jachimowski,
//   An Analytical Study of the Hydrogen-Air Reaction Mechanism With Application to Scramjet
//   Combustion, NASA TP-2791, 1988, https://ntrs.nasa.gov/citations/19880006464. The table uses
//   cm^3, mol, s and cal.
// - The NASA-9 polynomials, copied by a program from appendix D of B. J. McBride, M. J. Zehe and
//   S. Gordon, NASA Glenn Coefficients for Calculating Thermodynamic Properties of Individual
//   Species, NASA/TP-2002-211556, 2002, https://ntrs.nasa.gov/citations/20020085330. Entropies
//   belong to a standard pressure of 1 bar.
#pragma once

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/mechanism.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/nasa_9.hpp>
#include <ansatz/eos/van_der_waals.hpp>
#include <array>

namespace hydrogen {

namespace chem = ansatz::chem;
namespace eos = ansatz::eos;

const auto [H2, O2, H2O, OH, H, O, N2] = chem::species<7>();

inline auto mechanism() {
  using chem::Arrhenius;
  using chem::M;
  using chem::reaction;
  constexpr double cm3 = 1e-6;  // [m^3]
  constexpr double cm6 = cm3 * cm3;
  constexpr double cal = 4.184;  // [J]
  return chem::Mechanism{
      reaction<H2 + O2 <=> 2 * OH>(Arrhenius({.A = 1.70e13 * cm3, .Ea = 48000 * cal})),
      reaction<H + O2 <=> OH + O>(Arrhenius({.A = 2.60e14 * cm3, .Ea = 16800 * cal})),
      reaction<O + H2 <=> OH + H>(Arrhenius({.A = 1.80e10 * cm3, .b = 1, .Ea = 8900 * cal})),
      reaction<OH + H2 <=> H2O + H>(Arrhenius({.A = 2.20e13 * cm3, .Ea = 5150 * cal})),
      reaction<2 * OH <=> H2O + O>(Arrhenius({.A = 6.30e12 * cm3, .Ea = 1090 * cal})),
      reaction<H + OH + M <=> H2O + M>(Arrhenius({.A = 2.20e22 * cm6, .b = -2}), {{H2O, 6}}),
      reaction<2 * H + M <=> H2 + M>(Arrhenius({.A = 6.40e17 * cm6, .b = -1}), {{H2, 2}, {H2O, 6}}),
      reaction<H + O + M <=> OH + M>(Arrhenius({.A = 6.00e16 * cm6, .b = -0.6}), {{H2O, 5}}),
  };
}

// How many atoms of hydrogen, oxygen and nitrogen each species has.
inline constexpr std::array<std::array<int, 7>, 3> atoms{
    {{2, 0, 2, 1, 1, 0, 0}, {0, 2, 1, 1, 0, 1, 0}, {0, 0, 0, 0, 0, 0, 2}}};

inline constexpr std::array<eos::Nasa9Species<2>, 7> species{{
    // H2
    {.molar_mass = 0.00201588,
     .temperatures = {200, 1000, 6000},
     .coefficients = {{{40783.2321, -800.918604, 8.21470201, -0.01269714457, 1.753605076e-05,
                        -1.20286027e-08, 3.36809349e-12, 2682.484665, -30.43788844},
                       {560812.801, -837.150474, 2.975364532, 0.001252249124, -3.74071619e-07,
                        5.9366252e-11, -3.6069941e-15, 5339.82441, -2.202774769}}}},
    // O2
    {.molar_mass = 0.0319988,
     .temperatures = {200, 1000, 6000},
     .coefficients = {{{-34255.6342, 484.700097, 1.119010961, 0.00429388924, -6.83630052e-07,
                        -2.0233727e-09, 1.039040018e-12, -3391.45487, 18.4969947},
                       {-1037939.022, 2344.830282, 1.819732036, 0.001267847582, -2.188067988e-07,
                        2.053719572e-11, -8.19346705e-16, -16890.10929, 17.38716506}}}},
    // H2O
    {.molar_mass = 0.01801528,
     .temperatures = {200, 1000, 6000},
     .coefficients = {{{-39479.6083, 575.573102, 0.931782653, 0.00722271286, -7.34255737e-06,
                        4.95504349e-09, -1.336933246e-12, -33039.7431, 17.24205775},
                       {1034972.096, -2412.698562, 4.64611078, 0.002291998307, -6.83683048e-07,
                        9.42646893e-11, -4.82238053e-15, -13842.86509, -7.97814851}}}},
    // OH
    {.molar_mass = 0.01700734,
     .temperatures = {200, 1000, 6000},
     .coefficients = {{{-1998.85899, 93.0013616, 3.050854229, 0.001529529288, -3.157890998e-06,
                        3.31544618e-09, -1.138762683e-12, 2991.214235, 4.67411079},
                       {1017393.379, -2509.957276, 5.11654786, 0.000130529993, -8.28432226e-08,
                        2.006475941e-11, -1.556993656e-15, 20196.40206, -11.01282337}}}},
    // H
    {.molar_mass = 0.00100794,
     .temperatures = {200, 1000, 6000},
     .coefficients = {{{0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 25473.70801, -0.446682853},
                       {60.7877425, -0.1819354417, 2.500211817, -1.226512864e-07, 3.73287633e-11,
                        -5.68774456e-15, 3.410210197e-19, 25474.86398, -0.448191777}}}},
    // O
    {.molar_mass = 0.0159994,
     .temperatures = {200, 1000, 6000},
     .coefficients = {{{-7953.6113, 160.7177787, 1.966226438, 0.00101367031, -1.110415423e-06,
                        6.5175075e-10, -1.584779251e-13, 28403.62437, 8.40424182},
                       {261902.0262, -729.872203, 3.31717727, -0.000428133436, 1.036104594e-07,
                        -9.43830433e-12, 2.725038297e-16, 33924.2806, -0.667958535}}}},
    // N2
    {.molar_mass = 0.0280134,
     .temperatures = {200, 1000, 6000},
     .coefficients = {{{22103.71497, -381.846182, 6.08273836, -0.00853091441, 1.384646189e-05,
                        -9.62579362e-09, 2.519705809e-12, 710.846086, -10.76003744},
                       {587712.406, -2239.249073, 6.06694922, -0.00061396855, 1.491806679e-07,
                        -1.923105485e-11, 1.061954386e-15, 12832.10415, -15.86640027}}}},
}};

inline auto ideal_gas() { return eos::EquationOfState{eos::Nasa9{species}}; }

// Critical points of the stable molecules. Those of OH, H and O are made up.
inline constexpr std::array<eos::VanDerWaalsSpecies, 7> critical_points{{
    {.critical_temperature = 33.145, .critical_pressure = 1.2964e+06},   // H2
    {.critical_temperature = 154.581, .critical_pressure = 5.043e+06},   // O2
    {.critical_temperature = 647.096, .critical_pressure = 2.2064e+07},  // H2O
    {.critical_temperature = 400, .critical_pressure = 1.5e+07},         // OH
    {.critical_temperature = 30, .critical_pressure = 2e+06},            // H
    {.critical_temperature = 100, .critical_pressure = 6e+06},           // O
    {.critical_temperature = 126.192, .critical_pressure = 3.3958e+06},  // N2
}};

inline auto real_gas() {
  return eos::EquationOfState{eos::Nasa9{species}, eos::VanDerWaals{critical_points}};
}

}  // namespace hydrogen
