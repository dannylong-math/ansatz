// all_kinds.yaml, phase gas: 9 species and 10 reactions, in SI units.
//
// Written by tools/mechanism/convert.py of ansatz. Run it again instead of changing this file.
#pragma once

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/falloff.hpp>
#include <ansatz/chem/mechanism.hpp>
#include <ansatz/chem/plog.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/nasa_9.hpp>

#include <array>
#include <string_view>

namespace all_kinds {

namespace chem = ::ansatz::chem;
namespace eos = ::ansatz::eos;

// Names of the species in the source, in the order of the concentrations.
inline constexpr std::array<std::string_view, 9> species_names{
    "N2", "NO", "O", "O2", "NO2", "CH2", "CH2(S)", "1-C4H8", "1_C4H8"};

// The species for equations.
inline constexpr chem::Species<0, 9> N2;
inline constexpr chem::Species<1, 9> NO;
inline constexpr chem::Species<2, 9> O;
inline constexpr chem::Species<3, 9> O2;
inline constexpr chem::Species<4, 9> NO2;
inline constexpr chem::Species<5, 9> CH2;
inline constexpr chem::Species<6, 9> CH2_S;  // CH2(S)
inline constexpr chem::Species<7, 9> _1_C4H8;  // 1-C4H8
inline constexpr chem::Species<8, 9> _1_C4H8_2;  // 1_C4H8

inline constexpr std::array<eos::Nasa9Species<3>, 9> species_data{{
    // N2
    {.molar_mass = 0.028014,
     .reference_pressure = 1e5,
     .temperatures = {300, 1000, 3000, 5000},
     .coefficients = {{{0, 0, 3.3, 0.0007, 0, 0, 0, -1000, 4},
                       {0, 0, 3.3, 0.0007, 0, 0, 0, -1000, 4},
                       {0, 0, 3.3, 0.0007, 0, 0, 0, -1000, 4}}}},
    // NO
    {.molar_mass = 0.030006,
     .reference_pressure = 1e5,
     .temperatures = {200, 1000, 3500, 6000},
     .coefficients = {{{0, 0, 4.2, -0.0046, 1.1e-5, -9.3e-9, 2.8e-12, 9871, 2.69},
                       {0, 0, 3.3, 0.0012, -4.3e-7, 6.9e-11, -4e-15, 9900, 6.4},
                       {0, 0, 3.3, 0.0012, -4.3e-7, 6.9e-11, -4e-15, 9900, 6.4}}}},
    // O
    {.molar_mass = 0.015999,
     .reference_pressure = 1e5,
     .temperatures = {250, 1000, 3000, 5000},
     .coefficients = {{{0, 0, 2.6, 0, 0, 0, 0, 2.92e4, 4.5},
                       {0, 0, 2.6, 0, 0, 0, 0, 2.92e4, 4.5},
                       {0, 0, 2.6, 0, 0, 0, 0, 2.92e4, 4.5}}}},
    // O2
    {.molar_mass = 0.031998,
     .reference_pressure = 1e5,
     .temperatures = {200, 1000, 6000, 2e4},
     .coefficients = {{{-3.4e4, 480, 1.1, 0.0043, -6.8e-7, -2e-9, 1e-12, -3400, 18.5},
                       {-1e6, 2300, 1.8, 0.0013, -2.2e-7, 2.1e-11, -8.2e-16, -1.7e4, 17.4},
                       {5e8, -2.9e5, 67, -0.0062, 3e-7, -7.4e-12, 7.3e-17, 2.3e6, -553}}}},
    // NO2
    {.molar_mass = 0.046005,
     .reference_pressure = 1e5,
     .temperatures = {200, 800, 1000, 6000},
     .coefficients = {{{0, 0, 3.9, -0.0016, 1.7e-5, -2e-8, 7.8e-12, 2900, 6.3},
                       {0, 0, 4.9, 0.0022, -8.3e-7, 1.5e-10, -1e-14, 2300, -0.1},
                       {0, 0, 4.9, 0.0022, -8.3e-7, 1.5e-10, -1e-14, 2300, -0.1}}}},
    // CH2
    {.molar_mass = 0.014027,
     .reference_pressure = 1e5,
     .temperatures = {200, 1000, 2250, 3500},
     .coefficients = {{{0, 0, 3.8, 0.00097, 2.8e-6, -3.9e-9, 1.7e-12, 4.6e4, 1.6},
                       {0, 0, 2.9, 0.0037, -1.4e-6, 2.6e-10, -1.9e-14, 4.63e4, 6.2},
                       {0, 0, 2.9, 0.0037, -1.4e-6, 2.6e-10, -1.9e-14, 4.63e4, 6.2}}}},
    // CH2(S)
    {.molar_mass = 0.014027,
     .reference_pressure = 1e5,
     .temperatures = {200, 1000, 2250, 3500},
     .coefficients = {{{0, 0, 3.8, 0.00097, 2.8e-6, -3.9e-9, 1.7e-12, 4.6e4, 1.6},
                       {0, 0, 2.9, 0.0037, -1.4e-6, 2.6e-10, -1.9e-14, 4.63e4, 6.2},
                       {0, 0, 2.9, 0.0037, -1.4e-6, 2.6e-10, -1.9e-14, 4.63e4, 6.2}}}},
    // 1-C4H8
    {.molar_mass = 0.056108,
     .reference_pressure = 1e5,
     .temperatures = {300, 1000, 3000, 5000},
     .coefficients = {{{0, 0, 9, 0.01, 0, 0, 0, -3000, 5},
                       {0, 0, 9, 0.01, 0, 0, 0, -3000, 5},
                       {0, 0, 9, 0.01, 0, 0, 0, -3000, 5}}}},
    // 1_C4H8
    {.molar_mass = 0.056108,
     .reference_pressure = 1e5,
     .temperatures = {300, 1000, 3000, 5000},
     .coefficients = {{{0, 0, 9.5, 0.01, 0, 0, 0, -4000, 4},
                       {0, 0, 9.5, 0.01, 0, 0, 0, -4000, 4},
                       {0, 0, 9.5, 0.01, 0, 0, 0, -4000, 4}}}},
}};

// The gas without interactions of its molecules.
inline auto ideal_gas() { return eos::EquationOfState{eos::Nasa9{species_data}}; }

inline auto mechanism() {
  using chem::M;
  using chem::reaction;
  return chem::Mechanism{
      // O + O + M <=> O2 + M
      reaction<2 * O + M <=> O2 + M>(
          chem::Arrhenius({.A = 1.2e5, .b = -1}),
          {{NO, 0.5}, {O, 0.5}, {O2, 2.4}, {NO2, 0.5}, {CH2, 0.5}, {CH2_S, 0}, {_1_C4H8, 0.5},
           {_1_C4H8_2, 0.5}}),
      // NO + O (+M) <=> NO2 (+M)
      reaction<NO + O (+M) <=> NO2 (+M)>(
          chem::Troe({.low = {.A = 1.1e8, .b = -1.4, .Ea = 6485.280842159527},
                      .high = {.A = 1.3e9, .b = -0.75},
                      .a = 0.6, .T3 = 100, .T1 = 1800}),
          {{N2, 0.8}}),
      // CH2(S) + NO (+N2) = CH2 + NO (+ N2)
      reaction<CH2_S + NO (+M) <=> CH2 + NO (+M)>(
          chem::Lindemann({.low = {.A = 1e5, .Ea = 8368},
                           .high = {.A = 6022140.76, .Ea = 4824.266606165501}}),
          {{NO, 0}, {O, 0}, {O2, 0}, {NO2, 0}, {CH2, 0}, {CH2_S, 0}, {_1_C4H8, 0}, {_1_C4H8_2, 0}}),
      // NO2 + O (+M) <=> NO + O2 (+M)
      reaction<NO2 + O (+M) <=> NO + O2 (+M)>(
          chem::ChemicallyActivated(chem::Troe({.low = {.A = 3.9e6, .Ea = -1000},
                                                .high = {.A = 2e10, .b = -0.5, .Ea = 1e4},
                                                .a = 0.5, .T3 = 1e-30, .T1 = 1e30, .T2 = 1000}))),
      // CH2(S) + N2 <=> CH2 + N2
      reaction<CH2_S + M <=> CH2 + M>(
          chem::Arrhenius({.A = 1.5e7, .Ea = 2494.338785445972}),
          {{N2, 0.7}, {NO, 0}, {O, 0}, {O2, 0}, {NO2, 0}, {CH2, 0}, {CH2_S, 0}, {_1_C4H8, 0},
           {_1_C4H8_2, 0}}),
      // 2 NO + O2 <=> 2 NO2
      reaction<2 * NO + O2 <=> 2 * NO2>(chem::Arrhenius({.A = 0.0012, .Ea = -4406.665187621217})),
      // 2 NO + O2 <=> 2 NO2
      reaction<2 * NO + O2 <=> 2 * NO2>(chem::Arrhenius({.A = 0.0003, .b = 0.5})),
      // NO2 + O => NO + O2
      reaction<NO2 + O >= NO + O2>(chem::Arrhenius({.A = 5e6, .Ea = 831.446261815324})),
      // CH2(S) + M => CH2 + M
      reaction<CH2_S + M >= CH2 + M>(
          chem::Arrhenius({.A = 2e6, .Ea = 2078.61565453831}),
          {{N2, 0}}),
      // 1-C4H8 <=> 1_C4H8
      reaction<_1_C4H8 <=> _1_C4H8_2>(
          chem::Plog({{.p = 10132.5, .A = 2e12, .b = 0.1, .Ea = 241119.41592644397},
                      {.p = 101325, .A = 1e13, .Ea = 245276.6472355206},
                      {.p = 1e6, .A = 1e10, .Ea = 207861.565453831},
                      {.p = 1.01325e6, .A = 5e13, .Ea = 249433.8785445972}})),
  };
}

}  // namespace all_kinds
