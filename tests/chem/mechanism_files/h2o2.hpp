// h2o2.yaml, phase ohmech: 10 species and 29 reactions, in SI units.
//
// Written by tools/mechanism/convert.py of ansatz. Run it again instead of changing this file.
#pragma once

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/falloff.hpp>
#include <ansatz/chem/mechanism.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/nasa_7.hpp>

#include <array>
#include <string_view>

namespace h2o2 {

namespace chem = ::ansatz::chem;
namespace eos = ::ansatz::eos;

// Names of the species in the source, in the order of the concentrations.
inline constexpr std::array<std::string_view, 10> species_names{
    "H2", "H", "O", "O2", "OH", "H2O", "HO2", "H2O2", "AR", "N2"};

// The species for equations.
inline constexpr chem::Species<0, 10> H2;
inline constexpr chem::Species<1, 10> H;
inline constexpr chem::Species<2, 10> O;
inline constexpr chem::Species<3, 10> O2;
inline constexpr chem::Species<4, 10> OH;
inline constexpr chem::Species<5, 10> H2O;
inline constexpr chem::Species<6, 10> HO2;
inline constexpr chem::Species<7, 10> H2O2;
inline constexpr chem::Species<8, 10> AR;
inline constexpr chem::Species<9, 10> N2;

inline constexpr std::array<eos::Nasa7Species, 10> species_data{{
    // H2
    {.molar_mass = 0.002016,
     .reference_pressure = 101325,
     .temperatures = {200, 1000, 3500},
     .coefficients = {{{2.34433112, 0.00798052075, -1.9478151e-5, 2.01572094e-8, -7.37611761e-12,
                        -917.935173, 0.683010238},
                       {3.3372792, -4.94024731e-5, 4.99456778e-7, -1.79566394e-10, 2.00255376e-14,
                        -950.158922, -3.20502331}}}},
    // H
    {.molar_mass = 0.001008,
     .reference_pressure = 101325,
     .temperatures = {200, 1000, 3500},
     .coefficients = {{{2.5, 7.05332819e-13, -1.99591964e-15, 2.30081632e-18, -9.27732332e-22,
                        25473.6599, -0.446682853},
                       {2.50000001, -2.30842973e-11, 1.61561948e-14, -4.73515235e-18,
                        4.98197357e-22, 25473.6599, -0.446682914}}}},
    // O
    {.molar_mass = 0.015999,
     .reference_pressure = 101325,
     .temperatures = {200, 1000, 3500},
     .coefficients = {{{3.1682671, -0.00327931884, 6.64306396e-6, -6.12806624e-9, 2.11265971e-12,
                        29122.2592, 2.05193346},
                       {2.56942078, -8.59741137e-5, 4.19484589e-8, -1.00177799e-11, 1.22833691e-15,
                        29217.5791, 4.78433864}}}},
    // O2
    {.molar_mass = 0.031998,
     .reference_pressure = 101325,
     .temperatures = {200, 1000, 3500},
     .coefficients = {{{3.78245636, -0.00299673416, 9.84730201e-6, -9.68129509e-9, 3.24372837e-12,
                        -1063.94356, 3.65767573},
                       {3.28253784, 0.00148308754, -7.57966669e-7, 2.09470555e-10, -2.16717794e-14,
                        -1088.45772, 5.45323129}}}},
    // OH
    {.molar_mass = 0.017007,
     .reference_pressure = 101325,
     .temperatures = {200, 1000, 3500},
     .coefficients = {{{3.99201543, -0.00240131752, 4.61793841e-6, -3.88113333e-9, 1.3641147e-12,
                        3615.08056, -0.103925458},
                       {3.09288767, 0.000548429716, 1.26505228e-7, -8.79461556e-11, 1.17412376e-14,
                        3858.657, 4.4766961}}}},
    // H2O
    {.molar_mass = 0.018015,
     .reference_pressure = 101325,
     .temperatures = {200, 1000, 3500},
     .coefficients = {{{4.19864056, -0.0020364341, 6.52040211e-6, -5.48797062e-9, 1.77197817e-12,
                        -30293.7267, -0.849032208},
                       {3.03399249, 0.00217691804, -1.64072518e-7, -9.7041987e-11, 1.68200992e-14,
                        -30004.2971, 4.9667701}}}},
    // HO2
    {.molar_mass = 0.033006,
     .reference_pressure = 101325,
     .temperatures = {200, 1000, 3500},
     .coefficients = {{{4.30179801, -0.00474912051, 2.11582891e-5, -2.42763894e-8, 9.29225124e-12,
                        294.80804, 3.71666245},
                       {4.0172109, 0.00223982013, -6.3365815e-7, 1.1424637e-10, -1.07908535e-14,
                        111.856713, 3.78510215}}}},
    // H2O2
    {.molar_mass = 0.034014,
     .reference_pressure = 101325,
     .temperatures = {200, 1000, 3500},
     .coefficients = {{{4.27611269, -0.000542822417, 1.67335701e-5, -2.15770813e-8, 8.62454363e-12,
                        -17702.5821, 3.43505074},
                       {4.16500285, 0.00490831694, -1.90139225e-6, 3.71185986e-10, -2.87908305e-14,
                        -17861.7877, 2.91615662}}}},
    // AR
    {.molar_mass = 0.03995,
     .reference_pressure = 101325,
     .temperatures = {300, 1000, 5000},
     .coefficients = {{{2.5, 0, 0, 0, 0, -745.375, 4.366},
                       {2.5, 0, 0, 0, 0, -745.375, 4.366}}}},
    // N2
    {.molar_mass = 0.028014,
     .reference_pressure = 101325,
     .temperatures = {300, 1000, 5000},
     .coefficients = {{{3.298677, 0.0014082404, -3.963222e-6, 5.641515e-9, -2.444854e-12,
                        -1020.8999, 3.950372},
                       {2.92664, 0.0014879768, -5.68476e-7, 1.0097038e-10, -6.753351e-15, -922.7977,
                        5.980528}}}},
}};

// The gas without interactions of its molecules.
inline auto ideal_gas() { return eos::EquationOfState{eos::Nasa7{species_data}}; }

inline auto mechanism() {
  using chem::M;
  using chem::reaction;
  return chem::Mechanism{
      // 2 O + M <=> O2 + M
      reaction<2 * O + M <=> O2 + M>(
          chem::Arrhenius({.A = 1.2e5, .b = -1}),
          {{H2, 2.4}, {H2O, 15.4}, {AR, 0.83}}),
      // O + H + M <=> OH + M
      reaction<O + H + M <=> OH + M>(
          chem::Arrhenius({.A = 5e5, .b = -1}),
          {{H2, 2}, {H2O, 6}, {AR, 0.7}}),
      // O + H2 <=> H + OH
      reaction<O + H2 <=> H + OH>(chem::Arrhenius({.A = 0.0387, .b = 2.7, .Ea = 26191.84})),
      // O + HO2 <=> OH + O2
      reaction<O + HO2 <=> OH + O2>(chem::Arrhenius({.A = 2e7})),
      // O + H2O2 <=> OH + HO2
      reaction<O + H2O2 <=> OH + HO2>(chem::Arrhenius({.A = 9.63, .b = 2, .Ea = 16736})),
      // H + O2 + M <=> HO2 + M
      reaction<H + O2 + M <=> HO2 + M>(
          chem::Arrhenius({.A = 2.8e6, .b = -0.86}),
          {{O2, 0}, {H2O, 0}, {AR, 0}, {N2, 0}}),
      // H + 2 O2 <=> HO2 + O2
      reaction<H + 2 * O2 <=> HO2 + O2>(chem::Arrhenius({.A = 2.08e7, .b = -1.24})),
      // H + O2 + H2O <=> HO2 + H2O
      reaction<H + O2 + H2O <=> HO2 + H2O>(chem::Arrhenius({.A = 1.126e7, .b = -0.76})),
      // H + O2 + N2 <=> HO2 + N2
      reaction<H + O2 + N2 <=> HO2 + N2>(chem::Arrhenius({.A = 2.6e7, .b = -1.24})),
      // H + O2 + AR <=> HO2 + AR
      reaction<H + O2 + AR <=> HO2 + AR>(chem::Arrhenius({.A = 7e5, .b = -0.8})),
      // H + O2 <=> O + OH
      reaction<H + O2 <=> O + OH>(chem::Arrhenius({.A = 2.65e10, .b = -0.6707, .Ea = 71299.544})),
      // 2 H + M <=> H2 + M
      reaction<2 * H + M <=> H2 + M>(
          chem::Arrhenius({.A = 1e6, .b = -1}),
          {{H2, 0}, {H2O, 0}, {AR, 0.63}}),
      // 2 H + H2 <=> 2 H2
      reaction<2 * H + H2 <=> 2 * H2>(chem::Arrhenius({.A = 9e4, .b = -0.6})),
      // 2 H + H2O <=> H2 + H2O
      reaction<2 * H + H2O <=> H2 + H2O>(chem::Arrhenius({.A = 6e7, .b = -1.25})),
      // H + OH + M <=> H2O + M
      reaction<H + OH + M <=> H2O + M>(
          chem::Arrhenius({.A = 2.2e10, .b = -2}),
          {{H2, 0.73}, {H2O, 3.65}, {AR, 0.38}}),
      // H + HO2 <=> O + H2O
      reaction<H + HO2 <=> O + H2O>(chem::Arrhenius({.A = 3.97e6, .Ea = 2807.464})),
      // H + HO2 <=> O2 + H2
      reaction<H + HO2 <=> O2 + H2>(chem::Arrhenius({.A = 4.48e7, .Ea = 4468.512})),
      // H + HO2 <=> 2 OH
      reaction<H + HO2 <=> 2 * OH>(chem::Arrhenius({.A = 8.4e7, .Ea = 2656.84})),
      // H + H2O2 <=> HO2 + H2
      reaction<H + H2O2 <=> HO2 + H2>(chem::Arrhenius({.A = 12.1, .b = 2, .Ea = 21756.8})),
      // H + H2O2 <=> OH + H2O
      reaction<H + H2O2 <=> OH + H2O>(chem::Arrhenius({.A = 1e7, .Ea = 15062.4})),
      // OH + H2 <=> H + H2O
      reaction<OH + H2 <=> H + H2O>(chem::Arrhenius({.A = 216, .b = 1.51, .Ea = 14351.12})),
      // 2 OH (+M) <=> H2O2 (+M)
      reaction<2 * OH (+M) <=> H2O2 (+M)>(
          chem::Troe({.low = {.A = 2.3e6, .b = -0.9, .Ea = -7112.8},
                      .high = {.A = 7.4e7, .b = -0.37},
                      .a = 0.7346, .T3 = 94, .T1 = 1756, .T2 = 5182}),
          {{H2, 2}, {H2O, 6}, {AR, 0.7}}),
      // 2 OH <=> O + H2O
      reaction<2 * OH <=> O + H2O>(chem::Arrhenius({.A = 0.0357, .b = 2.4, .Ea = -8828.24})),
      // OH + HO2 <=> O2 + H2O
      reaction<OH + HO2 <=> O2 + H2O>(chem::Arrhenius({.A = 1.45e7, .Ea = -2092})),
      // OH + H2O2 <=> HO2 + H2O
      reaction<OH + H2O2 <=> HO2 + H2O>(chem::Arrhenius({.A = 2e6, .Ea = 1786.568})),
      // OH + H2O2 <=> HO2 + H2O
      reaction<OH + H2O2 <=> HO2 + H2O>(chem::Arrhenius({.A = 1.7e12, .Ea = 123051.44})),
      // 2 HO2 <=> O2 + H2O2
      reaction<2 * HO2 <=> O2 + H2O2>(chem::Arrhenius({.A = 1.3e5, .Ea = -6819.92})),
      // 2 HO2 <=> O2 + H2O2
      reaction<2 * HO2 <=> O2 + H2O2>(chem::Arrhenius({.A = 4.2e8, .Ea = 50208})),
      // OH + HO2 <=> O2 + H2O
      reaction<OH + HO2 <=> O2 + H2O>(chem::Arrhenius({.A = 5e9, .Ea = 72508.72})),
  };
}

}  // namespace h2o2
