// Reactions between the species of hydrogen.hpp whose rate constants depend on the pressure.
//
// The numbers are made up: they are of the size that such reactions have, and make every kind of
// rate constant change between its limits at ordinary pressures.
#pragma once

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/falloff.hpp>
#include <ansatz/chem/mechanism.hpp>
#include <ansatz/chem/plog.hpp>
#include <array>
#include <initializer_list>

#include "hydrogen.hpp"

namespace pressure_dependent {

namespace chem = ansatz::chem;
using hydrogen::H;
using hydrogen::H2;
using hydrogen::H2O;
using hydrogen::N2;
using hydrogen::O;
using hydrogen::O2;
using hydrogen::OH;

inline const chem::Lindemann lindemann({
    .low = {.A = 2.2e10, .b = -2},
    .high = {.A = 1e8, .b = -0.3, .Ea = 500},
});
inline const chem::Troe troe_3({
    .low = {.A = 6.4e5, .b = -1},
    .high = {.A = 1.5e6, .b = 0.1, .Ea = 2000},
    .a = 0.6,
    .T3 = 150,
    .T1 = 2000,
});
inline const chem::Troe troe_4({
    .low = {.A = 6e4, .b = -0.6, .Ea = 3000},
    .high = {.A = 5e5, .b = 0.2, .Ea = 1000},
    .a = 0.735,
    .T3 = 94,
    .T1 = 1756,
    .T2 = 5182,
});

// Temperatures as in published tables, which turn terms of Troe's formula off or make them
// constant. With both limits 1, k is the rate constant at 1000 K and 2 mol/m^3 of M, by a program
// with 50 digits, followed by its slopes.
struct ExtremeTroe {
  chem::TroeData data;
  double k;
  double by_T;
  double by_M;
};
inline constexpr chem::ArrheniusData one{.A = 1};
inline constexpr std::array extreme_troe{
    ExtremeTroe{{.low = one, .high = one, .a = 0.5, .T3 = 1e-30, .T1 = 1e30},
                0.33527331393370711,
                0,
                0.06414089378952519},
    ExtremeTroe{{.low = one, .high = one, .a = -73.9, .T3 = -10200, .T1 = -9147},
                0.13074693234358658,
                -5.8227076131292301e-4,
                0.035233190873793495},
    ExtremeTroe{{.low = one, .high = one, .a = 0.9, .T3 = 2500, .T1 = 1300, .T2 = 1e99},
                0.32498338478351937,
                -2.2415314131215527e-4,
                0.0630358499262874},
    ExtremeTroe{{.low = one, .high = one, .a = 0.5, .T3 = 1e-99, .T1 = 300},
                0.019777203294130628,
                -5.2310906484513756e-5,
                0.0070445514720485263},
    ExtremeTroe{{.low = one, .high = one, .a = 0.5, .T3 = 300, .T1 = 1e99},
                0.34682425029658785,
                -3.8561711896161349e-5,
                0.06536504168764219},
    ExtremeTroe{{.low = one, .high = one, .a = 0.5, .T3 = 1e99, .T1 = 300},
                0.34682425029658785,
                -3.8561711896161349e-5,
                0.06536504168764219},
};

inline const chem::ChemicallyActivated activated(chem::Troe({
    .low = {.A = 1.7e7, .Ea = 200000},
    .high = {.A = 3e9, .b = 0.5, .Ea = 215000},
    .a = 0.5,
    .T3 = 300,
    .T1 = 1500,
    .T2 = 4000,
}));
inline const chem::Plog plog_four({
    {.p = 1e3, .A = 1.8e3, .b = 1, .Ea = 30000},
    {.p = 1e5, .A = 1.8e4, .b = 1, .Ea = 37000},
    {.p = 1e6, .A = 2.5e5, .b = 0.8, .Ea = 42000},
    {.p = 2e8, .A = 4e5, .b = 0.9, .Ea = 47000},
});
// Constants at the same pressure are added.
inline const chem::Plog plog_sums({
    {.p = 2e4, .A = 6e5, .Ea = 4000},
    {.p = 2e4, .A = 3e2, .b = 1, .Ea = 1500},
    {.p = 3e5, .A = 5e6, .Ea = 9000},
    {.p = 3e5, .A = 4e3, .b = 0.9, .Ea = 2500},
    {.p = 3e5, .A = 20, .b = 1.5},
    {.p = 5e6, .A = 6e6, .b = 0.1, .Ea = 4500},
});

// Efficiencies if only H2O takes part in the collision.
inline const std::initializer_list<chem::Efficiency<7>> only_H2O{{H2, 0}, {O2, 0}, {OH, 0},
                                                                 {H, 0},  {O, 0},  {N2, 0}};

inline auto mechanism() {
  using chem::M;
  using chem::reaction;
  return chem::Mechanism{
      reaction<H + OH (+M) <=> H2O (+M)>(lindemann, {{H2O, 6}}),
      reaction<2 * H (+M) <=> H2 (+M)>(troe_3, {{H2, 2}, {H2O, 6}}),
      reaction<H + O (+M) <=> OH (+M)>(troe_4, only_H2O),
      reaction<O + H2 <=> OH + H>(plog_four),
      reaction<2 * OH <=> H2O + O>(plog_sums),
      reaction<H2 + O2 (+M) <=> 2 * OH (+M)>(activated),
  };
}

}  // namespace pressure_dependent
