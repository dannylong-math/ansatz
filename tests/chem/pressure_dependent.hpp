// Reactions between the species of hydrogen.hpp whose rate constants depend on the pressure.
//
// The numbers are made up: they are of the size that such reactions have, and make every kind of
// rate constant change between its limits at ordinary pressures.
#pragma once

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/falloff.hpp>
#include <ansatz/chem/mechanism.hpp>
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
  };
}

}  // namespace pressure_dependent
