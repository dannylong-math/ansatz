// Reactions between the species of hydrogen.hpp whose rate constants depend on the pressure.
//
// The numbers are made up: they are of the size that such reactions have, and make rate
// constants change between their limits at ordinary pressures.
#pragma once

#include <ansatz/chem/arrhenius.hpp>
#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/falloff.hpp>
#include <ansatz/chem/mechanism.hpp>

#include "hydrogen.hpp"

namespace pressure_dependent {

namespace chem = ansatz::chem;
using hydrogen::H;
using hydrogen::H2O;
using hydrogen::OH;

inline const chem::Lindemann lindemann({
    .low = {.A = 2.2e10, .b = -2},
    .high = {.A = 1e8, .b = -0.3, .Ea = 500},
});

inline auto mechanism() {
  using chem::M;
  using chem::reaction;
  return chem::Mechanism{reaction<H + OH (+M) <=> H2O (+M)>(lindemann, {{H2O, 6}})};
}

}  // namespace pressure_dependent
