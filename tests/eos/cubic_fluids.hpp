// Fluids with a cubic equation of state, made of the molecules in real_molecules.hpp.
#pragma once

#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/peng_robinson.hpp>
#include <ansatz/eos/van_der_waals.hpp>
#include <ansatz/linalg/small_matrix.hpp>

#include <array>
#include <cstddef>

#include "fugacity_reference.hpp"
#include "real_molecules.hpp"

namespace cubic_fluids {

namespace eos = ansatz::eos;
using ansatz::linalg::SmallMatrix;
using real_molecules::Molecule;

// The ideal part of the mixture, and that of carbon dioxide for a single species.
template <std::size_t N>
auto ideal_part() {
  if constexpr (N == 1) {
    return eos::ConstantHeatCapacity{std::array{fugacity_reference::species[2]}};
  } else {
    return eos::ConstantHeatCapacity{fugacity_reference::species};
  }
}

template <std::size_t N>
auto van_der_waals(const std::array<Molecule, N>& molecules,
                   const SmallMatrix<double, N, N>& pairs = {}) {
  std::array<eos::VanDerWaalsSpecies, N> species;
  for (std::size_t i = 0; i < N; ++i) {
    species[i] = {.critical_temperature = molecules[i].critical_temperature,
                  .critical_pressure = molecules[i].critical_pressure};
  }
  return eos::EquationOfState{ideal_part<N>(), eos::VanDerWaals{species, pairs}};
}
inline auto van_der_waals(const Molecule& molecule) { return van_der_waals(std::array{molecule}); }

template <std::size_t N>
auto peng_robinson(const std::array<Molecule, N>& molecules,
                   const SmallMatrix<double, N, N>& pairs = {}) {
  std::array<eos::PengRobinsonSpecies, N> species;
  for (std::size_t i = 0; i < N; ++i) {
    species[i] = {.critical_temperature = molecules[i].critical_temperature,
                  .critical_pressure = molecules[i].critical_pressure,
                  .acentric_factor = molecules[i].acentric_factor};
  }
  return eos::EquationOfState{ideal_part<N>(), eos::PengRobinson{species, pairs}};
}
inline auto peng_robinson(const Molecule& molecule) { return peng_robinson(std::array{molecule}); }

}  // namespace cubic_fluids
