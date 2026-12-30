/// @file
/// Finds mistakes in a mechanism with the molar masses of its species.
#pragma once

#include <ansatz/chem/equation.hpp>
#include <ansatz/chem/mechanism.hpp>
#include <ansatz/core/error.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <string>

namespace ansatz::chem {

namespace detail {

// One side of an equation. The library does not know the names of species, only their places.
template <std::size_t N, ThirdBody third_body>
std::string describe(const Equation<N, third_body>& equation, const std::array<int, N>& counts) {
  std::string text;
  for (std::size_t i = 0; i < N; ++i) {
    if (counts[i] == 0) continue;
    if (!text.empty()) text += " + ";
    if (counts[i] > 1) text += std::to_string(counts[i]) + " * ";
    text += "[" + std::to_string(i) + "]";
  }
  if (equation.is_falloff) return text + " (+M)";
  return equation.has_third_body ? text + " + M" : text;
}

} // namespace detail

/// Stops if a reaction has another mass on its left side than on its right.
///
/// Call it once, before the first rates are calculated. It finds two mistakes that would otherwise
/// give wrong rates without any error: an equation with too many or too few atoms, and a gas whose
/// species are in another order than those of the mechanism.
///
/// ```cpp
/// chem::check_masses(mechanism, gas);
/// ```
///
/// The masses may differ by a relative error of 1e-4, as tables round them. So it cannot tell apart
/// species with the same molar mass, such as isomers, or with almost the same, such as N2 and CO.
/// A species that is in no reaction is not checked.
///
/// @tparam Gas Type of the equation of state.
/// @param mechanism The reactions.
/// @param gas The equation of state for which their rates will be calculated. Its `molar_masses()`
///   are in kg/mol.
/// @throws core::FatalError For the first reaction whose sides differ. The message names it by its
///   place in the mechanism, from 1, and its species by their places among the concentrations, from
///   0.
template <class First, class... Others, class Gas>
  requires(Gas::component_count == First::species_count)
void check_masses([[maybe_unused]] const Mechanism<First, Others...>& mechanism, const Gas& gas) {
  std::size_t place = 0;
  const auto check = [&](const auto& equation) {
    ++place;
    double left = 0;
    double right = 0;
    for (std::size_t i = 0; i < Gas::component_count; ++i) {
      left += equation.reactants.counts[i] * gas.molar_masses()[i];
      right += equation.products.counts[i] * gas.molar_masses()[i];
    }
    if (std::abs(left - right) <= 1e-4 * left) return;
    core::fatal("reaction " + std::to_string(place) + ", " +
                detail::describe(equation, equation.reactants.counts) +
                (equation.is_one_way ? " >= " : " <=> ") +
                detail::describe(equation, equation.products.counts) + ", turns " +
                std::to_string(left) + " kg/mol into " + std::to_string(right) +
                " kg/mol. Either its atoms are not balanced, or the gas does not have its species "
                "in the same order as the mechanism. [0] is the first species");
  };
  check(First::equation);
  (check(Others::equation), ...);
}

} // namespace ansatz::chem
