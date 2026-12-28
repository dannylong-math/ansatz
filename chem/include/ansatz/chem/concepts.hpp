/// @file
/// What `ansatz::chem` needs from an equation of state.
#pragma once

#include <ansatz/core/simd.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <concepts>
#include <cstddef>

namespace ansatz::chem {

namespace detail {

template <class Gas, class Real>
concept HasChemicalPotentials = requires(
    const Gas& gas, const linalg::SmallVector<Real, Gas::component_count>& rho, Real T) {
  {
    gas.evaluate(eos::prop::chemical_potential_without_log, rho, T).chemical_potential_without_log()
  } -> std::convertible_to<linalg::SmallVector<Real, Gas::component_count>>;
  {
    gas.evaluate(eos::prop::residual_chemical_potential, rho, T).residual_chemical_potential()
  } -> std::convertible_to<linalg::SmallVector<Real, Gas::component_count>>;
};

template <class Gas, class Real>
concept HasPressure =
    requires(const Gas& gas, const linalg::SmallVector<Real, Gas::component_count>& rho, Real T) {
      { gas.evaluate(eos::prop::pressure, rho, T).pressure() } -> std::convertible_to<Real>;
    };

} // namespace detail

/// A gas or another fluid, whose chemical potentials drive the reactions.
///
/// - `component_count` is the number of species, a constant known at compile time.
/// - `evaluate(wanted, rho, T)` returns the properties asked for by tags of `ansatz::eos::prop`:
///   `chemical_potential_without_log`, `residual_chemical_potential`, or both. For a mechanism with
///   a rate constant such as `Plog`, also `pressure`, together with them.
///
/// Every `ansatz::eos::EquationOfState` is one.
///
/// @tparam Gas Type of the fluid.
template <class Gas>
concept ThermoModel = detail::HasChemicalPotentials<Gas, double> &&
                      detail::HasChemicalPotentials<Gas, core::Simd<double>>;

} // namespace ansatz::chem
