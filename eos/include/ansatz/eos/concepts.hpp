/// @file
/// What `ansatz::eos` needs from a model of a fluid. A type that satisfies a concept here can be
/// used without a change to `ansatz::eos`.
#pragma once

#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace ansatz::eos {

namespace detail {

template <class M, class Real>
concept HasHelmholtzDensity =
    requires(const M& model, const linalg::SmallVector<Real, M::component_count>& rho, Real T) {
      { model.helmholtz_density(rho, T) } -> std::same_as<Real>;
    };

template <class M, class Real>
concept HasValidStates =
    requires(const M& model, const linalg::SmallVector<Real, M::component_count>& rho, Real T) {
      model.is_valid(rho, T);
    };

} // namespace detail

/// A fluid, or a part of its energy, that is described by its Helmholtz energy.
///
/// - `component_count` is the number of species, a constant known at compile time.
/// - `helmholtz_density(rho, T)` is the Helmholtz energy per volume [J/m^3], from the concentration
///   of each species [mol/m^3] and the temperature [K]. It is a template over the type of number:
///
/// ```cpp
/// template <core::Number Real>
/// ANSATZ_FUNCTION Real helmholtz_density(const linalg::SmallVector<Real, N>& rho, Real T) const;
/// ```
///
/// All properties are derivatives of this function. It must follow the rules for kernels, see
/// `ansatz::core::Simd`, and have finite derivatives where a species is absent, see
/// `ansatz/core/derivatives.hpp`.
///
/// A model that only describes some states also has a function that tells which. It returns the type
/// of `T > 0`, one answer for each lane, and `EquationOfState::is_valid` calls it:
///
/// ```cpp
/// template <core::Number Real>
/// ANSATZ_FUNCTION auto is_valid(const linalg::SmallVector<Real, N>& rho, const Real& T) const;
/// ```
///
/// Test that it is called: one that needs other arguments, or is not `const`, is ignored, and every
/// state counts as valid.
///
/// @tparam M Type of the model.
template <class M>
concept HelmholtzModel = requires {
  typename std::integral_constant<std::size_t, M::component_count>;
  requires(std::integral_constant<std::size_t, M::component_count>::value > 0);
} && detail::HasHelmholtzDensity<M, double> && detail::HasHelmholtzDensity<M, core::Simd<double>>;

/// The ideal part of a fluid: its Helmholtz energy if the molecules did not interact.
///
/// Its Helmholtz energy must contain \f$R T \sum_i \rho_i \ln \rho_i\f$, and for the rest be
/// proportional to the concentrations. The pressure is then \f$R T \sum_i \rho_i\f$, and is
/// calculated from this formula.
///
/// - `molar_masses()` is the mass of a mole of each species [kg/mol], as
///   `ansatz::linalg::SmallVector` of `double`.
///
/// @tparam M Type of the model.
template <class M>
concept IdealModel = HelmholtzModel<M> && requires(const M& model) {
  {
    model.molar_masses()
  } -> std::convertible_to<linalg::SmallVector<double, M::component_count>>;
};

} // namespace ansatz::eos
