/// @file
/// All thermodynamic properties of a fluid from one function, its Helmholtz energy.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/concepts.hpp>
#include <ansatz/eos/energy_derivatives.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <cstddef>
#include <type_traits>

namespace ansatz::eos {

/// The residual part of an ideal gas, which is nothing.
/// @tparam N Number of species.
template <std::size_t N> struct NoResidual {
  /// Number of species.
  static constexpr std::size_t component_count = N;

  /// Helmholtz energy per volume.
  /// @tparam Real Type of the numbers.
  /// @return 0 [J/m^3].
  template <core::Number Real>
  ANSATZ_FUNCTION Real helmholtz_density(const linalg::SmallVector<Real, N>& /*rho*/,
                                         Real /*T*/) const {
    return 0;
  }
};

/// The thermodynamic properties of a fluid.
///
/// ```cpp
/// const eos::EquationOfState gas{eos::ConstantHeatCapacity{species}};
/// const auto fluid = gas.evaluate(prop::pressure + prop::internal_energy, rho, T);
/// Real p = fluid.pressure();
/// ```
///
/// The Helmholtz energy of the fluid is the sum of an ideal part and a residual part, which
/// describes how molecules interact. Without a second argument, the fluid is an ideal gas. Any type
/// that satisfies `HelmholtzModel` can be the residual part.
///
/// Properties are derivatives of this energy, exact and not finite differences. Only the pressure
/// of the ideal part, \f$R T \sum_i \rho_i\f$, comes from its formula: as a derivative, it would be
/// a small difference of large numbers. Link to the CMake target `ansatz::eos`, and build with
/// `-O1` or higher.
///
/// @tparam Ideal Type of the ideal part, such as `ConstantHeatCapacity`.
/// @tparam Residual Type of the residual part, such as `PengRobinson`.
template <IdealModel Ideal, HelmholtzModel Residual = NoResidual<Ideal::component_count>>
  requires(Ideal::component_count == Residual::component_count)
class EquationOfState {
public:
  /// Number of species.
  static constexpr std::size_t component_count = Ideal::component_count;

  /// Puts a fluid together.
  /// @param ideal Ideal part of its Helmholtz energy.
  /// @param residual Residual part.
  explicit EquationOfState(const Ideal& ideal, const Residual& residual = Residual())
      : ideal_(ideal), residual_(residual) {}

  /// Mass of one mole of each species.
  ///
  /// Mass density of species `i` divided by `molar_masses()[i]` is its molar concentration.
  ///
  /// @return Molar masses [kg/mol].
  [[nodiscard]] ANSATZ_FUNCTION linalg::SmallVector<double, component_count> molar_masses() const {
    return ideal_.molar_masses();
  }

  /// Whether the fluid can be in a state.
  ///
  /// It cannot if the temperature is not positive, if a concentration is negative, if all of them
  /// are 0, or if a number is infinite or NaN. Each part of the energy can reject more, such as
  /// molecules that are packed too densely.
  ///
  /// `evaluate` does not check this. A kernel that may meet such a state does it once, before:
  ///
  /// ```cpp
  /// if (!core::all_of(gas.is_valid(rho, T))) return core::EvaluationError::invalid_state;
  /// ```
  ///
  /// A valid state need not be stable: a real fluid might split into liquid and gas there.
  ///
  /// @tparam Real Type of the numbers.
  /// @param rho Molar concentration of each species [mol/m^3].
  /// @param T Temperature [K].
  /// @return The answer: a `bool`, or for `Simd` a `SimdMask` with one for each lane.
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION auto
  is_valid(const linalg::SmallVector<Real, component_count>& rho,
           const std::type_identity_t<Real>& T) const {
    auto valid = core::is_finite(T) && T > 0;
    Real concentration = 0;
    for (std::size_t i = 0; i < component_count; ++i) {
      valid = valid && rho[i] >= 0;
      concentration += rho[i];
    }
    valid = valid && core::is_finite(concentration) && concentration > 0;
    if constexpr (detail::HasValidStates<Ideal, Real>) valid = valid && ideal_.is_valid(rho, T);
    if constexpr (detail::HasValidStates<Residual, Real>) {
      valid = valid && residual_.is_valid(rho, T);
    }
    return valid;
  }

  /// The wanted properties at one point.
  ///
  /// Ask for all that are needed there in one call, as they share their work. Only the derivatives
  /// that they need are calculated:
  ///
  /// | Property | Derivatives |
  /// | --- | --- |
  /// | Helmholtz energy | None |
  /// | Pressure | None of the ideal part, first of the residual part |
  /// | Entropy, internal energy, enthalpy, chemical potentials and their parts | First |
  /// | Heat capacities, speed of sound | Second |
  ///
  /// With `Simd`, each lane is a point of its own.
  ///
  /// The state is not checked, see `is_valid`: an impossible one can give NaN or meaningless
  /// numbers. So can the heat capacity at constant pressure and the speed of sound
  /// where a real fluid would split into liquid and gas.
  ///
  /// `ansatz::core::jvp` and `ansatz::core::gradient` can differentiate the properties once more, as
  /// an implicit solver needs.
  ///
  /// @tparam Mask Which properties, deduced.
  /// @tparam Real Type of the numbers.
  /// @param wanted A sum of tags from `ansatz::eos::prop`.
  /// @param rho Molar concentration of each species. Some may be 0, but not all [mol/m^3].
  /// @param T Temperature [K].
  /// @return The wanted properties.
  /// @pre `T` is positive.
  template <unsigned Mask, core::Number Real>
  [[nodiscard, clang::always_inline]] ANSATZ_FUNCTION
  PropertyValues<Properties<Mask>, Real, component_count>
  evaluate([[maybe_unused]] Properties<Mask> wanted,
           const linalg::SmallVector<Real, component_count>& rho,
           const std::type_identity_t<Real>& T) const {
    using Wanted = Properties<Mask>;
    const auto ideal = detail::energy_derivatives<ideal_needs<Wanted>()>(ideal_, rho, T);
    const auto residual = detail::energy_derivatives<residual_needs<Wanted>()>(residual_, rho, T);
    const Real R = Real(gas_constant);
    Real concentration = 0;
    for (std::size_t i = 0; i < component_count; ++i) concentration += rho[i];

    // What is not wanted is wrong here, and PropertyValues leaves it out.
    AllProperties<Real, component_count> all;
    all.pressure = concentration * R * T + (residual.by_scale - residual.value);
    all.helmholtz_energy = ideal.value + residual.value;
    all.entropy = -(ideal.by_temperature + residual.by_temperature);
    all.internal_energy = all.helmholtz_energy + T * all.entropy;
    all.enthalpy = all.internal_energy + all.pressure;
    all.chemical_potential = ideal.by_concentration + residual.by_concentration;
    all.residual_chemical_potential = residual.by_concentration;
    if constexpr (Wanted::contains(prop::chemical_potential_without_log)) {
      // By `IdealModel`, only the logarithms in the ideal part depend on the concentrations. They
      // are 0 at 1 mol/m^3, also in the derivatives by the actual concentrations.
      // TODO(benchmarks): with -O2, a Simd still calculates these logarithms of 1. With -O3 not.
      linalg::SmallVector<Real, component_count> ones;
      for (std::size_t i = 0; i < component_count; ++i) ones[i] = 1;
      constexpr detail::Needs potentials{.by_concentration = true};
      const auto ideal_at_ones = detail::energy_derivatives<potentials>(ideal_, ones, T);
      for (std::size_t i = 0; i < component_count; ++i) {
        all.chemical_potential_without_log[i] =
            ideal_at_ones.by_concentration[i] + residual.by_concentration[i];
      }
    }
    all.heat_capacity_v = -T * (ideal.by_temperature_twice + residual.by_temperature_twice);

    if constexpr (needs_compression<Wanted>) {
      const Real pressure_by_T =
          concentration * R + (residual.by_temperature_and_scale - residual.by_temperature);
      // Derivative of the pressure by the scale of all concentrations, at constant temperature.
      const Real stiffness = concentration * R * T + residual.by_scale_twice;
      const Real by_heating = T * pressure_by_T * pressure_by_T;
      all.heat_capacity_p = all.heat_capacity_v + by_heating / stiffness;
      Real density = 0;
      for (std::size_t i = 0; i < component_count; ++i) {
        density += rho[i] * Real(ideal_.molar_masses()[i]);
      }
      all.sound_speed = core::sqrt((stiffness + by_heating / all.heat_capacity_v) / density);
    }
    return PropertyValues<Wanted, Real, component_count>(all);
  }

private:
  template <class Wanted>
  static constexpr bool needs_compression =
      Wanted::contains(prop::heat_capacity_p) || Wanted::contains(prop::sound_speed);

  template <class Wanted> static consteval detail::Needs ideal_needs() {
    const bool internal_energy =
        Wanted::contains(prop::internal_energy) || Wanted::contains(prop::enthalpy);
    return {.value = internal_energy || Wanted::contains(prop::helmholtz_energy),
            .by_temperature = internal_energy || Wanted::contains(prop::entropy),
            .by_concentration = Wanted::contains(prop::chemical_potential),
            .by_temperature_twice =
                needs_compression<Wanted> || Wanted::contains(prop::heat_capacity_v)};
  }

  template <class Wanted> static consteval detail::Needs residual_needs() {
    if (std::is_same_v<Residual, NoResidual<component_count>>) return {};
    detail::Needs needs = ideal_needs<Wanted>();
    if (Wanted::contains(prop::chemical_potential_without_log) ||
        Wanted::contains(prop::residual_chemical_potential)) {
      needs.by_concentration = true;
    }
    if (Wanted::contains(prop::pressure) || Wanted::contains(prop::enthalpy)) {
      needs.value = true;
      needs.by_scale = true;
    }
    if (needs_compression<Wanted>) {
      needs.by_temperature = true;
      needs.by_temperature_and_scale = true;
      needs.by_scale_twice = true;
    }
    return needs;
  }

  Ideal ideal_;       ///< Ideal part of the Helmholtz energy.
  Residual residual_; ///< Residual part.
};

} // namespace ansatz::eos
