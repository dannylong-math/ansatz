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

/// The thermodynamic properties of an ideal gas.
///
/// ```cpp
/// const eos::EquationOfState gas{eos::ConstantHeatCapacity{species}};
/// const auto fluid = gas.evaluate(prop::pressure + prop::internal_energy, rho, T);
/// Real p = fluid.pressure();
/// ```
///
/// Everything except the pressure is a derivative of the Helmholtz energy, exact and not a finite
/// difference. Link to the CMake target `ansatz::eos`, and build with `-O1` or higher.
///
/// @tparam Ideal Type of the model, such as `ConstantHeatCapacity`.
template <IdealModel Ideal> class EquationOfState {
public:
  /// Number of species.
  static constexpr std::size_t component_count = Ideal::component_count;

  /// Makes an ideal gas.
  /// @param ideal Model of its Helmholtz energy.
  explicit EquationOfState(const Ideal& ideal) : ideal_(ideal) {}

  /// Mass of one mole of each species.
  ///
  /// Mass density of species `i` divided by `molar_masses()[i]` is its molar concentration.
  ///
  /// @return Molar masses [kg/mol].
  [[nodiscard]] ANSATZ_FUNCTION linalg::SmallVector<double, component_count> molar_masses() const {
    return ideal_.molar_masses();
  }

  /// The wanted properties at one point.
  ///
  /// Ask for all that are needed there in one call, as they share their work. Only the derivatives
  /// that they need are calculated:
  ///
  /// | Property | Derivatives |
  /// | --- | --- |
  /// | Pressure, Helmholtz energy | None |
  /// | Entropy, internal energy, enthalpy, chemical potentials | First |
  /// | Heat capacities, speed of sound | Second |
  ///
  /// With `Simd`, each lane is a point of its own. The state is not checked: an impossible one, such
  /// as a negative temperature, can give NaN or meaningless numbers.
  ///
  /// @tparam Mask Which properties, deduced.
  /// @tparam Real Type of the numbers.
  /// @param wanted A sum of tags from `ansatz::eos::prop`.
  /// @param rho Molar concentration of each species. Some may be 0, but not all [mol/m^3].
  /// @param T Temperature [K].
  /// @return The wanted properties.
  /// @pre `T` is positive.
  template <unsigned Mask, core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION PropertyValues<Properties<Mask>, Real, component_count>
  evaluate([[maybe_unused]] Properties<Mask> wanted,
           const linalg::SmallVector<Real, component_count>& rho,
           const std::type_identity_t<Real>& T) const {
    using Wanted = Properties<Mask>;
    const auto energy = detail::energy_derivatives<ideal_needs<Wanted>()>(ideal_, rho, T);
    const Real R = Real(gas_constant);
    Real concentration = 0;
    for (std::size_t i = 0; i < component_count; ++i) concentration += rho[i];

    // What is not wanted is wrong here, and PropertyValues leaves it out.
    AllProperties<Real, component_count> all;
    all.pressure = concentration * R * T;
    all.helmholtz_energy = energy.value;
    all.entropy = -energy.by_temperature;
    all.internal_energy = energy.value + T * all.entropy;
    all.enthalpy = all.internal_energy + all.pressure;
    all.chemical_potential = energy.by_concentration;
    all.heat_capacity_v = -T * energy.by_temperature_twice;

    if constexpr (needs_compression<Wanted>) {
      const Real pressure_by_T = concentration * R;
      // How much the pressure rises with a relative change of volume, at constant temperature.
      const Real stiffness = concentration * R * T;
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

  Ideal ideal_; ///< Model of the Helmholtz energy.
};

} // namespace ansatz::eos
