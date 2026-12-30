/// @file
/// Ideal gases whose heat capacities do not depend on the temperature.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <string>

namespace ansatz::eos {

/// Data of one species for `ConstantHeatCapacity`.
///
/// The molar mass and the heat capacity have to be set. The enthalpy and the entropy at the
/// reference state only matter if species react, or if values are compared with tables.
struct ConstantHeatCapacitySpecies {
  /// Mass of one mole [kg/mol].
  double molar_mass = std::numeric_limits<double>::quiet_NaN();

  /// Molar heat capacity at constant pressure [J/(mol K)].
  double heat_capacity = std::numeric_limits<double>::quiet_NaN();

  double reference_temperature = 298.15; ///< Temperature of the reference state [K].
  double reference_pressure = 1e5;       ///< Pressure of the reference state [Pa].
  double reference_enthalpy = 0;         ///< Molar enthalpy at the reference state [J/mol].
  double reference_entropy = 0;          ///< Molar entropy at the reference state [J/(mol K)].
};

/// Ideal gas with constant heat capacities, the ideal part of an `EquationOfState`.
///
/// The molar enthalpy and entropy of each species are
///
/// \f[ h_i = h_i^0 + c_{p,i} (T - T_i^0), \qquad
///     s_i = s_i^0 + c_{p,i} \ln \frac{T}{T_i^0} - R \ln \frac{\rho_i R T}{p_i^0} \f]
///
/// and the Helmholtz energy per volume is \f$\sum_i \rho_i (h_i - T s_i - R T)\f$.
///
/// ```cpp
/// const eos::EquationOfState air{eos::ConstantHeatCapacity{std::array{
///     eos::ConstantHeatCapacitySpecies{.molar_mass = 0.02897, .heat_capacity = 29.1}}}};
/// ```
///
/// @tparam N Number of species.
template <std::size_t N>
  requires(N > 0)
class ConstantHeatCapacity {
public:
  /// Number of species.
  static constexpr std::size_t component_count = N;

  /// Prepares the constants of all species.
  /// @param species Data of each species.
  /// @throws core::FatalError If a number is not finite, if a molar mass or a reference
  ///         temperature or pressure is not positive, or if a heat capacity is not larger than the
  ///         gas constant.
  explicit ConstantHeatCapacity(const std::array<ConstantHeatCapacitySpecies, N>& species) {
    for (std::size_t i = 0; i < N; ++i) {
      const ConstantHeatCapacitySpecies& s = species[i];
      check(i, s);
      const double cp = s.heat_capacity;
      molar_masses_[i] = s.molar_mass;
      heat_capacities_[i] = cp - gas_constant;
      energies_[i] = s.reference_enthalpy - cp * s.reference_temperature;
      entropies_[i] = s.reference_entropy - cp * std::log(s.reference_temperature) -
                      gas_constant * std::log(gas_constant / s.reference_pressure);
    }
  }

  /// Mass of one mole of each species.
  /// @return Molar masses [kg/mol].
  [[nodiscard]] ANSATZ_FUNCTION const linalg::SmallVector<double, N>& molar_masses() const {
    return molar_masses_;
  }

  /// Helmholtz energy per volume.
  ///
  /// Inside the logarithm, concentrations are at least 1e-30 mol/m^3, or 1e-18 mol/m^3 in `float`.
  /// An absent species then has a very low chemical potential, instead of minus infinity.
  ///
  /// Up to the third derivative, all are finite then. In `float`, the fourth can be NaN, such as a
  /// second derivative of a heat capacity.
  ///
  /// @tparam Real Type of the numbers.
  /// @param rho Molar concentration of each species [mol/m^3].
  /// @param T Temperature [K].
  /// @return Helmholtz energy per volume [J/m^3].
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION Real helmholtz_density(const linalg::SmallVector<Real, N>& rho,
                                                       Real T) const {
    // The formula of the class, sorted by powers of T and with only one logarithm of T.
    Real energy = 0;
    Real heat_capacity = 0;
    Real entropy = 0;
    Real mixing = 0;
    for (std::size_t i = 0; i < N; ++i) {
      energy += rho[i] * Real(energies_[i]);
      heat_capacity += rho[i] * Real(heat_capacities_[i]);
      entropy += rho[i] * Real(entropies_[i]);
      mixing += rho[i] * core::log(core::max(rho[i], Real(smallest<Real>)));
    }
    return energy +
           T * (heat_capacity * (1 - core::log(T)) - entropy + Real(gas_constant) * mixing);
  }

private:
  // The square is not 0, as second derivatives of the logarithm divide by it.
  template <core::Number Real>
  static constexpr double smallest =
      std::same_as<decltype(core::reduce(Real(0))), float> ? 1e-18 : 1e-30;

  static void check(std::size_t i, const ConstantHeatCapacitySpecies& s) {
    const auto require = [i](bool condition, const char* message) {
      if (!condition) core::fatal("species " + std::to_string(i) + ": " + message);
    };
    const auto positive = [](double x) { return std::isfinite(x) && x > 0; };
    require(positive(s.molar_mass), "the molar mass has to be positive");
    require(std::isfinite(s.heat_capacity) && s.heat_capacity > gas_constant,
            "the heat capacity at constant pressure has to be larger than the gas constant");
    require(positive(s.reference_temperature), "the reference temperature has to be positive");
    require(positive(s.reference_pressure), "the reference pressure has to be positive");
    require(std::isfinite(s.reference_enthalpy), "the reference enthalpy has to be finite");
    require(std::isfinite(s.reference_entropy), "the reference entropy has to be finite");
  }

  linalg::SmallVector<double, N> molar_masses_;    ///< Mass of a mole [kg/mol].
  linalg::SmallVector<double, N> heat_capacities_; ///< At constant volume [J/(mol K)].
  linalg::SmallVector<double, N> energies_;        ///< Terms without `T` [J/mol].
  linalg::SmallVector<double, N> entropies_;       ///< Constant part of the entropy [J/(mol K)].
};

} // namespace ansatz::eos
