/// @file
/// Which properties of a fluid to calculate, and the results.
///
/// Properties are asked for together, because they share most of the work. What to calculate is a
/// sum of tags from `ansatz::eos::prop`:
///
/// ```cpp
/// constexpr auto wanted = prop::pressure + prop::internal_energy;
/// const auto fluid = gas.evaluate(wanted, rho, T);
/// Real p = fluid.pressure();
/// Real a = fluid.sound_speed(); // does not compile, as it was not asked for
/// ```
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <cstddef>
#include <type_traits>

/// Equations of state: the thermodynamic properties of a fluid at one point.
///
/// Amounts are molar concentrations, and energies, entropies and heat capacities are those of a
/// volume, all in SI units.
namespace ansatz::eos {

/// A set of properties, known at compile time.
///
/// Add the tags in `ansatz::eos::prop` to get one. Neither their order nor repetition matters.
///
/// @tparam Mask One bit for each property.
template <unsigned Mask> struct Properties {
  /// Whether all of some properties are in this set.
  /// @param other The properties to look for.
  /// @return `true` if none is missing.
  template <unsigned Other>
  [[nodiscard]] static consteval bool contains([[maybe_unused]] Properties<Other> other) {
    return (Mask & Other) == Other;
  }

  /// The properties of both sets.
  /// @param a First set.
  /// @param b Second set.
  /// @return Their union.
  template <unsigned Other>
  friend consteval Properties<Mask | Other> operator+([[maybe_unused]] Properties a,
                                                      [[maybe_unused]] Properties<Other> b) {
    return {};
  }
};

/// The properties that can be asked for.
namespace prop {

/// Pressure \f$p\f$ [Pa].
inline constexpr Properties<1U << 0U> pressure;

/// Helmholtz energy per volume \f$\Psi\f$ [J/m^3].
inline constexpr Properties<1U << 1U> helmholtz_energy;

/// Entropy per volume \f$S = -\partial \Psi / \partial T\f$ [J/(m^3 K)].
inline constexpr Properties<1U << 2U> entropy;

/// Internal energy per volume \f$U = \Psi + T S\f$ [J/m^3].
inline constexpr Properties<1U << 3U> internal_energy;

/// Enthalpy per volume \f$H = U + p\f$ [J/m^3].
inline constexpr Properties<1U << 4U> enthalpy;

/// Chemical potential of each species \f$\mu_i = \partial \Psi / \partial \rho_i\f$ [J/mol].
inline constexpr Properties<1U << 5U> chemical_potential;

/// Heat capacity per volume \f$\partial U / \partial T\f$, at constant volume [J/(m^3 K)].
inline constexpr Properties<1U << 6U> heat_capacity_v;

/// Heat capacity per volume at constant pressure and composition [J/(m^3 K)].
inline constexpr Properties<1U << 7U> heat_capacity_p;

/// Speed of sound without reactions, at constant entropy [m/s].
inline constexpr Properties<1U << 8U> sound_speed;

/// Chemical potential of each species without the logarithm of its concentration,
/// \f$\hat\mu_i = \mu_i - R T \ln (\rho_i / (1\,\mathrm{mol/m^3}))\f$.
///
/// It is finite for an absent species, whose chemical potential is minus infinity, and so are its
/// derivatives. For an ideal gas it depends only on the temperature [J/mol].
inline constexpr Properties<1U << 9U> chemical_potential_without_log;

/// What the interactions of the molecules add to the chemical potential of each species,
/// \f$\mu_i^\mathrm{res} = \partial \Psi^\mathrm{res} / \partial \rho_i\f$. It is 0 for an
/// ideal gas [J/mol].
inline constexpr Properties<1U << 10U> residual_chemical_potential;

} // namespace prop

/// Room for every property at one point.
///
/// Only code that provides an equation of state needs it: it fills in what was asked for, and
/// makes `PropertyValues` of it.
///
/// @tparam Real Type of the numbers.
/// @tparam N Number of species.
template <core::Number Real, std::size_t N> struct AllProperties {
  Real pressure{};                                   ///< See `prop::pressure` [Pa].
  Real helmholtz_energy{};                           ///< See `prop::helmholtz_energy` [J/m^3].
  Real entropy{};                                    ///< See `prop::entropy` [J/(m^3 K)].
  Real internal_energy{};                            ///< See `prop::internal_energy` [J/m^3].
  Real enthalpy{};                                   ///< See `prop::enthalpy` [J/m^3].
  linalg::SmallVector<Real, N> chemical_potential{}; ///< See `prop::chemical_potential` [J/mol].
  Real heat_capacity_v{};                            ///< See `prop::heat_capacity_v` [J/(m^3 K)].
  Real heat_capacity_p{};                            ///< See `prop::heat_capacity_p` [J/(m^3 K)].
  Real sound_speed{};                                ///< See `prop::sound_speed` [m/s].

  /// See `prop::chemical_potential_without_log` [J/mol].
  linalg::SmallVector<Real, N> chemical_potential_without_log{};

  /// See `prop::residual_chemical_potential` [J/mol].
  linalg::SmallVector<Real, N> residual_chemical_potential{};
};

namespace detail {

// Takes the place of a property that was not asked for. Each has a type of its own, as two empty
// members of the same type cannot share an address.
template <class Property> struct Missing {
  template <class Value> constexpr explicit Missing(const Value& /*unused*/) {}
};

template <class Wanted, class Property, class Value>
using Stored = std::conditional_t<Wanted::contains(Property{}), Value, Missing<Property>>;

} // namespace detail

/// The properties at one point that were asked for.
///
/// It holds nothing else, and reading another property does not compile.
///
/// @tparam Wanted Which properties it has, a `Properties`.
/// @tparam Real Type of the numbers. With `Simd`, each lane is a point of its own.
/// @tparam N Number of species.
template <class Wanted, core::Number Real, std::size_t N> class PropertyValues {
public:
  /// Takes over the wanted properties.
  /// @param all Properties, of which the others are ignored.
  ANSATZ_FUNCTION constexpr explicit PropertyValues(const AllProperties<Real, N>& all)
      : pressure_(all.pressure), helmholtz_energy_(all.helmholtz_energy), entropy_(all.entropy),
        internal_energy_(all.internal_energy), enthalpy_(all.enthalpy),
        chemical_potential_(all.chemical_potential), heat_capacity_v_(all.heat_capacity_v),
        heat_capacity_p_(all.heat_capacity_p), sound_speed_(all.sound_speed),
        chemical_potential_without_log_(all.chemical_potential_without_log),
        residual_chemical_potential_(all.residual_chemical_potential) {}

  /// Pressure.
  /// @return See `prop::pressure` [Pa].
  ANSATZ_FUNCTION constexpr const Real& pressure() const
    requires(Wanted::contains(prop::pressure))
  {
    return pressure_;
  }

  /// Helmholtz energy per volume.
  /// @return See `prop::helmholtz_energy` [J/m^3].
  ANSATZ_FUNCTION constexpr const Real& helmholtz_energy() const
    requires(Wanted::contains(prop::helmholtz_energy))
  {
    return helmholtz_energy_;
  }

  /// Entropy per volume.
  /// @return See `prop::entropy` [J/(m^3 K)].
  ANSATZ_FUNCTION constexpr const Real& entropy() const
    requires(Wanted::contains(prop::entropy))
  {
    return entropy_;
  }

  /// Internal energy per volume.
  /// @return See `prop::internal_energy` [J/m^3].
  ANSATZ_FUNCTION constexpr const Real& internal_energy() const
    requires(Wanted::contains(prop::internal_energy))
  {
    return internal_energy_;
  }

  /// Enthalpy per volume.
  /// @return See `prop::enthalpy` [J/m^3].
  ANSATZ_FUNCTION constexpr const Real& enthalpy() const
    requires(Wanted::contains(prop::enthalpy))
  {
    return enthalpy_;
  }

  /// Chemical potential of each species.
  /// @return See `prop::chemical_potential` [J/mol].
  ANSATZ_FUNCTION constexpr const linalg::SmallVector<Real, N>& chemical_potential() const
    requires(Wanted::contains(prop::chemical_potential))
  {
    return chemical_potential_;
  }

  /// Heat capacity per volume, at constant volume.
  /// @return See `prop::heat_capacity_v` [J/(m^3 K)].
  ANSATZ_FUNCTION constexpr const Real& heat_capacity_v() const
    requires(Wanted::contains(prop::heat_capacity_v))
  {
    return heat_capacity_v_;
  }

  /// Heat capacity per volume, at constant pressure and composition.
  /// @return See `prop::heat_capacity_p` [J/(m^3 K)].
  ANSATZ_FUNCTION constexpr const Real& heat_capacity_p() const
    requires(Wanted::contains(prop::heat_capacity_p))
  {
    return heat_capacity_p_;
  }

  /// Speed of sound.
  /// @return See `prop::sound_speed` [m/s].
  ANSATZ_FUNCTION constexpr const Real& sound_speed() const
    requires(Wanted::contains(prop::sound_speed))
  {
    return sound_speed_;
  }

  /// Chemical potential of each species without the logarithm of its concentration.
  /// @return See `prop::chemical_potential_without_log` [J/mol].
  ANSATZ_FUNCTION constexpr const linalg::SmallVector<Real, N>&
  chemical_potential_without_log() const
    requires(Wanted::contains(prop::chemical_potential_without_log))
  {
    return chemical_potential_without_log_;
  }

  /// Residual part of the chemical potential of each species.
  /// @return See `prop::residual_chemical_potential` [J/mol].
  ANSATZ_FUNCTION constexpr const linalg::SmallVector<Real, N>& residual_chemical_potential() const
    requires(Wanted::contains(prop::residual_chemical_potential))
  {
    return residual_chemical_potential_;
  }

private:
  template <class Property, class Value = Real>
  using Stored = detail::Stored<Wanted, std::remove_const_t<Property>, Value>;

  [[no_unique_address]] Stored<decltype(prop::pressure)>
      pressure_; ///< Or nothing, if not wanted.
  [[no_unique_address]] Stored<decltype(prop::helmholtz_energy)>
      helmholtz_energy_; ///< Or nothing, if not wanted.
  [[no_unique_address]] Stored<decltype(prop::entropy)>
      entropy_; ///< Or nothing, if not wanted.
  [[no_unique_address]] Stored<decltype(prop::internal_energy)>
      internal_energy_; ///< Or nothing, if not wanted.
  [[no_unique_address]] Stored<decltype(prop::enthalpy)>
      enthalpy_; ///< Or nothing, if not wanted.
  [[no_unique_address]] Stored<decltype(prop::chemical_potential), linalg::SmallVector<Real, N>>
      chemical_potential_; ///< Or nothing, if not wanted.
  [[no_unique_address]] Stored<decltype(prop::heat_capacity_v)>
      heat_capacity_v_; ///< Or nothing, if not wanted.
  [[no_unique_address]] Stored<decltype(prop::heat_capacity_p)>
      heat_capacity_p_; ///< Or nothing, if not wanted.
  [[no_unique_address]] Stored<decltype(prop::sound_speed)>
      sound_speed_; ///< Or nothing, if not wanted.
  [[no_unique_address]] Stored<decltype(prop::chemical_potential_without_log),
                               linalg::SmallVector<Real, N>>
      chemical_potential_without_log_; ///< Or nothing, if not wanted.
  [[no_unique_address]] Stored<decltype(prop::residual_chemical_potential),
                               linalg::SmallVector<Real, N>>
      residual_chemical_potential_; ///< Or nothing, if not wanted.
};

} // namespace ansatz::eos
