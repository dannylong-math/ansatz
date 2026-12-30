/// @file
/// Ideal gases whose heat capacities are NASA-7 polynomials.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/nasa_polynomials.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

namespace ansatz::eos {

/// Data of one species for `Nasa7`. Everything has to be set.
struct Nasa7Species {
  /// Mass of one mole [kg/mol].
  double molar_mass = std::numeric_limits<double>::quiet_NaN();

  /// Pressure that the entropy belongs to [Pa].
  ///
  /// It is 101325 in some tables and 1e5 in others, and can differ between the species of one file.
  /// The wrong one of these changes the entropy by 0.11 J/(mol K).
  double reference_pressure = std::numeric_limits<double>::quiet_NaN();

  /// Lowest temperature, the one where the two ranges meet, and the highest [K].
  std::array<double, 3> temperatures{};

  /// The coefficients \f$a_1\f$ to \f$a_7\f$ of the lower range, and then those of the upper one.
  /// Files for CHEMKIN have the upper range first.
  std::array<std::array<double, 7>, 2> coefficients{};
};

/// Ideal gas with NASA-7 polynomials, the ideal part of an `EquationOfState`.
///
/// Many databases for combustion have such polynomials. Each species has two ranges of
/// temperatures, with seven coefficients each:
///
/// \f{align*}{
///   \frac{c_p}{R} &= a_1 + a_2 T + a_3 T^2 + a_4 T^3 + a_5 T^4 \\
///   \frac{h}{R T} &= a_1 + \frac{a_2}{2} T + \frac{a_3}{3} T^2 + \frac{a_4}{4} T^3
///                    + \frac{a_5}{5} T^4 + \frac{a_6}{T} \\
///   \frac{s^0}{R} &= a_1 \ln T + a_2 T + \frac{a_3}{2} T^2 + \frac{a_4}{3} T^3
///                    + \frac{a_5}{4} T^4 + a_7
/// \f}
///
/// The Helmholtz energy per volume is \f$\sum_i \rho_i (h_i - T s_i - R T)\f$, where
/// \f$s_i = s_i^0 - R \ln (\rho_i R T / p_i^0)\f$ and \f$p_i^0\f$ is the reference pressure.
///
/// ```cpp
/// const eos::Nasa7 ideal{std::array{eos::Nasa7Species{
///     .molar_mass = 0.0280134,
///     .reference_pressure = 1e5,
///     .temperatures = {300, 1000, 5000},
///     .coefficients = {{{3.7381613, -1.6249225e-3, 3.2942428e-6, -1.5752448e-9, 9.8431628e-14,
///                        -1068.3479, 2.0984589},
///                       {2.9302102, 1.4863944e-3, -5.6950778e-7, 1.0148901e-10, -6.8089048e-15,
///                        -926.27374, 5.9675446}}}}}};
/// const eos::EquationOfState nitrogen{ideal};
/// ```
///
/// These numbers are an example, our own fit to data of NASA/TP-2002-211556. Its heat capacities are
/// at most 0.3 % off.
///
/// Where two ranges meet, the lower one holds, and so do its derivatives. In most tables, both give
/// almost the same values there, but not exactly, so all properties jump a little. For
/// `temperature_from_energy`, this means:
///
/// - If the energy jumps up, no temperature has an energy inside the jump. The result is then the
///   temperature where the ranges meet.
/// - If it jumps down, some energies belong to two temperatures. The result is one of them, or its
///   energy is off by at most the jump.
///
/// @tparam N Number of species.
template <std::size_t N>
  requires(N > 0)
class Nasa7 {
public:
  /// Number of species.
  static constexpr std::size_t component_count = N;

  /// Prepares the constants of all species.
  /// @param species Data of each species.
  /// @throws core::FatalError If a number is not finite, if a molar mass, a reference pressure or a
  ///         temperature is not positive, if the temperatures do not increase, if a heat capacity
  ///         at the end of a range is not larger than the gas constant, or if the ranges of all
  ///         species do not overlap. A single temperature that all have in common is not enough.
  explicit Nasa7(const std::array<Nasa7Species, N>& species) : polynomials_(converted(species)) {}

  /// Mass of one mole of each species.
  /// @return Molar masses [kg/mol].
  [[nodiscard]] ANSATZ_FUNCTION const linalg::SmallVector<double, N>& molar_masses() const {
    return polynomials_.molar_masses();
  }

  /// Helmholtz energy per volume.
  ///
  /// Outside of all ranges, the nearest polynomial continues. That is inaccurate, see `is_valid`.
  /// An absent species is treated as in `ConstantHeatCapacity::helmholtz_density`.
  ///
  /// @tparam Real Type of the numbers.
  /// @param rho Molar concentration of each species [mol/m^3].
  /// @param T Temperature [K].
  /// @return Helmholtz energy per volume [J/m^3].
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION Real helmholtz_density(const linalg::SmallVector<Real, N>& rho,
                                                       Real T) const {
    return polynomials_.helmholtz_density(rho, T);
  }

  /// Whether the temperature is in the ranges of all species, also of those that are absent. The
  /// lowest and the highest temperature are.
  ///
  /// `EquationOfState::is_valid` includes this, and also rejects what is impossible for every
  /// fluid.
  ///
  /// @tparam Real Type of the numbers.
  /// @param T Temperature [K].
  /// @return The answer: a `bool`, or for `Simd` a `SimdMask` with one for each lane.
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION auto is_valid(const linalg::SmallVector<Real, N>& /*rho*/,
                                              const Real& T) const {
    return polynomials_.is_valid(T);
  }

private:
  static std::array<detail::NasaSpecies<2>, N>
  converted(const std::array<Nasa7Species, N>& species) {
    std::array<detail::NasaSpecies<2>, N> all;
    for (std::size_t i = 0; i < N; ++i) {
      const Nasa7Species& s = species[i];
      all[i] = {s.molar_mass, s.reference_pressure, s.temperatures, {}};
      for (std::size_t range = 0; range < 2; ++range) {
        std::ranges::copy(s.coefficients[range], all[i].coefficients[range].begin() + 2);
      }
    }
    return all;
  }

  detail::NasaPolynomials<N, 2, false> polynomials_; ///< Energies in both ranges.
};

} // namespace ansatz::eos
