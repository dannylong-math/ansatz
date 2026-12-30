/// @file
/// Ideal gases whose heat capacities are NASA-9 polynomials.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/nasa_polynomials.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cstddef>
#include <limits>

namespace ansatz::eos {

/// Data of one species for `Nasa9`. All but the reference pressure has to be set.
/// @tparam Ranges Number of temperature ranges, each with its own coefficients.
template <std::size_t Ranges>
  requires(Ranges > 0)
struct Nasa9Species {
  /// Mass of one mole [kg/mol].
  double molar_mass = std::numeric_limits<double>::quiet_NaN();

  /// Pressure that the entropy belongs to. NASA's own tables use 1 bar [Pa].
  double reference_pressure = 1e5;

  /// Lowest temperature, those where two ranges meet, and the highest [K].
  std::array<double, Ranges + 1> temperatures{};

  /// The coefficients \f$a_1\f$ to \f$a_7\f$, \f$b_1\f$ and \f$b_2\f$ of each range, starting with
  /// the lowest. This is the order in NASA's files.
  std::array<std::array<double, 9>, Ranges> coefficients{};
};

/// Ideal gas with NASA-9 polynomials, the ideal part of an `EquationOfState`.
///
/// They are more accurate than those of `Nasa7`, and reach 20000 K for some species. The report
/// [NASA/TP-2002-211556](https://ntrs.nasa.gov/citations/20020085330) lists over 2000 substances.
/// Each range of temperatures has nine coefficients:
///
/// \f{align*}{
///   \frac{c_p}{R} &= \frac{a_1}{T^2} + \frac{a_2}{T} + a_3 + a_4 T + a_5 T^2 + a_6 T^3
///                    + a_7 T^4 \\
///   \frac{h}{R T} &= -\frac{a_1}{T^2} + a_2 \frac{\ln T}{T} + a_3 + \frac{a_4}{2} T
///                    + \frac{a_5}{3} T^2 + \frac{a_6}{4} T^3 + \frac{a_7}{5} T^4
///                    + \frac{b_1}{T} \\
///   \frac{s^0}{R} &= -\frac{a_1}{2 T^2} - \frac{a_2}{T} + a_3 \ln T + a_4 T + \frac{a_5}{2} T^2
///                    + \frac{a_6}{3} T^3 + \frac{a_7}{4} T^4 + b_2
/// \f}
///
/// The Helmholtz energy follows from these as for `Nasa7`, and ranges meet in the same way: the
/// lower one holds at the boundary, and all properties can jump a little there.
///
/// ```cpp
/// const eos::Nasa9 ideal{std::array{eos::Nasa9Species<2>{
///     .molar_mass = 0.0280134,
///     .temperatures = {200, 1000, 6000},
///     .coefficients = {{{2.210371497e4, -3.81846182e2, 6.08273836, -8.53091441e-3,
///                        1.384646189e-5, -9.62579362e-9, 2.519705809e-12, 7.10846086e2,
///                        -1.076003744e1},
///                       {5.87712406e5, -2.239249073e3, 6.06694922, -6.1396855e-4,
///                        1.491806679e-7, -1.923105485e-11, 1.061954386e-15, 1.283210415e4,
///                        -1.586640027e1}}}}}};
/// const eos::EquationOfState nitrogen{ideal};
/// ```
///
/// All species have the same number of ranges. If a table has fewer for one of them, leave out the
/// ranges of the others that start where its data ends, as data for all species is needed. Or split
/// one of its ranges in two with the same coefficients.
///
/// @tparam N Number of species.
/// @tparam Ranges Number of temperature ranges of each species.
template <std::size_t N, std::size_t Ranges>
  requires(N > 0 && Ranges > 0)
class Nasa9 {
public:
  /// Number of species.
  static constexpr std::size_t component_count = N;

  /// Prepares the constants of all species.
  /// @param species Data of each species.
  /// @throws core::FatalError If a number is not finite, if a molar mass, a reference pressure or a
  ///         temperature is not positive, if the temperatures do not increase, if a heat capacity
  ///         at the end of a range is not larger than the gas constant, or if the ranges of all
  ///         species do not overlap. A single temperature that all have in common is not enough.
  explicit Nasa9(const std::array<Nasa9Species<Ranges>, N>& species)
      : polynomials_(converted(species)) {}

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
  static std::array<detail::NasaSpecies<Ranges>, N>
  converted(const std::array<Nasa9Species<Ranges>, N>& species) {
    std::array<detail::NasaSpecies<Ranges>, N> all;
    for (std::size_t i = 0; i < N; ++i) {
      const auto& [molar_mass, reference_pressure, temperatures, coefficients] = species[i];
      all[i] = {molar_mass, reference_pressure, temperatures, coefficients};
    }
    return all;
  }

  detail::NasaPolynomials<N, Ranges, true> polynomials_; ///< Energies in all ranges.
};

} // namespace ansatz::eos
