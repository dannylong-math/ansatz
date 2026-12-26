/// @file
/// The equation of state of Peng and Robinson.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/cubic_mixture.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <string>

namespace ansatz::eos {

/// Data of one species for `PengRobinson`. All of it has to be set.
struct PengRobinsonSpecies {
  /// Temperature of the critical point [K].
  double critical_temperature = std::numeric_limits<double>::quiet_NaN();

  /// Pressure of the critical point [Pa].
  double critical_pressure = std::numeric_limits<double>::quiet_NaN();

  /// Acentric factor \f$\omega\f$, which describes how the vapor pressure depends on the
  /// temperature. It is near 0 for small round molecules, and larger for long ones [-].
  double acentric_factor = std::numeric_limits<double>::quiet_NaN();
};

/// Residual part of a fluid after Peng and Robinson, a common model for gases and liquids of
/// molecules that are not very polar.
///
/// The Helmholtz energy per volume is
///
/// \f[ -c R T \ln(1 - B) - \frac{A}{2 \sqrt{2}\, B}
///     \ln \frac{1 + (1 + \sqrt{2}) B}{1 + (1 - \sqrt{2}) B}, \qquad
///     c = \sum_i \rho_i, \quad B = \sum_i b_i \rho_i, \quad
///     A = \sum_{i,j} a_{ij} \rho_i \rho_j \f]
///
/// and one species has the pressure
/// \f$p = c R T / (1 - b c) - a c^2 / (1 + 2 b c - (b c)^2)\f$. The constants of a species follow
/// from its critical point and its acentric factor \f$\omega_i\f$, and those of a pair from both
/// species:
///
/// \f[ a_i = 0.45724 \frac{(R T_{c,i})^2}{p_{c,i}}
///           \left[ 1 + m_i \left( 1 - \sqrt{T / T_{c,i}} \right) \right]^2, \qquad
///     b_i = 0.07780 \frac{R T_{c,i}}{p_{c,i}}, \qquad
///     a_{ij} = (1 - k_{ij}) \sqrt{a_i a_j} \f]
///
/// The two factors are calculated to all digits, so that the critical point is met exactly. For
/// \f$m_i\f$, the formula of 1978 is used, with a cubic polynomial of \f$\omega_i\f$ above 0.491.
///
/// ```cpp
/// const eos::PengRobinson residual{std::array{eos::PengRobinsonSpecies{
///     .critical_temperature = 304.1282, .critical_pressure = 7.3773e6, .acentric_factor = 0.224}}};
/// const eos::EquationOfState carbon_dioxide{ideal, residual};
/// ```
///
/// If \f$m_i\f$ is positive, \f$a_i\f$ falls to 0 at the temperature
/// \f$T_{c,i} (1 + 1 / m_i)^2\f$, which is 1390 K for nitrogen, and rises again above it. The
/// formula was not made for such hot gases. In mixtures, the square root of \f$a_i a_j\f$ has a kink
/// there, so entropy and internal energy jump up. The jump is small in thin gases.
///
/// @tparam N Number of species.
template <std::size_t N>
  requires(N > 0)
class PengRobinson {
public:
  /// Number of species.
  static constexpr std::size_t component_count = N;

  /// Prepares the constants of all species.
  /// @param species Data of each species.
  /// @param corrections The \f$k_{ij}\f$, by which a pair attracts each other less than the formula
  ///   says. They come from measurements of mixtures and are usually 0 for equal species. If the
  ///   numbers for `i, j` and `j, i` differ, their mean counts [-].
  /// @throws core::FatalError If a critical temperature or pressure is not positive and finite, or
  ///   an acentric factor or a correction not finite.
  explicit PengRobinson(const std::array<PengRobinsonSpecies, N>& species,
                        const linalg::SmallMatrix<double, N, N>& corrections = {})
      : mixture_(mix(species, corrections)) {
    for (std::size_t i = 0; i < N; ++i) {
      const double m = slope(species[i].acentric_factor);
      cold_[i] = 1 + m;
      warming_[i] = m / std::sqrt(species[i].critical_temperature);
    }
  }

  /// Helmholtz energy per volume.
  ///
  /// It is finite if no molecules are there.
  ///
  /// @tparam Real Type of the numbers.
  /// @param rho Molar concentration of each species [mol/m^3].
  /// @param T Temperature [K].
  /// @return Residual Helmholtz energy per volume [J/m^3].
  /// @pre The state is valid, see `is_valid`.
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION Real helmholtz_density(const linalg::SmallVector<Real, N>& rho,
                                                       Real T) const {
    const Real root = core::sqrt(T);
    Real c = 0;
    linalg::SmallVector<Real, N> attracting;
    for (std::size_t i = 0; i < N; ++i) {
      c += rho[i];
      // The square root of a_i / a_i(T_c) is not negative.
      attracting[i] = rho[i] * core::abs(Real(cold_[i]) - Real(warming_[i]) * root);
    }
    const Real B = mixture_.filled(rho);
    // This avoids 0 / 0. The limit changes the attraction so little that the pressure is the same up
    // to rounding. Derivatives divide by powers of x, of which the fourth is not 0 in float either.
    const Real x = core::max(B, Real(1e-9));
    constexpr double root_2 = std::numbers::sqrt2;
    const Real quotient = (1 + Real(1 + root_2) * x) / (1 + Real(1 - root_2) * x);
    return -c * Real(gas_constant) * T * core::log(1 - B) -
           mixture_.attraction(attracting) * core::log(quotient) / (Real(2 * root_2) * x);
  }

  /// Whether there is room for the molecules: \f$\sum_i b_i \rho_i < 1\f$.
  ///
  /// `EquationOfState::is_valid` includes this, and also rejects what is impossible for every
  /// fluid.
  ///
  /// @tparam Real Type of the numbers.
  /// @param rho Molar concentration of each species [mol/m^3].
  /// @return The answer: a `bool`, or for `Simd` a `SimdMask` with one for each lane.
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION auto is_valid(const linalg::SmallVector<Real, N>& rho,
                                              const Real& /*T*/) const {
    return mixture_.filled(rho) < 1;
  }

private:
  // How fast the attraction decreases with the temperature: m, from the acentric factor.
  static double slope(double w) {
    if (w <= 0.491) return 0.37464 + w * (1.54226 - w * 0.26992);
    return 0.379642 + w * (1.48503 + w * (-0.164423 + w * 0.016666));
  }

  static detail::CubicMixture<N> mix(const std::array<PengRobinsonSpecies, N>& species,
                                     const linalg::SmallMatrix<double, N, N>& corrections) {
    // B at the critical point of one species, and what follows from it.
    const double filled = 1 / (1 + std::cbrt(4 - std::sqrt(8.0)) + std::cbrt(4 + std::sqrt(8.0)));
    const double attraction_factor = (8 + 40 * filled) / (49 - 37 * filled);
    const double covolume_factor = filled / (3 + filled);
    linalg::SmallVector<double, N> covolumes;
    linalg::SmallVector<double, N> attractions;
    for (std::size_t i = 0; i < N; ++i) {
      const auto& [temperature, pressure, acentric_factor] = species[i];
      detail::check_critical_point(i, temperature, pressure);
      if (!std::isfinite(acentric_factor)) {
        core::fatal("species " + std::to_string(i) + ": the acentric factor has to be finite");
      }
      const double energy = gas_constant * temperature;
      covolumes[i] = covolume_factor * energy / pressure;
      attractions[i] = attraction_factor * energy * energy / pressure;
    }
    return detail::CubicMixture<N>(covolumes, attractions, corrections);
  }

  detail::CubicMixture<N> mixture_;        ///< The molecules, each at its critical temperature.
  linalg::SmallVector<double, N> cold_;    ///< \f$1 + m_i\f$ [-].
  linalg::SmallVector<double, N> warming_; ///< \f$m_i / \sqrt{T_{c,i}}\f$.
};

} // namespace ansatz::eos
