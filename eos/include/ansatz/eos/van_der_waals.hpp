/// @file
/// The equation of state of van der Waals.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/cubic_mixture.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cstddef>
#include <limits>

namespace ansatz::eos {

/// Data of one species for `VanDerWaals`. All of it has to be set.
struct VanDerWaalsSpecies {
  /// Temperature of the critical point [K].
  double critical_temperature = std::numeric_limits<double>::quiet_NaN();

  /// Pressure of the critical point [Pa].
  double critical_pressure = std::numeric_limits<double>::quiet_NaN();
};

/// Residual part of a fluid after van der Waals, the simplest model of molecules that take up room
/// and attract each other.
///
/// It shows what real gases do, but is not accurate. `PengRobinson` is better for calculations.
/// The Helmholtz energy per volume is
///
/// \f[ -c R T \ln(1 - B) - \sum_{i,j} a_{ij} \rho_i \rho_j, \qquad
///     c = \sum_i \rho_i, \quad B = \sum_i b_i \rho_i \f]
///
/// and one species has the pressure \f$p = c R T / (1 - b c) - a c^2\f$. The constants of a species
/// follow from its critical point, and those of a pair from both species:
///
/// \f[ a_i = \frac{27 (R T_{c,i})^2}{64\, p_{c,i}}, \qquad b_i = \frac{R T_{c,i}}{8\, p_{c,i}},
///     \qquad a_{ij} = (1 - k_{ij}) \sqrt{a_i a_j} \f]
///
/// ```cpp
/// const eos::VanDerWaals residual{std::array{
///     eos::VanDerWaalsSpecies{.critical_temperature = 126.192, .critical_pressure = 3.3958e6}}};
/// const eos::EquationOfState nitrogen{ideal, residual};
/// ```
///
/// @tparam N Number of species.
template <std::size_t N>
  requires(N > 0)
class VanDerWaals {
public:
  /// Number of species.
  static constexpr std::size_t component_count = N;

  /// Prepares the constants of all species.
  /// @param species Data of each species.
  /// @param corrections The \f$k_{ij}\f$, by which a pair attracts each other less than the formula
  ///   says. They come from measurements of mixtures and are usually 0 for equal species. If the
  ///   numbers for `i, j` and `j, i` differ, their mean counts [-].
  /// @throws core::FatalError If a critical temperature or pressure is not positive and finite, or
  ///   a correction not finite.
  explicit VanDerWaals(const std::array<VanDerWaalsSpecies, N>& species,
                       const linalg::SmallMatrix<double, N, N>& corrections = {})
      : mixture_(mix(species, corrections)) {}

  /// Helmholtz energy per volume.
  /// @tparam Real Type of the numbers.
  /// @param rho Molar concentration of each species [mol/m^3].
  /// @param T Temperature [K].
  /// @return Residual Helmholtz energy per volume [J/m^3].
  /// @pre The state is valid, see `is_valid`.
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION Real helmholtz_density(const linalg::SmallVector<Real, N>& rho,
                                                       Real T) const {
    Real c = 0;
    for (std::size_t i = 0; i < N; ++i) c += rho[i];
    return -c * Real(gas_constant) * T * core::log(1 - mixture_.filled(rho)) -
           mixture_.attraction(rho);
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
  static detail::CubicMixture<N> mix(const std::array<VanDerWaalsSpecies, N>& species,
                                     const linalg::SmallMatrix<double, N, N>& corrections) {
    linalg::SmallVector<double, N> covolumes;
    linalg::SmallVector<double, N> attractions;
    for (std::size_t i = 0; i < N; ++i) {
      const auto& [temperature, pressure] = species[i];
      detail::check_critical_point(i, temperature, pressure);
      const double energy = gas_constant * temperature;
      covolumes[i] = energy / (8 * pressure);
      attractions[i] = 27 * energy * energy / (64 * pressure);
    }
    return detail::CubicMixture<N>(covolumes, attractions, corrections);
  }

  detail::CubicMixture<N> mixture_; ///< Size and attraction of the molecules.
};

} // namespace ansatz::eos
