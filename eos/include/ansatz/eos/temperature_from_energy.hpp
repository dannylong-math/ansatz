/// @file
/// The temperature of a fluid whose internal energy is known.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/concepts.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/nonlin/bracketed.hpp>
#include <ansatz/nonlin/point_solve.hpp>

#include <limits>
#include <type_traits>

namespace ansatz::eos {

/// Where to look for a temperature. Both bounds have to be set.
///
/// The heat capacity of the fluid has to be positive between them, so that no two temperatures have
/// the same energy. A wide range costs nothing if the guesses are good.
// TODO: a model could state where it is valid, such as the range of its polynomials.
struct TemperatureRange {
  double lower = std::numeric_limits<double>::quiet_NaN(); ///< Lowest temperature, above 0 [K].
  double upper = std::numeric_limits<double>::quiet_NaN(); ///< Highest temperature [K].
};

/// Finds the temperature at which a fluid has a given internal energy.
///
/// ```cpp
/// constexpr eos::TemperatureRange range{.lower = 200, .upper = 6000};
/// Real T = 300; // the guess
/// const auto error = eos::temperature_from_energy(gas, rho, energy, range, T);
/// if (error != nonlin::PointSolveError::none) return core::EvaluationError::inner_solve_failed;
/// ```
///
/// It works for every equation of state with a positive heat capacity, and for any guess. A good
/// guess makes it faster, such as the temperature that the point had before.
///
/// Do not differentiate a kernel through this function yet: that would follow the iterations.
///
/// With `Simd`, each lane is a point of its own. If one lane fails, the solve fails.
///
/// The state itself is not checked. Negative concentrations usually give `no_sign_change`, but can
/// also give a temperature. Without any species, an energy of 0 fits every temperature, and the
/// guess comes back as the solution.
///
/// @tparam Ideal Type of the ideal part, deduced.
/// @tparam Residual Type of the residual part, deduced.
/// @tparam Real Type of the numbers.
/// @param fluid Its equation of state.
/// @param rho Molar concentration of each species. Some may be 0, but not all [mol/m^3].
/// @param energy Internal energy per volume, see `prop::internal_energy` [J/m^3].
/// @param range Where to look for the temperature.
/// @param[in,out] T The guess, and then the temperature. A guess outside the range is replaced.
///   After a failure, the guess is still there [K].
/// @return `none`, or why there is no temperature: `no_sign_change` if the energy is too low or too
///   high for the range, `undefined_value` if a concentration or the energy is NaN,
///   `invalid_bounds` if a bound is not set.
template <IdealModel Ideal, HelmholtzModel Residual, core::Number Real>
ANSATZ_FUNCTION nonlin::PointSolveError
temperature_from_energy(const EquationOfState<Ideal, Residual>& fluid,
                        const linalg::SmallVector<Real, Ideal::component_count>& rho,
                        const std::type_identity_t<Real>& energy, const TemperatureRange& range,
                        Real& T) {
  const auto excess = [&](const Real& at) {
    const auto found = fluid.evaluate(prop::internal_energy + prop::heat_capacity_v, rho, at);
    return core::ValueAndDerivative<Real>{found.internal_energy() - energy,
                                          found.heat_capacity_v()};
  };
  return nonlin::solve_increasing(excess, Real(range.lower), Real(range.upper), T);
}

} // namespace ansatz::eos
