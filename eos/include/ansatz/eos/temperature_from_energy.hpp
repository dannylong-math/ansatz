/// @file
/// The temperature of a fluid whose internal energy is known.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/with_derivative.hpp>
#include <ansatz/eos/concepts.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/nonlin/bracketed.hpp>
#include <ansatz/nonlin/point_solve.hpp>

#include <cstddef>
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

namespace detail {

// The temperature as a function of the concentrations and the energy, which are in one vector as
// it states its derivative by all of them. Everything else is a constant for derivatives.
template <class Fluid, core::Number Real> struct TemperatureFromEnergy {
  static constexpr std::size_t N = Fluid::component_count;
  using Concentrations = linalg::SmallVector<Real, N>;
  using Point = linalg::SmallVector<Real, N + 1>;

  const Fluid* fluid;
  TemperatureRange range;
  Real guess;
  nonlin::PointSolveError* error; // a function that Enzyme differentiates returns only numbers

  Real operator()(const Point& x) const {
    const Concentrations rho = concentrations(x);
    const auto excess = [&](const Real& T) {
      const auto found = fluid->evaluate(prop::internal_energy + prop::heat_capacity_v, rho, T);
      return core::ValueAndDerivative<Real>{found.internal_energy() - x[N],
                                            found.heat_capacity_v()};
    };
    Real T = guess;
    *error = nonlin::solve_increasing(excess, Real(range.lower), Real(range.upper), T);
    return T;
  }

  // dT = (de - sum of dU/drho_i drho_i) / c_v, where dU/drho_i is at constant temperature.
  Real derivative(const Point& x, const Point& dx, const Real& T) const {
    const Concentrations rho = concentrations(x);
    const auto energy = [&](const Concentrations& at) {
      return fluid->evaluate(prop::internal_energy, at, T).internal_energy();
    };
    // TODO(benchmarks): both derivatives of the energy could come from one pass over the model.
    const Real by_rho = core::jvp(energy, rho, concentrations(dx)).derivative;
    return (dx[N] - by_rho) / fluid->evaluate(prop::heat_capacity_v, rho, T).heat_capacity_v();
  }

private:
  static Concentrations concentrations(const Point& x) {
    Concentrations rho;
    for (std::size_t i = 0; i < N; ++i) rho[i] = x[i];
    return rho;
  }
};

} // namespace detail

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
/// Its derivatives do not follow the iterations. They come from
///
/// \f[ dT = \frac{de - \sum_i (\partial U / \partial \rho_i)_T \, d\rho_i}{c_v} \f]
///
/// where \f$e\f$ is the energy, \f$U\f$ that of the fluid as a function of concentrations and
/// temperature, and \f$c_v\f$ its heat capacity per volume. So `ansatz::core::jvp` and
/// `ansatz::core::gradient` can differentiate a kernel that contains the solve, by the energy and
/// the concentrations. The guess counts as a constant. If the solve fails, so that `T` is still the
/// guess, the derivatives mean nothing.
///
/// Second derivatives of the temperature do not compile. Where a kernel needs a derivative of the
/// temperature, such as its gradient for a heat flux, write out the formula above in the kernel.
/// That can be differentiated once more.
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
  using Solve = detail::TemperatureFromEnergy<EquationOfState<Ideal, Residual>, Real>;
  typename Solve::Point x;
  for (std::size_t i = 0; i < Ideal::component_count; ++i) x[i] = rho[i];
  x[Ideal::component_count] = energy;
  auto error = nonlin::PointSolveError::none;
  T = core::WithDerivative{Solve{&fluid, range, T, &error}}(x);
  return error;
}

} // namespace ansatz::eos
