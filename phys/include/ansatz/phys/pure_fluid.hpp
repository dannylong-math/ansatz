/// @file
/// A fluid of one species for a flow, from an equation of state.
///
/// Link to the CMake target `ansatz::eos` as well to use it. The other headers of `ansatz::phys` do
/// not need it.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/concepts.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/eos/temperature_from_energy.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/nonlin/point_solve.hpp>
#include <ansatz/phys/fluid.hpp>

#include <limits>

namespace ansatz::phys {

/// A fluid of one species, whose thermodynamics come from an `ansatz::eos::EquationOfState`.
///
/// ```cpp
/// const eos::EquationOfState air{eos::ConstantHeatCapacity{std::array{
///     eos::ConstantHeatCapacitySpecies{.molar_mass = 0.02897, .heat_capacity = 29.1}}}};
/// const phys::PureFluid fluid(air, {.lower = 200, .upper = 3000});
/// ```
///
/// Flows work with masses and `ansatz::eos` with moles; this class converts between them. All
/// numbers are in SI units.
///
/// The energy counts from the reference state of the equation of state, so it can be negative. What
/// makes a state impossible is an energy that belongs to no temperature in the given range, a
/// density that is not positive, or anything else that `EquationOfState::is_valid` rejects.
///
/// It satisfies `Fluid`, and builds with `-O1` or higher.
///
/// @tparam Ideal Type of the ideal part of the equation of state.
/// @tparam Residual Type of its residual part.
template <eos::IdealModel Ideal, eos::HelmholtzModel Residual>
  requires(Ideal::component_count == 1)
class PureFluid {
public:
  /// Combines an equation of state with the temperatures that may occur.
  ///
  /// @param gas The equation of state, of which this object keeps a copy.
  /// @param range Where to look for temperatures, within what the equation of state describes.
  /// @throws core::FatalError if a bound is missing or not finite, or if they are not positive and
  ///   in order.
  PureFluid(const eos::EquationOfState<Ideal, Residual>& gas, const eos::TemperatureRange& range)
      : gas_(gas), range_(range) {
    // This is false for NaN.
    if (!(range.lower > 0 && range.lower < range.upper &&
          range.upper <= std::numeric_limits<float>::max())) {
      core::fatal("the bounds of the temperature have to be positive, finite and in order");
    }
  }

  /// The pressure and the temperature.
  ///
  /// With `Simd`, all lanes count as invalid if there is no temperature in the range for one.
  ///
  /// @tparam Real Type of the numbers.
  /// @param density Mass per volume [kg/m^3].
  /// @param energy Internal energy per volume [J/m^3].
  /// @return The state.
  // TODO(benchmarks): the solve starts from the middle of the range. The temperature that the point
  // had before is a better guess, but needs a place to keep it.
  template <core::Number Real>
  [[nodiscard]] ANSATZ_FUNCTION FluidState<Real> state(const Real& density,
                                                       const Real& energy) const {
    using Concentration = linalg::SmallVector<Real, 1>;
    const Real moles = Real(1 / gas_.molar_masses()[0]); // in a mass of 1
    const Concentration rho{moles * density};
    Real T = Real((range_.lower + range_.upper) / 2);
    const auto error = eos::temperature_from_energy(gas_, rho, energy, range_, T);

    const auto found = gas_.evaluate(eos::prop::pressure + eos::prop::heat_capacity_v, rho, T);
    const auto energy_at = [&](const Concentration& at) {
      return gas_.evaluate(eos::prop::internal_energy, at, T).internal_energy();
    };
    // At constant energy, dT = -(dU/drho)_T drho / c_v.
    const Real energy_by_density = core::jvp(energy_at, rho, Concentration{moles}).derivative;

    FluidState<Real> result;
    result.pressure = found.pressure();
    result.temperature = T;
    result.temperature_by_density = -energy_by_density / found.heat_capacity_v();
    result.temperature_by_energy = Real(1) / found.heat_capacity_v();
    result.is_valid = gas_.is_valid(rho, T);
    if (error != nonlin::PointSolveError::none) result.is_valid = {};
    return result;
  }

private:
  eos::EquationOfState<Ideal, Residual> gas_; ///< The equation of state.
  eos::TemperatureRange range_;               ///< Where to look for temperatures.
};

} // namespace ansatz::phys
