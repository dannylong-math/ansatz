// An ideal gas with constant heat capacities in closed form, as a fluid for tests that run without
// derivatives.
#pragma once

#include <ansatz/core/simd.hpp>
#include <ansatz/phys/fluid.hpp>

namespace test_fluids {

struct PerfectGas {
  double gamma = 1.4;          // ratio of the heat capacities
  double heat_capacity = 1.8;  // of a mass, at constant volume

  [[nodiscard]] double pressure(double density, double T) const {
    return (gamma - 1) * density * heat_capacity * T;
  }

  template <ansatz::core::Number Real>
  ansatz::phys::FluidState<Real> state(const Real& density, const Real& energy) const {
    ansatz::phys::FluidState<Real> result;
    result.pressure = Real(gamma - 1) * energy;
    result.temperature = energy / (density * Real(heat_capacity));
    result.temperature_by_density = -result.temperature / density;
    result.temperature_by_energy = Real(1) / (density * Real(heat_capacity));
    result.is_valid = density > 0 && energy > 0;
    return result;
  }
};

}  // namespace test_fluids
