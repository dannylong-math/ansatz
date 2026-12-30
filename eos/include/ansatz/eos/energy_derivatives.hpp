/// @file
/// The derivatives of a Helmholtz energy that the properties are made of.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/concepts.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <cstddef>
#include <utility>

namespace ansatz::eos::detail {

// Which numbers in EnergyDerivatives are needed.
struct Needs {
  bool value = false;
  bool by_temperature = false;
  bool by_concentration = false;
  bool by_temperature_twice = false;
};

// Helmholtz energy per volume and its derivatives. Those that are not needed may be 0.
template <core::Number Real, std::size_t N> struct EnergyDerivatives {
  Real value{};
  Real by_temperature{};
  linalg::SmallVector<Real, N> by_concentration{}; // at constant temperature
  Real by_temperature_twice{};
};

// Calculates what is needed, in one pass over the model.
//
// All variables of a derivative are in one vector: the concentrations and the temperature, or only
// one of them.
template <Needs needs, HelmholtzModel Model, core::Number Real, std::size_t N>
ANSATZ_FUNCTION EnergyDerivatives<Real, N>
energy_derivatives(const Model& model, const linalg::SmallVector<Real, N>& rho, const Real& T) {
  constexpr bool by_T = needs.by_temperature || needs.by_temperature_twice;
  constexpr std::size_t concentrations = needs.by_concentration ? N : 0;
  constexpr std::size_t variables = concentrations + (by_T ? 1 : 0);

  EnergyDerivatives<Real, N> result;
  if constexpr (variables == 0) {
    if constexpr (needs.value) result.value = model.helmholtz_density(rho, T);
  } else {
    using Point = linalg::SmallVector<Real, variables>;
    const auto energy = [&](const Point& x) {
      Real temperature = T;
      if constexpr (by_T) temperature = x[concentrations];
      if constexpr (needs.by_concentration) {
        linalg::SmallVector<Real, N> amounts;
        for (std::size_t i = 0; i < N; ++i) amounts[i] = x[i];
        return model.helmholtz_density(amounts, temperature);
      } else {
        return model.helmholtz_density(rho, temperature);
      }
    };
    // The derivatives by all variables, then the value.
    const auto slopes_and_value = [&](const Point& x) {
      if constexpr (variables == 1) {
        const auto [value, slope] = core::jvp(energy, x, Point{1});
        return linalg::SmallVector<Real, 2>{slope, value};
      } else {
        const auto [value, slopes] = core::value_and_gradient(energy, x);
        linalg::SmallVector<Real, variables + 1> all;
        for (std::size_t i = 0; i < variables; ++i) all[i] = slopes[i];
        all[variables] = value;
        return all;
      }
    };

    Point x;
    if constexpr (needs.by_concentration) {
      for (std::size_t i = 0; i < N; ++i) x[i] = rho[i];
    }
    if constexpr (by_T) x[concentrations] = T;

    linalg::SmallVector<Real, variables + 1> first;
    if constexpr (needs.by_temperature_twice) {
      Point along_T;
      along_T[concentrations] = 1;
      const auto [value, derivative] = core::jvp(slopes_and_value, x, along_T);
      first = value;
      result.by_temperature_twice = derivative[concentrations];
    } else {
      first = slopes_and_value(x);
    }
    result.value = first[variables];
    if constexpr (by_T) result.by_temperature = first[concentrations];
    if constexpr (needs.by_concentration) {
      for (std::size_t i = 0; i < N; ++i) result.by_concentration[i] = first[i];
    }
  }
  return result;
}

} // namespace ansatz::eos::detail
