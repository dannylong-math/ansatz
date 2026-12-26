/// @file
/// The derivatives of a Helmholtz energy that the properties are made of.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/concepts.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <cstddef>

namespace ansatz::eos::detail {

// Which numbers in EnergyDerivatives are needed.
struct Needs {
  bool value = false;
  bool by_temperature = false;
  bool by_concentration = false;
  bool by_scale = false;
  bool by_temperature_twice = false;
  bool by_temperature_and_scale = false;
  bool by_scale_twice = false;
};

// Helmholtz energy per volume and its derivatives. Those that are not needed may be 0.
template <core::Number Real, std::size_t N> struct EnergyDerivatives {
  Real value{};
  Real by_temperature{};
  linalg::SmallVector<Real, N> by_concentration{}; // at constant temperature
  // By s at s = 1, if all concentrations are multiplied by s.
  Real by_scale{};
  Real by_temperature_twice{};
  Real by_temperature_and_scale{};
  Real by_scale_twice{};
};

// The functions here are inlined because Enzyme 0.0.263 otherwise does not find the derivatives
// inside a function that is differentiated once more.

// Value of f, whose variables are in a vector, and its derivatives: first those by each variable,
// and then the value itself.
template <class F, core::Number Real, std::size_t N>
[[clang::always_inline]] ANSATZ_FUNCTION linalg::SmallVector<Real, N + 1>
slopes_and_value(const F& f, const linalg::SmallVector<Real, N>& x) {
  if constexpr (N == 1) {
    const auto [value, slope] = core::jvp(f, x, linalg::SmallVector<Real, 1>{1});
    return {slope, value};
  } else {
    const auto [value, slopes] = core::value_and_gradient(f, x);
    linalg::SmallVector<Real, N + 1> all;
    for (std::size_t i = 0; i < N; ++i) all[i] = slopes[i];
    all[N] = value;
    return all;
  }
}

template <class Model, core::Number Real, std::size_t N>
ANSATZ_FUNCTION Real scaled_energy(const Model& model, const linalg::SmallVector<Real, N>& rho,
                                   const Real& T, const Real& scale) {
  linalg::SmallVector<Real, N> scaled;
  for (std::size_t i = 0; i < N; ++i) scaled[i] = scale * rho[i];
  return model.helmholtz_density(scaled, T);
}

// Calculates what is needed, in one pass over the model, and a second one for by_scale_twice.
//
// All variables of a derivative are in one vector. First come the concentrations or, if derivatives
// by each of them are not needed, their scale. The temperature is the last.
template <Needs needs, HelmholtzModel Model, core::Number Real, std::size_t N>
[[clang::always_inline]] ANSATZ_FUNCTION EnergyDerivatives<Real, N>
energy_derivatives(const Model& model, const linalg::SmallVector<Real, N>& rho, const Real& T) {
  constexpr bool by_T =
      needs.by_temperature || needs.by_temperature_twice || needs.by_temperature_and_scale;
  constexpr bool by_scale = needs.by_scale || needs.by_temperature_and_scale;
  constexpr std::size_t amounts = needs.by_concentration ? N : (by_scale ? 1 : 0);
  constexpr std::size_t variables = amounts + (by_T ? 1 : 0);

  EnergyDerivatives<Real, N> result;
  if constexpr (variables == 0) {
    if constexpr (needs.value) result.value = model.helmholtz_density(rho, T);
  } else {
    using Point = linalg::SmallVector<Real, variables>;
    const auto energy = [&](const Point& x) {
      Real temperature = T;
      if constexpr (by_T) temperature = x[amounts];
      if constexpr (needs.by_concentration) {
        linalg::SmallVector<Real, N> concentrations;
        for (std::size_t i = 0; i < N; ++i) concentrations[i] = x[i];
        return model.helmholtz_density(concentrations, temperature);
      } else if constexpr (by_scale) {
        return scaled_energy(model, rho, temperature, x[0]);
      } else {
        return model.helmholtz_density(rho, temperature);
      }
    };

    Point x;
    if constexpr (needs.by_concentration) {
      for (std::size_t i = 0; i < N; ++i) x[i] = rho[i];
    } else if constexpr (by_scale) {
      x[0] = 1;
    }
    if constexpr (by_T) x[amounts] = T;

    // The derivative along the scale, from those by the amounts.
    const auto along_scale = [&](const linalg::SmallVector<Real, variables + 1>& slopes) {
      if constexpr (!needs.by_concentration) return slopes[0];
      Real sum = 0;
      for (std::size_t i = 0; i < amounts; ++i) sum += x[i] * slopes[i];
      return sum;
    };

    linalg::SmallVector<Real, variables + 1> first;
    if constexpr (needs.by_temperature_twice || needs.by_temperature_and_scale) {
      Point along_T;
      along_T[amounts] = 1;
      const auto [value, derivative] =
          core::jvp([&](const Point& y) { return slopes_and_value(energy, y); }, x, along_T);
      first = value;
      result.by_temperature_twice = derivative[amounts];
      if constexpr (amounts > 0) result.by_temperature_and_scale = along_scale(derivative);
    } else {
      first = slopes_and_value(energy, x);
    }
    result.value = first[variables];
    if constexpr (by_T) result.by_temperature = first[amounts];
    if constexpr (amounts > 0) result.by_scale = along_scale(first);
    if constexpr (needs.by_concentration) {
      for (std::size_t i = 0; i < N; ++i) result.by_concentration[i] = first[i];
    }
  }

  if constexpr (needs.by_scale_twice) {
    const auto slope = [&](const Real& s) {
      const auto energy = [&](const Real& y) { return scaled_energy(model, rho, T, y); };
      return core::jvp(energy, s, 1).derivative;
    };
    result.by_scale_twice = core::jvp(slope, Real(1), 1).derivative;
  }
  return result;
}

} // namespace ansatz::eos::detail
