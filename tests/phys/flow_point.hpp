// A point in a flow, described by density, velocity and temperature, and the flux of mass, momentum
// and energy there. The equations of the library work with other variables.
#pragma once

#include <ansatz/core/simd.hpp>

#include <array>
#include <cstddef>

namespace flow_point {

template <class Real>
constexpr int lanes = 1;
template <class T, int N>
constexpr int lanes<ansatz::core::Simd<T, N>> = N;

template <class Real>
constexpr bool is_single = sizeof(Real) == lanes<Real> * sizeof(float);

// A number whose lanes come from a function of the lane.
template <class Real>
Real per_lane(const auto& function) {
  if constexpr (lanes<Real> == 1) {
    return static_cast<Real>(function(0));
  } else {
    return Real(function);
  }
}

template <class Real>
double lane_of(const Real& x, int lane) {
  if constexpr (requires { x[lane]; }) {
    return x[lane];
  } else {
    return x;
  }
}

template <int D>
using PerDirection = std::array<double, std::size_t{D}>;

template <int D>
struct Primitive {
  double density = 1.3;
  double temperature = 0.9;
  PerDirection<D> velocity = first({0.4, -0.7, 0.25});
  PerDirection<D> density_slope = first({0.6, -0.2, 0.35});
  PerDirection<D> temperature_slope = first({-0.45, 0.15, 0.8});
  // Row i has the derivatives of velocity i.
  std::array<PerDirection<D>, std::size_t{D}> velocity_slope = velocity_slopes();

  static constexpr PerDirection<D> first(const std::array<double, 3>& all) {
    PerDirection<D> some{};
    for (std::size_t d = 0; d < some.size(); ++d) { some[d] = all[d]; }
    return some;
  }

  static constexpr std::array<PerDirection<D>, std::size_t{D}> velocity_slopes() {
    constexpr std::array<std::array<double, 3>, 3> all{
        {{0.5, -0.3, 0.2}, {0.9, 0.7, -0.6}, {-0.1, 0.4, -0.8}}};
    std::array<PerDirection<D>, std::size_t{D}> some{};
    for (std::size_t i = 0; i < some.size(); ++i) { some[i] = first(all[i]); }
    return some;
  }

  [[nodiscard]] double kinetic_energy() const {
    double sum = 0;
    for (const double u : velocity) { sum += u * u / 2; }
    return sum;
  }
};

// Density, momentum and total energy, then the gradient of each. The internal energy per volume
// comes with its derivatives by the density and the temperature.
template <int D>
std::array<double, std::size_t{D + 2} * std::size_t{D + 1}>
conserved(const Primitive<D>& at, double energy, double energy_by_density,
          double energy_by_temperature) {
  std::array<double, std::size_t{D + 2} * std::size_t{D + 1}> all{};
  constexpr std::size_t n = D;
  const auto slope = [&](std::size_t c, std::size_t d) -> double& {
    return all[n + 2 + c * n + d];
  };
  all[0] = at.density;
  all[n + 1] = energy + at.density * at.kinetic_energy();
  for (std::size_t i = 0; i < n; ++i) { all[1 + i] = at.density * at.velocity[i]; }
  for (std::size_t d = 0; d < n; ++d) {
    slope(0, d) = at.density_slope[d];
    slope(n + 1, d) = energy_by_density * at.density_slope[d] +
                      energy_by_temperature * at.temperature_slope[d] +
                      at.kinetic_energy() * at.density_slope[d];
    for (std::size_t i = 0; i < n; ++i) {
      slope(1 + i, d) = at.density_slope[d] * at.velocity[i] + at.density * at.velocity_slope[i][d];
      slope(n + 1, d) += at.density * at.velocity[i] * at.velocity_slope[i][d];
    }
  }
  return all;
}

// The flux of each component along each direction, for a fluid of Newton and the law of Fourier.
template <int D>
std::array<double, std::size_t{D + 2} * std::size_t{D}>
flux(const Primitive<D>& at, double energy, double pressure, double viscosity,
     double conductivity) {
  std::array<double, std::size_t{D + 2} * std::size_t{D}> all{};
  constexpr std::size_t n = D;
  double divergence = 0;
  for (std::size_t i = 0; i < n; ++i) { divergence += at.velocity_slope[i][i]; }
  for (std::size_t d = 0; d < n; ++d) {
    all[d] = at.density * at.velocity[d];
    double& heat = all[(n + 1) * n + d];
    heat = (energy + at.density * at.kinetic_energy() + pressure) * at.velocity[d] -
           conductivity * at.temperature_slope[d];
    for (std::size_t i = 0; i < n; ++i) {
      double stress = viscosity * (at.velocity_slope[i][d] + at.velocity_slope[d][i]);
      if (i == d) { stress -= viscosity * 2 / 3 * divergence; }
      all[(1 + i) * n + d] = at.density * at.velocity[i] * at.velocity[d] - stress;
      if (i == d) { all[(1 + i) * n + d] += pressure; }
      heat -= stress * at.velocity[i];
    }
  }
  return all;
}

}  // namespace flow_point
