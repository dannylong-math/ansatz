// Points where a temperature and the energy that belongs to it are known.
#pragma once

#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cstddef>

#include "property_checks.hpp"

namespace temperature_points {

using namespace property_checks;

// Largest relative error of a temperature. The solver stops at steps of 1e-10, or 1e-5 in single
// precision, where the rounding errors of the energy add to it.
template <class Real>
constexpr double allowed = is_single<Real> ? 5e-5 : 1e-10;

// Concentrations, temperature and energy at one point. Each lane is another one.
template <class Real, std::size_t N>
struct Point {
  SmallVector<Real, N> rho;
  Real T;
  Real energy;
};

// Calls check(point) for all concentrations of a fluid at several temperatures in its range.
template <class Real, class Fluid, class Check>
void for_points(const Check& check) {
  constexpr auto& concentrations = Fluid::concentrations;
  constexpr std::array places{0.03, 0.041, 0.23, 0.0002, 0.98};  // 0 and 1 are the bounds
  constexpr std::size_t N = concentrations[0].size();
  const auto gas = Fluid::gas();
  for (std::size_t first = 0; first < concentrations.size() * places.size(); ++first) {
    const auto of = [&](const auto& all, int lane) {
      return all[(first + static_cast<std::size_t>(lane)) % all.size()];
    };
    const auto temperature = [&](int lane) {
      return Fluid::range.lower + of(places, lane) * (Fluid::range.upper - Fluid::range.lower);
    };
    Point<Real, N> point{};
    for (std::size_t i = 0; i < N; ++i) {
      point.rho[i] = per_lane<Real>([&](int lane) { return of(concentrations, lane)[i]; });
    }
    point.T = per_lane<Real>(temperature);
    // In double, so that single precision is not compared with its own rounding errors.
    point.energy = per_lane<Real>([&](int lane) {
      return gas.evaluate(prop::internal_energy, of(concentrations, lane), temperature(lane))
          .internal_energy();
    });
    check(point);
  }
}

}  // namespace temperature_points
