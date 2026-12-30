// Properties of an ideal gas as derivatives of its Helmholtz energy, for tests, and the formulas
// that follow by hand. The energy has what makes derivatives hard for a compiler: `select` with
// masks, math functions lane by lane, `if_any`, and a species that is absent.
#pragma once

#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/if_any.hpp>
#include <ansatz/core/math.hpp>

#include <array>
#include <cmath>
#include <cstddef>

namespace ideal_gas {

namespace core = ansatz::core;

constexpr double R = 8.314462618;  // [J/(mol K)]
constexpr std::size_t species = 3;
constexpr double T_mid = 1000;                        // the heat capacities change here [K]
constexpr double T_hot = 1500;                        // an extra term starts here [K]
constexpr double extra = 0.002;                       // its factor [J/(mol K^2)]
constexpr std::array<double, species> low{20, 21, 30};  // heat capacities [J/(mol K)]
constexpr std::array<double, species> high{25, 30, 50};

template <class Real>
using Concentrations = std::array<Real, species>;

// Helmholtz energy per volume.
template <class Real>
Real energy(const Concentrations<Real>& c, Real T) {
  Real sum = 0;
  for (std::size_t i = 0; i < species; ++i) {
    const Real safe = core::max(c[i], Real(1e-30));  // no logarithm of zero
    const Real cv = core::select(T < Real(T_mid), Real(low[i]), Real(high[i]));
    const Real thermal = cv * (T - Real(T_mid) - T * core::log(T / Real(T_mid)));
    sum += c[i] * (Real(R) * T * (core::log(safe) - 1) + thermal);
  }
  core::if_any(T > Real(T_hot), [&] {
    const Real above = core::select(T > Real(T_hot), T - Real(T_hot), Real(0));
    sum -= Real(extra) * c[0] * above * above;
  });
  return sum;
}

template <class Real>
Concentrations<Real> chemical_potentials(const Concentrations<Real>& c, Real T) {
  return core::gradient([&](const Concentrations<Real>& x) { return energy(x, T); }, c);
}

template <class Real>
Real pressure(const Concentrations<Real>& c, Real T) {
  const auto mu = chemical_potentials(c, T);
  Real sum = -energy(c, T);
  for (std::size_t i = 0; i < species; ++i) { sum += c[i] * mu[i]; }
  return sum;
}

template <class Real>
Real heat_capacity(const Concentrations<Real>& c, Real T) {
  const auto slope = [&](Real x) {
    return core::gradient([&](Real y) { return energy(c, y); }, x);
  };
  return -T * core::jvp(slope, T, Real(1)).derivative;
}

// The same by hand, at one point.
struct ByHand {
  std::array<double, species> c;
  double T;

  double cv(std::size_t i) const { return T < T_mid ? low[i] : high[i]; }
  double pressure_slope() const { return R * (c[0] + c[1] + c[2]); }
  double pressure() const { return pressure_slope() * T; }
  double heat_capacity() const {
    const double jump = T > T_hot ? 2 * extra * c[0] * T : 0;
    return c[0] * cv(0) + c[1] * cv(1) + c[2] * cv(2) + jump;
  }
  double mu(std::size_t i) const {
    const double above = i == 0 && T > T_hot ? T - T_hot : 0;
    return R * T * std::log(c[i]) + cv(i) * (T - T_mid - T * std::log(T / T_mid)) -
           extra * above * above;
  }
  double mu_slope(std::size_t i) const {
    const double above = i == 0 && T > T_hot ? T - T_hot : 0;
    return R * std::log(c[i]) - cv(i) * std::log(T / T_mid) - 2 * extra * above;
  }
};

// Lanes on both sides of each limit, between 400 K and 2000 K.
template <class Real>
Real temperatures() {
  return Real([](int lane) { return 400 + 533 * (lane % 4) + 3 * lane; });
}

// The last species is absent in every second lane.
template <class Real>
Concentrations<Real> concentrations() {
  return {Real([](int lane) { return 2 + 0.25 * lane; }), Real([](int) { return 0.5; }),
          Real([](int lane) { return lane % 2 == 0 ? 0 : 3; })};
}

}  // namespace ideal_gas
