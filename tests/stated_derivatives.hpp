// Functions that state their derivative, for tests: exp, log, and an iterative solve for a
// temperature.
#pragma once

#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/with_derivative.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>

#include "derivative_error.hpp"

namespace stated_derivatives {

namespace core = ansatz::core;
using core::Simd;

struct Exp {
  template <class Real>
  Real operator()(Real x) const { return core::exp(x); }

  template <class Real>
  Real derivative(Real /*x*/, Real dx, Real value) const { return value * dx; }
};

struct Log {
  template <class Real>
  Real operator()(Real x) const { return core::log(x); }

  template <class Real>
  Real derivative(Real x, Real dx) const { return dx / x; }
};

// A gas with the energy e = rho (a T + b T^2 / 2) per volume.
struct Gas {
  double a;
  double b;
};
constexpr Gas gas{.a = 700, .b = 0.2};

// Newton's method for the temperature, from the energy and the density.
struct Temperature {
  const Gas* gas;
  double start = 300;

  template <class Real>
  Real operator()(const std::array<Real, 2>& x) const {
    const Real a = Real(gas->a);
    const Real b = Real(gas->b);
    const Real energy = x[0] / x[1];
    const Real tolerance = energy * Real(derivative_checks::is_single<Real> ? 1e-6 : 1e-13);
    Real T = Real(start);
    for (int iteration = 0; iteration < 50; ++iteration) {
      const Real residual = energy - T * (a + b * T / 2);
      const auto converged = core::abs(residual) <= tolerance;
      if (core::all_of(converged)) { break; }
      T = core::select(converged, T, T + residual / (a + b * T));
    }
    return T;
  }

  // From de = (e / rho) d rho + rho c_v dT, with c_v = a + b T.
  template <class Real>
  Real derivative(const std::array<Real, 2>& x, const std::array<Real, 2>& dx, Real T) const {
    return (dx[0] - x[0] / x[1] * dx[1]) / (x[1] * (Real(gas->a) + Real(gas->b) * T));
  }
};

constexpr core::WithDerivative own_exp{Exp{}};
constexpr core::WithDerivative own_log{Log{}};

// Derivatives of the temperature by energy and density, from e = rho (a T + b T^2 / 2).
struct ByHand {
  double e;
  double rho;
  double T = (std::sqrt(gas.a * gas.a + 2 * gas.b * e / rho) - gas.a) / gas.b;
  double cv = gas.a + gas.b * T;

  // By the energy per mass, u = e / rho.
  double first = 1 / cv;
  double second = -gas.b / (cv * cv * cv);

  double slope(std::size_t j) const { return j == 0 ? first / rho : -first * e / (rho * rho); }
  double curvature(std::size_t i, std::size_t j) const {
    const std::array<double, 2> du{1 / rho, -e / (rho * rho)};
    const double d2u = i + j == 0 ? 0 : i + j == 1 ? -1 / (rho * rho) : 2 * e / (rho * rho * rho);
    return second * du[i] * du[j] + first * d2u;
  }
};

template <class Real>
ByHand by_hand(const std::array<Real, 2>& x, int lane) {
  return {.e = derivative_checks::lane_of(x[0], lane),
          .rho = derivative_checks::lane_of(x[1], lane)};
}

template <class Real>
constexpr double largest_error = derivative_checks::is_single<Real> ? 1e-5 : 1e-8;

// Different in each lane.
template <class Real>
Real spread(double first, double step) {
  using T = decltype(core::reduce(Real(0)));
  if constexpr (derivative_checks::lanes<Real> == 1) {
    return Real(static_cast<T>(first));
  } else {
    return Real([=](int lane) { return static_cast<T>(first + step * lane); });
  }
}

template <class Real>
Real small_numbers() { return spread<Real>(0.4, 0.3); }

// Energy and density, between about 400 K and 1200 K.
template <class Real>
std::array<Real, 2> states() { return {spread<Real>(4e5, 1.5e5), spread<Real>(1.2, 0.05)}; }

using all_types = std::tuple<double, Simd<double, 1>, Simd<double, 2>, Simd<double, 4>,
                             Simd<double, 8>, float, Simd<float, 4>, Simd<float, 8>>;

}  // namespace stated_derivatives
