// Properties of an ideal gas as derivatives of its Helmholtz energy, compared with the formulas
// that follow by hand. The energy has what makes derivatives hard for a compiler: `select` with
// masks, math functions lane by lane, `if_any`, and a species that is absent.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/if_any.hpp>
#include <ansatz/core/math.hpp>

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <tuple>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::Simd;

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

// Compares a property with the one by hand at the point of each lane: calculated for all lanes
// at once, and for each lane as a plain number.
template <class V, class Property, class Expected>
void expect_matches(const Property& property, const Expected& expected) {
  using T = typename V::value_type;
  const auto c = concentrations<V>();
  const V temperature = temperatures<V>();
  const V together = property(c, temperature);
  for (int lane = 0; lane < V::size; ++lane) {
    const Concentrations<T> c_lane{c[0][lane], c[1][lane], c[2][lane]};
    const T alone = property(c_lane, temperature[lane]);
    const double want = expected(ByHand{{c_lane[0], c_lane[1], c_lane[2]}, temperature[lane]});
    const double tolerance = (std::same_as<T, float> ? 3e-5 : 1e-12) * (1 + std::abs(want));
    expect(approx(static_cast<double>(together[lane]), want, tolerance)) << "lane=" << lane;
    expect(approx(static_cast<double>(alone), want, tolerance)) << "alone, lane=" << lane;
  }
}

// Each also tests the plain number in its lanes.
using all_types = std::tuple<Simd<double, 1>, Simd<double, 2>, Simd<double, 4>, Simd<double, 8>,
                             Simd<float, 4>, Simd<float, 8>>;

const suite<"ideal gas derivatives"> ideal_gas_derivatives_suite = [] {
  tag("fn:ansatz::core::gradient") / "gives the chemical potentials"_test = []<class V>() {
    for (std::size_t i = 0; i < 2; ++i) {  // by hand, that of the absent species is infinite
      expect_matches<V>([i](const auto& c, auto T) { return chemical_potentials(c, T)[i]; },
                        [i](const ByHand& gas) { return gas.mu(i); });
    }
  } | all_types{};

  tag("fn:ansatz::core::gradient") / "gives the pressure"_test = []<class V>() {
    expect_matches<V>([](const auto& c, auto T) { return pressure(c, T); },
                      [](const ByHand& gas) { return gas.pressure(); });
  } | all_types{};

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      "a nested derivative gives the heat capacity"_test = []<class V>() {
    expect_matches<V>([](const auto& c, auto T) { return heat_capacity(c, T); },
                      [](const ByHand& gas) { return gas.heat_capacity(); });
  } | all_types{};

  // The temperature is a constant of the inner derivative, and the variable of the outer one.
  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      "a nested derivative by a captured temperature"_test = []<class V>() {
    expect_matches<V>(
        []<class Real>(const Concentrations<Real>& c, Real T) {
          return core::jvp([&](Real x) { return pressure(c, x); }, T, Real(1)).derivative;
        },
        [](const ByHand& gas) { return gas.pressure_slope(); });
    expect_matches<V>(
        []<class Real>(const Concentrations<Real>& c, Real T) {
          const auto mu = [&](Real x) { return chemical_potentials(c, x); };
          return core::jvp(mu, T, Real(1)).derivative[0];
        },
        [](const ByHand& gas) { return gas.mu_slope(0); });
  } | all_types{};

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jacobian") /
      "the jacobian of a gradient has all second derivatives"_test = []<class V>() {
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 2; ++j) {
        expect_matches<V>(
            [i, j]<class Real>(const Concentrations<Real>& c, Real T) {
              const auto mu = [&](const Concentrations<Real>& x) {
                return chemical_potentials(x, T);
              };
              return core::jacobian(mu, c)[i][j];
            },
            [i, j](const ByHand& gas) { return i == j ? R * gas.T / gas.c[i] : 0; });
      }
    }
  } | all_types{};
};
}  // namespace
