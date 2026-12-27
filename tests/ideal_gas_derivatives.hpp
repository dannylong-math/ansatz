// Compares the properties in ideal_gas.hpp, which are derivatives, with the formulas by hand.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>

#include <cmath>
#include <concepts>
#include <cstddef>
#include <tuple>

#include "ideal_gas.hpp"

namespace {
using namespace boost::ut;
using namespace ideal_gas;
using core::Simd;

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
