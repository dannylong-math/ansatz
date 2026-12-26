// Compares all properties of an equation of state with known ones, for every type of number.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>

#include "state.hpp"

namespace property_checks {

namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace prop = ansatz::eos::prop;
using ansatz::linalg::SmallVector;
using core::Simd;

using all_types =
    std::tuple<double, float, Simd<double, 2>, Simd<double, 4>, Simd<double, 8>, Simd<float, 8>>;

constexpr auto everything = prop::pressure + prop::helmholtz_energy + prop::entropy +
                            prop::internal_energy + prop::enthalpy + prop::chemical_potential +
                            prop::heat_capacity_v + prop::heat_capacity_p + prop::sound_speed;

template <class Real>
double lane_of(const Real& x, int lane) {
  if constexpr (requires { x[lane]; }) {
    return x[lane];
  } else {
    return x;
  }
}

// A number made of one value for each lane.
template <class Real, class Generator>
Real per_lane(const Generator& generator) {
  if constexpr (requires { Real::size; }) {
    return Real(generator);
  } else {
    return static_cast<Real>(generator(0));
  }
}

// Calls check(rho, T, state) for lanes that hold different states, where state(lane) is one of
// them. Each state comes first once, and so also goes into a plain number.
template <class Real, std::size_t N, std::size_t States, class Check>
void for_states(const std::array<State<N>, States>& states, const Check& check) {
  for (std::size_t first = 0; first < States; ++first) {
    const auto state = [&](int lane) -> const State<N>& {
      return states[(first + static_cast<std::size_t>(lane)) % States];
    };
    SmallVector<Real, N> rho;
    for (std::size_t i = 0; i < N; ++i) {
      rho[i] = per_lane<Real>([&](int lane) { return state(lane).rho[i]; });
    }
    check(rho, per_lane<Real>([&](int lane) { return state(lane).T; }), state);
  }
}

// Compares a property in all lanes with the values that `read` finds in the states. Many terms of
// an energy cancel, so `scale(state)` gives the size that errors are relative to.
template <class Real, class States, class Read, class Scale>
void expect_close(const Real& got, const States& state, const Read& read, const Scale& scale,
                  const char* name) {
  using namespace boost::ut;
  constexpr double relative = is_single<Real> ? 2e-5 : 1e-12;
  for (int lane = 0; lane < lanes<Real>; ++lane) {
    const double tolerance = relative * std::abs(scale(state(lane)));
    expect(approx(lane_of(got, lane), read(state(lane).values), tolerance))
        << name << "T=" << state(lane).T << "lane=" << lane;
  }
}

// Compares every property at every state: asked for alone, and together with all others.
template <class Real, class Gas, std::size_t N, std::size_t States>
void check_properties(const Gas& gas, const std::array<State<N>, States>& states) {
  const auto energy = [](const State<N>& s) {
    return std::abs(s.values.helmholtz_energy) + s.T * std::abs(s.values.entropy);
  };
  for_states<Real>(states, [&](const SmallVector<Real, N>& rho, const Real& T, const auto& state) {
    const auto together = gas.evaluate(everything, rho, T);

    // `read` takes a property from the results and from the stored values.
    const auto check = [&](auto wanted, const auto& read, const auto& want, const auto& scale,
                           const char* name) {
      expect_close(read(gas.evaluate(wanted, rho, T)), state, want, scale, name);
      expect_close(read(together), state, want, scale, name);
    };
#define CHECK_PROPERTY(name, scale)                                     \
  check(                                                                \
      prop::name, [](const auto& fluid) { return fluid.name(); },       \
      [](const auto& values) { return values.name; }, scale, #name)
    CHECK_PROPERTY(pressure, [](const State<N>& s) { return s.values.pressure; });
    CHECK_PROPERTY(helmholtz_energy, energy);
    CHECK_PROPERTY(entropy, [&](const State<N>& s) { return energy(s) / s.T; });
    CHECK_PROPERTY(internal_energy, energy);
    CHECK_PROPERTY(enthalpy, energy);
    CHECK_PROPERTY(heat_capacity_v, [](const State<N>& s) { return s.values.heat_capacity_v; });
    CHECK_PROPERTY(heat_capacity_p, [](const State<N>& s) { return s.values.heat_capacity_p; });
    CHECK_PROPERTY(sound_speed, [](const State<N>& s) { return s.values.sound_speed; });
#undef CHECK_PROPERTY

    for (std::size_t i = 0; i < N; ++i) {
      const auto read = [i](const auto& fluid) { return fluid.chemical_potential()[i]; };
      const auto want = [i](const auto& values) { return values.chemical_potential[i]; };
      const auto scale = [i](const State<N>& s) {
        return std::abs(s.values.chemical_potential[i]) + eos::gas_constant * s.T;
      };
      check(prop::chemical_potential, read, want, scale, "chemical_potential");
    }
  });
}

}  // namespace property_checks
