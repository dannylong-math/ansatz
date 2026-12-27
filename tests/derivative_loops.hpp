// Derivatives taken at each point of a loop, as programs do. The results have to be those of the
// same functions called one by one, bit for bit, and those of formulas by hand.
//
//   const suite<"derivatives in serial loops"> suite_name = [] {
//     add_derivative_loop_tests<core::backend::Serial>();
//   };
//
// Compiled for several backends, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/for_each.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/with_derivative.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <vector>

#include "derivative_error.hpp"
#include "ideal_gas.hpp"
#include "stated_derivatives.hpp"

namespace derivative_loops {

namespace core = ansatz::core;
using derivative_checks::lane_of;
using derivative_checks::lanes;

template <class Real>
using LaneNumber = std::remove_cvref_t<decltype(core::reduce(Real(0)))>;

constexpr std::size_t points = 48;  // a multiple of all numbers of lanes

// One array for each quantity, as in a program.
template <class T, std::size_t N>
using Fields = std::array<std::vector<T>, N>;

template <class Real, class T>
Real load(const T* from) {
  if constexpr (lanes<Real> == 1) {
    return Real(*from);
  } else {
    return Real([from](int lane) { return from[lane]; });
  }
}

// Calculates f at all points, as many at once as Real has lanes. `loop` calls a function for each
// index below a limit. It gets a function that holds pointers only.
template <class Real, class F, class T, std::size_t Inputs, class Loop>
auto evaluate(const F& f, const Fields<T, Inputs>& in, const Loop& loop) {
  using Results = std::invoke_result_t<const F&, const std::array<Real, Inputs>&>;
  constexpr std::size_t results = std::tuple_size_v<Results>;
  Fields<T, results> out;
  std::array<const T*, Inputs> from{};
  std::array<T*, results> to{};
  for (std::size_t k = 0; k < Inputs; ++k) { from[k] = in[k].data(); }
  for (std::size_t k = 0; k < results; ++k) {
    out[k].resize(points);
    to[k] = out[k].data();
  }
  loop(static_cast<core::LocalIndex>(points / lanes<Real>), [=](core::LocalIndex batch) {
    const auto first = static_cast<std::size_t>(batch) * lanes<Real>;
    std::array<Real, Inputs> x{};
    for (std::size_t k = 0; k < Inputs; ++k) { x[k] = load<Real>(from[k] + first); }
    const Results y = f(x);
    for (std::size_t k = 0; k < results; ++k) {
      for (int lane = 0; lane < lanes<Real>; ++lane) { to[k][first + lane] = lane_of(y[k], lane); }
    }
  });
  return out;
}

// Calls a function in a way that the compiler cannot join with other calls.
template <class Body>
[[gnu::noinline]] void call_alone(const Body& body, core::LocalIndex i) {
  body(i);
  asm volatile("");
}

template <std::floating_point T>
auto bits(T number) {
  return std::bit_cast<std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>(number);
}

// `want(x)` gives the results at one point in double. The errors are relative, or absolute below 1.
template <class B, class Real, class F, class T, std::size_t Inputs, class Want>
void expect_loop(const F& f, const Fields<T, Inputs>& in, const Want& want, double tolerance) {
  using namespace boost::ut;
  const auto looped = evaluate<Real>(f, in, [](core::LocalIndex size, const auto& body) {
    const core::Context context{B()};
    const auto result = core::for_each(context, {.begin = 0, .end = size}, [=](core::LocalIndex i) {
      body(i);
      return core::EvaluationError::none;
    });
    expect(static_cast<bool>(result));
  });
  const auto alone = evaluate<Real>(f, in, [](core::LocalIndex size, const auto& body) {
    for (core::LocalIndex i = 0; i < size; ++i) { call_alone(body, i); }
  });
  for (std::size_t i = 0; i < points; ++i) {
    std::array<double, Inputs> x{};
    for (std::size_t k = 0; k < Inputs; ++k) { x[k] = in[k][i]; }
    const auto exact = want(x);
    static_assert(std::tuple_size_v<decltype(exact)> == std::tuple_size_v<decltype(looped)>);
    for (std::size_t k = 0; k < exact.size(); ++k) {
      expect(that % bits(looped[k][i]) == bits(alone[k][i])) << "point=" << i << "result=" << k;
      expect(approx(static_cast<double>(looped[k][i]), exact[k],
                    tolerance * (1 + std::abs(exact[k]))))
          << "point=" << i << "result=" << k;
    }
  }
}

// Different at each point, and on both sides of all limits in the energy.
template <class T>
Fields<T, 4> gas_states() {
  Fields<T, 4> in;
  for (std::size_t i = 0; i < points; ++i) {
    const auto at = static_cast<T>(i);
    in[0].push_back(2 + at / 4);
    in[1].push_back(T(0.5) + at / 64);
    in[2].push_back(i % 2 == 0 ? T(0) : 3 + at / 8);  // absent at every second point
    in[3].push_back(400 + 33 * at);
  }
  return in;
}

// Everything that ideal_gas_derivatives.hpp tests, at c = (x0, x1, x2) and T = x3.
struct IdealGas {
  template <class Real>
  auto operator()(const std::array<Real, 4>& x) const {
    const ideal_gas::Concentrations<Real> c{x[0], x[1], x[2]};
    const Real T = x[3];
    const auto energy = [&](const auto& y) { return ideal_gas::energy(y, T); };
    const auto by_c = [&](const auto& y) { return ideal_gas::chemical_potentials(y, T); };
    const auto by_T = [&](Real y) { return ideal_gas::chemical_potentials(c, y); };
    const auto pressure = [&](Real y) { return ideal_gas::pressure(c, y); };
    const auto [value, mu] = core::value_and_gradient(energy, c);
    const auto [p, dp_dT] = core::jvp(pressure, T, Real(1));
    const auto dmu_dT = core::jvp(by_T, T, Real(1)).derivative;
    const auto dmu_dc = core::jacobian(by_c, c);
    return std::array{mu[0] * c[0] + mu[1] * c[1] + mu[2] * c[2] - value,
                      mu[0],
                      mu[1],
                      p,
                      dp_dT,
                      dmu_dT[0],
                      dmu_dc[0][0],
                      dmu_dc[0][1],
                      dmu_dc[1][1],
                      dmu_dc[2][2],
                      ideal_gas::heat_capacity(c, T)};
  }

  static std::array<double, 11> by_hand(const std::array<double, 4>& x) {
    const ideal_gas::ByHand gas{{x[0], x[1], x[2]}, x[3]};
    const double RT = ideal_gas::R * gas.T;
    return {gas.pressure(),
            gas.mu(0),
            gas.mu(1),
            gas.pressure(),
            gas.pressure_slope(),
            gas.mu_slope(0),
            RT / gas.c[0],
            0,
            RT / gas.c[1],
            gas.c[2] > 0 ? RT / gas.c[2] : 0,
            gas.heat_capacity()};
  }
};

// Functions that state their derivative: exp and log inside another function of x0, and a solve for
// the temperature at the energy x1 and the density x2.
struct Stated {
  core::WithDerivative<stated_derivatives::Temperature> temperature;

  template <class Real>
  auto operator()(const std::array<Real, 3>& x) const {
    using stated_derivatives::own_exp;
    using stated_derivatives::own_log;
    const auto f = [](Real y) { return own_exp(y * y) + y * own_log(y); };
    const auto slope = [&](Real y) { return core::gradient(f, y); };
    const auto [first, second] = core::jvp(slope, x[0], Real(1));

    const std::array<Real, 2> state{x[1], x[2]};
    const auto slopes = [&](const auto& y) { return core::gradient(temperature, y); };
    const auto dT = slopes(state);
    const auto along = core::jvp(temperature, state, {Real(1), Real(0)});
    const auto curvature = core::jacobian(slopes, state);
    return std::array{core::jvp(f, x[0], Real(1)).derivative,
                      first,
                      second,
                      along.value,
                      along.derivative * state[0],
                      dT[0] * state[0],
                      dT[1],
                      curvature[0][0] * state[0] * state[0],
                      curvature[0][1] * state[0],
                      curvature[1][1]};
  }

  static std::array<double, 10> by_hand(const std::array<double, 3>& x) {
    const double exp = std::exp(x[0] * x[0]);
    const double first = 2 * x[0] * exp + std::log(x[0]) + 1;
    const double e = x[1];
    const stated_derivatives::ByHand T{.e = e, .rho = x[2]};
    return {first,
            first,
            (2 + 4 * x[0] * x[0]) * exp + 1 / x[0],
            T.T,
            T.slope(0) * e,
            T.slope(0) * e,
            T.slope(1),
            T.curvature(0, 0) * e * e,
            T.curvature(0, 1) * e,
            T.curvature(1, 1)};
  }
};

template <class T>
Fields<T, 3> stated_inputs() {
  Fields<T, 3> in;
  for (std::size_t i = 0; i < points; ++i) {
    const auto at = static_cast<T>(i);
    in[0].push_back(T(0.4) + at / 32);
    in[1].push_back(400000 + 20000 * at);
    in[2].push_back(T(1.2) + at / 64);
  }
  return in;
}

template <class... Backends>
void add_derivative_loop_tests() {
  using namespace boost::ut;

  tag("fn:ansatz::core::for_each") / tag("fn:ansatz::core::gradient") /
      tag("fn:ansatz::core::value_and_gradient") / tag("fn:ansatz::core::jvp") /
      tag("fn:ansatz::core::jacobian") /
      "properties of an ideal gas at each point of a loop"_test = []<class Real>() {
    using T = LaneNumber<Real>;
    const double tolerance = std::same_as<T, float> ? 3e-5 : 1e-12;
    (expect_loop<Backends, Real>(IdealGas{}, gas_states<T>(), IdealGas::by_hand, tolerance), ...);
  } | stated_derivatives::all_types{};

  tag("fn:ansatz::core::for_each") / tag("fn:ansatz::core::WithDerivative") /
      tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      tag("fn:ansatz::core::jacobian") /
      "functions that state their derivative at each point of a loop"_test = []<class Real>() {
    using T = LaneNumber<Real>;
    const double tolerance = std::same_as<T, float> ? 3e-5 : 1e-11;
    const Stated f{core::WithDerivative{
        stated_derivatives::Temperature{.gas = &stated_derivatives::gas}}};
    (expect_loop<Backends, Real>(f, stated_inputs<T>(), Stated::by_hand, tolerance), ...);
  } | stated_derivatives::all_types{};
}

}  // namespace derivative_loops
