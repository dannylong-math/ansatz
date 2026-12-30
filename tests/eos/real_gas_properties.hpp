// Properties of a gas with a residual part, compared with formulas by hand.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/constant_heat_capacity.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>

#include "fugacity_reference.hpp"
#include "property_checks.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;
namespace reference = fugacity_reference;

// Molecules that take up room, and attract each other less when it is warmer. The energy is
// -c R T ln(1 - B) - A g(T), with c the sum of all rho_i, B that of b_i rho_i, A the square of that
// of a_i rho_i, and g = 1 - T / 1000 + (T / 2000)^2.
struct Interactions {
  static constexpr std::size_t component_count = 3;
  static constexpr std::array a{1.0, 0.8, 1.5};
  static constexpr std::array b{4e-4, 5e-4, 1e-3};

  template <core::Number Real>
  Real helmholtz_density(const SmallVector<Real, 3>& rho, Real T) const {
    Real c = 0;
    Real filled = 0;
    Real attraction = 0;
    for (std::size_t i = 0; i < 3; ++i) {
      c += rho[i];
      filled += Real(b[i]) * rho[i];
      attraction += Real(a[i]) * rho[i];
    }
    const Real g = 1 - T / 1000 + T * T / 4000000;
    return -c * Real(eos::gas_constant) * T * core::log(1 - filled) - attraction * attraction * g;
  }
};

// Derivative of the pressure by the temperature.
double slope_of_pressure(const State<3>& state) {
  double c = 0;
  double free = 1;
  double sum = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    c += state.rho[i];
    free -= Interactions::b[i] * state.rho[i];
    sum += Interactions::a[i] * state.rho[i];
  }
  return c * eos::gas_constant / free - sum * sum * (-1e-3 + state.T / 2e6);
}

// Derivative of the pressure by one concentration.
double pressure_by_species(const State<3>& state, std::size_t i) {
  const double RT = eos::gas_constant * state.T;
  double c = 0;
  double free = 1;
  double sum = 0;
  for (std::size_t j = 0; j < 3; ++j) {
    c += state.rho[j];
    free -= Interactions::b[j] * state.rho[j];
    sum += Interactions::a[j] * state.rho[j];
  }
  const double g = 1 - state.T / 1000 + state.T * state.T / 4e6;
  return RT / free + c * RT * Interactions::b[i] / (free * free) -
         2 * sum * Interactions::a[i] * g;
}

// Adds the residual part to a state of the ideal gas.
State<3> with_interactions(State<3> state) {
  const auto& rho = state.rho;
  const double T = state.T;
  const double RT = eos::gas_constant * T;
  const double c = rho[0] + rho[1] + rho[2];
  double free = 1;
  double sum = 0;
  double density = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    free -= Interactions::b[i] * rho[i];
    sum += Interactions::a[i] * rho[i];
    density += reference::species[i].molar_mass * rho[i];
  }
  const double g = 1 - T / 1000 + T * T / 4e6;
  const double g_slope = -1e-3 + T / 2e6;
  const double A = sum * sum;

  auto& v = state.values;
  const double helmholtz = -c * RT * std::log(free) - A * g;
  const double entropy = c * eos::gas_constant * std::log(free) + A * g_slope;
  v.pressure = c * RT / free - A * g;
  v.helmholtz_energy += helmholtz;
  v.entropy += entropy;
  v.internal_energy += helmholtz + T * entropy;
  v.enthalpy = v.internal_energy + v.pressure;
  for (std::size_t i = 0; i < 3; ++i) {
    v.chemical_potential[i] += -RT * std::log(free) + c * RT * Interactions::b[i] / free -
                               2 * sum * Interactions::a[i] * g;
  }
  v.heat_capacity_v += T * A / 2e6;
  const double pressure_by_T = slope_of_pressure(state);
  const double stiffness = c * RT / (free * free) - 2 * A * g;  // c dp/dc
  v.heat_capacity_p = v.heat_capacity_v + T * pressure_by_T * pressure_by_T / stiffness;
  v.sound_speed = std::sqrt(v.heat_capacity_p / v.heat_capacity_v * stiffness / density);
  return state;
}

// The states with interactions, and one with a trace of a species, which an absent one can become.
template <class Real>
std::array<State<3>, 5> states_to_differentiate() {
  std::array<State<3>, 5> states{};
  for (std::size_t i = 0; i < 4; ++i) { states[i] = with_interactions(reference::states<Real>[i]); }
  states[4] = states[3];
  states[4].rho[1] = 1e-22;
  return states;
}

// The same fluid at another temperature, and with all concentrations multiplied by `scale`.
State<3> moved(State<3> state, double T, double scale) {
  state.T = T;
  state.values = {};
  for (std::size_t i = 0; i < 3; ++i) {
    state.rho[i] *= scale;
    state.values.heat_capacity_v +=
        state.rho[i] * (reference::species[i].heat_capacity - eos::gas_constant);
  }
  return with_interactions(state);
}

const suite<"real gas properties"> real_gas_properties_suite = [] {
  tag("fn:ansatz::eos::EquationOfState::evaluate") /
      "all properties of a gas with a residual part"_test = []<class Real>() {
    auto states = reference::states<Real>;
    for (auto& state : states) { state = with_interactions(state); }
    const eos::EquationOfState gas{eos::ConstantHeatCapacity{reference::species}, Interactions{}};
    check_properties<Real>(gas, states);
  } | all_types{};

  // As an implicit flow solver does. The derivatives by hand are thermodynamic identities.
  tag("fn:ansatz::eos::EquationOfState::evaluate") / tag("fn:ansatz::core::jvp") /
      "properties can be differentiated"_test = []<class Real>() {
    const eos::EquationOfState gas{eos::ConstantHeatCapacity{reference::species}, Interactions{}};
    for_states<Real>(states_to_differentiate<Real>(), [&](const SmallVector<Real, 3>& rho,
                                                          const Real& T, const auto& state) {
      const auto properties = [&](const SmallVector<Real, 4>& x) {
        const auto fluid =
            gas.evaluate(prop::pressure + prop::internal_energy + prop::chemical_potential,
                         SmallVector<Real, 3>{x[0], x[1], x[2]}, x[3]);
        const auto& mu = fluid.chemical_potential();
        return std::array{fluid.pressure(), fluid.internal_energy(), mu[0], mu[1], mu[2]};
      };
      const SmallVector<Real, 4> x{rho[0], rho[1], rho[2], T};
      const auto by_T = core::jvp(properties, x, {0, 0, 0, 1}).derivative;
      const auto by_scale = core::jvp(properties, x, {rho[0], rho[1], rho[2], 0}).derivative;
      const auto times_rho = [&](const auto& slopes) {
        return rho[0] * slopes[2] + rho[1] * slopes[3] + rho[2] * slopes[4];
      };
      const Real potentials_by_T = times_rho(by_T);
      const Real potentials_by_scale = times_rho(by_scale);

      for (int lane = 0; lane < lanes<Real>; ++lane) {
        const auto& at = state(lane);
        const auto& v = at.values;
        const double pressure_by_T = slope_of_pressure(at);
        const double size = std::abs(v.entropy) + v.heat_capacity_p + pressure_by_T;
        const auto expect_near = [&](const Real& got, double want, double scale,
                                     const char* name) {
          expect(approx(lane_of(got, lane), want, (is_single<Real> ? 1e-4 : 1e-11) * scale))
              << name << "T=" << at.T << "lane=" << lane;
        };
        const double stiffness =
            at.T * pressure_by_T * pressure_by_T / (v.heat_capacity_p - v.heat_capacity_v);
        expect_near(by_T[0], pressure_by_T, size, "pressure by T");
        expect_near(by_T[1], v.heat_capacity_v, size, "energy by T");
        expect_near(potentials_by_T, pressure_by_T - v.entropy, size, "potentials by T");
        expect_near(by_scale[0], stiffness, size * at.T, "pressure by scale");
        expect_near(by_scale[1], v.enthalpy - at.T * pressure_by_T,
                    size * at.T + std::abs(v.enthalpy), "energy by scale");
        expect_near(potentials_by_scale, stiffness, size * at.T, "potentials by scale");
      }
    });
  } | all_types{};

  // Third derivatives of the energy, compared with differences of the formulas by hand. Only with
  // the chemical potentials do they reach the logarithm of an absent species.
  tag("fn:ansatz::eos::EquationOfState::evaluate") / tag("fn:ansatz::core::jvp") /
      "heat capacities and the speed of sound can be differentiated"_test = []<class Real>() {
    const eos::EquationOfState gas{eos::ConstantHeatCapacity{reference::species}, Interactions{}};
    for_states<Real>(states_to_differentiate<Real>(), [&](const SmallVector<Real, 3>& rho,
                                                          const Real& T, const auto& state) {
      const auto properties = [&](const SmallVector<Real, 4>& x) {
        const auto fluid =
            gas.evaluate(prop::heat_capacity_v + prop::heat_capacity_p + prop::sound_speed +
                             prop::chemical_potential,
                         SmallVector<Real, 3>{x[0], x[1], x[2]}, x[3]);
        return std::array{fluid.heat_capacity_v(), fluid.heat_capacity_p(), fluid.sound_speed()};
      };
      const SmallVector<Real, 4> x{rho[0], rho[1], rho[2], T};
      const auto by_T = core::jvp(properties, x, {0, 0, 0, T}).derivative;
      const auto by_scale = core::jvp(properties, x, {rho[0], rho[1], rho[2], 0}).derivative;

      for (int lane = 0; lane < lanes<Real>; ++lane) {
        const auto& at = state(lane);
        constexpr double step = 1e-5;
        const auto hotter = moved(at, at.T * (1 + step), 1).values;
        const auto colder = moved(at, at.T * (1 - step), 1).values;
        const auto denser = moved(at, at.T, 1 + step).values;
        const auto thinner = moved(at, at.T, 1 - step).values;
        const auto expect_slopes = [&](std::size_t i, auto property, const char* name) {
          const double tolerance = (is_single<Real> ? 1e-4 : 1e-9) * at.values.*property;
          const auto slope = [&](const auto& up, const auto& down) {
            return (up.*property - down.*property) / (2 * step);
          };
          expect(approx(lane_of(by_T[i], lane), slope(hotter, colder), tolerance))
              << name << "by T, T=" << at.T << "lane=" << lane;
          expect(approx(lane_of(by_scale[i], lane), slope(denser, thinner), tolerance))
              << name << "by scale, T=" << at.T << "lane=" << lane;
        };
        using Values = eos::AllProperties<double, 3>;
        expect_slopes(0, &Values::heat_capacity_v, "heat_capacity_v");
        expect_slopes(1, &Values::heat_capacity_p, "heat_capacity_p");
        expect_slopes(2, &Values::sound_speed, "sound_speed");
      }
    });
  } | all_types{};

  tag("fn:ansatz::eos::EquationOfState::evaluate") / tag("fn:ansatz::core::jvp") /
      tag("fn:ansatz::core::gradient") / "a derivative by each species"_test = []<class Real>() {
    const eos::EquationOfState gas{eos::ConstantHeatCapacity{reference::species}, Interactions{}};
    for_states<Real>(states_to_differentiate<Real>(), [&](const SmallVector<Real, 3>& rho,
                                                          const Real& T, const auto& state) {
      const auto pressure = [&](const SmallVector<Real, 4>& x) {
        return gas
            .evaluate(prop::pressure + prop::chemical_potential,
                      SmallVector<Real, 3>{x[0], x[1], x[2]}, x[3])
            .pressure();
      };
      const SmallVector<Real, 4> x{rho[0], rho[1], rho[2], T};
      const auto slopes = core::gradient(pressure, x);
      for (std::size_t i = 0; i < 3; ++i) {
        SmallVector<Real, 4> direction{};
        direction[i] = 1;
        const Real slope = core::jvp(pressure, x, direction).derivative;
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          const double want = pressure_by_species(state(lane), i);
          const double tolerance = (is_single<Real> ? 1e-4 : 1e-11) * std::abs(want);
          expect(approx(lane_of(slope, lane), want, tolerance)) << "jvp, i=" << i;
          expect(approx(lane_of(slopes[i], lane), want, tolerance)) << "gradient, i=" << i;
        }
      }
    });
  } | all_types{};
};
}  // namespace
