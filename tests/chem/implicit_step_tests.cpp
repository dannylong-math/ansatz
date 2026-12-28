// Implicit steps at a point, made with the Jacobian of the rates, end in chemical equilibrium.

#include <algorithm>
#include <ansatz/chem/kinetics.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/eos/temperature_from_energy.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/nonlin/point_newton.hpp>
#include <ansatz/nonlin/point_solve.hpp>
#include <array>
#include <boost/ut.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <tuple>

#include "../eos/property_checks.hpp"
#include "hydrogen.hpp"
#include "random_states.hpp"

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
namespace core = ansatz::core;
namespace eos = ansatz::eos;
namespace mass_action = ansatz::chem::mass_action;
namespace nonlin = ansatz::nonlin;
using ansatz::linalg::SmallVector;
using property_checks::lane_of;
using property_checks::lanes;
using property_checks::per_lane;
using random_states::Generator;
using random_states::State;

constexpr eos::TemperatureRange range{.lower = 200, .upper = 6000};

double sum(const SmallVector<double, 7>& x) { return x.dot({1, 1, 1, 1, 1, 1, 1}); }

double energy_at(const auto& gas, const State& at) {
  return gas.evaluate(eos::prop::internal_energy, at.rho, at.T).internal_energy();
}

// A step of the backward Euler method at constant volume, and at constant energy or temperature.
// It fails if there is no solution without negative concentrations near the state before.
template <class Real, class Gas, class Kinetics>
bool step(const Gas& gas, const Kinetics& kinetics, bool constant_energy, const Real& energy,
          double dt, SmallVector<Real, 7>& rho, Real& T) {
  using Vector = SmallVector<Real, 7>;
  const Vector before = rho;
  const auto find_temperature = [&](const Vector& x, Real& guess) {
    return not constant_energy || eos::temperature_from_energy(gas, x, energy, range, guess) ==
                                      nonlin::PointSolveError::none;
  };
  const auto equations = [&](const Vector& x) {
    Real at = T;
    if (not find_temperature(x, at)) { at = Real(std::numeric_limits<double>::quiet_NaN()); }
    const auto slopes = constant_energy ? kinetics.jacobian_by_energy(gas, x, at)
                                        : kinetics.jacobian(gas, x, at);
    nonlin::ValueAndJacobian<Real, 7> found;
    found.value = x - before - Real(dt) * kinetics.production_rates(gas, x, at);
    for (std::size_t i = 0; i < 7; ++i) {
      for (std::size_t j = 0; j < 7; ++j) {
        found.jacobian[i, j] = Real(i == j ? 1 : 0) - Real(dt) * slopes[i, j];
      }
    }
    return found;
  };
  Vector next = rho;
  if (nonlin::solve_newton(equations, next, {.max_iterations = 20}) !=
      nonlin::PointSolveError::none) {
    return false;
  }
  for (std::size_t i = 0; i < 7; ++i) {
    if (not core::all_of(next[i] >= Real(0))) { return false; }
  }
  rho = next;
  return find_temperature(rho, T);
}

const suite<"implicit steps"> implicit_steps_suite = [] {
  tag("fn:ansatz::chem::Kinetics::jacobian") /
      tag("fn:ansatz::chem::Kinetics::jacobian_by_energy") /
      "steps far beyond the chemical times end in equilibrium"_test = []<class Real>() {
    const auto check = [](const auto& gas, const auto& kinetics, bool constant_energy) {
      Generator random;
      for (int repetition = 0; repetition < 20; ++repetition) {
        // Equilibria that a generator finds without the rates, and starts with the same atoms and
        // the same energy or temperature.
        std::array<State, lanes<Real>> equilibria;
        std::array<State, lanes<Real>> starts;
        for (std::size_t lane = 0; lane < equilibria.size(); ++lane) {
          State& end = equilibria[lane];
          do { end = random.in_equilibrium(gas); } while (end.T < 2000);
          std::array<double, 3> elements{};
          for (std::size_t a = 0; a < 3; ++a) {
            for (std::size_t i = 0; i < 7; ++i) {
              elements[a] += hydrogen::atoms[a][i] * end.rho[i];
            }
          }
          const SmallVector<double, 7> unburnt{
              elements[0] / 2, elements[1] / 2, 0, 0, 0, 0, elements[2] / 2};
          starts[lane] = {.rho = 0.9 * end.rho + 0.1 * unburnt, .T = end.T};
          if (constant_energy) {
            expect(eos::temperature_from_energy(gas, starts[lane].rho, energy_at(gas, end), range,
                                                starts[lane].T) == nonlin::PointSolveError::none);
          }
        }
        const auto in_lanes = [](const auto& value) {
          return per_lane<Real>([&](int lane) { return value(static_cast<std::size_t>(lane)); });
        };
        SmallVector<Real, 7> rho;
        for (std::size_t i = 0; i < 7; ++i) {
          rho[i] = in_lanes([&](std::size_t lane) { return starts[lane].rho[i]; });
        }
        Real T = in_lanes([&](std::size_t lane) { return starts[lane].T; });
        const Real energy =
            in_lanes([&](std::size_t lane) { return energy_at(gas, equilibria[lane]); });

        double dt = 1e-6;  // [s]
        int failures = 0;
        for (int steps = 0; steps < 20 && failures < 20;) {
          if (step(gas, kinetics, constant_energy, energy, dt, rho, T)) {
            ++steps;
            dt = std::min(10 * dt, 100.0);
          } else {
            ++failures;
            dt /= 10;
          }
        }
        expect(that % failures < 20);
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          const State& want = equilibria[static_cast<std::size_t>(lane)];
          for (std::size_t i = 0; i < 7; ++i) {
            expect(approx(lane_of(rho[i], lane), want.rho[i], 1e-8 * want.rho[i]))
                << "species" << i;
          }
          expect(approx(lane_of(T, lane), want.T, 1e-8 * want.T));
          for (const auto& atoms : hydrogen::atoms) {
            double change = 0;
            for (std::size_t i = 0; i < 7; ++i) {
              change += atoms[i] * (lane_of(rho[i], lane) - want.rho[i]);
            }
            expect(approx(change, 0.0, 1e-10 * sum(want.rho)));
          }
        }
      }
    };
    const auto mechanism = hydrogen::mechanism();
    for (const bool constant_energy : {false, true}) {
      check(hydrogen::ideal_gas(), chem::Kinetics{mechanism}, constant_energy);
      check(hydrogen::real_gas(), chem::Kinetics{mechanism, mass_action::activity},
            constant_energy);
    }
  } | std::tuple<double, core::Simd<double, 4>>{};
};
}  // namespace
