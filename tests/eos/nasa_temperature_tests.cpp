// The temperature that belongs to an energy, next to where two ranges of NASA polynomials meet.
#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/nasa_7.hpp>
#include <ansatz/eos/nasa_9.hpp>
#include <ansatz/eos/temperature_from_energy.hpp>
#include <ansatz/nonlin/point_solve.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <tuple>

#include "nasa_7_reference.hpp"
#include "nasa_9_reference.hpp"
#include "property_checks.hpp"
#include "temperature_points.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;
using eos::TemperatureRange;
using temperature_points::allowed;
using ansatz::nonlin::PointSolveError;

using some_types = std::tuple<double, float, Simd<double, 4>, Simd<float, 8>>;

template <class Gas, std::size_t N>
double energy_at(const Gas& gas, const SmallVector<double, N>& rho, double T) {
  return gas.evaluate(prop::internal_energy, rho, T).internal_energy();
}
template <class Gas, std::size_t N>
double heat_capacity_at(const Gas& gas, const SmallVector<double, N>& rho, double T) {
  return gas.evaluate(prop::heat_capacity_v, rho, T).heat_capacity_v();
}

// Finds the temperatures of several energies, one in each lane, from guesses near and far. Calls
// check(energy, T) for each.
template <class Real, class Gas, std::size_t N, std::size_t Cases, class Check>
void for_solutions(const Gas& gas, const SmallVector<double, N>& rho, const TemperatureRange& range,
                   double boundary, const std::array<double, Cases>& energies, const Check& check) {
  for (const double guess : {boundary, boundary - 50, boundary + 50, range.lower, range.upper}) {
    for (std::size_t first = 0; first < Cases; ++first) {
      const auto energy = [&](int lane) {
        return energies[(first + static_cast<std::size_t>(lane)) % Cases];
      };
      Real T(static_cast<float>(guess));
      const auto error = eos::temperature_from_energy(gas, SmallVector<Real, N>(rho),
                                                      per_lane<Real>(energy), range, T);
      expect(error == PointSolveError::none) << "guess=" << guess;
      for (int lane = 0; lane < lanes<Real>; ++lane) { check(energy(lane), lane_of(T, lane)); }
    }
  }
}

// Expects to find temperatures around a boundary, at most as far off as the energy jumps there.
template <class Real, class Gas>
void check_boundary(const Gas& gas, const TemperatureRange& range, double boundary) {
  const SmallVector<double, 3> rho{10, 5, 2};
  const double heat_capacity = heat_capacity_at(gas, rho, boundary);
  const double after = std::nextafter(boundary, range.upper);
  const double jump =
      std::abs(energy_at(gas, rho, after) - energy_at(gas, rho, boundary)) / heat_capacity;
  expect(that % jump < 1e-3) << "the data is as smooth as it should be, in K";
  const std::array temperatures{boundary - 20,   boundary - 1e-3, boundary,
                                after,           boundary + 1e-3, boundary + 20};
  std::array<double, temperatures.size()> energies{};
  for (std::size_t i = 0; i < energies.size(); ++i) {
    energies[i] = energy_at(gas, rho, temperatures[i]);
  }
  for_solutions<Real>(gas, rho, range, boundary, energies, [&](double energy, double T) {
    double nearest = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < energies.size(); ++i) {
      if (energies[i] == energy) { nearest = std::min(nearest, std::abs(T - temperatures[i])); }
    }
    expect(that % nearest <= allowed<Real> * boundary + jump) << "T=" << T;
  });
}

// One species with a heat capacity c_v / R of 3 and then 5. At 1000 K, its energy jumps by what
// heats the gas by `jump` below.
eos::EquationOfState<eos::Nasa7<1>> jumping_gas(double jump) {
  return eos::EquationOfState{eos::Nasa7{std::array{
      eos::Nasa7Species{.molar_mass = 0.03,
                        .reference_pressure = 1e5,
                        .temperatures = {200, 1000, 3000},
                        .coefficients = {{{4}, {6, 0, 0, 0, 0, -2000 + 3 * jump}}}}}}};
}
constexpr TemperatureRange jumping_range{.lower = 200, .upper = 3000};

const suite<"temperature between two ranges"> nasa_temperature_suite = [] {
  tag("fn:ansatz::eos::temperature_from_energy") / tag("fn:ansatz::eos::Nasa7") /
      tag("fn:ansatz::eos::Nasa9") / "finds temperatures around each boundary"_test =
      []<class Real>() {
        const eos::EquationOfState nasa_7{eos::Nasa7{nasa_7_reference::species}};
        for (const double boundary : {1000.0, 1478.0}) {
          check_boundary<Real>(nasa_7, {.lower = 300, .upper = 3500}, boundary);
        }
        const eos::EquationOfState nasa_9{eos::Nasa9{nasa_9_reference::species}};
        for (const double boundary : {1000.0, 6000.0}) {
          check_boundary<Real>(nasa_9, {.lower = 200, .upper = 20000}, boundary);
        }
      } | some_types{};

  tag("fn:ansatz::eos::temperature_from_energy") / tag("fn:ansatz::eos::Nasa7") /
      "an energy inside a jump belongs to the boundary"_test = []<class Real>() {
    const auto gas = jumping_gas(10);
    const SmallVector<double, 1> rho{40};
    const double heat = heat_capacity_at(gas, rho, 1000);
    const double below = energy_at(gas, rho, 1000);
    for_solutions<Real>(gas, rho, jumping_range, 1000,
                        std::array{below + 1 * heat, below + 5 * heat, below + 9 * heat},
                        [](double /*energy*/, double T) {
                          expect(approx(T, 1000, allowed<Real> * 1000));
                        });
  } | some_types{};

  // Energies of 990 to 1000 K then also belong to a temperature up to 1006 K.
  tag("fn:ansatz::eos::temperature_from_energy") / tag("fn:ansatz::eos::Nasa7") /
      "is off by at most the jump if the energy jumps down"_test = []<class Real>() {
    const auto gas = jumping_gas(-10);
    const SmallVector<double, 1> rho{40};
    const double heat = heat_capacity_at(gas, rho, 1000);
    const double below = energy_at(gas, rho, 1000);
    const double rounding = 2 * allowed<Real> * 1000 * heat;
    for_solutions<Real>(
        gas, rho, jumping_range, 1000,
        std::array{below - 20 * heat, below - 9 * heat, below - 5 * heat, below - 1 * heat,
                   below + 20 * heat},
        [&](double energy, double T) {
          expect(approx(energy_at(gas, rho, T), energy, rounding)) << "T=" << T;
        });

    // From some guesses, the last tiny step to the energy just above 1000 K crosses to the other
    // side, where the energy is higher by the jump.
    const double above = energy_at(gas, rho, std::nextafter(1000.0, 2000.0));
    for (int guess = 1000; guess < 2400; guess += 10) {
      Real T(static_cast<float>(guess));
      const auto error = eos::temperature_from_energy(gas, SmallVector<Real, 1>(rho), Real(above),
                                                      jumping_range, T);
      expect(error == PointSolveError::none) << "guess=" << guess;
      for (int lane = 0; lane < lanes<Real>; ++lane) {
        const double energy = energy_at(gas, rho, lane_of(T, lane));
        expect(approx(energy, above, below - above + rounding)) << "guess=" << guess;
      }
    }
  } | some_types{};

  tag("fn:ansatz::eos::temperature_from_energy") / tag("fn:ansatz::core::jvp") /
      "the derivative is that of the range"_test = []<class Real>() {
    const auto gas = jumping_gas(0);
    const auto temperature = [&](const Real& energy) {
      Real T = 1000;
      const auto error = eos::temperature_from_energy(gas, SmallVector<Real, 1>{40}, energy,
                                                      jumping_range, T);
      return error == PointSolveError::none ? T : Real(0);
    };
    constexpr std::array temperatures{999.0, 1001.0, 400.0, 2500.0};
    for (std::size_t first = 0; first < temperatures.size(); ++first) {
      const auto want = [&](int lane) {
        return temperatures[(first + static_cast<std::size_t>(lane)) % temperatures.size()];
      };
      const auto energy = per_lane<Real>(
          [&](int lane) { return energy_at(gas, SmallVector<double, 1>{40}, want(lane)); });
      const auto got = core::jvp(temperature, energy, Real(1));
      for (int lane = 0; lane < lanes<Real>; ++lane) {
        const double T = want(lane);
        const double slope = 1 / (40 * eos::gas_constant * (T < 1000 ? 3 : 5));
        expect(approx(lane_of(got.value, lane), T, allowed<Real> * T));
        expect(approx(lane_of(got.derivative, lane), slope, 1e-5 * slope)) << "T=" << T;
      }
    }
  } | some_types{};
};
}  // namespace
