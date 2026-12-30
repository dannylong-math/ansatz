// Derivatives of the temperature that belongs to an energy.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/eos/temperature_from_energy.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/nonlin/point_solve.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>

#include "fluids.hpp"
#include "fugacity_reference.hpp"
#include "property_checks.hpp"
#include "temperature_points.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;
using eos::temperature_from_energy;
using temperature_points::for_points;
using ansatz::nonlin::PointSolveError;

using some_types = std::tuple<double, float, Simd<double, 4>, Simd<float, 8>>;

// The concentrations, and then the energy: all that the temperature depends on.
template <class Real, std::size_t N>
SmallVector<Real, N + 1> joined(const SmallVector<Real, N>& rho, const Real& energy) {
  SmallVector<Real, N + 1> x;
  for (std::size_t i = 0; i < N; ++i) { x[i] = rho[i]; }
  x[N] = energy;
  return x;
}
template <class Real, std::size_t N>
SmallVector<Real, N - 1> concentrations(const SmallVector<Real, N>& x) {
  SmallVector<Real, N - 1> rho;
  for (std::size_t i = 0; i + 1 < N; ++i) { rho[i] = x[i]; }
  return rho;
}

// The temperature as a function of those, started far from the solution.
template <class Fluid>
struct Temperature {
  PointSolveError* status;
  decltype(Fluid::gas()) gas = Fluid::gas();

  template <class Real, std::size_t N>
  Real operator()(const SmallVector<Real, N>& x) const {
    Real T = 700;
    const auto error = temperature_from_energy(gas, concentrations(x), x[N - 1], Fluid::range, T);
    if (error != PointSolveError::none) { *status = error; }
    return T;
  }
};

// One lane of a vector, in double.
template <class Real, std::size_t N>
SmallVector<double, N> lane_of_all(const SmallVector<Real, N>& x, int lane) {
  SmallVector<double, N> one;
  for (std::size_t i = 0; i < N; ++i) { one[i] = lane_of(x[i], lane); }
  return one;
}

// Differences of f in double, by one of its variables.
template <class F, std::size_t N>
double difference(const F& f, SmallVector<double, N> x, std::size_t i, double step) {
  const double middle = x[i];
  const auto at = [&](double shift) {
    x[i] = middle + shift * step;
    return f(x);
  };
  return (8 * (at(1) - at(-1)) - (at(2) - at(-2))) / (12 * step);
}

const suite<"derivatives of the temperature"> temperature_derivatives_suite = [] {
  // From the energy, the sum of rho_i u_i with u_i = h_i + cp_i (T - T_i) - R T.
  tag("fn:ansatz::eos::temperature_from_energy") /
      "derivatives agree with the formula for constant heat capacities"_test = []<class Real>() {
    for_points<Real, fluids::Mixture>([&](const auto& point) {
      auto status = PointSolveError::none;
      const Temperature<fluids::Mixture> temperature{&status};
      const auto x = joined(point.rho, point.energy);
      const auto slopes = core::gradient(temperature, x);
      expect(status == PointSolveError::none);
      for (std::size_t j = 0; j < 4; ++j) {
        SmallVector<Real, 4> direction;
        direction[j] = 1;
        const Real slope = core::jvp(temperature, x, direction).derivative;
        for (int lane = 0; lane < lanes<Real>; ++lane) {
          const double T = lane_of(point.T, lane);
          double heat_capacity = 0;
          std::array<double, 4> energies{0, 0, 0, -1};
          double size = j < 3 ? eos::gas_constant * T : 1;
          for (std::size_t i = 0; i < 3; ++i) {
            const auto& s = fugacity_reference::species[i];
            energies[i] = s.reference_enthalpy +
                          s.heat_capacity * (T - s.reference_temperature) - eos::gas_constant * T;
            heat_capacity += lane_of(point.rho[i], lane) * (s.heat_capacity - eos::gas_constant);
            if (i == j) { size += std::abs(s.reference_enthalpy) + 30 * s.heat_capacity * T; }
          }
          const double want = -energies[j] / heat_capacity;
          const double allowed = (is_single<Real> ? 1e-5 : 1e-13) * size / heat_capacity;
          expect(approx(lane_of(slope, lane), want, allowed)) << "jvp, j=" << j;
          expect(approx(lane_of(slopes[j], lane), want, allowed)) << "gradient, j=" << j;
        }
      }
    });
  } | some_types{};

  tag("fn:ansatz::eos::temperature_from_energy") / "derivatives agree with differences"_test =
      []<class Fluid>() {
        const auto check = []<class Real>() {
          for_points<Real, Fluid>([]<std::size_t N>(
                                      const temperature_points::Point<Real, N>& point) {
            auto status = PointSolveError::none;
            const Temperature<Fluid> temperature{&status};
            const auto x = joined(point.rho, point.energy);
            const auto slopes = core::gradient(temperature, x);
            SmallVector<Real, N + 1> mixed;
            for (std::size_t j = 0; j < N; ++j) { mixed[j] = 1 + static_cast<int>(j); }
            mixed[N] = x[N];
            const auto along = core::jvp(temperature, x, mixed);
            for (int lane = 0; lane < lanes<Real>; ++lane) {
              const auto at = lane_of_all(x, lane);
              double total = 0;
              for (std::size_t j = 0; j < N; ++j) { total += at[j]; }
              const double T = lane_of(point.T, lane);
              const double allowed = is_single<Real> ? 1e-3 : 1e-7;
              double sum = 0;
              double sizes = 0;
              for (std::size_t j = 0; j <= N; ++j) {
                const double slope = lane_of(slopes[j], lane);
                // A step that changes the temperature a little.
                const double step =
                    std::min(1e-3 * T / std::abs(slope), j < N ? 0.01 * total : INFINITY);
                const double want = difference(temperature, at, j, step);
                const double size = std::max(std::abs(want), j < N ? T / total : 0);
                expect(approx(slope, want, allowed * size)) << "j=" << j << "T=" << T;
                sum += want * lane_of(mixed[j], lane);
                sizes += size * std::abs(lane_of(mixed[j], lane));
              }
              expect(approx(lane_of(along.derivative, lane), sum, allowed * sizes)) << "T=" << T;
              expect(approx(lane_of(along.value, lane), T, 2e-4 * T));
            }
            expect(status == PointSolveError::none);
          });
        };
        check.template operator()<double>();
        check.template operator()<float>();
        check.template operator()<Simd<double, 4>>();
        check.template operator()<Simd<float, 8>>();
      } | fluids::all{};

  // What a flow needs: properties at the temperature, and how fast the temperature changes along a
  // line. The latter is written out, as its own derivative could not be taken otherwise.
  tag("fn:ansatz::eos::temperature_from_energy") / tag("fn:ansatz::core::jvp") /
      "a kernel with properties at the temperature can be differentiated"_test =
      []<class Fluid>() {
        const auto check = []<class Real>() {
          for_points<Real, Fluid>([]<std::size_t N>(
                                      const temperature_points::Point<Real, N>& point) {
            auto status = PointSolveError::none;
            const Temperature<Fluid> temperature{&status};
            const auto kernel = [&]<class Number>(const SmallVector<Number, N + 1>& x) {
              const auto rho = concentrations(x);
              const Number T = temperature(x);
              const auto fluid = temperature.gas.evaluate(
                  prop::pressure + prop::chemical_potential + prop::sound_speed +
                      prop::heat_capacity_v,
                  rho, T);
              const auto energy = [&](const SmallVector<Number, N>& at) {
                return temperature.gas.evaluate(prop::internal_energy, at, T).internal_energy();
              };
              const SmallVector<Number, N> along(rho);  // the density changes, but not the energy
              const Number change = -core::jvp(energy, rho, along).derivative;
              Number gibbs_energy = 0;
              for (std::size_t i = 0; i < N; ++i) {
                gibbs_energy += rho[i] * fluid.chemical_potential()[i];
              }
              return std::array{fluid.pressure(), gibbs_energy, fluid.sound_speed(),
                                change / fluid.heat_capacity_v()};
            };
            const auto x = joined(point.rho, point.energy);
            // Hotter by about T, with the same composition.
            SmallVector<Real, N + 1> direction;
            direction[N] = point.T * Fluid::gas()
                                         .evaluate(prop::heat_capacity_v, point.rho, point.T)
                                         .heat_capacity_v();
            const auto slopes = core::jvp(kernel, x, direction).derivative;
            expect(status == PointSolveError::none);
            for (int lane = 0; lane < lanes<Real>; ++lane) {
              const auto at = lane_of_all(x, lane);
              const auto along = lane_of_all(direction, lane);
              const auto shifted = [&](double shift) {
                SmallVector<double, N + 1> y = at;
                for (std::size_t j = 0; j <= N; ++j) { y[j] += shift * along[j]; }
                return kernel(y);
              };
              constexpr double step = 1e-3;
              const auto up = shifted(step);
              const auto down = shifted(-step);
              const auto far_up = shifted(2 * step);
              const auto far_down = shifted(-2 * step);
              for (std::size_t i = 0; i < 4; ++i) {
                const double want =
                    (8 * (up[i] - down[i]) - (far_up[i] - far_down[i])) / (12 * step);
                const double allowed = (is_single<Real> ? 2e-3 : 1e-7) *
                                       (std::abs(want) + std::abs(kernel(at)[i]));
                expect(approx(lane_of(slopes[i], lane), want, allowed))
                    << "i=" << i << "T=" << lane_of(point.T, lane);
              }
            }
          });
        };
        check.template operator()<double>();
        check.template operator()<float>();
        check.template operator()<Simd<double, 4>>();
        check.template operator()<Simd<float, 8>>();
      } | fluids::all{};

  tag("fn:ansatz::eos::temperature_from_energy") / "reports a failure under derivatives"_test =
      []<class Real>() {
        const auto gas = fluids::OneSpecies::gas();
        const auto heat = [&](double T) {
          return gas.evaluate(prop::internal_energy, SmallVector<double, 1>{40}, T)
              .internal_energy();
        };
        for (int bad = 0; bad < lanes<Real>; ++bad) {
          const SmallVector<Real, 2> x{
              40, per_lane<Real>([&](int lane) { return heat(lane == bad ? 9000 : 400); })};
          auto status = PointSolveError::none;
          const Temperature<fluids::OneSpecies> temperature{&status};
          const auto along = core::jvp(temperature, x, {0, 1});
          expect(status == PointSolveError::no_sign_change);
          expect(core::all_of(along.value == 700)) << "the guess";
          status = PointSolveError::none;
          const auto reverse = core::value_and_gradient(temperature, x);
          expect(status == PointSolveError::no_sign_change);
          expect(core::all_of(reverse.value == 700));
        }
      } | some_types{};

  tag("fn:ansatz::eos::temperature_from_energy") / "the guess has no derivative"_test =
      []<class Real>() {
        const auto gas = fluids::VibratingMixture::gas();
        const SmallVector<Real, 2> rho{30, 8};
        const auto state = gas.evaluate(prop::internal_energy + prop::heat_capacity_v, rho, 900);
        auto status = PointSolveError::none;
        const auto temperature = [&](const Real& energy) {
          Real T = energy / state.internal_energy() * 800;
          status = temperature_from_energy(gas, rho, energy, fluids::wide_range, T);
          return T;
        };
        const Real energy = state.internal_energy();
        const Real want = 1 / state.heat_capacity_v();
        const Real allowed = want * Real(is_single<Real> ? 1e-4 : 1e-11);
        const Real slope = core::jvp(temperature, energy, 1).derivative;
        expect(core::all_of(core::abs(slope - want) <= allowed));
        expect(core::all_of(core::abs(core::gradient(temperature, energy) - want) <= allowed));
        expect(status == PointSolveError::none);
      } | some_types{};
};
}  // namespace
