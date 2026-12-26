// The temperature that belongs to an energy.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/enzyme.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/eos/equation_of_state.hpp>
#include <ansatz/eos/gas_constant.hpp>
#include <ansatz/eos/properties.hpp>
#include <ansatz/eos/temperature_from_energy.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/nonlin/point_solve.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <tuple>

#include "../allocation_counter.hpp"
#include "fluids.hpp"
#include "fugacity_reference.hpp"
#include "property_checks.hpp"
#include "temperature_points.hpp"

namespace {
using namespace boost::ut;
using namespace property_checks;
using eos::temperature_from_energy;
using eos::TemperatureRange;
using temperature_points::allowed;
using temperature_points::for_points;
using ansatz::nonlin::PointSolveError;

int evaluations = 0;
[[gnu::noinline]] ANSATZ_NOT_DIFFERENTIATED void count_evaluation() { ++evaluations; }

// A vibrating gas that counts how often its energy is calculated, with or without derivatives.
struct Counted : fluids::Vibrating {
  template <core::Number Real>
  Real helmholtz_density(const SmallVector<Real, 2>& rho, Real T) const {
    count_evaluation();
    return fluids::Vibrating::helmholtz_density(rho, T);
  }
};

template <class Real>
void expect_temperature(const Real& got, const Real& want, const char* guess) {
  for (int lane = 0; lane < lanes<Real>; ++lane) {
    const double T = lane_of(want, lane);
    expect(approx(lane_of(got, lane), T, allowed<Real> * T)) << guess << "lane=" << lane;
  }
}

template <class Real>
bool same(const Real& a, const Real& b) {
  return core::all_of(a == b);
}

const suite<"temperature from energy"> temperature_from_energy_suite = [] {
  // The energy is the sum of rho_i (h_i + cp_i (T - T_i) - R T), linear in T.
  tag("fn:ansatz::eos::temperature_from_energy") /
      "agrees with the formula for constant heat capacities"_test = []<class Real>() {
    for_points<Real, fluids::Mixture>([&](const auto& point) {
      Real T = 300;
      const auto error = temperature_from_energy(fluids::Mixture::gas(), point.rho, point.energy,
                                                 fluids::wide_range, T);
      expect(error == PointSolveError::none);
      for (int lane = 0; lane < lanes<Real>; ++lane) {
        double rest = lane_of(point.energy, lane);
        double heat_capacity = 0;
        for (std::size_t i = 0; i < 3; ++i) {
          const auto& s = fugacity_reference::species[i];
          const double rho = lane_of(point.rho[i], lane);
          rest -= rho * (s.reference_enthalpy - s.heat_capacity * s.reference_temperature);
          heat_capacity += rho * (s.heat_capacity - eos::gas_constant);
        }
        const double want = rest / heat_capacity;
        expect(approx(lane_of(T, lane), want, allowed<Real> * want)) << "lane=" << lane;
      }
    });
  } | all_types{};

  tag("fn:ansatz::eos::temperature_from_energy") / "finds the temperature from any guess"_test =
      []<class Fluid>() {
        const auto check = []<class Real>() {
          for_points<Real, Fluid>([](const auto& point) {
            const auto solve = [&](const Real& guess, const char* name) {
              Real T = guess;
              const auto error =
                  temperature_from_energy(Fluid::gas(), point.rho, point.energy, Fluid::range, T);
              expect(error == PointSolveError::none) << name;
              expect_temperature(T, point.T, name);
            };
            solve(point.T, "exact guess");
            solve(point.T * Real(1.001F), "good guess");
            solve(Real(Fluid::range.lower), "lower bound");
            solve(Real(Fluid::range.upper), "upper bound");
            solve(20, "below the bounds");
            solve(-20, "negative");
            solve(1e6F, "above the bounds");
            solve(std::numeric_limits<float>::quiet_NaN(), "NaN");
            solve(std::numeric_limits<float>::infinity(), "infinite");
          });
        };
        check.template operator()<double>();
        check.template operator()<float>();
        check.template operator()<Simd<double, 4>>();
        check.template operator()<Simd<float, 8>>();
      } | fluids::all{};

  // Each evaluation takes an energy and a heat capacity, so few of them make a kernel fast.
  tag("fn:ansatz::eos::temperature_from_energy") / "needs few evaluations and no memory"_test =
      []<class Real>() {
        const eos::EquationOfState gas{Counted{}};
        const SmallVector<Real, 2> rho{30, 8};
        const Real want = per_lane<Real>([](int lane) { return 400 + 150 * lane; });
        const Real energy = gas.evaluate(prop::internal_energy, rho, want).internal_energy();
        const auto expect_at_most = [&](int most, double error) {
          Real T = want * Real(1 + error);
          evaluations = 0;
          auto status = PointSolveError::none;
          const int allocated = count_allocations(
              [&] { status = temperature_from_energy(gas, rho, energy, fluids::wide_range, T); });
          expect(status == PointSolveError::none);
          expect(that % evaluations <= most) << "error=" << error;
          expect(that % allocated == 0);
        };
        expect_at_most(2, 1e-6);
        expect_at_most(3, 1e-3);
        expect_at_most(4, 0.1);
        expect_at_most(4, -0.1);
      } | std::tuple<double, Simd<double, 4>>{};

  // The energy at the guess then differs from the given one by a rounding error.
  tag("fn:ansatz::eos::temperature_from_energy") / "is fast if the guess is exact"_test =
      []<class Real>() {
        const eos::EquationOfState gas{Counted{}};
        const SmallVector<Real, 2> rho{30, 8};
        int most = 0;
        for (int i = 0; i < 1000; ++i) {
          const Real want = per_lane<Real>([&](int lane) { return 200 + 3.7 * i + 41 * lane; });
          constexpr float rounding = is_single<Real> ? 0x1p-23F : 0x1p-52F;
          const Real energy = gas.evaluate(prop::internal_energy, rho, want).internal_energy() *
                              (1 + Real(i % 2 == 0 ? rounding : -rounding));
          Real T = want;
          evaluations = 0;
          const auto error = temperature_from_energy(gas, rho, energy, fluids::wide_range, T);
          expect(error == PointSolveError::none);
          expect_temperature(T, want, "exact guess");
          most = std::max(most, evaluations);
        }
        expect(that % most <= 5);
      } | std::tuple<double, float, Simd<double, 4>, Simd<float, 8>>{};

  tag("fn:ansatz::eos::temperature_from_energy") / "fails if any lane has no temperature"_test =
      []<class Real>() {
        const auto gas = fluids::VibratingMixture::gas();
        const auto energy_at = [&](double T) {
          return gas.evaluate(prop::internal_energy, SmallVector<double, 2>{30, 8}, T)
              .internal_energy();
        };
        constexpr double nan = std::numeric_limits<double>::quiet_NaN();
        constexpr double infinity = std::numeric_limits<double>::infinity();
        const auto expect_error = [&](PointSolveError want, double energy, double rho = 30,
                                      TemperatureRange within = fluids::wide_range) {
          for (int bad = 0; bad < lanes<Real>; ++bad) {
            const auto in_bad = [&](double wrong, double right) {
              return per_lane<Real>([&](int lane) { return lane == bad ? wrong : right; });
            };
            for (const float guess : {300.0F, 4000.0F, -1.0F}) {
              Real T = guess;
              const auto error =
                  temperature_from_energy(gas, SmallVector<Real, 2>{in_bad(rho, 30), 8},
                                          in_bad(energy, energy_at(500)), within, T);
              expect(that % static_cast<int>(error) == static_cast<int>(want))
                  << "bad=" << bad << "energy=" << energy << "rho=" << rho << "guess=" << guess;
              if (want != PointSolveError::none) {
                expect(same(T, Real(guess))) << "T stays as it was";
              }
            }
          }
        };
        using enum PointSolveError;
        expect_error(none, energy_at(101));
        expect_error(none, energy_at(4990));
        expect_error(no_sign_change, energy_at(95));
        expect_error(no_sign_change, energy_at(5050));
        expect_error(no_sign_change, -infinity);
        expect_error(no_sign_change, infinity);
        expect_error(undefined_value, nan);
        expect_error(undefined_value, energy_at(500), nan);
        expect_error(undefined_value, energy_at(500), infinity);
        expect_error(no_sign_change, energy_at(500), -30);  // negative heat capacity
        expect_error(invalid_bounds, energy_at(500), 30, {});
        expect_error(invalid_bounds, energy_at(500), 30, {.lower = 100});
        expect_error(invalid_bounds, energy_at(500), 30, {.lower = 700, .upper = 600});
      } | all_types{};
};
}  // namespace
