// Derivatives of rates, compared with differences.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <algorithm>
#include <ansatz/chem/kinetics.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <array>
#include <boost/ut.hpp>
#include <cmath>
#include <cstddef>
#include <tuple>

#include "../eos/property_checks.hpp"
#include "hydrogen.hpp"
#include "pressure_dependent.hpp"

namespace {
using namespace boost::ut;
namespace chem = ansatz::chem;
namespace core = ansatz::core;
namespace mass_action = ansatz::chem::mass_action;
using ansatz::linalg::SmallVector;
using property_checks::is_single;
using property_checks::lane_of;
using property_checks::lanes;
using property_checks::per_lane;

// The concentrations [mol/m^3], and then the temperature [K]. Radicals or products are absent in
// some, and all but one species in the last.
using Points = std::array<std::array<double, 8>, 4>;
constexpr Points points{{{5, 3, 2, 0.1, 0.05, 0.02, 20, 1500},
                         {8, 4, 0, 0, 0, 0, 15, 1100},
                         {900, 500, 1200, 20, 5, 0, 3000, 2500},
                         {0, 0, 40, 0, 0, 0, 0, 3000}}};

// The same for rate constants that depend on the pressure. They are not smooth where there is no
// H2O, which alone is M in one reaction, and at the pressures of tables, so these are elsewhere.
constexpr Points pressure_points{{{5, 3, 2, 0.1, 0.05, 0.02, 20, 1500},
                                  {0.05, 0.03, 0.02, 0.01, 0.01, 0.02, 0.2, 800},
                                  {900, 500, 1200, 20, 5, 0, 3000, 2500},
                                  {0, 0, 40, 0, 0, 0, 0, 3000}}};

template <class Real>
SmallVector<Real, 7> concentrations(const SmallVector<Real, 8>& x) {
  SmallVector<Real, 7> rho;
  for (std::size_t i = 0; i < 7; ++i) { rho[i] = x[i]; }
  return rho;
}

// d production[i] / d x[j], and the rounding error of each column.
struct Differences {
  std::array<std::array<double, 8>, 7> matrix;
  std::array<double, 8> rounding;
};

// By differences of fourth order in double.
template <class Gas, class Kinetics>
Differences differences(const Gas& gas, const Kinetics& kinetics,
                        const std::array<double, 8>& point) {
  SmallVector<double, 8> x;
  double all = 0;
  for (std::size_t j = 0; j < 8; ++j) {
    x[j] = point[j];
    if (j < 7) { all += point[j]; }
  }
  Differences found{};
  for (std::size_t j = 0; j < 8; ++j) {
    // The formulas also hold for negative concentrations, so an absent species needs no other ones.
    const double step = j < 7 ? 1e-3 * all : 1.0;
    const auto at = [&](double shift) {
      auto moved = x;
      moved[j] += shift;
      return kinetics.production_rates(gas, concentrations(moved), moved[7]);
    };
    const auto far_up = at(2 * step);
    const auto up = at(step);
    const auto down = at(-step);
    const auto far_down = at(-2 * step);
    for (std::size_t i = 0; i < 7; ++i) {
      found.matrix[i][j] = (8 * (up[i] - down[i]) - (far_up[i] - far_down[i])) / (12 * step);
      found.rounding[j] = std::max(found.rounding[j], 1e-14 * std::abs(up[i]) / step);
    }
  }
  return found;
}

// Calls check(gas, kinetics) for each gas and each form of the rates.
template <class Mechanism, class Check>
void for_all_kinetics(const Mechanism& mechanism, const Check& check) {
  const auto both_forms = [&](const auto& gas) {
    check(gas, chem::Kinetics{mechanism, mass_action::concentration});
    check(gas, chem::Kinetics{mechanism, mass_action::activity});
  };
  both_forms(hydrogen::ideal_gas());
  both_forms(hydrogen::real_gas());
}

// Compares columns first, first + 1, ... with differences. Each lane holds another point.
//
// Not inlined, as Clang 22 and 23 can crash at -O1 if one function holds many Jacobians.
template <class Real, class Matrix, class Gas, class Kinetics>
[[gnu::noinline]] void expect_columns(const Matrix& matrix, std::size_t first, std::size_t columns,
                                      const Gas& gas, const Kinetics& kinetics, const Points& all,
                                      std::size_t point) {
  for (int lane = 0; lane < lanes<Real>; ++lane) {
    const std::size_t p = (point + static_cast<std::size_t>(lane)) % all.size();
    const auto [want, rounding] = differences(gas, kinetics, all[p]);
    for (std::size_t j = 0; j < columns; ++j) {
      double largest = 0;
      for (std::size_t i = 0; i < 7; ++i) {
        largest = std::max(largest, std::abs(want[i][first + j]));
      }
      const double tolerance = (is_single<Real> ? 2e-3 : 1e-6) * largest + rounding[first + j];
      for (std::size_t i = 0; i < 7; ++i) {
        expect(core::is_finite(lane_of(matrix[i][j], lane)));
        expect(approx(lane_of(matrix[i][j], lane), want[i][first + j], tolerance))
            << "point" << p << "species" << i << "by" << first + j;
      }
    }
  }
}

// Compares the Jacobians of a mechanism with differences, at each point.
template <class Real, class Mechanism>
void expect_jacobians(const Mechanism& mechanism, const Points& all) {
  for_all_kinetics(
      mechanism, [&]<class Gas, class Kinetics>(const Gas& gas, const Kinetics& kinetics) {
        for (std::size_t p = 0; p < all.size(); ++p) {
          SmallVector<Real, 8> x;
          for (std::size_t j = 0; j < 8; ++j) {
            x[j] = per_lane<Real>([&](int lane) {
              return all[(p + static_cast<std::size_t>(lane)) % all.size()][j];
            });
          }
          const auto by_all = [&](const SmallVector<Real, 8>& y) {
            return kinetics.production_rates(gas, concentrations(y), y[7]);
          };
          expect_columns<Real>(core::jacobian(by_all, x), 0, 8, gas, kinetics, all, p);

          // With the temperature, and then the concentrations, as constants.
          const auto rho = concentrations(x);
          const auto by_amounts = [&](const SmallVector<Real, 7>& y) {
            return kinetics.production_rates(gas, y, x[7]);
          };
          expect_columns<Real>(core::jacobian(by_amounts, rho), 0, 7, gas, kinetics, all, p);
          const auto by_temperature = [&](const SmallVector<Real, 1>& T) {
            return kinetics.production_rates(gas, rho, T[0]);
          };
          expect_columns<Real>(core::jacobian(by_temperature, SmallVector<Real, 1>{x[7]}), 7, 1,
                               gas, kinetics, all, p);
        }
      });
}

using number_types = std::tuple<double, float, core::Simd<double, 4>, core::Simd<float, 8>>;

const suite<"rate derivatives"> rate_derivatives_suite = [] {
  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "the Jacobian matches differences, also where species are absent"_test = []<class Real>() {
    expect_jacobians<Real>(hydrogen::mechanism(), points);
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "the Jacobian matches differences for rates that depend on the pressure"_test =
      []<class Real>() {
        expect_jacobians<Real>(pressure_dependent::mechanism(), pressure_points);
      } |
      number_types{};

  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "derivatives are finite and right without any colliders"_test = []<class Real>() {
    // All rates are 0 here, but not their slopes by the concentration of H2O.
    const chem::Mechanism mechanism{
        chem::reaction<hydrogen::H + hydrogen::O (+chem::M) <=> hydrogen::OH (+chem::M)>(
            pressure_dependent::troe_4, pressure_dependent::only_H2O)};
    const auto gas = hydrogen::ideal_gas();
    const chem::Kinetics kinetics{mechanism};
    const SmallVector<Real, 8> x(SmallVector<double, 8>{8, 4, 0, 0.1, 0.05, 0.02, 15, 1100});
    const auto rates = [&](const SmallVector<Real, 8>& y) {
      return kinetics.production_rates(gas, concentrations(y), y[7]);
    };
    const auto matrix = core::jacobian(rates, x);
    // Of OH, by the formula in 50 digits, with the smallest reduced pressure that the library uses:
    // 1e-30, or 1e-18 in float.
    const double relative = is_single<Real> ? 1e-4 : 1e-10;
    const double want = is_single<Real> ? 0.62269689096002152 : 0.62838159539798442;
    for (std::size_t j = 0; j < 8; ++j) {
      for (std::size_t i = 0; i < 7; ++i) {
        expect(core::all_of(core::is_finite(matrix[i][j]))) << i << "by" << j;
      }
      const double slope = j == hydrogen::H2O.index ? want : 0;
      expect(approx(lane_of(matrix[hydrogen::OH.index][j], 0), slope, relative * want)) << j;
    }
  } | number_types{};

  tag("fn:ansatz::chem::Troe") /
      "derivatives take the extreme temperatures of tables"_test = []<class Real>() {
    for (const auto& [data, k, by_T, by_M] : pressure_dependent::extreme_troe) {
      const chem::Troe rate(data);
      const auto log_k = [&](const SmallVector<Real, 2>& x) {
        return SmallVector<Real, 1>{rate.log_rate_constant(chem::RateConditions<Real>(x[0]), x[1])};
      };
      const auto got = core::jacobian(log_k, SmallVector<Real, 2>{Real(1000), Real(2)});
      // The class returns the logarithm of k / M. The terms of the second one nearly cancel.
      const double tolerance = (is_single<Real> ? 1e-5 : 1e-13) * (data.a < 0 ? 1000 : 10);
      const double want_T = by_T / k;
      expect(approx(lane_of(got[0][0], 0), want_T, tolerance * (std::abs(want_T) + 1e-6)))
          << "a=" << data.a << "T3=" << data.T3 << "T1=" << data.T1;
      expect(approx(lane_of(got[0][1], 0), by_M / k - 0.5, tolerance))
          << "a=" << data.a << "T3=" << data.T3 << "T1=" << data.T1;
    }
  } | number_types{};

  tag("fn:ansatz::chem::Plog") /
      "at a pressure of the table, the slope is that towards higher ones"_test = []<class Real>() {
    const chem::RateConditions<Real> at(Real(1500));
    const auto log_k = [&](const SmallVector<Real, 1>& p) {
      return SmallVector<Real, 1>{pressure_dependent::plog_sums.log_rate_constant(
          chem::PressureConditions<Real>(at, p[0]))};
    };
    // d ln(k) / d ln(p) in the middle of each interval and outside, by differences.
    struct Case {
      double p;
      double inside;
    };
    for (const auto& [p, inside] :
         {Case{1e4, 1.5e4}, Case{2e4, 1e5}, Case{3e5, 1e6}, Case{5e6, 1e7}, Case{0, 1e4}}) {
      const chem::RateConditions<double> plain(1500);
      const auto value = [&](double pressure) {
        return pressure_dependent::plog_sums.log_rate_constant(
            chem::PressureConditions<double>(plain, pressure));
      };
      const double want = (value(1.1 * inside) - value(0.9 * inside)) / std::log(1.1 / 0.9);
      const Real got = core::jacobian(log_k, SmallVector<Real, 1>{Real(p)})[0][0];
      expect(core::all_of(core::is_finite(got))) << p;
      expect(approx(lane_of(got, 0) * p, want, is_single<Real> ? 1e-4 : 1e-10)) << p;
    }
  } | number_types{};

  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "several species in a row may take part in no reaction"_test = []<class Real>() {
    // Only H2 and H react.
    const chem::Mechanism mechanism{
        chem::reaction<hydrogen::H2 <=> 2 * hydrogen::H>(chem::Arrhenius({.A = 2.2e8, .Ea = 4e5}))};
    const auto check = [&](const auto& gas, auto form) {
      const chem::Kinetics kinetics{mechanism, form};
      SmallVector<Real, 8> x;
      for (std::size_t j = 0; j < 8; ++j) { x[j] = Real(points[2][j]); }
      const auto rates = [&](const SmallVector<Real, 8>& y) {
        return kinetics.production_rates(gas, concentrations(y), y[7]);
      };
      const auto matrix = core::jacobian(rates, x);
      const auto [want, rounding] = differences(gas, kinetics, points[2]);
      for (std::size_t j = 0; j < 8; ++j) {
        const double tolerance =
            (is_single<Real> ? 2e-3 : 1e-6) * std::abs(want[hydrogen::H.index][j]) + rounding[j];
        for (std::size_t i = 0; i < 7; ++i) {
          expect(approx(lane_of(matrix[i][j], 0), want[i][j], tolerance + 1e-30))
              << "species" << i << "by" << j;
        }
      }
      for (const std::size_t inert : {1, 2, 3, 5, 6}) {
        for (std::size_t j = 0; j < 8; ++j) { expect(core::all_of(matrix[inert][j] == Real(0))); }
      }
    };
    check(hydrogen::ideal_gas(), mass_action::concentration);
    check(hydrogen::real_gas(), mass_action::activity);
  } | number_types{};
};
}  // namespace
