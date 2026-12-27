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
constexpr std::array<std::array<double, 8>, 4> points{{{5, 3, 2, 0.1, 0.05, 0.02, 20, 1500},
                                                       {8, 4, 0, 0, 0, 0, 15, 1100},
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
template <class Check>
void for_all_kinetics(const Check& check) {
  const auto mechanism = hydrogen::mechanism();
  const auto both_forms = [&](const auto& gas) {
    check(gas, chem::Kinetics{mechanism, mass_action::concentration});
    check(gas, chem::Kinetics{mechanism, mass_action::activity});
  };
  both_forms(hydrogen::ideal_gas());
  both_forms(hydrogen::real_gas());
}

// Compares columns first, first + 1, ... with differences. Each lane holds another point.
template <class Real, class Matrix, class Gas, class Kinetics>
void expect_columns(const Matrix& matrix, std::size_t first, std::size_t columns, const Gas& gas,
                    const Kinetics& kinetics, std::size_t point) {
  for (int lane = 0; lane < lanes<Real>; ++lane) {
    const std::size_t p = (point + static_cast<std::size_t>(lane)) % points.size();
    const auto [want, rounding] = differences(gas, kinetics, points[p]);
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

const suite<"rate derivatives"> rate_derivatives_suite = [] {
  tag("fn:ansatz::chem::Kinetics::production_rates") /
      "the Jacobian matches differences, also where species are absent"_test = []<class Real>() {
    for_all_kinetics([]<class Gas, class Kinetics>(const Gas& gas, const Kinetics& kinetics) {
      for (std::size_t p = 0; p < points.size(); ++p) {
        SmallVector<Real, 8> x;
        for (std::size_t j = 0; j < 8; ++j) {
          x[j] = per_lane<Real>([&](int lane) {
            return points[(p + static_cast<std::size_t>(lane)) % points.size()][j];
          });
        }
        const auto by_all = [&](const SmallVector<Real, 8>& y) {
          return kinetics.production_rates(gas, concentrations(y), y[7]);
        };
        expect_columns<Real>(core::jacobian(by_all, x), 0, 8, gas, kinetics, p);

        // With the temperature, and then the concentrations, as constants.
        const auto rho = concentrations(x);
        const auto by_amounts = [&](const SmallVector<Real, 7>& y) {
          return kinetics.production_rates(gas, y, x[7]);
        };
        expect_columns<Real>(core::jacobian(by_amounts, rho), 0, 7, gas, kinetics, p);
        const auto by_temperature = [&](const SmallVector<Real, 1>& T) {
          return kinetics.production_rates(gas, rho, T[0]);
        };
        expect_columns<Real>(core::jacobian(by_temperature, SmallVector<Real, 1>{x[7]}), 7, 1, gas,
                             kinetics, p);
      }
    });
  } | std::tuple<double, float, core::Simd<double, 4>, core::Simd<float, 8>>{};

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
  } | std::tuple<double, float, core::Simd<double, 4>, core::Simd<float, 8>>{};
};
}  // namespace
