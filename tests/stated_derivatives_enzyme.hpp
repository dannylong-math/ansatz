// Derivatives through functions that state their own, compared with formulas by hand.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/with_derivative.hpp>

#include <array>
#include <cmath>
#include <cstddef>

#include "derivative_error.hpp"
#include "stated_derivatives.hpp"

namespace {
using namespace boost::ut;
using namespace stated_derivatives;
using core::gradient;
using core::jvp;
using core::WithDerivative;

constexpr WithDerivative own_exp{Exp{}};
constexpr WithDerivative own_log{Log{}};

template <class Real, class Want>
void expect_lanes(const Real& got, const Want& want) {
  for (int lane = 0; lane < derivative_checks::lanes<Real>; ++lane) {
    const double expected = want(lane);
    const double relative = derivative_checks::is_single<Real> ? 2e-5 : 1e-11;
    expect(approx(derivative_checks::lane_of(got, lane), expected, relative * std::abs(expected)))
        << "lane=" << lane;
  }
}

// Derivatives of the temperature by energy and density, from e = rho (a T + b T^2 / 2).
struct ByHand {
  double e;
  double rho;
  double T = (std::sqrt(gas.a * gas.a + 2 * gas.b * e / rho) - gas.a) / gas.b;
  double cv = gas.a + gas.b * T;

  // By the energy per mass, u = e / rho.
  double first = 1 / cv;
  double second = -gas.b / (cv * cv * cv);

  double slope(std::size_t j) const { return j == 0 ? first / rho : -first * e / (rho * rho); }
  double curvature(std::size_t i, std::size_t j) const {
    const std::array<double, 2> du{1 / rho, -e / (rho * rho)};
    const double d2u = i + j == 0 ? 0 : i + j == 1 ? -1 / (rho * rho) : 2 * e / (rho * rho * rho);
    return second * du[i] * du[j] + first * d2u;
  }
};

template <class Real>
ByHand by_hand(const std::array<Real, 2>& x, int lane) {
  return {.e = derivative_checks::lane_of(x[0], lane),
          .rho = derivative_checks::lane_of(x[1], lane)};
}

const suite<"stated derivatives with Enzyme"> stated_derivatives_enzyme_suite = [] {
  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      tag("fn:ansatz::core::jvp") / "exp and log inside another function"_test = []<class Real>() {
    const Real x = small_numbers<Real>();
    const auto f = [](Real y) { return own_exp(y * y) + y * own_log(y); };
    const auto slope = [&](Real y) { return gradient(f, y); };
    const auto first = [&](int lane) {
      const double at = derivative_checks::lane_of(x, lane);
      return 2 * at * std::exp(at * at) + std::log(at) + 1;
    };
    expect_lanes(slope(x), first);
    expect_lanes(jvp(f, x, Real(1)).derivative, first);
    expect_lanes(jvp(slope, x, Real(1)).derivative, [&](int lane) {
      const double at = derivative_checks::lane_of(x, lane);
      return (2 + 4 * at * at) * std::exp(at * at) + 1 / at;
    });
  } | all_types{};

  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      tag("fn:ansatz::core::jacobian") / "first and second derivatives of a solve"_test =
      []<class Real>() {
        const auto x = states<Real>();
        const WithDerivative temperature{Temperature{.gas = &gas}};
        const auto slopes = [&](const std::array<Real, 2>& y) { return gradient(temperature, y); };
        const auto first = slopes(x);
        const auto second = core::jacobian(slopes, x);
        for (std::size_t i = 0; i < 2; ++i) {
          expect_lanes(first[i], [&](int lane) { return by_hand(x, lane).slope(i); });
          for (std::size_t j = 0; j < 2; ++j) {
            expect_lanes(second[i][j], [&](int lane) { return by_hand(x, lane).curvature(i, j); });
          }
        }
      } | all_types{};

  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      tag("fn:ansatz::core::jvp") / "the derivative of a solve does not see its iterations"_test =
      [] {
        const std::array<double, 2> x{6e5, 1.2};
        const double solution = by_hand(x, 0).T;
        const std::array<double, 2> along_energy{1, 0};
        const double want = by_hand(x, 0).slope(0);
        for (const double start : {solution, 1.001 * solution, 100.0, 5000.0}) {
          const WithDerivative temperature{Temperature{.gas = &gas, .start = start}};
          expect(approx(gradient(temperature, x)[0], want, 1e-12 * want)) << "start=" << start;
          expect(approx(jvp(temperature, x, along_energy).derivative, want, 1e-12 * want))
              << "start=" << start;
        }
        // Without its own, starting at the solution takes no iteration, and gives no derivative.
        const Temperature looked_inside{.gas = &gas, .start = solution};
        expect(that % gradient(looked_inside, x)[0] == 0.0);
      };
};
}  // namespace
