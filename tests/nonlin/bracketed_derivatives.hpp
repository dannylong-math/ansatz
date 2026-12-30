// The bracketed solve together with Enzyme, which takes the slope for it, or differentiates a
// kernel that contains it.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/with_derivative.hpp>
#include <ansatz/nonlin/bracketed.hpp>
#include <ansatz/nonlin/point_solve.hpp>

#include "../linalg/small_support.hpp"

#include <array>
#include <cmath>
#include <concepts>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using ansatz::nonlin::PointSolveError;
using ansatz::nonlin::solve_bracketed;
using core::ValueAndDerivative;
using small_support::all_types;
using small_support::lane;
using small_support::lanes;
using small_support::set_lane;

template <class T>
constexpr double tolerance = std::same_as<decltype(lane(T(), 0)), float> ? 3e-6 : 1e-14;

// The solution of a x + e^x = b for a, b = x. The status is a constant for derivatives.
struct Root {
  PointSolveError* status;
  bool with_slope;

  template <class T>
  T operator()(const std::array<T, 2>& x) const {
    const T a = x[0];
    const T b = x[1];
    T root = 1;
    const auto value = [&](const T& at) { return a * at + core::exp(at) - b; };
    const auto both = [&](const T& at) {
      return ValueAndDerivative<T>{value(at), a + core::exp(at)};
    };
    const auto error =
        with_slope ? solve_bracketed(both, -20, 5, root) : solve_bracketed(value, -20, 5, root);
    if (error != PointSolveError::none) { *status = error; }
    return root;
  }

  // From da x + (a + e^x) dx = db.
  template <class T>
  std::type_identity_t<T> derivative(const std::array<T, 2>& x, const std::array<T, 2>& dx,
                                     const T& root) const {
    return (dx[1] - dx[0] * root) / (x[0] + core::exp(root));
  }
};

// a = 2, 2.5, ..., and b so that the solution is -1, -0.75, ...
template <class T>
std::array<T, 2> sample() {
  std::array<T, 2> x{};
  for (int l = 0; l < lanes<T>; ++l) {
    const double root = -1 + l / 4.0;
    const double a = 2 + l / 2.0;
    set_lane(x[0], l, a);
    set_lane(x[1], l, a * root + std::exp(root));
  }
  return x;
}

// Compares the derivatives of 3 x^2 with their formula.
template <class T, class Solve>
void check_kernel(const Solve& solve, double allowed) {
  const auto kernel = [&](const std::array<T, 2>& x) {
    const T root = solve(x);
    return 3 * root * root;
  };
  const auto x = sample<T>();
  const auto slopes = core::gradient(kernel, x);
  const auto along = core::jvp(kernel, x, {1, 2});
  for (int l = 0; l < lanes<T>; ++l) {
    const double root = -1 + l / 4.0;
    const double by_b = 6 * root / (2 + l / 2.0 + std::exp(root));
    expect(approx(lane(along.value, l), 3 * root * root, allowed)) << "lane=" << l;
    expect(approx(lane(slopes[0], l), -root * by_b, allowed)) << "lane=" << l;
    expect(approx(lane(slopes[1], l), by_b, allowed)) << "lane=" << l;
    expect(approx(lane(along.derivative, l), (2 - root) * by_b, allowed)) << "lane=" << l;
  }
}

const suite<"bracketed solve and derivatives"> bracketed_derivatives_suite = [] {
  tag("fn:ansatz::nonlin::solve_bracketed") / "takes the slope from Enzyme"_test = []<class T>() {
    auto status = PointSolveError::none;
    const T root = Root{.status = &status, .with_slope = false}(sample<T>());
    expect(status == PointSolveError::none);
    for (int l = 0; l < lanes<T>; ++l) {
      expect(approx(lane(root, l), -1 + l / 4.0, tolerance<T>)) << "lane=" << l;
    }
  } | all_types{};

  tag("fn:ansatz::nonlin::solve_bracketed") / tag("fn:ansatz::core::WithDerivative") /
      "a kernel uses the derivative stated for a solve"_test = []<class T>() {
        for (const bool with_slope : {true, false}) {
          auto status = PointSolveError::none;
          check_kernel<T>(core::WithDerivative{Root{.status = &status, .with_slope = with_slope}},
                          10 * tolerance<T>);
          expect(status == PointSolveError::none);
        }
      } | all_types{};

  tag("fn:ansatz::nonlin::solve_bracketed") / tag("fn:ansatz::core::WithDerivative") /
      "a solve that fails reports it under derivatives"_test = []<class T>() {
        auto x = sample<T>();
        set_lane(x[1], lanes<T> - 1, 1000);  // the solution is above the upper bound
        auto status = PointSolveError::none;
        const core::WithDerivative root{Root{.status = &status, .with_slope = false}};
        const auto kernel = [&](const std::array<T, 2>& at) { return 3 * root(at); };
        const auto slopes = core::gradient(kernel, x);
        expect(core::all_of(slopes[0] == slopes[0]));
        expect(status == PointSolveError::no_sign_change);
        status = PointSolveError::none;
        const auto along = core::jvp(kernel, x, {1, 0});
        expect(core::all_of(along.value == 3));
        expect(status == PointSolveError::no_sign_change);
      } | all_types{};

  tag("fn:ansatz::nonlin::solve_bracketed") / "can be differentiated itself"_test =
      []<class T>() {
        for (const bool with_slope : {true, false}) {
          auto status = PointSolveError::none;
          // The steps before the last one have an effect on the derivative.
          const double allowed = std::same_as<decltype(lane(T(), 0)), float> ? 1e-4 : 1e-9;
          check_kernel<T>(Root{.status = &status, .with_slope = with_slope}, allowed);
          expect(status == PointSolveError::none);
        }
      } | all_types{};
};
}  // namespace
