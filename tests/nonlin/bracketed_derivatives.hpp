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
using ansatz::nonlin::solve_increasing;
using core::ValueAndDerivative;
using small_support::all_types;
using small_support::in_one_lane;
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

// Increases, with the root 2.25 and an infinite slope at 2.
struct Cusp {
  template <class T>
  T operator()(const T& x) const {
    const T right = core::pow(core::max(x - 2, 0), T(0.5F));
    const T left = core::pow(core::max(2 - x, 0), T(0.5F));
    return core::select(x < 2, -left, right) - T(0.5F);
  }
};

// The same function, which takes its slope itself.
struct CuspWithSlope {
  template <class T>
  ValueAndDerivative<T> operator()(const T& x) const { return core::jvp(Cusp{}, x, T(1)); }
};

// The slope of 2 sqrt(x) - x, which is 0 at the largest value of that, and NaN below 0.
struct SlopeOfRoot {
  template <class T>
  T operator()(const T& x) const {
    return core::jvp([](const T& at) { return 2 * core::sqrt(at) - at; }, x, T(1)).derivative;
  }
};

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

  // The compiler takes slopes from Enzyme to be finite. The solves then took a step of 0 for the last.
  tag("fn:ansatz::nonlin::solve_bracketed") / tag("fn:ansatz::nonlin::solve_increasing") /
      "goes on from a point with an infinite slope"_test = []<class T>() {
        const auto expect_root = [](PointSolveError error, const T& root) {
          expect(error == PointSolveError::none);
          for (int l = 0; l < lanes<T>; ++l) {
            expect(approx(lane(root, l), 2.25, 10 * tolerance<T>)) << "lane=" << l;
          }
        };
        for (int where = 0; where < lanes<T>; ++where) {
          const auto check = [&](const auto& f, double bad) {
            const T guess = in_one_lane<T>(bad, where, 2.5);
            T root = guess;
            expect_root(solve_bracketed(f, 0, 9, root), root);
            root = guess;
            expect_root(solve_increasing(f, 0, 9, root), root);
          };
          for (const double bad : {2.0, 3.0}) {  // from 3, the first step leads to 2
            check(Cusp{}, bad);
            check(CuspWithSlope{}, bad);
          }
        }
      } | all_types{};

  tag("fn:ansatz::nonlin::solve_bracketed") / tag("fn:ansatz::nonlin::solve_increasing") /
      "notices that a function made of derivatives is undefined"_test = []<class T>() {
        for (int where = 0; where < lanes<T>; ++where) {
          T x = 2;
          expect(solve_bracketed(SlopeOfRoot{}, 0.25F, 4, x) == PointSolveError::none);
          for (int l = 0; l < lanes<T>; ++l) {
            expect(approx(lane(x, l), 1.0, 10 * tolerance<T>)) << "lane=" << l;
          }
          const T lower = in_one_lane<T>(-1, where, 0.25);
          x = 2;
          expect(solve_bracketed(SlopeOfRoot{}, lower, 4, x) == PointSolveError::undefined_value);
          expect(core::all_of(x == 2));

          // The derivative itself, without any arithmetic by which the compiler could notice it.
          const auto rising = [](const T& at) {
            return core::jvp([](const T& y) { return y - 2 * core::sqrt(y); }, at, T(1)).derivative;
          };
          const T guess = in_one_lane<T>(-1, where, 2);
          x = guess;
          expect(solve_increasing(rising, -2, 4, x) == PointSolveError::undefined_value);
          expect(core::all_of(x == guess));

          const auto log = [](const T& y) { return core::log(y); };
          const T upper = core::jvp(log, in_one_lane<T>(0, where, 0.25), T(1)).derivative;
          const auto line = [](const T& at) { return at - 1; };
          x = 2;
          expect(solve_bracketed(line, 0, upper, x) == PointSolveError::invalid_bounds);
          expect(solve_increasing(line, 0, upper, x) == PointSolveError::invalid_bounds);

          const T factor = in_one_lane<T>(std::nan(""), where, 1);
          const auto increasing = [&](const T& at) { return factor * -SlopeOfRoot{}(at); };
          expect(solve_increasing(increasing, 0.25F, 4, x) == PointSolveError::undefined_value);
          expect(core::all_of(x == 2));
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
