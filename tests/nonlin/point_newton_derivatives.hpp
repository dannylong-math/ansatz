// Newton's method at a point together with Enzyme, which takes the Jacobian for it, or
// differentiates a kernel that contains it.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/with_derivative.hpp>
#include <ansatz/linalg/small_lu.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/nonlin/point_newton.hpp>
#include <ansatz/nonlin/point_solve.hpp>

#include "../linalg/small_support.hpp"

#include <array>
#include <concepts>
#include <cstddef>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using ansatz::linalg::SmallLU;
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using ansatz::nonlin::PointSolveError;
using ansatz::nonlin::solve_newton;
using ansatz::nonlin::ValueAndJacobian;
using small_support::all_types;
using small_support::lane;
using small_support::lanes;
using small_support::set_lane;

template <class T>
constexpr double tolerance = std::same_as<decltype(lane(T(), 0)), float> ? 3e-6 : 1e-14;

// The solution of x^2 + y^2 = a and x y = b with x > y. The status is a constant for derivatives.
template <bool with_jacobian>
struct Intersection {
  PointSolveError* status;

  template <class T>
  static SmallMatrix<T, 2, 2> jacobian(const SmallVector<T, 2>& x) {
    SmallMatrix<T, 2, 2> slopes;
    slopes[0, 0] = 2 * x[0];
    slopes[0, 1] = 2 * x[1];
    slopes[1, 0] = x[1];
    slopes[1, 1] = x[0];
    return slopes;
  }

  template <class T>
  SmallVector<T, 2> operator()(const SmallVector<T, 2>& right) const {
    using Vector = SmallVector<T, 2>;
    const auto value = [&](const Vector& x) {
      return Vector{x[0] * x[0] + x[1] * x[1] - right[0], x[0] * x[1] - right[1]};
    };
    const auto f = [&](const Vector& x) {
      if constexpr (with_jacobian) {
        return ValueAndJacobian<T, 2>{.value = value(x), .jacobian = jacobian(x)};
      } else {
        return value(x);
      }
    };
    Vector x{4, T(1.5F)};
    const auto error = solve_newton(f, x);
    if (error != PointSolveError::none) { *status = error; }
    return x;
  }

  template <class T>
  SmallVector<T, 2> derivative(const SmallVector<T, 2>& /*right*/, const SmallVector<T, 2>& dright,
                               const SmallVector<T, 2>& x) const {
    SmallLU<T, 2> lu;
    SmallVector<T, 2> dx;
    if (core::any_of(lu.factorize(jacobian(x)))) { *status = PointSolveError::singular_jacobian; }
    lu.solve(dright, dx);
    return dx;
  }
};

// The right sides for which the solution is x = 2, 3, ... and y = 1.
template <class T>
SmallVector<T, 2> right_sides() {
  SmallVector<T, 2> right;
  for (int l = 0; l < lanes<T>; ++l) {
    set_lane(right[0], l, (2.0 + l) * (2.0 + l) + 1);
    set_lane(right[1], l, 2.0 + l);
  }
  return right;
}

// x + 3 y as a function of the right sides.
template <class T, class Solve>
auto kernel_with(const Solve& solve) {
  return [=](const SmallVector<T, 2>& right) {
    const SmallVector<T, 2> x = solve(right);
    return x[0] + 3 * x[1];
  };
}

// The derivatives of the kernel by a and b where y = 1. The inverse of the Jacobian is
// (x, -2 y; -y, 2 x) / (2 x^2 - 2 y^2).
std::array<double, 2> slopes_at(double x) {
  const double determinant = 2 * x * x - 2;
  return {(x - 3) / determinant, (6 * x - 2) / determinant};
}

const suite<"newton at a point and derivatives"> point_newton_derivatives_suite = [] {
  tag("fn:ansatz::nonlin::solve_newton") / "takes the jacobian from Enzyme"_test = []<class T>() {
    // The solution is (1, 2, 3), (1, 2, 4), ...
    T last = 0;
    for (int l = 0; l < lanes<T>; ++l) { set_lane(last, l, 3.0 + l); }
    const auto f = [&](const SmallVector<T, 3>& x) {
      return SmallVector<T, 3>{x[0] + x[1] + x[2] - (3 + last), x[0] * x[1] * x[2] - 2 * last,
                               x[1] * x[1] - x[0] * x[2] - (4 - last)};
    };
    SmallVector<T, 3> x{T(0.875F), T(2.25F), last};
    const PointSolveError error = solve_newton(f, x, {.max_iterations = 8});
    expect(error == PointSolveError::none) << "a wrong jacobian takes more iterations";
    for (int l = 0; l < lanes<T>; ++l) {
      const double size = 3.0 + l;
      expect(approx(lane(x[0], l), 1.0, size * tolerance<T>)) << "lane=" << l;
      expect(approx(lane(x[1], l), 2.0, size * tolerance<T>)) << "lane=" << l;
      expect(approx(lane(x[2], l), size, size * tolerance<T>)) << "lane=" << l;
    }
  } | all_types{};

  tag("fn:ansatz::nonlin::solve_newton") / tag("fn:ansatz::core::WithDerivative") /
      "a kernel uses the derivative stated for a solve"_test = []<class T>() {
        auto status = PointSolveError::none;
        const auto check = [](const auto& kernel) {
          const auto right = right_sides<T>();
          const auto slopes = core::gradient(kernel, right);
          const auto along = core::jvp(kernel, right, {1, 2});
          for (int l = 0; l < lanes<T>; ++l) {
            const double x = 2.0 + l;
            const auto [by_a, by_b] = slopes_at(x);
            const double allowed = 10 * tolerance<T>;
            expect(approx(lane(along.value, l), x + 3, x * allowed)) << "lane=" << l;
            expect(approx(lane(slopes[0], l), by_a, allowed)) << "lane=" << l;
            expect(approx(lane(slopes[1], l), by_b, allowed)) << "lane=" << l;
            expect(approx(lane(along.derivative, l), by_a + 2 * by_b, allowed)) << "lane=" << l;
          }
        };
        check(kernel_with<T>(core::WithDerivative{Intersection<true>{&status}}));
        check(kernel_with<T>(core::WithDerivative{Intersection<false>{&status}}));
        expect(status == PointSolveError::none);
      } | all_types{};

  // Forward only, and with a jacobian of its own. Enzyme fails to compile the other combinations.
  tag("fn:ansatz::nonlin::solve_newton") / "can be differentiated itself, forward"_test =
      []<class T>() {
        auto status = PointSolveError::none;
        const auto x = right_sides<T>();
        const auto along = core::jvp(kernel_with<T>(Intersection<true>{&status}), x, {1, 2});
        expect(status == PointSolveError::none);
        for (int l = 0; l < lanes<T>; ++l) {
          // The steps before the last one have an effect on the derivative.
          const double allowed = std::same_as<decltype(lane(T(), 0)), float> ? 1e-4 : 1e-9;
          const auto [by_a, by_b] = slopes_at(2.0 + l);
          expect(approx(lane(along.derivative, l), by_a + 2 * by_b, allowed)) << "lane=" << l;
        }
      } | all_types{};
};
}  // namespace
