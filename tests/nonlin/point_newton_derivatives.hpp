// Newton's method at a point together with Enzyme, which takes the Jacobian for it, or
// differentiates a kernel that contains it.
//
// In a header, as two programs run these tests, see CMakeLists.txt.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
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
using small_support::in_one_lane;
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

  // The compiler takes slopes from Enzyme to be finite. The solve then took a step of 0 for the last.
  tag("fn:ansatz::nonlin::solve_newton") / "fails where the jacobian is not finite"_test =
      []<class T>() {
        for (int where = 0; where < lanes<T>; ++where) {
          const auto expect_singular = [&]<std::size_t n>(const auto& f, SmallVector<T, n> x) {
            const auto with_jacobian = [&](const SmallVector<T, n>& at) {
              return ValueAndJacobian<T, n>{.value = f(at), .jacobian = core::jacobian(f, at)};
            };
            const auto guess = x;
            expect(solve_newton(f, x) == PointSolveError::singular_jacobian) << "n=" << n;
            expect(solve_newton(with_jacobian, x) == PointSolveError::singular_jacobian);
            for (std::size_t i = 0; i < n; ++i) { expect(core::all_of(x[i] == guess[i])); }
          };
          // sqrt(x) = 1 has an infinite slope at 0, and that of x log(x) = -1/4 is NaN there.
          const T x = in_one_lane<T>(0, where, 0.75);
          const auto root = [](const T& at) { return core::pow(at, T(0.5F)) - 1; };
          const auto product = [](const T& at) {
            return core::select(at > 0, at * core::log(at), T(0)) + T(0.25F);
          };
          const auto alone = [](const auto& f) {
            return [=](const SmallVector<T, 1>& at) { return SmallVector<T, 1>{f(at[0])}; };
          };
          const auto with_sum = [](const auto& f) {
            return [=](const SmallVector<T, 2>& at) {
              return SmallVector<T, 2>{at[0] + at[1] - 2, f(at[0])};
            };
          };
          expect_singular(alone(root), SmallVector<T, 1>{x});
          expect_singular(alone(product), SmallVector<T, 1>{x});
          expect_singular(with_sum(root), SmallVector<T, 2>{x, 1});
          expect_singular(with_sum(product), SmallVector<T, 2>{x, 1});
        }
      } | all_types{};

  // The steps of the other unknowns hide that those of the first one are tiny, but grow.
  tag("fn:ansatz::nonlin::solve_newton") / "goes on while the steps of a tiny unknown grow"_test =
      []<class T>() {
        constexpr bool single = std::same_as<decltype(lane(T(), 0)), float>;
        const auto root = [](const T& at) { return core::pow(at, T(0.5F)) - T(0.5F); };
        const auto log = [](const T& at) { return core::log(at); };
        const auto check = [](const auto& f, double tiny, double good, double want) {
          for (int where = 0; where < lanes<T>; ++where) {
            const auto of_two = [&](const SmallVector<T, 2>& x) {
              return SmallVector<T, 2>{f(x[0]), x[1] * x[1] - 1};
            };
            const auto of_three = [&](const SmallVector<T, 3>& x) {
              return SmallVector<T, 3>{x[1] * x[1] - 1, f(x[0]), x[2] - x[1]};
            };
            const T start = in_one_lane<T>(tiny, where, good);
            SmallVector<T, 2> two{start, T(1.25F)};
            SmallVector<T, 3> three{start, T(1.25F), 1};
            expect(solve_newton(of_two, two) == PointSolveError::none);
            expect(solve_newton(of_three, three) == PointSolveError::none);
            for (int l = 0; l < lanes<T>; ++l) {
              expect(approx(lane(two[0], l), want, tolerance<T>)) << "lane=" << l;
              expect(approx(lane(three[0], l), want, tolerance<T>)) << "lane=" << l;
            }
          }
        };
        check(root, single ? 1e-30 : 1e-300, 0.36, 0.25);
        check(log, 1e-20, 0.75, 1);
      } | all_types{};

  tag("fn:ansatz::nonlin::solve_newton") /
      "notices that equations made of derivatives are undefined"_test = []<class T>() {
        // The slope of 2 sqrt(x) - x is 0 at 1 and NaN below 0.
        const auto f = [](const SmallVector<T, 1>& x) {
          const auto g = [](const T& at) { return 2 * core::sqrt(at) - at; };
          return SmallVector<T, 1>{core::jvp(g, x[0], T(1)).derivative};
        };
        for (int where = 0; where < lanes<T>; ++where) {
          SmallVector<T, 1> x{in_one_lane<T>(1.25, where, 0.75)};
          expect(solve_newton(f, x) == PointSolveError::none);
          for (int l = 0; l < lanes<T>; ++l) {
            expect(approx(lane(x[0], l), 1.0, tolerance<T>)) << "lane=" << l;
          }
          x[0] = in_one_lane<T>(-1, where, 0.75);
          expect(solve_newton(f, x) == PointSolveError::undefined_value);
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
