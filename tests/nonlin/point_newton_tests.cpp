#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/nonlin/point_newton.hpp>
#include <ansatz/nonlin/point_solve.hpp>

#include "../allocation_counter.hpp"
#include "../linalg/small_support.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <tuple>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using ansatz::linalg::SmallVector;
using ansatz::nonlin::PointSolveError;
using ansatz::nonlin::PointSolveSettings;
using ansatz::nonlin::solve_newton;
using ansatz::nonlin::ValueAndJacobian;
using core::Simd;
using small_support::all_types;
using small_support::lane;
using small_support::lanes;
using small_support::set_lane;

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

template <class T>
constexpr double tolerance = std::same_as<decltype(lane(T(), 0)), float> ? 3e-6 : 1e-14;

// A number that differs between the lanes.
template <class T, class Function>
T each_lane(const Function& value) {
  T number = 0;
  for (int l = 0; l < lanes<T>; ++l) { set_lane(number, l, value(l)); }
  return number;
}

// x^2 + y^2 = a and x y = b. At x = y the Jacobian is singular.
template <class T>
struct CircleAndHyperbola {
  T a;
  T b;
  int* evaluations;

  ValueAndJacobian<T, 2> operator()(const SmallVector<T, 2>& x) const {
    ++*evaluations;
    ValueAndJacobian<T, 2> result;
    result.value = {x[0] * x[0] + x[1] * x[1] - a, x[0] * x[1] - b};
    result.jacobian[0, 0] = 2 * x[0];
    result.jacobian[0, 1] = 2 * x[1];
    result.jacobian[1, 0] = x[1];
    result.jacobian[1, 1] = x[0];
    return result;
  }
};

const suite<"newton at a point"> point_newton_suite = [] {
  tag("fn:ansatz::nonlin::solve_newton") / "solves the equations of each lane"_test =
      []<class T>() {
        // The solution is x = 2, 3, ... and y = 1.
        const T first = each_lane<T>([](int l) { return 2.0 + l; });
        int evaluations = 0;
        const CircleAndHyperbola<T> f{
            .a = first * first + 1, .b = first, .evaluations = &evaluations};
        SmallVector<T, 2> x{8, 2};
        auto error = PointSolveError::too_many_iterations;
        const int allocated = count_allocations([&] { error = solve_newton(f, x); });
        expect(error == PointSolveError::none);
        expect(that % allocated == 0);
        expect(that % evaluations <= 10) << "stops once it has the solution";
        for (int l = 0; l < lanes<T>; ++l) {
          expect(approx(lane(x[0], l), 2.0 + l, (2 + l) * tolerance<T>)) << "lane=" << l;
          expect(approx(lane(x[1], l), 1.0, (2 + l) * tolerance<T>)) << "lane=" << l;
        }
      } | all_types{};

  tag("fn:ansatz::nonlin::solve_newton") / "one lane that fails is enough"_test = []<class T>() {
    // Lane by lane, the others solve x^2 = 2.
    const auto expect_error = [](PointSolveError want, double start, auto value, auto slope) {
      for (int bad = 0; bad < lanes<T>; ++bad) {
        const auto f = [&](const SmallVector<T, 1>& x) {
          ValueAndJacobian<T, 1> result;
          for (int l = 0; l < lanes<T>; ++l) {
            const double at = lane(x[0], l);
            set_lane(result.value[0], l, l == bad ? double{value(at)} : at * at - 2);
            set_lane(result.jacobian[0, 0], l, l == bad ? double{slope(at)} : 2 * at);
          }
          return result;
        };
        SmallVector<T, 1> x;
        for (int l = 0; l < lanes<T>; ++l) { set_lane(x[0], l, l == bad ? start : 1.5); }
        const auto before = x;
        const auto error = solve_newton(f, x);
        expect(that % static_cast<int>(error) == static_cast<int>(want)) << "bad=" << bad;
        expect(core::all_of(x[0] == before[0])) << "x stays as it was";
      }
    };
    const auto one = [](double) { return 1.0; };
    const auto twice = [](double x) { return 2 * x; };
    using enum PointSolveError;
    expect_error(singular_jacobian, 0, [](double x) { return x * x - 1; }, twice);
    expect_error(singular_jacobian, 2, one, [](double) { return nan; });
    expect_error(singular_jacobian, 2, one, [](double) { return infinity; });
    expect_error(singular_jacobian, 2, [](double) { return 1e30; }, [](double) { return 1e-300; });
    expect_error(undefined_value, 2, [](double) { return nan; }, one);
    expect_error(undefined_value, 2, [](double x) { return 1 / (x - 2); }, one);
    expect_error(undefined_value, 2, [](double x) { return x < 1.5 ? nan : 1.0; }, one);
    // Goes back and forth between 0 and 1.
    expect_error(too_many_iterations, 0, [](double x) { return x * x * x - 2 * x + 2; },
                 [](double x) { return 3 * x * x - 2; });
  } | all_types{};

  tag("fn:ansatz::nonlin::solve_newton") /
      "accepts a solution with a singular jacobian"_test = [] {
    // Lane 0 starts at such a solution, lane 1 does not.
    using Batch = Simd<double, 2>;
    int evaluations = 0;
    const CircleAndHyperbola<Batch> f{.a = Batch([](int l) { return l == 0 ? 2.0 : 5.0; }),
                                      .b = Batch([](int l) { return 1.0 + l; }),
                                      .evaluations = &evaluations};
    SmallVector<Batch, 2> x{Batch([](int l) { return 1.0 + 2 * l; }), 1};
    expect(solve_newton(f, x) == PointSolveError::none);
    expect(that % x[0][0] == 1.0);
    expect(that % x[1][0] == 1.0);
    expect(approx(x[0][1], 2.0, tolerance<double>));
    expect(approx(x[1][1], 1.0, tolerance<double>));
  };

  tag("fn:ansatz::nonlin::solve_newton") / "a finished lane ignores its function"_test =
      [](double wrong) {
        // Lane 0 finishes with its second step, to 0.5625, where its function was never evaluated.
        using Batch = Simd<double, 2>;
        const auto f = [&](const SmallVector<Batch, 1>& x) {
          const double at = x[0][0];
          const double other = x[0][1];
          ValueAndJacobian<Batch, 1> result;
          result.value[0] = Batch([&](int l) {
            return l == 1 ? other * other * other - 2 : (at <= 0.5625 ? wrong : at - 0.5);
          });
          result.jacobian[0, 0] = Batch([&](int l) {
            return l == 1 ? 3 * other * other : (at <= 0.5625 ? wrong - 1 : 2);
          });
          return result;
        };
        const Batch tolerances([](int l) { return l == 0 ? 0.5 : 1e-10; });
        SmallVector<Batch, 1> x{Batch([](int l) { return l == 0 ? 0.75 : 3.0; })};
        expect(solve_newton(f, x, {.relative_tolerance = tolerances}) == PointSolveError::none);
        expect(that % x[0][0] == 0.5625);
        expect(approx(x[0][1], std::cbrt(2.0), 1e-15));
      } | std::array{nan, infinity, 1.0, 3.0};

  tag("fn:ansatz::nonlin::solve_newton") / "a lane does not depend on the others"_test = [] {
    using Batch = Simd<double, 4>;
    int evaluations = 0;
    // The later lanes have nearly a double solution, and take longer.
    const Batch first([](int l) { return 1 + std::pow(10.0, -l); });
    const CircleAndHyperbola<Batch> all{
        .a = first * first + 1, .b = first, .evaluations = &evaluations};
    SmallVector<Batch, 2> together{8, 2};
    expect(solve_newton(all, together) == PointSolveError::none);
    const int longest = evaluations;
    std::array<int, 4> alone_evaluations{};
    for (int l = 0; l < 4; ++l) {
      evaluations = 0;
      const CircleAndHyperbola<Batch> one{
          .a = all.a[l], .b = all.b[l], .evaluations = &evaluations};
      SmallVector<Batch, 2> alone{8, 2};
      expect(solve_newton(one, alone) == PointSolveError::none);
      expect(that % together[0][l] == alone[0][l]) << "lane=" << l;
      expect(that % together[1][l] == alone[1][l]) << "lane=" << l;
      alone_evaluations.at(static_cast<std::size_t>(l)) = evaluations;
    }
    expect(that % alone_evaluations[0] < alone_evaluations[3]);
    expect(that % longest == std::ranges::max(alone_evaluations));
  };

  tag("fn:ansatz::nonlin::solve_newton") / "does not take a tiny first step for the last one"_test =
      [] {
        const auto log = [](const SmallVector<double, 1>& x) {
          ValueAndJacobian<double, 1> result;
          result.value[0] = std::log(x[0]);
          result.jacobian[0, 0] = 1 / x[0];
          return result;
        };
        for (const double tolerance : {1e-10, 1e-9}) {  // the second also allows the second step
          SmallVector<double, 1> x{1e-12};
          expect(solve_newton(log, x, {.absolute_tolerance = tolerance}) == PointSolveError::none);
          expect(approx(x[0], 1.0, 1e-9));
        }
      };

  tag("fn:ansatz::nonlin::solve_newton") / "stops at a guess that is exact"_test =
      []<class T>() {
        // Only rounding errors are left, and the steps of the unknowns go up and down.
        ValueAndJacobian<T, 4> linear;
        for (std::size_t i = 0; i < 4; ++i) {
          for (std::size_t j = 0; j < 4; ++j) {
            const T other = 1 / T(static_cast<float>(i + 2 * j + 3));
            linear.jacobian[i, j] = i == j ? 5 + other : other;
          }
        }
        for (int k = 1; k <= 200; ++k) {
          const T size = T(static_cast<float>(k)) / 7;
          const SmallVector<T, 4> solution{size, 1 / size, 3, -size * size};
          // Added in another order than in the product, which would give a residual of exactly 0.
          SmallVector<T, 4> right;
          for (std::size_t i = 0; i < 4; ++i) {
            for (std::size_t j = 4; j-- > 0;) right[i] += linear.jacobian[i, j] * solution[j];
          }
          const auto f = [&](const SmallVector<T, 4>& x) {
            auto result = linear;
            result.value = linear.jacobian * x - right;
            return result;
          };
          SmallVector<T, 4> x = solution;
          expect(solve_newton(f, x, {.max_iterations = 8}) == PointSolveError::none) << "k=" << k;
        }
      } | all_types{};

  tag("fn:ansatz::nonlin::solve_newton") /
      "a tolerance of 0 means as exact as rounding allows"_test = []<class T>() {
        for (int square = 2; square < 100; ++square) {
          const auto f = [&](const SmallVector<T, 1>& x) {
            ValueAndJacobian<T, 1> result;
            result.value[0] = x[0] * x[0] - T(square);
            result.jacobian[0, 0] = 2 * x[0];
            return result;
          };
          SmallVector<T, 1> x{T(4)};
          expect(solve_newton(f, x, {.relative_tolerance = 0}) == PointSolveError::none) << square;
          const T want = std::sqrt(T(square));
          expect(approx(x[0], want, 4 * std::numeric_limits<T>::epsilon() * want)) << square;
        }
      } | std::tuple<float, double>{};

  tag("fn:ansatz::nonlin::solve_newton") / "stops as the settings say"_test = [] {
    // Each step halves both unknowns. The first stays 1000 times as large as the second.
    int evaluations = 0;
    const auto f = [&](const SmallVector<double, 2>& x) {
      ++evaluations;
      ValueAndJacobian<double, 2> result;
      for (std::size_t i = 0; i < 2; ++i) {
        result.value[i] = x[i] * x[i];
        result.jacobian[i, i] = 2 * x[i];
      }
      return result;
    };
    const auto solve = [&](SmallVector<double, 2>& x, const PointSolveSettings<double>& settings) {
      evaluations = 0;
      return solve_newton(f, x, settings);
    };
    SmallVector x{1000.0, 1.0};
    expect(solve(x, {.max_iterations = 5}) == PointSolveError::too_many_iterations);
    expect(that % evaluations == 5);
    expect(that % x[0] == 1000.0);
    expect(solve(x, {.absolute_tolerance = 1}) == PointSolveError::none);
    expect(that % evaluations == 10) << "the last step is 1000 / 2^10";
    x = {1000.0, 1.0};
    expect(solve(x, {.relative_tolerance = 1}) == PointSolveError::none);
    expect(that % evaluations == 2) << "the step after the first one is enough";
    expect(that % x[0] == 250.0);
  };
};
}  // namespace
