#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/nonlin/bracketed.hpp>
#include <ansatz/nonlin/point_solve.hpp>

#include "../allocation_counter.hpp"
#include "../linalg/small_support.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <tuple>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using ansatz::nonlin::PointSolveError;
using ansatz::nonlin::PointSolveSettings;
using ansatz::nonlin::solve_bracketed;
using ansatz::nonlin::solve_increasing;
using core::Simd;
using core::ValueAndDerivative;
using small_support::all_types;
using small_support::lane;
using small_support::lanes;
using small_support::set_lane;

template <class T>
constexpr bool is_single = std::same_as<decltype(lane(T(), 0)), float>;

// A number that differs between the lanes.
template <class T, class Function>
T each_lane(const Function& value) {
  T number = 0;
  for (int l = 0; l < lanes<T>; ++l) { set_lane(number, l, value(l)); }
  return number;
}

// A function that is hard for Newton's method, with its derivative. It works in plain numbers.
struct Problem {
  const char* name;
  double (*value)(double);
  double (*slope)(double);
  double lower;
  double upper;
  double guess;
  double root;
};

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

const std::array hard_problems{
    Problem{"flat far from the root: Newton diverges", [](double x) { return std::atan(x - 1); },
            [](double x) { return 1 / (1 + (x - 1) * (x - 1)); }, -10, 9, 5, 1},
    Problem{"inflection: Newton cycles between 0 and 1",
            [](double x) { return x * x * x - 2 * x + 2; },
            [](double x) { return 3 * x * x - 2; }, -3, 1.5, 0, -1.7692923542386314},
    Problem{"flat at the root", [](double x) { return (x - 1) * (x - 1) * (x - 1); },
            [](double x) { return 3 * (x - 1) * (x - 1); }, -1, 2.5, 2, 1},
    Problem{"flat at the root, which is the guess",
            [](double x) { return (x - 1) * (x - 1) * (x - 1); },
            [](double x) { return 3 * (x - 1) * (x - 1); }, -1, 2.5, 1, 1},
    Problem{"very flat at the root: Newton is slow", [](double x) { return std::pow(x - 1, 9); },
            [](double x) { return 9 * std::pow(x - 1, 8); }, -1, 2.5, 2, 1},
    Problem{"flat at the guess", [](double x) { return x * x - 2; },
            [](double x) { return 2 * x; }, -1, 4, 0, std::sqrt(2.0)},
    Problem{"nearly flat, then steep", [](double x) { return std::pow(x, 20) - 1; },
            [](double x) { return 20 * std::pow(x, 19); }, 0, 3, 0.1, 1},
    Problem{"infinite slope at the guess", [](double x) { return std::sqrt(x) - 1; },
            [](double x) { return 0.5 / std::sqrt(x); }, 0, 9, 0, 1},
    Problem{"infinite value at the guess", [](double x) { return std::log(x) + 1; },
            [](double x) { return 1 / x; }, 0, 50, 0, std::exp(-1.0)},
    Problem{"a steep step between two flat parts",
            [](double x) { return std::tanh(1000 * (x - 0.3)); },
            [](double x) { return 1000 * (1 - std::pow(std::tanh(1000 * (x - 0.3)), 2)); }, -1, 1,
            0.9, 0.3},
    Problem{"falling", [](double x) { return 2 - std::exp(x); },
            [](double x) { return -std::exp(x); }, -20, 5, -20, std::log(2.0)},
    Problem{"slope 0 everywhere", [](double x) { return x < 0.3 ? -1.0 : 1.0; },
            [](double) { return 0.0; }, -1, 1, 0, 0.3},
    Problem{"slope with the wrong sign", [](double x) { return x * x * x - 2; },
            [](double x) { return -3 * x * x; }, 0, 3, 3, std::cbrt(2.0)},
    Problem{"undefined slope", [](double x) { return x * x * x - 2; },
            [](double) { return nan; }, 0, 3, 1, std::cbrt(2.0)}};

// The function of a problem in any type of number. Every point where it is evaluated must be
// within the bounds.
template <class T>
auto in_bounds(const Problem& problem, int& evaluations) {
  return [&](const T& x) {
    ++evaluations;
    ValueAndDerivative<T> result{};
    for (int l = 0; l < lanes<T>; ++l) {
      const double at = lane(x, l);
      expect(at >= problem.lower and at <= problem.upper) << problem.name << "x=" << at;
      set_lane(result.value, l, problem.value(at));
      set_lane(result.derivative, l, problem.slope(at));
    }
    return result;
  };
}

const suite<"bracketed solve"> bracketed_suite = [] {
  tag("fn:ansatz::nonlin::solve_bracketed") / "finds the root of each lane"_test = []<class T>() {
    // x^2 = 2, 3, ...
    const T square = each_lane<T>([](int l) { return 2.0 + l; });
    const auto f = [&](const T& x) { return ValueAndDerivative<T>{x * x - square, 2 * x}; };
    T x = 3;
    auto error = PointSolveError::none;
    const int allocated = count_allocations([&] { error = solve_bracketed(f, 0, 20, x); });
    expect(error == PointSolveError::none);
    expect(that % allocated == 0);
    for (int l = 0; l < lanes<T>; ++l) {
      const double want = std::sqrt(2.0 + l);
      expect(approx(double{lane(x, l)}, want, is_single<T> ? 1e-6 : 2e-15)) << "lane=" << l;
    }
  } | all_types{};

  tag("fn:ansatz::nonlin::solve_bracketed") /
      "solves hard problems without leaving the bounds"_test = []<class T>() {
        for (const auto& problem : hard_problems) {
          int evaluations = 0;
          // The guess of the problem in the first lane, and others between the bounds.
          const double width = problem.upper - problem.lower;
          T x = each_lane<T>([&](int l) {
            return l == 0 ? problem.guess : problem.lower + width * l / lanes<T>;
          });
          const auto f = in_bounds<T>(problem, evaluations);
          expect(solve_bracketed(f, T(static_cast<float>(problem.lower)),
                                 T(static_cast<float>(problem.upper)),
                                 x) == PointSolveError::none)
              << problem.name;
          expect(that % evaluations <= 90) << problem.name;
          for (int l = 0; l < lanes<T>; ++l) {
            expect(approx(double{lane(x, l)}, problem.root, is_single<T> ? 1e-4 : 1e-9))
                << problem.name << "lane=" << l;
          }
        }
      } | all_types{};

  tag("fn:ansatz::nonlin::solve_bracketed") / "finds a root at a bound"_test = []<class T>() {
    // The root is 2 in every lane, and the bounds differ.
    const auto f = [](const T& x) { return ValueAndDerivative<T>{x - 2, 1}; };
    const T lower = each_lane<T>([](int l) { return l % 3 == 0 ? 2 : 1; });
    const T upper = each_lane<T>([](int l) { return l % 3 == 1 ? 2 : 3; });
    for (const float guess : {0.0F, 1.0F, 1.5F, 2.0F, 3.0F}) {
      T x = guess;
      expect(solve_bracketed(f, lower, upper, x) == PointSolveError::none);
      expect(core::all_of(x == 2)) << "guess=" << guess;
    }
    T x = 0;
    expect(solve_bracketed(f, 2, 2, x) == PointSolveError::none) << "both bounds";
    expect(core::all_of(x == 2));
  } | all_types{};

  tag("fn:ansatz::nonlin::solve_bracketed") /
      "starts from the middle if the guess is not within the bounds"_test = [] {
        for (const double guess : {-5.0, 11.0, nan, infinity, 4.0}) {
          double first = 0;
          int evaluations = 0;
          const auto f = [&](double x) {
            if (++evaluations == 3) { first = x; }  // the first two are at the bounds
            return ValueAndDerivative<double>{x - 3, 1};
          };
          double x = guess;
          expect(solve_bracketed(f, 0, 10, x) == PointSolveError::none);
          expect(that % x == 3.0);
          expect(that % first == (guess == 4 ? 4.0 : 5.0));
        }
      };

  tag("fn:ansatz::nonlin::solve_bracketed") / "one lane that fails is enough"_test =
      []<class T>() {
        // Lane by lane, the others get a problem with a solution.
        const auto expect_error = [](PointSolveError want, double lower, double upper, auto value) {
          for (int bad = 0; bad < lanes<T>; ++bad) {
            const auto f = [&](const T& x) {
              return ValueAndDerivative<T>{
                  each_lane<T>([&](int l) {
                    const double at = lane(x, l);
                    return l == bad ? double{value(at)} : at - 0.25;
                  }),
                  1};
            };
            const auto in_bad = [&](double wrong, double right) {
              return each_lane<T>([&](int l) { return l == bad ? wrong : right; });
            };
            T x = 0.75F;
            const auto error = solve_bracketed(f, in_bad(lower, 0), in_bad(upper, 1), x);
            expect(that % static_cast<int>(error) == static_cast<int>(want))
                << "bad=" << bad << "bounds:" << lower << upper;
            expect(core::all_of(x == T(0.75F))) << "x stays as it was";
          }
        };
        const auto line = [](double x) { return x - 0.5; };
        using enum PointSolveError;
        expect_error(no_sign_change, 1, 2, line);
        expect_error(no_sign_change, -2, -1, line);
        expect_error(no_sign_change, 1, 1, line);
        expect_error(invalid_bounds, 1, 0, line);
        expect_error(invalid_bounds, nan, 1, line);
        expect_error(invalid_bounds, 0, nan, line);
        expect_error(invalid_bounds, -infinity, 1, line);
        expect_error(invalid_bounds, 0, infinity, line);
        const auto undefined_from = [](double start) {
          return [=](double x) { return x >= start ? nan : x - 0.95; };
        };
        expect_error(undefined_value, 0, 1, undefined_from(0));
        expect_error(undefined_value, 0, 1, undefined_from(1));
        expect_error(undefined_value, 0, 1, [](double x) { return x == 0 ? nan : x - 0.5; });
        expect_error(undefined_value, 0, 1,
                     [](double x) { return x > 0.7 && x < 1 ? nan : x - 0.5; });
      } | all_types{};

  tag("fn:ansatz::nonlin::solve_bracketed") /
      "stays within the bounds when the last step would leave them"_test = [] {
        // The root is just above the lower bound, but the slope points down.
        const auto f = [](double x) { return ValueAndDerivative<double>{x - 1 - 1e-12, -1}; };
        double x = 1;
        expect(solve_bracketed(f, 1, 2, x) == PointSolveError::none);
        expect(that % x >= 1.0);
        expect(approx(x, 1 + 1e-12, 1e-10));
      };

  tag("fn:ansatz::nonlin::solve_bracketed") / "stops as the settings say"_test = [] {
    int evaluations = 0;
    const auto f = [&](double x) {
      ++evaluations;
      return ValueAndDerivative<double>{x * x * x, 3 * x * x};
    };
    const auto solve = [&](double& x, const PointSolveSettings<double>& settings) {
      evaluations = 0;
      return solve_bracketed(f, -1, 1.5, x, settings);
    };
    // Each step of Newton's method leaves 2/3 of the error.
    double x = 1;
    expect(solve(x, {.max_iterations = 5}) == PointSolveError::too_many_iterations);
    expect(that % evaluations == 7) << "two of them at the bounds";
    expect(that % x == 1.0);
    expect(solve(x, {.absolute_tolerance = 1e-3}) == PointSolveError::none);
    expect(that % std::abs(x) <= 2e-3);
    const int few = evaluations;
    x = 1;
    expect(solve(x, {.absolute_tolerance = 1e-9}) == PointSolveError::none);
    expect(that % std::abs(x) <= 2e-9);
    expect(that % evaluations > few);
    x = 1;
    expect(solve(x, {.relative_tolerance = 0.5}) == PointSolveError::none);
    expect(that % evaluations == 4) << "the step after the first one is enough";
    x = 2000;
    const auto far = [&](double x) { return f(x - 1000); };
    expect(solve_bracketed(far, 0, 3000, x, {.relative_tolerance = 1e-3}) == PointSolveError::none);
    expect(approx(x, 1000.0, 3.0));
    expect(that % x > 1000.1) << "stopped once a step was below 1";
  };

  tag("fn:ansatz::nonlin::solve_bracketed") /
      "does not take a tiny first step for the last one"_test = [] {
        const auto log = [](double x) { return ValueAndDerivative<double>{std::log(x), 1 / x}; };
        double x = 0;
        for (const double tolerance : {1e-10, 1e-9}) {  // the second also allows the second step
          x = 1e-12;
          expect(solve_bracketed(log, 1e-15, 10, x, {.absolute_tolerance = tolerance}) ==
                 PointSolveError::none);
          expect(approx(x, 1.0, 1e-9));
        }

        // Very steep at 1, close to the guess. The root is 1 + 0.5^5.
        const auto steep = [](double x) {
          const double root = std::pow(std::abs(x - 1), 0.2);
          return ValueAndDerivative<double>{std::copysign(root, x - 1) - 0.5,
                                            0.2 * root / std::abs(x - 1)};
        };
        x = 1 + 1e-13;
        expect(solve_bracketed(steep, 0, 3, x) == PointSolveError::none);
        expect(approx(x, 1.03125, 1e-9));

        // The first step leads to 2, where the slope is infinite and the next step 0.
        const auto spike = [](double x) {
          return ValueAndDerivative<double>{x - 3, x == 2 ? infinity : 2.0};
        };
        x = 1;
        expect(solve_bracketed(spike, 0, 5, x) == PointSolveError::none);
        expect(approx(x, 3.0, 1e-9));
      };

  tag("fn:ansatz::nonlin::solve_bracketed") / "is fast for an ordinary function"_test = [] {
    // Newton's method alone needs a step for each unit of the distance from above.
    for (int guess = -20; guess <= 20; ++guess) {
      int evaluations = 0;
      const auto f = [&](double x) {
        ++evaluations;
        return ValueAndDerivative<double>{std::exp(x) - 3, std::exp(x)};
      };
      double x = guess;
      expect(solve_bracketed(f, -20, 20, x) == PointSolveError::none);
      expect(that % evaluations <= 20) << "guess=" << guess;
    }
  };

  tag("fn:ansatz::nonlin::solve_bracketed") /
      "needs few more evaluations than bisection, however flat the function is"_test = [] {
        for (const double power : {0.2, 3.0, 7.0, 15.0}) {
          for (const double upper : {1e2, 1e6, 1e8}) {
            for (const double part : {1e-6, 1e-3, 0.1, 0.3, 0.77}) {
              const double root = part * upper;
              int evaluations = 0;
              const auto f = [&](double x) {
                ++evaluations;
                const double distance = std::abs(x - root);
                return ValueAndDerivative<double>{
                    std::copysign(std::pow(distance, power), x - root),
                    power * std::pow(distance, power - 1)};
              };
              double x = 0.9 * upper;
              expect(solve_bracketed(f, 0, upper, x) == PointSolveError::none);
              const double halvings = std::log2(upper / (1e-10 * root));
              expect(that % evaluations <= halvings + 13) << power << upper << root;
              expect(approx(x, root, 1e-8 * root)) << power << upper;
            }
          }
        }
      };

  tag("fn:ansatz::nonlin::solve_bracketed") /
      "a tolerance of 0 means as exact as rounding allows"_test = []<class T>() {
        for (int square = 2; square < 100; ++square) {
          const auto f = [&](T x) { return ValueAndDerivative<T>{x * x - T(square), 2 * x}; };
          T x = 1;
          expect(solve_bracketed(f, 0, 20, x, {.relative_tolerance = 0}) == PointSolveError::none);
          const T want = std::sqrt(T(square));
          expect(approx(x, want, 4 * std::numeric_limits<T>::epsilon() * want)) << square;
        }
      } | std::tuple<float, double>{};

  tag("fn:ansatz::nonlin::solve_bracketed") / "a lane does not depend on the others"_test = [] {
    using Batch = Simd<double, 4>;
    for (const auto& problem : hard_problems) {
      const Batch guesses([&](int l) {
        return l == 0 ? problem.guess
                      : problem.lower + (problem.upper - problem.lower) * (l * l + 1) / 11;
      });
      int evaluations = 0;
      const auto f = in_bounds<Batch>(problem, evaluations);
      Batch together = guesses;
      expect(solve_bracketed(f, problem.lower, problem.upper, together) == PointSolveError::none);
      const int longest = evaluations;
      int longest_alone = 0;
      for (int l = 0; l < 4; ++l) {
        evaluations = 0;
        Batch alone = guesses[l];
        expect(solve_bracketed(f, problem.lower, problem.upper, alone) == PointSolveError::none);
        expect(that % together[l] == alone[l]) << problem.name << "lane=" << l;
        longest_alone = std::max(longest_alone, evaluations);
      }
      expect(that % longest == longest_alone) << problem.name << "waits for the slowest lane";
    }
  };

  tag("fn:ansatz::nonlin::solve_bracketed") / "a finished lane ignores its function"_test =
      [](double wrong) {
        // Lane 0 finishes with its second step, to 0.5625, where its function was never evaluated.
        using Batch = Simd<double, 2>;
        const auto f = [&](const Batch& x) {
          const double first = x[0] == 0.5625 ? wrong : x[0] - 0.5;
          const double second = x[1] * x[1] * x[1] - 2;
          return ValueAndDerivative<Batch>{
              Batch([&](int l) { return l == 0 ? first : second; }),
              Batch([&](int l) { return l == 0 ? 2 : 3 * x[1] * x[1]; })};
        };
        const Batch tolerances([](int l) { return l == 0 ? 0.25 : 1e-10; });
        Batch x([](int l) { return l == 0 ? 0.75 : 3.0; });
        expect(solve_bracketed(f, 0, 4, x, {.relative_tolerance = tolerances}) ==
               PointSolveError::none);
        expect(that % x[0] == 0.5625);
        expect(approx(x[1], std::cbrt(2.0), 1e-15));
      } | std::array{nan, 1.0, -1.0};
};

// The hard problems that rise, and others.
const std::array rising_problems{
    hard_problems[0], hard_problems[2], hard_problems[3], hard_problems[4], hard_problems[7],
    hard_problems[8], hard_problems[9], hard_problems[11],
    Problem{"slope with the wrong sign", [](double x) { return x * x * x - 2; },
            [](double x) { return -3 * x * x; }, 0, 3, 3, std::cbrt(2.0)},
    Problem{"undefined slope", [](double x) { return x * x * x - 2; },
            [](double) { return nan; }, 0, 3, 1, std::cbrt(2.0)},
    Problem{"root at the lower bound", [](double x) { return x - 2; }, [](double) { return 1.0; },
            2, 4, 3, 2},
    Problem{"root at the upper bound", [](double x) { return x - 4; }, [](double) { return 0.1; },
            2, 4, 3, 4},
    Problem{"both bounds are the root", [](double x) { return x - 2; }, [](double) { return 1.0; },
            2, 2, 0, 2}};

const suite<"solve of an increasing function"> increasing_suite = [] {
  tag("fn:ansatz::nonlin::solve_increasing") / "does not evaluate the bounds needlessly"_test =
      []<class T>() {
        // x^2 = 2, 3, ..., where the function is not defined at the bounds.
        int evaluations = 0;
        const auto f = [&](const T& x) {
          ++evaluations;
          expect(core::all_of(x > 0 && x < 20));
          const T square = each_lane<T>([](int l) { return 2.0 + l; });
          return ValueAndDerivative<T>{x * x - square, 2 * x};
        };
        T x = each_lane<T>([](int l) { return std::sqrt(2.0 + l) * (1 + 1e-3); });
        auto error = PointSolveError::none;
        const int allocated = count_allocations([&] { error = solve_increasing(f, 0, 20, x); });
        expect(error == PointSolveError::none);
        expect(that % allocated == 0);
        expect(that % evaluations <= 3);
        for (int l = 0; l < lanes<T>; ++l) {
          const double want = std::sqrt(2.0 + l);
          expect(approx(double{lane(x, l)}, want, is_single<T> ? 1e-6 : 2e-15)) << "lane=" << l;
        }
      } | all_types{};

  tag("fn:ansatz::nonlin::solve_increasing") /
      "solves hard problems without leaving the bounds"_test = []<class T>() {
        for (const auto& problem : rising_problems) {
          int evaluations = 0;
          const double width = problem.upper - problem.lower;
          T x = each_lane<T>([&](int l) {
            return l == 0 ? problem.guess : problem.lower + width * l / lanes<T>;
          });
          const auto f = in_bounds<T>(problem, evaluations);
          expect(solve_increasing(f, T(static_cast<float>(problem.lower)),
                                  T(static_cast<float>(problem.upper)),
                                  x) == PointSolveError::none)
              << problem.name;
          expect(that % evaluations <= 90) << problem.name;
          for (int l = 0; l < lanes<T>; ++l) {
            expect(approx(double{lane(x, l)}, problem.root, is_single<T> ? 1e-4 : 1e-9))
                << problem.name << "lane=" << l;
          }
        }
      } | all_types{};

  tag("fn:ansatz::nonlin::solve_increasing") / "one lane that fails is enough"_test =
      []<class T>() {
        // The solution is 0.5, or -1, 2, 1e30 or undefined in one lane.
        const auto expect_error = [](PointSolveError want, double solution, double upper = 1) {
          for (int bad = 0; bad < lanes<T>; ++bad) {
            for (const float guess : {0.75F, 0.0F, 1.0F, -7.0F}) {
              int evaluations = 0;
              const auto f = [&](const T& x) {
                ++evaluations;
                return ValueAndDerivative<T>{
                    x - each_lane<T>([&](int l) { return l == bad ? solution : 0.5; }), 1};
              };
              const T end = each_lane<T>([&](int l) { return l == bad ? upper : 1; });
              T x = guess;
              const auto error = solve_increasing(f, 0, end, x);
              expect(that % static_cast<int>(error) == static_cast<int>(want))
                  << "bad=" << bad << "solution=" << solution << "guess=" << guess;
              expect(core::all_of(x == T(guess))) << "x stays as it was";
              expect(that % evaluations <= 2);
            }
          }
        };
        using enum PointSolveError;
        expect_error(no_sign_change, -1);
        expect_error(no_sign_change, 2);
        expect_error(no_sign_change, 1e30);
        expect_error(no_sign_change, infinity);
        expect_error(no_sign_change, -infinity);
        expect_error(no_sign_change, 0.5, 0);  // both bounds are 0
        expect_error(undefined_value, nan);
        expect_error(invalid_bounds, 0.5, -1);
        expect_error(invalid_bounds, 0.5, nan);
        expect_error(invalid_bounds, 0.5, infinity);
      } | all_types{};

  // The value at the solution is a rounding error, and Newton's step is too small to change x.
  tag("fn:ansatz::nonlin::solve_increasing") / tag("fn:ansatz::nonlin::solve_bracketed") /
      "is fast if the guess is exact up to rounding"_test = []<class T>() {
        for (const float sign : {1.0F, -1.0F}) {
          int evaluations = 0;
          const auto f = [&](const T& x) {
            ++evaluations;
            return ValueAndDerivative<T>{800 * (x - 300) + T(sign * 1e-6F), 800};
          };
          const T allowed = 1e-4F;  // three times the distance between two numbers
          T x = 300;
          expect(solve_increasing(f, 100, 5000, x) == PointSolveError::none);
          expect(that % evaluations <= 2);
          expect(core::all_of(core::abs(x - 300) <= allowed));
          evaluations = 0;
          x = 300;
          expect(solve_bracketed(f, 100, 5000, x) == PointSolveError::none);
          expect(that % evaluations <= 4) << "two of them at the bounds";
          expect(core::all_of(core::abs(x - 300) <= allowed));
        }
      } | std::tuple<float, Simd<float, 8>>{};

  // The guess is where the function is so steep that Newton's step does not change x.
  tag("fn:ansatz::nonlin::solve_increasing") / tag("fn:ansatz::nonlin::solve_bracketed") /
      "does not stop at a steep place away from the solution"_test = [] {
        const auto wave = [](double x) {
          const double steep = 1e17 * (x - 1);
          return ValueAndDerivative<double>{x - 2 + 0.1 * std::atan(steep),
                                            1 + 1e16 / (1 + steep * steep)};
        };
        const auto root = [](float x) {
          const float distance = std::abs(x - 1) + 1e-15F;
          const float value = (x - 1) / std::sqrt(distance);
          return ValueAndDerivative<float>{
              value - 0.5F, (distance - std::abs(x - 1) / 2) / (distance * std::sqrt(distance))};
        };
        double x = 1;
        expect(solve_increasing(wave, 0, 3, x) == PointSolveError::none);
        expect(approx(x, 2 - 0.05 * std::numbers::pi, 1e-9));
        x = 1;
        expect(solve_bracketed(wave, 0, 3, x) == PointSolveError::none);
        expect(approx(x, 2 - 0.05 * std::numbers::pi, 1e-9));
        float y = 1;
        expect(solve_increasing(root, 0, 3, y) == PointSolveError::none);
        expect(approx(y, 1.25F, 1e-5F));
        y = 1;
        expect(solve_bracketed(root, 0, 3, y) == PointSolveError::none);
        expect(approx(y, 1.25F, 1e-5F));
      };

  tag("fn:ansatz::nonlin::solve_increasing") / tag("fn:ansatz::nonlin::solve_bracketed") /
      "needs few more evaluations than bisection if all steps are tiny"_test = [] {
        for (const double guess : {0.5, 1.0, 2.9}) {
          int evaluations = 0;
          const auto f = [&](double x) {
            ++evaluations;
            return ValueAndDerivative<double>{x - 2, 1e20};
          };
          const double halvings = std::log2(3 / 2e-10);
          double x = guess;
          expect(solve_increasing(f, 0, 3, x) == PointSolveError::none);
          expect(approx(x, 2.0, 5e-10));
          expect(that % evaluations <= halvings + 13) << "guess=" << guess;
          evaluations = 0;
          x = guess;
          expect(solve_bracketed(f, 0, 3, x) == PointSolveError::none);
          expect(approx(x, 2.0, 5e-10));
          expect(that % evaluations <= halvings + 13) << "guess=" << guess;
        }
      };

  tag("fn:ansatz::nonlin::solve_increasing") /
      "returns the bound if the solution is just outside"_test = [] {
        // From the guess, two small steps lead to 1, or by symmetry from the other side.
        for (const double side : {1.0, -1.0}) {
          const double solution = 1 - side * 1e-11;
          int evaluations = 0;
          const auto f = [&](double x) {
            ++evaluations;
            const double distance = x - solution;
            return ValueAndDerivative<double>{distance, evaluations == 1 ? 5.0 / 3 : 1};
          };
          double x = 1 + side * 4e-11;
          const auto error = side > 0 ? solve_increasing(f, 1, 2, x) : solve_increasing(f, 0, 1, x);
          expect(error == PointSolveError::none);
          expect(that % x == 1.0);
        }
      };

  tag("fn:ansatz::nonlin::solve_increasing") / "evaluates each bound at most once"_test = [] {
    for (const auto& problem : rising_problems) {
      for (int part = 0; part <= 10; ++part) {
        int at_lower = 0;
        int at_upper = 0;
        const auto f = [&](double x) {
          at_lower += x == problem.lower ? 1 : 0;
          at_upper += x == problem.upper ? 1 : 0;
          return ValueAndDerivative<double>{problem.value(x), problem.slope(x)};
        };
        double x = problem.lower + (problem.upper - problem.lower) * part / 10;
        expect(solve_increasing(f, problem.lower, problem.upper, x) == PointSolveError::none);
        expect(that % at_lower <= 1) << problem.name << "part=" << part;
        expect(that % at_upper <= 1) << problem.name << "part=" << part;
      }
    }
  };

  tag("fn:ansatz::nonlin::solve_increasing") /
      "checks the sign also if the bounds are closer than the tolerance"_test = [] {
        const auto f = [](double x) { return ValueAndDerivative<double>{x - 3, 1}; };
        for (const double lower : {2.0, 4.0}) {
          const double upper = lower + 1e-12;
          for (const double guess : {lower, upper, lower + 0.5e-12}) {
            double x = guess;
            expect(solve_increasing(f, lower, upper, x) == PointSolveError::no_sign_change);
            expect(that % x == guess);
          }
        }
      };

  tag("fn:ansatz::nonlin::solve_increasing") / "a lane does not depend on the others"_test = [] {
    using Batch = Simd<double, 4>;
    for (const auto& problem : rising_problems) {
      const Batch guesses([&](int l) {
        return l == 0 ? problem.guess
                      : problem.lower + (problem.upper - problem.lower) * (l * l + 1) / 11;
      });
      int evaluations = 0;
      const auto f = in_bounds<Batch>(problem, evaluations);
      Batch together = guesses;
      expect(solve_increasing(f, problem.lower, problem.upper, together) == PointSolveError::none);
      for (int l = 0; l < 4; ++l) {
        Batch alone = guesses[l];
        expect(solve_increasing(f, problem.lower, problem.upper, alone) == PointSolveError::none);
        expect(that % together[l] == alone[l]) << problem.name << "lane=" << l;
      }
    }
  };
};
}  // namespace
