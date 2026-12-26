#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/if_any.hpp>
#include <ansatz/core/math.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>
#include <utility>

namespace {
using namespace boost::ut;
using ansatz::core::gradient;
using ansatz::core::jacobian;
using ansatz::core::jvp;
using ansatz::core::PointFunction;
using ansatz::core::Simd;
using ansatz::core::value_and_gradient;

constexpr double tolerance = 1e-12;

double cube(double x) { return x * x * x; }

// Which functions can be differentiated.
constexpr auto twice = [](auto x) { return x + x; };
using Pair = std::array<double, 2>;
static_assert(PointFunction<decltype(twice), double>);
static_assert(PointFunction<decltype(twice), Simd<float, 4>>);
static_assert(PointFunction<decltype([](const Pair& x) { return x[0]; }), Pair>);
static_assert(PointFunction<decltype([](double x) { return Pair{x, x}; }), double>);
static_assert(not PointFunction<double (*)(double), double>);  // the compiler cannot see which
static_assert(not PointFunction<decltype(twice), int>);
static_assert(not PointFunction<decltype([](double) { return 1; }), double>);
static_assert(not PointFunction<decltype([](double x) { return float(x); }), double>);
static_assert(not PointFunction<decltype([](double&) { return 1.0; }), double>);

struct Point {
  using value_type = double;
  static constexpr std::size_t size() { return 2; }
  double& operator[](std::size_t i) { return numbers[i]; }
  const double& operator[](std::size_t i) const { return numbers[i]; }
  Pair numbers;
};

struct Grid {
  using value_type = double;
  static constexpr std::size_t size() { return 4; }
  double& operator[](std::size_t i, std::size_t j) { return numbers[2 * i + j]; }
  const double& operator[](std::size_t i, std::size_t j) const { return numbers[2 * i + j]; }
  std::array<double, 4> numbers;
};

const suite<"derivatives"> derivatives_suite = [] {
  tag("fn:ansatz::core::jvp") / "gives the value and the derivative"_test = [] {
    const auto f = [](double x) { return cube(x); };
    const auto [value, derivative] = jvp(f, 2.0, 1.0);
    expect(approx(value, 8.0, tolerance));
    expect(approx(derivative, 12.0, tolerance));
  };

  tag("fn:ansatz::core::jvp") / "scales the derivative with the direction"_test = [] {
    const auto f = [](double x) { return cube(x); };
    expect(approx(jvp(f, 2.0, -0.5).derivative, -6.0, tolerance));
  };

  tag("fn:ansatz::core::jvp") / "takes and returns small arrays"_test = [] {
    const auto f = [](const Pair& x) { return std::array{x[0] * x[1], x[1] * x[1], x[0]}; };
    const auto [value, derivative] = jvp(f, Pair{2, 3}, {1, 10});
    expect(approx(value[0], 6.0, tolerance));
    expect(approx(value[1], 9.0, tolerance));
    expect(approx(value[2], 2.0, tolerance));
    expect(approx(derivative[0], 23.0, tolerance));
    expect(approx(derivative[1], 60.0, tolerance));
    expect(approx(derivative[2], 1.0, tolerance));
  };

  tag("fn:ansatz::core::jacobian") / "takes a class that tells its size itself"_test = [] {
    const auto f = [](const Point& x) { return std::array{x[0] * x[1], x[1], 4 * x[0]}; };
    const auto slopes = jacobian(f, Point{.numbers = {2, 3}});
    using Row = std::array<double, 2>;
    expect(that % slopes.size() == 3);
    expect(slopes[0] == Row{3, 2});
    expect(slopes[1] == Row{0, 1});
    expect(slopes[2] == Row{4, 0});
  };

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") / "takes a matrix"_test = [] {
    const auto determinant = [](const Grid& a) { return a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]; };
    const Grid a{.numbers = {2, 3, 5, 7}};
    const Grid slopes = gradient(determinant, a);
    expect(slopes.numbers == std::array{7.0, -5.0, -3.0, 2.0});
    const auto doubled = [](const Grid& x) {
      Grid y = x;
      for (double& number : y.numbers) { number *= 2; }
      return y;
    };
    expect(jvp(doubled, a, slopes).derivative.numbers == std::array{14.0, -10.0, -6.0, 4.0});
  };

  tag("fn:ansatz::core::gradient") / "gives the derivative by one number"_test = [] {
    const auto f = [](double x) { return cube(x); };
    expect(approx(gradient(f, 2.0), 12.0, tolerance));
  };

  tag("fn:ansatz::core::gradient") / "gives the derivative by each input"_test = [] {
    const auto f = [](const std::array<double, 3>& x) { return x[0] * x[1] + x[1] * x[2] * x[2]; };
    const auto derivatives = gradient(f, std::array{2.0, 3.0, 5.0});
    expect(approx(derivatives[0], 3.0, tolerance));
    expect(approx(derivatives[1], 27.0, tolerance));
    expect(approx(derivatives[2], 30.0, tolerance));
  };

  tag("fn:ansatz::core::value_and_gradient") / "gives both at each lane"_test = []<class Real>() {
    using Inputs = std::array<Real, 2>;
    const auto f = [](const Inputs& x) { return x[0] * x[0] * x[1]; };
    const auto [value, slopes] = value_and_gradient(f, Inputs{3, 5});
    expect(ansatz::core::all_of(value == Real(45)));
    expect(ansatz::core::all_of(slopes[0] == Real(30)));
    expect(ansatz::core::all_of(slopes[1] == Real(9)));
  } | std::tuple<double, float, Simd<double, 4>>{};

  tag("fn:ansatz::core::gradient") / "differentiates through the standard maths functions"_test =
      [] {
        const auto f = [](double x) { return x * std::sin(x); };
        expect(approx(gradient(f, 2.0), std::sin(2.0) + 2.0 * std::cos(2.0), tolerance));
      };

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      "treats captured values as constants"_test = [] {
    const double a = 3.0;
    const auto f = [&a](double x) { return a * x * x; };
    expect(approx(gradient(f, 2.0), 12.0, tolerance));
    expect(approx(jvp(f, 2.0, 1.0).derivative, 12.0, tolerance));
  };

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      "follows the branch taken at x"_test = [] {
    const auto f = [](double x) { return x < 0.0 ? -x : 2.0 * x; };
    expect(approx(gradient(f, -1.0), -1.0, tolerance));
    expect(approx(gradient(f, 1.0), 2.0, tolerance));
    expect(approx(jvp(f, -1.0, 1.0).derivative, -1.0, tolerance));
    expect(approx(jvp(f, 1.0, 1.0).derivative, 2.0, tolerance));
  };

  tag("fn:ansatz::core::gradient") / "stays finite where max limits a logarithm"_test =
      []<class Real>() {
        const auto f = [](Real c) {
          return c * ansatz::core::log(ansatz::core::max(c, Real(1e-30)));
        };
        const double lanes = ansatz::core::reduce(Real(1));
        const double got = ansatz::core::reduce(gradient(f, Real(0)));
        expect(approx(got, lanes * std::log(1e-30), tolerance * 100));
        const double present = ansatz::core::reduce(gradient(f, Real(2)));
        expect(approx(present, lanes * (std::log(2.0) + 1), tolerance));
      } | std::tuple<double, Simd<double, 4>>{};

  // The second derivative divides by the square of the argument, and 1e-30^2 is 0 in float.
  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      "a second derivative stays finite where max limits a logarithm"_test =
      []<class Real>() {
        const auto f = [](Real c) {
          return c * ansatz::core::log(ansatz::core::max(c, Real(1e-18F)));
        };
        const auto slope = [&](Real c) { return gradient(f, c); };
        const double lanes = ansatz::core::reduce(Real(1));
        const double trace = ansatz::core::reduce(jvp(slope, Real(1e-25F), Real(1)).derivative);
        expect(approx(trace, 0.0, tolerance));
        const double present = ansatz::core::reduce(jvp(slope, Real(2), Real(1)).derivative);
        expect(approx(present, lanes / 2, 1e-6 * lanes));
      } | std::tuple<float, Simd<float, 8>>{};

  // Does not compile without the options for long arrays in core/CMakeLists.txt.
  tag("fn:ansatz::core::gradient") / "differentiates a copy of an array with over 500 bytes"_test =
      []<class Real>() {
        using Inputs = std::array<Real, 20>;
        const auto f = [](const Inputs& x) {
          const auto copy = [&]<std::size_t... I>(std::index_sequence<I...>) {
            return Inputs{x[I]...};
          }(std::make_index_sequence<20>());
          Real sum = 0;
          for (const Real& y : copy) { sum += y * ansatz::core::log(y); }
          return sum;
        };
        Inputs x{};
        x.fill(Real(2));
        const double want = ansatz::core::reduce(Real(1)) * (std::log(2.0) + 1);
        for (const Real& slope : gradient(f, x)) {
          expect(approx(ansatz::core::reduce(slope), want, tolerance));
        }
      } | std::tuple<double, Simd<double, 4>, Simd<double, 8>>{};

  tag("fn:ansatz::core::gradient") / "differentiates each lane at its own point"_test = [] {
    using Real = Simd<double, 4>;
    const Real x([](int lane) { return lane - 1.0; });  // -1, 0, 1, 2
    const auto f = [](Real y) { return ansatz::core::select(y > 0, y * y * y, -y); };
    const Real derivative = gradient(f, x);
    expect(approx(derivative[0], -1.0, tolerance));
    expect(approx(derivative[1], -1.0, tolerance));
    expect(approx(derivative[2], 3.0, tolerance));
    expect(approx(derivative[3], 12.0, tolerance));
  };

  tag("fn:ansatz::core::jacobian") / "has a row for each result and a column for each input"_test =
      [] {
        const auto f = [](const Pair& x) { return std::array{x[0] * x[1], x[1] * x[1], x[0]}; };
        const auto matrix = jacobian(f, Pair{2, 3});
        expect(that % matrix.size() == 3u) << fatal;
        expect(approx(matrix[0][0], 3.0, tolerance));
        expect(approx(matrix[0][1], 2.0, tolerance));
        expect(approx(matrix[1][0], 0.0, tolerance));
        expect(approx(matrix[1][1], 6.0, tolerance));
        expect(approx(matrix[2][0], 1.0, tolerance));
        expect(approx(matrix[2][1], 0.0, tolerance));
      };

  // In builds with assertions, if_any changes global counters, which Enzyme has to ignore.
  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") / tag("fn:ansatz::core::if_any") /
      "differentiates a function with if_any"_test = []<class Real>() {
    const auto f = [](Real x) {
      Real result = x;
      ansatz::core::if_any(x > 1, [&] { result = ansatz::core::select(x > 1, x * x, x); });
      return result;
    };
    using ansatz::core::reduce;
    const double lanes = reduce(Real(1));
    expect(approx(reduce(gradient(f, Real(0.5))), lanes, tolerance));
    expect(approx(reduce(gradient(f, Real(3))), 6 * lanes, tolerance));
    expect(approx(reduce(jvp(f, Real(3), Real(1)).derivative), 6 * lanes, tolerance));
  } | std::tuple<double, Simd<double, 1>, Simd<double, 4>>{};

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      "a jvp of a gradient gives second derivatives"_test = [] {
    // f = x^3 y, with the gradient (3 x^2 y, x^3)
    const auto f = [](const Pair& x) { return cube(x[0]) * x[1]; };
    const auto slope = [&](const Pair& x) { return gradient(f, x); };
    const auto [first, second] = jvp(slope, Pair{2, 5}, {1, 0});
    expect(approx(first[0], 60.0, tolerance));
    expect(approx(first[1], 8.0, tolerance));
    expect(approx(second[0], 60.0, tolerance));
    expect(approx(second[1], 12.0, tolerance));
  };

  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      "the outer derivative includes what the inner function captures"_test = [] {
    // The gradient of a x^2 by x is 2 a x, and its derivative by a is 2 x.
    const auto slope = [](double a) { return gradient([&](double x) { return a * x * x; }, 5.0); };
    expect(approx(jvp(slope, 3.0, 1.0).derivative, 10.0, tolerance));
  };
};
}  // namespace
