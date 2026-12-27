// Calls of functions that state their derivative where Enzyme treats them in a special way.
#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/with_derivative.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <tuple>

namespace {
int allocated = 0;
int total_allocated = 0;
}  // namespace

// Count what is allocated and not freed yet.
void* operator new(std::size_t size) {
  void* memory = std::malloc(size);
  if (memory == nullptr) { throw std::bad_alloc{}; }
  ++allocated;
  ++total_allocated;
  return memory;
}
void operator delete(void* memory) noexcept {
  if (memory != nullptr) { --allocated; }
  std::free(memory);
}
void operator delete(void* memory, std::size_t /*size*/) noexcept { operator delete(memory); }

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::gradient;
using core::jvp;
using core::Simd;
using core::WithDerivative;

constexpr float tolerance = 1e-5F;

struct Square {
  template <class Real>
  Real operator()(Real x) const { return x * x; }

  template <class Real>
  Real derivative(Real x, Real dx) const { return 2 * x * dx; }
};
constexpr WithDerivative square{Square{}};

// Holds its coefficients itself, as a solve holds the model of a gas.
struct Line {
  std::array<double, 2> coefficients;

  template <class Real>
  Real operator()(Real x) const { return Real(coefficients[0]) + Real(coefficients[1]) * x; }

  template <class Real>
  Real derivative(Real /*x*/, Real dx) const { return Real(coefficients[1]) * dx; }
};

struct ScaledSquare {
  template <class Real>
  Real operator()(const std::array<Real, 2>& x) const { return x[0] * x[0] * x[1]; }

  template <class Real>
  Real derivative(const std::array<Real, 2>& x, const std::array<Real, 2>& dx) const {
    return 2 * x[0] * dx[0] * x[1] + x[0] * x[0] * dx[1];
  }
};

struct NotTriviallyCopyable : Square {
  NotTriviallyCopyable(const NotTriviallyCopyable& other) : Square(other) {}
};
struct OtherResult {
  double operator()(double x) const { return x; }
  float derivative(double /*x*/, double dx) const { return static_cast<float>(dx); }
};
static_assert(core::StatesDerivative<Square, double>);
static_assert(not core::StatesDerivative<NotTriviallyCopyable, double>);
static_assert(not core::StatesDerivative<OtherResult, double>);
static_assert(not core::StatesDerivative<decltype([](double x) { return x; }), double>);

using all_types = std::tuple<double, Simd<double, 1>, Simd<double, 2>, Simd<double, 4>,
                             Simd<double, 8>, float, Simd<float, 4>, Simd<float, 8>>;

template <class Real>
void expect_all_lanes(const Real& got, double want) {
  const Real error = core::abs(got - Real(static_cast<float>(want)));
  expect(that % core::reduce(error) <= tolerance * static_cast<float>(want));
}

// First and second derivatives of x^3 + x at 1.5, each in both ways to get it.
template <class Real, class F>
void expect_cubic(const F& f) {
  const Real x = 1.5F;
  const auto by_gradient = [&](Real y) { return gradient(f, y); };
  const auto by_jvp = [&](Real y) { return jvp(f, y, Real(1)).derivative; };
  expect_all_lanes(f(x), 4.875);
  expect_all_lanes(by_gradient(x), 7.75);
  expect_all_lanes(by_jvp(x), 7.75);
  expect_all_lanes(jvp(by_gradient, x, Real(1)).derivative, 9);
  expect_all_lanes(jvp(by_jvp, x, Real(1)).derivative, 9);
}

// If the result of a call does not affect the output, it has no derivative, and Enzyme passes the
// result itself where the derivative would be.
const suite<"with derivative, edge cases"> with_derivative_edge_suite = [] {
  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      "a result that is only used in a condition"_test = []<class Real>() {
    expect_cubic<Real>([](Real x) {
      if (core::all_of(square(x) > Real(1))) { return x * x * x + x; }
      return x;
    });
    expect_cubic<Real>([](Real x) { return core::select(square(x) > Real(1), x * x * x + x, x); });
  } | all_types{};

  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      "a result that is not used"_test = []<class Real>() {
    expect_cubic<Real>([](Real x) {
      static_cast<void>(square(x));
      return x * x * x + x;
    });
  } | all_types{};

  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      "a result that is overwritten"_test = []<class Real>() {
    expect_cubic<Real>([](Real x) {
      Real y = square(x * x);
      y = square(x);
      return x * y + x;
    });
    // x^4 + x^3 + x - x^4, where the first result is needed, too.
    expect_cubic<Real>([](Real x) {
      Real y = square(x * x);
      const Real first = y;
      y = square(x);
      return first + x * y + x - x * x * x * x;
    });
  } | all_types{};

  // The compiler could copy the constant as an integer, of which Enzyme knows no derivative.
  tag("fn:ansatz::core::WithDerivative") / "a constant beside the variable"_test =
      []<class Real>() {
        expect_cubic<Real>([](Real x) {
          return WithDerivative{ScaledSquare{}}(std::array<Real, 2>{x, 1}) * x + x;
        });
      } | std::tuple<float, Simd<float, 2>>{};

  // The compiler unrolls the loop after Enzyme, and the calls use the same memory for their results.
  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      "calls in a loop that can end early"_test = []<class Real>() {
    const auto f = [](Real x) {  // x^8
      for (int k = 0; k < 2; ++k) {
        if (core::any_of(x > Real(100))) { return Real(0); }
        x = square(x);
      }
      return x * x;
    };
    expect_all_lanes(gradient(f, Real(1.5F)), 8 * 17.0859375);
  } | all_types{};

  // As for a property at a temperature that a solve gives. The compiler does not inline a
  // function by itself if it is as long as this one and called in several places.
  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      tag("fn:ansatz::core::jvp") / "a gradient inside a function, at a stated result"_test =
      []<class Real>() {
        using Point = std::array<Real, 2>;
        const auto energy = [](const Point& y) {  // -3 y0 y1^2 log(y0)
          Real sum = 0;
          for (int k = 1; k <= 2; ++k) {
            sum += core::log(core::exp(-Real(float(k)) * y[1])) * core::log(y[0]) * y[1];
          }
          return y[0] * sum;
        };
        const auto f = [&](Real x) {
          const Point y{x, square(x)};
          const auto slopes = gradient(energy, y);
          return slopes[0] * slopes[1] + energy(y);
        };
        // f = 18 x^7 (log(x)^2 + log(x)) - 3 x^5 log(x)
        const double x = 1.5;
        const double log_x = std::log(x);
        const double want = 18 * std::pow(x, 6) * (7 * log_x * log_x + 9 * log_x + 1) -
                            3 * std::pow(x, 4) * (5 * log_x + 1);
        expect_all_lanes(jvp(f, Real(1.5F), Real(1)).derivative, want);
        expect_all_lanes(f(Real(1.5F)), 18 * std::pow(x, 7) * (log_x * log_x + log_x) -
                                            3 * std::pow(x, 5) * log_x);
        expect_all_lanes(f(Real(1)), 0);
      } | all_types{};

  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      tag("fn:ansatz::core::jvp") / "a function that holds several numbers"_test =
      []<class Real>() {
        const WithDerivative line{Line{.coefficients = {1, 3}}};
        expect_cubic<Real>([=](Real x) { return x * x * x + (line(x) - 1) / 3; });
      } | all_types{};

  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      "a gradient frees what it has remembered"_test = [] {
    const auto f = [](double x) {
      double y = square(3 * x) > 1 ? x : -x;
      for (int k = 0; k < 3; ++k) { y = square(y); }
      return y;
    };
    const auto slope = [&](double x) { return gradient(f, x); };
    const int before = allocated;
    const int total_before = total_allocated;
    expect_all_lanes(slope(1.5), 8 * 17.0859375);
    expect_all_lanes(jvp(slope, 1.5, 1.0).derivative, 56 * 11.390625);
    expect(that % allocated == before);
    expect(that % total_allocated >= total_before + 6);
  };

  tag("fn:ansatz::core::WithDerivative") / tag("fn:ansatz::core::gradient") /
      "a loop over calls that get constants"_test = []<class Real>() {
    const auto f = [](Real x) {  // x^3 + x, as 1^2 - 2^2 + 3^2 = 6
      Real y = x * x * x;
      for (int k = 1; k <= 3; ++k) {
        const Real part = square(Real(float(k))) * x / Real(6);
        y += k == 2 ? -part : part;
      }
      return y;
    };
    expect_cubic<Real>(f);
  } | all_types{};
};
}  // namespace
