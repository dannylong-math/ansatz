#include <boost/ut.hpp>
#include <ansatz/core/if_any.hpp>
#include <ansatz/derivative.hpp>

#include <cmath>

namespace {
using namespace boost::ut;

constexpr double tolerance = 1e-12;

double cube(double x) { return x * x * x; }

const suite<"derivative"> derivative_suite = [] {
  tag("fn:ansatz::derivative") / "differentiates a function called by a lambda"_test = [] {
    const auto f = [](double x) { return cube(x); };
    expect(approx(ansatz::derivative(f, 2.0), 12.0, tolerance));
  };

  tag("fn:ansatz::derivative") / "differentiates through the standard maths functions"_test = [] {
    const auto f = [](double x) { return x * std::sin(x); };
    expect(approx(ansatz::derivative(f, 2.0), std::sin(2.0) + 2.0 * std::cos(2.0), tolerance));
  };

  tag("fn:ansatz::derivative") / "treats captured values as constants"_test = [] {
    const double a = 3.0;
    const auto f = [&a](double x) { return a * x * x; };
    expect(approx(ansatz::derivative(f, 2.0), 12.0, tolerance));
  };

  tag("fn:ansatz::derivative") / "follows the branch taken at x"_test = [] {
    const auto f = [](double x) { return x < 0.0 ? -x : 2.0 * x; };
    expect(approx(ansatz::derivative(f, -1.0), -1.0, tolerance));
    expect(approx(ansatz::derivative(f, 1.0), 2.0, tolerance));
  };

  // In builds with assertions, if_any changes global counters, which Enzyme has to ignore.
  tag("fn:ansatz::derivative") / tag("fn:ansatz::core::if_any") /
      "differentiates a function with if_any"_test = [] {
    const auto f = [](double x) {
      double result = x;
      ansatz::core::if_any(x > 1, [&] { result = x * x; });
      return result;
    };
    expect(approx(ansatz::derivative(f, 0.5), 1.0, tolerance));
    expect(approx(ansatz::derivative(f, 3.0), 6.0, tolerance));
  };
};
}  // namespace
