// Compiled for the machine that builds it, see CMakeLists.txt. Enzyme stores values on the heap,
// where code for wide registers must not expect more than the alignment of malloc.
#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/math.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>

// Not anonymous: there, the compiler inlines a function that is called once in any case.
namespace mixture {

constexpr std::size_t count = 12;
constexpr double a = 1.5;
constexpr double b = 0.02;

template <class Real>
std::array<Real, count> scale(std::array<Real, count> values, Real factor) {
  for (Real& value : values) { value *= factor; }
  return values;
}

// Energy of a mixture of equal components, similar to that of Peng and Robinson. Its local arrays
// are changed and copied. By default Enzyme moves such arrays to the heap, without the alignment
// that Simd needs, unless the compiler has inlined the function. `cold` keeps it from doing so.
template <class Real>
[[gnu::cold]] Real energy(std::array<Real, count> x, Real t) {
  std::array<Real, count> attraction{};
  std::array<Real, count> size{};
  for (std::size_t i = 0; i < count; ++i) {
    attraction[i] = a;
    size[i] = b;
  }
  attraction = scale(attraction, t);
  const std::array<Real, count> scaled = attraction;
  Real sum = 0;
  Real filled = 0;
  Real mixed = 0;
  for (std::size_t i = 0; i < count; ++i) {
    sum += x[i];
    filled += size[i] * x[i];
    for (std::size_t j = 0; j < count; ++j) {
      mixed += x[i] * x[j] * ansatz::core::sqrt(scaled[i] * scaled[j]);
    }
  }
  return -sum * t * ansatz::core::log(1 - filled) -
         mixed / (2 * filled) * ansatz::core::log((1 + 2 * filled) / (1 - filled));
}

// The derivative of the energy by the amount of any component, divided by t. `r` is the sum of
// all amounts, so that the energy is
// t (-r log(1 - b r) - a r / (2 b) log((1 + 2 b r) / (1 - b r))).
inline double slope(double r) {
  const double free = 1 - b * r;
  const double more = 1 + 2 * b * r;
  return -std::log(free) + b * r / free -
         a / (2 * b) * (std::log(more / free) + 2 * b * r / more + b * r / free);
}

}  // namespace mixture

namespace {
using namespace boost::ut;
using ansatz::core::Simd;
using mixture::count;

using all_types = std::tuple<Simd<double, 2>, Simd<double, 4>, Simd<double, 8>>;

// Different in each element and lane, and positive.
template <class Real, std::size_t N>
std::array<Real, N> amounts() {
  std::array<Real, N> x{};
  for (std::size_t i = 0; i < N; ++i) {
    x[i] = Real([i](int lane) { return 0.3 + 0.1 * static_cast<double>(i) + 0.01 * lane; });
  }
  return x;
}

template <class Real, std::size_t N>
void expect_entropy_slopes() {
  const auto x = amounts<Real, N>();
  const Real t = 1.1;
  const auto entropy = [&](const std::array<Real, N>& y) {
    Real sum = 0;
    for (std::size_t i = 0; i < N; ++i) {
      sum += y[i] * t * (ansatz::core::log(ansatz::core::max(y[i], Real(1e-30))) - 1);
    }
    return sum;
  };
  const auto slopes = ansatz::core::gradient(entropy, x);
  for (std::size_t i = 0; i < N; ++i) {
    for (int lane = 0; lane < Real::size; ++lane) {
      expect(approx(slopes[i][lane], 1.1 * std::log(x[i][lane]), 1e-12)) << "i=" << i;
    }
  }
}

template <class Real, std::size_t N>
void expect_copy_slopes() {
  const auto x = amounts<Real, N>();
  const Real t = 1.1;
  // The sum over k = 1, ..., 4 of (k t)^2.5 S Q, with S the sum of all x and Q that of x^1.5.
  const auto energy = [&](const std::array<Real, N>& y) {
    Real sum = 0;
    for (int k = 1; k <= 4; ++k) {
      std::array<Real, N> scaled = y;
      for (Real& value : scaled) { value *= t * k; }
      for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
          sum += scaled[i] * scaled[j] * ansatz::core::sqrt(scaled[i]);
        }
      }
    }
    return sum;
  };
  const auto slopes = ansatz::core::gradient(energy, x);
  double factor = 0;
  for (int k = 1; k <= 4; ++k) { factor += std::pow(1.1 * k, 2.5); }
  for (int lane = 0; lane < Real::size; ++lane) {
    double sum = 0;
    double powers = 0;
    for (std::size_t i = 0; i < N; ++i) {
      sum += x[i][lane];
      powers += std::pow(x[i][lane], 1.5);
    }
    for (std::size_t i = 0; i < N; ++i) {
      const double want = factor * (powers + 1.5 * std::sqrt(x[i][lane]) * sum);
      expect(approx(slopes[i][lane], want, 1e-12 * want)) << "i=" << i;
    }
  }
}

const suite<"derivatives native"> derivatives_native_suite = [] {
  tag("fn:ansatz::core::gradient") / tag("fn:ansatz::core::jvp") /
      "differentiates functions with local arrays"_test = []<class Real>() {
    std::array<Real, count> x{};
    for (std::size_t i = 0; i < count; ++i) {
      x[i] = Real([i](int lane) { return 0.1 * static_cast<double>(i) + 0.01 * lane; });
    }
    const Real t([](int lane) { return 2.0 + lane; });
    const auto by_x = [&](Real s) {
      const auto energy = [&](const std::array<Real, count>& y) { return mixture::energy(y, s); };
      return ansatz::core::gradient(energy, x);
    };
    constexpr double tolerance = 1e-10;
    const auto [first, second] = ansatz::core::jvp(by_x, t, Real(1));
    for (std::size_t i = 0; i < count; ++i) {
      for (int lane = 0; lane < Real::size; ++lane) {
        const double expected = mixture::slope(6.6 + 0.12 * lane);
        expect(approx(first[i][lane], expected * t[lane], tolerance)) << "lane=" << lane;
        expect(approx(second[i][lane], expected, tolerance)) << "lane=" << lane;
      }
    }
  } | all_types{};

  tag("fn:ansatz::core::gradient") / "differentiates a loop that reads its input"_test =
      []<class Real>() {
        expect_entropy_slopes<Real, 5>();
        expect_entropy_slopes<Real, 12>();
      } | all_types{};

  tag("fn:ansatz::core::gradient") / "differentiates a loop with a copy of its input"_test =
      []<class Real>() {
        expect_copy_slopes<Real, 5>();
        expect_copy_slopes<Real, 12>();
      } | all_types{};
};
}  // namespace
