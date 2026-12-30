// Compares the derivative that a function states with differences of its values. It works in every
// build, as it does not use Enzyme.
//
//   expect(that % derivative_error(Exp{}, x) < 1e-8);
//
// Pass the function itself, not a WithDerivative. Its call has to be a template over the number
// type: the differences are taken in double, lane by lane, also for float.
#pragma once

#include <ansatz/core/simd.hpp>
#include <ansatz/core/with_derivative.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace derivative_checks {

namespace core = ansatz::core;

// A plain number has one lane.
template <class Real>
constexpr int lanes = 1;
template <class T, int N>
constexpr int lanes<core::Simd<T, N>> = N;

template <class Real>
double lane_of(Real x, int lane) {
  if constexpr (requires { x[lane]; }) {
    return x[lane];
  } else {
    return x;
  }
}

template <class Real>
constexpr bool is_single = sizeof(Real) == lanes<Real> * sizeof(float);

template <core::PointValue V>
using NumberOf = typename core::detail::NumberIn<V>::type;

// One lane of a point, as double.
template <core::Number X>
double point_of(const X& x, int lane) { return lane_of(x, lane); }
template <class Real, std::size_t N>
std::array<double, N> point_of(const std::array<Real, N>& x, int lane) {
  std::array<double, N> point{};
  for (std::size_t j = 0; j < N; ++j) { point[j] = lane_of(x[j], lane); }
  return point;
}

// The largest error of the stated derivative at `x`, over all lanes, inputs and results, and for a
// direction that changes all inputs. It is relative to the derivative, or to value / input if that
// is larger.
template <class F, class X>
  requires core::StatesDerivative<F, X>
double derivative_error(const F& f, const X& x) {
  using core::detail::number_at;
  using Real = NumberOf<X>;
  constexpr std::size_t inputs = core::detail::number_count<X>();
  constexpr std::size_t results = core::detail::number_count<core::detail::ValueAt<F, X>>();
  const auto value = f(x);
  const auto stated = [&](const X& dx) {
    return core::detail::stated_derivative(f, x, dx, value);
  };

  X mixed{};
  std::array<double, inputs> weights{};
  for (std::size_t j = 0; j < inputs; ++j) {
    weights[j] = j % 2 == 0 ? 1.5 + static_cast<double>(j) : -0.5;
    number_at(mixed, j) = Real(static_cast<float>(weights[j]));
  }
  auto along_mixed = stated(mixed);

  double largest = 0;
  for (int lane = 0; lane < lanes<Real>; ++lane) {
    const auto point = point_of(x, lane);
    std::array<double, results> sums{};
    std::array<double, results> scales{};
    for (std::size_t j = 0; j < inputs; ++j) {
      X direction{};
      number_at(direction, j) = 1;
      auto column = stated(direction);
      const auto at = [&](double shift) {
        auto shifted = point;
        number_at(shifted, j) += shift;
        return f(shifted);
      };
      auto center = point;
      const double input = std::abs(number_at(center, j));
      const double size = input > 0 ? input : 1;
      const double step = 1e-3 * size;
      auto far_up = at(2 * step);
      auto up = at(step);
      auto down = at(-step);
      auto far_down = at(-2 * step);
      auto middle = at(0);
      for (std::size_t i = 0; i < results; ++i) {
        const double difference = (8 * (number_at(up, i) - number_at(down, i)) -
                                   (number_at(far_up, i) - number_at(far_down, i))) /
                                  (12 * step);
        const double scale = std::max(std::abs(difference), std::abs(number_at(middle, i)) / size);
        const double error = std::abs(lane_of(number_at(column, i), lane) - difference);
        largest = std::max(largest, scale > 0 ? error / scale : error);
        sums[i] += weights[j] * difference;
        scales[i] += std::abs(weights[j]) * scale;
      }
    }
    for (std::size_t i = 0; i < results; ++i) {
      const double error = std::abs(lane_of(number_at(along_mixed, i), lane) - sums[i]);
      largest = std::max(largest, scales[i] > 0 ? error / scales[i] : error);
    }
  }
  return largest;
}

}  // namespace derivative_checks
