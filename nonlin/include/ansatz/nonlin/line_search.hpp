/// @file
/// How far to go along the step of Newton's method. Only `NewtonSolver` uses it.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace ansatz::nonlin::detail {

// A search for the part s of a step after which f(s), half of the square of the residual, is small.
// Each value of f takes an evaluation of the residual, and is infinite if there is none.
//
// This is algorithm A6.3.1mod of Dennis and Schnabel, "Numerical Methods for Unconstrained
// Optimization and Nonlinear Equations", as KINSOL has it.
struct LineSearch {
  double start;    // f(0)
  double slope;    // f'(0), which is negative
  double decrease; // f has to fall by this fraction of what the slope promises,
  double curvature; // and by no more than this one, or a longer step would be better
  double max_part;
  double min_part = 0;

  struct Result {
    double part;
    bool is_found;
    bool is_short; // whether f fell by more than `curvature`, although nothing longer was found
  };

  [[nodiscard]] bool is_low(double part, double value) const {
    return value <= start + decrease * slope * part;
  }
  [[nodiscard]] bool is_long(double part, double value) const {
    return value >= start + curvature * slope * part;
  }
  // Whether the whole step can be taken.
  [[nodiscard]] bool accepts(double value) const {
    return is_low(1, value) && (is_long(1, value) || max_part <= 1);
  }

  // Finds a part, where `value` is f(1). The last call of f is at the part in the result.
  template <class F> Result run(double value, F&& f) const {
    double part = 1;
    double other = 1; // the part that was tried before
    double known_part = 0; // the last one with a finite value before `part`, or 0
    double known_value = 0;
    while (!is_low(part, value)) {
      double next = part / 2;
      if (std::isfinite(value)) {
        const double guess = known_part == 0 ? minimum_of_parabola(value)
                                             : minimum_of_cubic(part, value, known_part, known_value);
        next = std::max(0.1 * part, std::min(next, guess)); // which also replaces NaN
        known_part = part;
        known_value = value;
      }
      other = part;
      part = next;
      value = f(part);
      if (part < min_part) return {.part = part, .is_found = false, .is_short = false};
    }
    if (is_long(part, value)) return {.part = part, .is_found = true, .is_short = false};

    if (part == 1 && max_part > 1) {
      do {
        other = part;
        part = std::min(2 * part, max_part);
        value = f(part);
      } while (is_low(part, value) && !is_long(part, value) && part < max_part);
      if (is_low(part, value)) return {.part = part, .is_found = true, .is_short = false};
    }
    // Halves the interval between a part that is too short and one that is too long.
    double low = std::min(part, other);
    double width = std::abs(part - other);
    const double min_width = std::max(min_part, std::numeric_limits<double>::epsilon());
    do {
      const double half = width / 2;
      part = low + half;
      value = f(part);
      if (is_low(part, value) && !is_long(part, value)) low = part;
      // The value at `low` was good before, so f has changed: the residual fails from now on.
      if (part == low && !is_low(part, value)) {
        return {.part = part, .is_found = false, .is_short = false};
      }
      width = half;
    } while (!is_low(part, value) || (!is_long(part, value) && width >= min_width));
    return {.part = part, .is_found = true, .is_short = !is_long(part, value)};
  }

  // Where a parabola with f(0), f'(0) and f(1) is smallest.
  [[nodiscard]] double minimum_of_parabola(double value) const {
    return -slope / (2 * (value - start - slope));
  }

  // The same for a cubic polynomial with f(0), f'(0) and two values.
  [[nodiscard]] double minimum_of_cubic(double part, double value, double known_part,
                                        double known_value) const {
    const double rest = (value - start - part * slope) / (part * part);
    const double known_rest =
        (known_value - start - known_part * slope) / (known_part * known_part);
    const double a = (rest - known_rest) / (part - known_part);
    const double b = (part * known_rest - known_part * rest) / (part - known_part);
    if (std::abs(a) < std::numeric_limits<double>::epsilon()) return -slope / (2 * b);
    return (-b + std::sqrt(b * b - 3 * a * slope)) / (3 * a);
  }
};

} // namespace ansatz::nonlin::detail
