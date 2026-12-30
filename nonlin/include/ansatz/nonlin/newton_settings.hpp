/// @file
/// The options of Newton's method for large systems.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/nonlin/nonlinear_solver.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>

namespace ansatz::nonlin {

/// How far Newton's method goes along the step that it gets from the linear system.
///
/// In both cases, a step that is longer than `NewtonSettings::max_step_length` is shortened first.
/// If the residual cannot be computed after it, the step is halved, up to four times.
enum class Strategy : std::uint8_t {
  /// All of the way. The guess has to be close enough to the solution.
  full_step,
  /// Until the residual has fallen enough, which works from more guesses. Two conditions decide: the
  /// residual falls by at least `NewtonSettings::sufficient_decrease`, and not by more than
  /// `NewtonSettings::curvature`, as a longer step would then be better. It can get stuck where the
  /// norm of the residual has a local minimum, with `SolveError::line_search_failed`.
  line_search,
};

/// How accurately Newton's method solves the linear system of each step.
///
/// The *forcing term* is the largest norm of the linear residual, as a fraction of the norm of the
/// residual of the equation. Far from the solution, an accurate step is wasted work. The two choices
/// that adapt are those of Eisenstat and Walker, "Choosing the forcing terms in an inexact Newton
/// method", 1996.
enum class Forcing : std::uint8_t {
  /// How far the last residual was from what the linear system promised. It costs one more
  /// application of the Jacobian in each step.
  choice_1,
  /// \f$\gamma (\lvert G_k \rvert / \lvert G_{k-1} \rvert)^\alpha\f$, which is small if the last step
  /// reduced the residual a lot. See `NewtonSettings::forcing_gamma` and
  /// `NewtonSettings::forcing_alpha`.
  choice_2,
  constant, ///< Always `NewtonSettings::forcing_constant`.
};

/// The options of `NewtonSolver`. The defaults are those of KINSOL, the nonlinear solver of
/// SUNDIALS. Those of both tolerances are meant for `double`, so set larger ones for vectors of
/// `float`.
struct NewtonSettings {
  Strategy strategy = Strategy::full_step; ///< How far to go in each step.
  /// Largest entry of the scaled residual that counts as solved. The default is the cube root of
  /// the rounding error of `double`.
  double residual_tolerance = 6.055454452393343e-06;
  /// Largest step after which the solver gives up with `SolveError::step_too_small`, unless the
  /// residual is small, or this step made its norm at least 2 times smaller. The default is the
  /// square of the other one.
  ///
  /// It is compared with `NonlinearSolveStatistics::relative_step`, so 1e-10 means that no unknown
  /// changed by more than that fraction of its size, or of its typical size if it is close to 0.
  double step_tolerance = 3.666852862501022e-11;
  int max_iterations = 200; ///< Most steps in one solve.

  Forcing forcing = Forcing::choice_1; ///< How accurately the linear systems are solved.
  double forcing_constant = 0.1;       ///< The forcing term. Only for `Forcing::constant`.
  double forcing_gamma = 0.9;      ///< The factor \f$\gamma\f$. Only for `Forcing::choice_2`.
  double forcing_alpha = 2;        ///< The exponent \f$\alpha\f$. Only for `Forcing::choice_2`.
  double first_forcing_term = 0.5; ///< For the first step, unless the forcing term is constant.
  /// Smallest forcing term, unless it is constant.
  double min_forcing_term = 1e-4;
  /// Largest forcing term, unless it is constant.
  double max_forcing_term = 0.9;
  /// Linear systems are not solved more accurately than this fraction of `residual_tolerance`, as
  /// that would not help. 0 for no such limit.
  double min_linear_tolerance = 0.01;
  /// Whether a linear solver that misses its tolerance ends the solve. Otherwise, its result is used
  /// if it reduced the linear residual at all.
  bool require_linear_tolerance = false;
  /// The guess counts as solved only if its residual is below this fraction of
  /// `residual_tolerance`. So one step is taken from a guess that is only just good enough.
  double guess_tolerance = 0.01;

  /// Largest 2-norm of a scaled step. Longer ones are shortened to it. After five of them in a row,
  /// the solver gives up with `SolveError::line_search_failed`.
  ///
  /// 0 stands for `Scales::max_step_length`, which time steppers set to infinity. If that is 0 as
  /// well, it is 1000 times the norm of the scaled guess, but at least 1. That is too short for a
  /// guess of 0 if the scaled solution is much larger than 1, so set it in this case.
  double max_step_length = 0;
  /// How much a step of a line search has to gain: half of the square of the scaled residual falls
  /// by at least this fraction of what its slope at the start promises.
  double sufficient_decrease = 1e-4;
  /// If it falls by more than this fraction, a line search tries a longer step.
  double curvature = 0.9;
  /// How many steps in one solve may be too short by `curvature` because the residual is too large
  /// after each longer one. With more, the solve fails with `SolveError::line_search_failed`.
  int max_short_steps = 10;
};

/// The times at which KINSOL sets up a preconditioner, as a schedule for
/// `NewtonSolver::set_refresh_schedule`.
struct RefreshIfOutdated {
  int max_age = 10; ///< Largest number of steps with the same preconditioner.
  /// It is also due after a step whose `NonlinearSolveStatistics::relative_step` is larger.
  double max_relative_step = 1.5;
  /// Whether it is due at the start of each solve. Turn it off if the equations of several solves
  /// are similar, as in the steps of a simulation. `NewtonSolver::refresh_preconditioner` asks for a
  /// setup when this is no longer so.
  bool at_start = true;

  /// Whether to set up the preconditioner before the next step.
  ///
  /// @param statistics The progress of the solver.
  /// @return Whether it is due.
  [[nodiscard]] bool is_due(const NonlinearSolveStatistics& statistics) const {
    return (at_start && statistics.step == 0) || statistics.preconditioner_age >= max_age ||
           statistics.relative_step > max_relative_step;
  }
};

namespace detail {

// Ends the program if an option makes no sense. NaN fails each of these comparisons.
inline NewtonSettings checked(const NewtonSettings& s) {
  if (!(s.residual_tolerance >= 0) || !(s.step_tolerance >= 0) || !(s.min_linear_tolerance >= 0) ||
      !(s.guess_tolerance >= 0)) {
    core::fatal("the tolerances of Newton's method have to be 0 or positive");
  }
  if (!(s.max_step_length >= 0)) {
    core::fatal("the largest step of Newton's method has to be positive, or 0 for the default");
  }
  if (!(s.sufficient_decrease > 0 && s.sufficient_decrease < s.curvature && s.curvature < 1)) {
    core::fatal("a line search needs a sufficient decrease above 0 and a larger curvature below 1");
  }
  if (s.max_short_steps < 0) core::fatal("the number of short steps cannot be negative");
  if (s.max_iterations < 1) core::fatal("Newton's method needs at least one iteration");
  const auto is_fraction = [](double x) { return x > 0 && x < 1; };
  if (!is_fraction(s.forcing_constant)) {
    core::fatal("the forcing constant of Newton's method has to be between 0 and 1");
  }
  if (!is_fraction(s.first_forcing_term) || !is_fraction(s.min_forcing_term) ||
      !is_fraction(s.max_forcing_term) || !(s.min_forcing_term <= s.max_forcing_term)) {
    core::fatal("the limits of the forcing term and its first value have to be between 0 and 1");
  }
  if (!(s.forcing_gamma > 0 && s.forcing_gamma <= 1) ||
      !(s.forcing_alpha > 1 && s.forcing_alpha <= 2)) {
    core::fatal("the forcing term needs a gamma above 0 and up to 1, and an alpha above 1 and up "
                "to 2");
  }
  return s;
}

[[nodiscard]] inline double first_forcing_term(const NewtonSettings& s) {
  return s.forcing == Forcing::constant ? s.forcing_constant : s.first_forcing_term;
}

// The forcing term after a step. `ratio` is the norm of the new residual relative to the last one,
// and `predicted_ratio` the same for the residual of the linear system.
[[nodiscard]] inline double next_forcing_term(const NewtonSettings& s, double last, double ratio,
                                              double predicted_ratio) {
  if (s.forcing == Forcing::constant) return s.forcing_constant;
  const bool is_first = s.forcing == Forcing::choice_1;
  const double next = is_first ? std::abs(ratio - predicted_ratio)
                               : s.forcing_gamma * std::pow(ratio, s.forcing_alpha);
  // It must not fall too fast by accident, unless it is small already.
  const double least = is_first ? std::pow(last, std::numbers::phi)
                                : s.forcing_gamma * std::pow(last, s.forcing_alpha);
  constexpr double small = 0.1;
  return std::clamp(least < small ? next : std::max(next, least), s.min_forcing_term,
                    s.max_forcing_term);
}

} // namespace detail
} // namespace ansatz::nonlin
