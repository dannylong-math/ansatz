/// @file
/// The options of Newton's method for large systems.
#pragma once

#include <ansatz/core/error.hpp>

namespace ansatz::nonlin {

/// The options of `NewtonSolver`. The defaults of both tolerances are meant for `double`, so set
/// larger ones for vectors of `float`.
struct NewtonSettings {
  /// Largest entry of the scaled residual that counts as solved. The default is the cube root of
  /// the rounding error of `double`.
  double residual_tolerance = 6.055454452393343e-06;
  /// Largest step after which the solver gives up with `SolveError::step_too_small`, unless the
  /// residual is small. The default is the square of the other one.
  ///
  /// It is compared with `NonlinearSolveStatistics::relative_step`, so 1e-10 means that no unknown
  /// changed by more than that fraction of its size, or of its typical size if it is close to 0.
  double step_tolerance = 3.666852862501022e-11;
  int max_iterations = 200; ///< Most steps in one solve.

  /// How accurately the linear system of each step is solved: the largest norm of its residual, as
  /// a fraction of the norm of the residual of the equation. Both norms are scaled 2-norms.
  double forcing_constant = 0.1;
  /// Linear systems are not solved more accurately than this fraction of `residual_tolerance`, as
  /// that would not help. 0 for no such limit.
  double min_linear_tolerance = 0.01;
  /// Whether a linear solver that misses its tolerance ends the solve. Otherwise, its result is used
  /// if it reduced the linear residual at all.
  bool require_linear_tolerance = false;
  /// The guess counts as solved only if its residual is below this fraction of
  /// `residual_tolerance`. So one step is taken from a guess that is only just good enough.
  double guess_tolerance = 0.01;
};

namespace detail {

// Ends the program if an option makes no sense. NaN fails each of these comparisons.
inline NewtonSettings checked(const NewtonSettings& s) {
  if (!(s.residual_tolerance >= 0) || !(s.step_tolerance >= 0) || !(s.min_linear_tolerance >= 0) ||
      !(s.guess_tolerance >= 0)) {
    core::fatal("the tolerances of Newton's method have to be 0 or positive");
  }
  if (s.max_iterations < 1) core::fatal("Newton's method needs at least one iteration");
  if (!(s.forcing_constant > 0 && s.forcing_constant < 1)) {
    core::fatal("the forcing constant of Newton's method has to be between 0 and 1");
  }
  return s;
}

} // namespace detail
} // namespace ansatz::nonlin
