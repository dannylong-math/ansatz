// The form in which the results of KINSOL are stored, see reference_data.hpp.
#pragma once

#include <span>
#include <string_view>

namespace kinsol {

enum class Strategy { full_newton, line_search };

/// How accurately KINSOL solves each linear system: Eisenstat and Walker's choice 1 or 2, or a
/// constant.
enum class Forcing { choice_1, choice_2, constant };

/// What a solve depends on besides the problem. The initializers are the defaults of KINSOL,
/// except for krylov_dimension, where they are those of its GMRES solver SPGMR.
struct Settings {
    Strategy strategy = Strategy::full_newton;
    Forcing forcing = Forcing::choice_1;
    double forcing_constant = 0.1;                    ///< only for Forcing::constant
    double forcing_gamma = 0.9;                       ///< only for Forcing::choice_2
    double forcing_alpha = 2.0;                       ///< only for Forcing::choice_2
    double residual_tolerance = 6.055454452393343e-06; ///< cube root of the machine epsilon
    double step_tolerance = 3.666852862501022e-11;     ///< its power 2/3
    /// Longest step |u scale * step|, but KINSOL uses at least 1. 0 stands for KINSOL's default,
    /// 1000 |u scale * initial guess|.
    double max_step_length = 0.0;
    int max_iterations = 200;
    int max_iterations_between_setups = 10; ///< of the preconditioner
    int max_beta_failures = 10;
    bool minimum_linear_tolerance = true; ///< linear tolerance at least 0.01 residual_tolerance
    bool precondition = false; ///< with the diagonal of J at the last setup, from the right
    int krylov_dimension = 5;
    int max_restarts = 0; ///< of GMRES, which uses modified Gram-Schmidt
};

/// One solve of the linear system J step = -F, and the step taken with it. Norms are 2-norms.
struct Iteration {
    /// Counts from 1. Two entries have the same number if KINSOL repeats an iteration with a new
    /// preconditioner, because no step along the first direction was good enough.
    int number;
    double residual_norm;    ///< |residual scale * F| before the step
    double residual_max;     ///< its largest entry, which decides about convergence
    /// Relative to residual_norm. The forcing term, unless at its minimum, or in a repeated
    /// iteration, which keeps the absolute tolerance.
    double linear_tolerance;
    double linear_residual;  ///< relative to residual_norm, as GMRES estimates it
    int linear_iterations;
    bool linear_converged; ///< if not, KINSOL uses the step anyway, as the residual got smaller
    bool setup;            ///< whether the preconditioner was set up at the current u
    /// |u scale * step| before the line search, but after shortening the step to the longest
    /// allowed one, and by halves after a recoverable failure of F. If F stays undefined, this is
    /// half the last length that was tried.
    double step_length;
    /// Factor that the line search then applied, or 0 if no step was taken. Computed from the
    /// change of u, so not exact.
    double step_factor;
    int residual_evaluations; ///< for this step
    int jvp_evaluations;      ///< one more than linear_iterations for Forcing::choice_1

    bool operator==(const Iteration&) const = default;
};

/// One run of KINSOL. The totals include the evaluation of F at the initial guess.
struct Run {
    std::string_view name;
    std::string_view problem; ///< see make_problem
    Settings settings;
    std::string_view return_name;
    std::span<const Iteration> iterations;
    double final_residual_norm; ///< |residual scale * F| at the last u at which it was computed
    double final_residual_max;  ///< its largest entry
    int return_code;
    int residual_evaluations;
    int jvp_evaluations;
    int linear_iterations;
    int preconditioner_setups;
    int preconditioner_solves;
    /// Trial states of the line search after the first one at which F is defined, which KINSOL
    /// calls backtrack operations. Searches that get stuck are not counted.
    int line_search_steps;
    int beta_failures;     ///< steps that miss the second condition of the line search
};

} // namespace kinsol
