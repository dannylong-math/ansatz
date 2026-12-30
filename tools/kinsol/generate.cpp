// Runs KINSOL on the problems of tests/nonlin/kinsol/problems.hpp, and prints
// tests/nonlin/kinsol/reference_data.hpp. Run it through generate.cmake.
//
// KINSOL calls its linear solver once for every step. This program puts itself between the two,
// and reads KINSOL's counters there, which gives the values of each step.
#include "kinsol/problems.hpp"
#include "kinsol/reference.hpp"

#include <kinsol/kinsol.h>
#include <nvector/nvector_serial.h>
#include <sundials/sundials_context.h>
#include <sundials/sundials_version.h>
#include <sunlinsol/sunlinsol_spgmr.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <print>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace kinsol;

struct Case {
    std::string_view name;
    std::string_view problem;
    int expected; // return code of KINSOL
    Settings settings;
};

constexpr auto line_search = Strategy::line_search;

constexpr Case cases[]{
    // Both strategies with every forcing term
    {"bratu_full_newton_choice_1", "bratu", KIN_SUCCESS, {.krylov_dimension = 20}},
    {"bratu_full_newton_choice_2", "bratu", KIN_SUCCESS,
     {.forcing = Forcing::choice_2, .krylov_dimension = 20}},
    {"bratu_full_newton_constant", "bratu", KIN_SUCCESS,
     {.forcing = Forcing::constant, .krylov_dimension = 20}},
    {"rosenbrock_full_newton_choice_1", "rosenbrock", KIN_SUCCESS, {}},
    {"rosenbrock_line_search_choice_1", "rosenbrock", KIN_SUCCESS, {.strategy = line_search}},
    {"rosenbrock_line_search_choice_2", "rosenbrock", KIN_SUCCESS,
     {.strategy = line_search, .forcing = Forcing::choice_2}},
    {"rosenbrock_line_search_constant", "rosenbrock", KIN_SUCCESS,
     {.strategy = line_search, .forcing = Forcing::constant}},
    // Other values for the parameters of the forcing terms
    {"bratu_choice_2_parameters", "bratu", KIN_SUCCESS,
     {.forcing = Forcing::choice_2, .forcing_gamma = 0.5, .forcing_alpha = 1.5,
      .krylov_dimension = 20}},
    // GMRES stops before it reaches its tolerance, then with a restart
    {"bratu_short_linear_solves", "bratu", KIN_SUCCESS, {.krylov_dimension = 8}},
    {"bratu_restarted_gmres", "bratu", KIN_SUCCESS, {.krylov_dimension = 8, .max_restarts = 5}},
    // Unknowns with very different units
    {"robertson_full_newton", "robertson", KIN_SUCCESS, {}},
    {"robertson_line_search", "robertson", KIN_SUCCESS, {.strategy = line_search}},
    // A step that is too short, so that the line search lengthens it
    {"short_step", "short_step", KIN_SUCCESS, {.strategy = line_search, .krylov_dimension = 1}},
    // Trial states at which F is not defined
    {"logarithm_full_newton", "logarithm", KIN_SUCCESS, {}},
    {"logarithm_line_search", "logarithm", KIN_SUCCESS, {.strategy = line_search}},
    // When the preconditioner is set up: after a number of iterations, after a large step, and
    // after a failure with an old one
    {"bratu_preconditioned", "bratu", KIN_SUCCESS,
     {.forcing = Forcing::constant, .forcing_constant = 0.5, .precondition = true,
      .krylov_dimension = 20}},
    {"logarithm_preconditioned", "logarithm", KIN_SUCCESS, {.precondition = true}},
    {"freudenstein_roth_preconditioned", "freudenstein_roth", KIN_LINESEARCH_NONCONV,
     {.strategy = line_search, .precondition = true}},
    // Two more such failures, after which the new preconditioner gives a good step
    {"freudenstein_roth_retry", "freudenstein_roth", KIN_LINESEARCH_NONCONV,
     {.strategy = line_search, .forcing = Forcing::constant, .precondition = true,
      .krylov_dimension = 1}},
    // The longest step
    {"bratu_limited_step", "bratu_large_scale", KIN_SUCCESS,
     {.max_step_length = 3.0, .krylov_dimension = 20}},
    // Failures
    {"freudenstein_roth_line_search", "freudenstein_roth", KIN_LINESEARCH_NONCONV,
     {.strategy = line_search}},
    {"bratu_too_few_iterations", "bratu", KIN_MAXITER_REACHED,
     {.max_iterations = 2, .krylov_dimension = 20}},
    {"bratu_five_longest_steps", "bratu_large_scale", KIN_MXNEWT_5X_EXCEEDED,
     {.max_step_length = 1.0, .krylov_dimension = 20}},
    {"logarithm_far_full_newton", "logarithm_far", KIN_REPTD_SYSFUNC_ERR, {}},
    {"logarithm_far_line_search", "logarithm_far", KIN_REPTD_SYSFUNC_ERR,
     {.strategy = line_search}},
};

// For the functions of SUNDIALS that return 0 on success
void check(int code, std::source_location where = std::source_location::current()) {
    if (code != 0) {
        throw std::runtime_error("line " + std::to_string(where.line()) + ": SUNDIALS returned " +
                                 std::to_string(code));
    }
}

template <class T>
T* check_pointer(T* pointer) {
    if (pointer == nullptr) { throw std::runtime_error("SUNDIALS returned a null pointer"); }
    return pointer;
}

Values values(N_Vector vector) {
    return {N_VGetArrayPointer(vector), static_cast<std::size_t>(N_VGetLength(vector))};
}

double largest_scaled(ConstValues v, const std::vector<double>& scale) {
    double result = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        result = std::max(result, std::abs(v[i] * scale[i]));
    }
    return result;
}

using Vector = std::unique_ptr<_generic_N_Vector, decltype(&N_VDestroy)>;

// One run of KINSOL, with the state that the functions called by KINSOL need
class Solve {
public:
    Solve(const Case& what, bool set_all)
        : what_{what}, problem_{make_problem(what.problem)},
          u_{make_vector(problem_->start().initial_guess)},
          unknown_scale_{make_vector(problem_->start().unknown_scale)},
          residual_scale_{make_vector(problem_->start().residual_scale)},
          diagonal_(problem_->size()), u_before_(problem_->size()) {
        const Settings& settings = what.settings;
        check(KINInit(kinsol_.get(), residual, u_.get()));
        check(KINSetUserData(kinsol_.get(), this));
        apply(settings, set_all);

        linear_solver_.reset(check_pointer(
            SUNLinSol_SPGMR(u_.get(), settings.precondition ? SUN_PREC_RIGHT : SUN_PREC_NONE,
                            settings.krylov_dimension, context_.get())));
        check(SUNLinSol_SPGMRSetMaxRestarts(linear_solver_.get(), settings.max_restarts));
        check(SUNLinSol_SPGMRSetGSType(linear_solver_.get(), SUN_MODIFIED_GS));
        linear_solver_->ops->solve = solve_linear_system;
        check(KINSetLinearSolver(kinsol_.get(), linear_solver_.get(), nullptr));
        check(KINSetJacTimesVecFn(kinsol_.get(), jvp));
        if (settings.precondition) {
            check(KINSetPreconditioner(kinsol_.get(), setup_preconditioner, precondition));
        }
    }

    // The span in the result points into this object.
    Run run() {
        active = this;
        const int strategy = what_.settings.strategy == line_search ? KIN_LINESEARCH : KIN_NONE;
        const int code = KINSol(kinsol_.get(), u_.get(), strategy, unknown_scale_.get(),
                                residual_scale_.get());
        finish_iteration();
        if (failure_) { std::rethrow_exception(failure_); }
        const std::unique_ptr<char, decltype(&std::free)> code_name{
            KINGetReturnFlagName(code), std::free};
        return_name_ = code_name.get();
        if (code != what_.expected) {
            throw std::runtime_error(std::string{what_.name} + ": unexpected " + return_name_);
        }
        double norm = 0.0;
        check(KINGetFuncNorm(kinsol_.get(), &norm));
        return {.name = what_.name,
                .problem = what_.problem,
                .settings = what_.settings,
                .return_name = return_name_,
                .iterations = iterations_,
                .final_residual_norm = norm,
                .final_residual_max = last_residual_max_,
                .return_code = code,
                .residual_evaluations = count(KINGetNumFuncEvals),
                .jvp_evaluations = count(KINGetNumJtimesEvals),
                .linear_iterations = count(KINGetNumLinIters),
                .preconditioner_setups = count(KINGetNumPrecEvals),
                .preconditioner_solves = count(KINGetNumPrecSolves),
                .line_search_steps = count(KINGetNumBacktrackOps),
                .beta_failures = count(KINGetNumBetaCondFails)};
    }

private:
    // Without `all`, leaves what equals the default in Settings to KINSOL.
    void apply(const Settings& settings, bool all) {
        void* const kinsol = kinsol_.get();
        const auto wanted = [&](auto Settings::* member) {
            return all || settings.*member != Settings{}.*member;
        };
        const auto set = [&](auto Settings::* member, auto setter) {
            if (wanted(member)) { check(setter(kinsol, settings.*member)); }
        };
        if (wanted(&Settings::forcing)) {
            check(KINSetEtaForm(kinsol, settings.forcing == Forcing::choice_1   ? KIN_ETACHOICE1
                                        : settings.forcing == Forcing::choice_2 ? KIN_ETACHOICE2
                                                                                : KIN_ETACONSTANT));
        }
        if (wanted(&Settings::forcing_gamma) || wanted(&Settings::forcing_alpha)) {
            check(KINSetEtaParams(kinsol, settings.forcing_gamma, settings.forcing_alpha));
        }
        if (wanted(&Settings::minimum_linear_tolerance)) {
            check(KINSetNoMinEps(kinsol, settings.minimum_linear_tolerance ? SUNFALSE : SUNTRUE));
        }
        set(&Settings::forcing_constant, KINSetEtaConstValue);
        set(&Settings::residual_tolerance, KINSetFuncNormTol);
        set(&Settings::step_tolerance, KINSetScaledStepTol);
        set(&Settings::max_step_length, KINSetMaxNewtonStep);
        set(&Settings::max_iterations, KINSetNumMaxIters);
        set(&Settings::max_iterations_between_setups, KINSetMaxSetupCalls);
        set(&Settings::max_beta_failures, KINSetMaxBetaFails);
    }

    Vector make_vector(const std::vector<double>& from) {
        Vector vector{check_pointer(N_VNew_Serial(std::ssize(from), context_.get())), N_VDestroy};
        std::ranges::copy(from, values(vector.get()).begin());
        return vector;
    }

    int count(int (*get)(void*, long*)) const {
        long result = 0;
        check(get(kinsol_.get(), &result));
        return static_cast<int>(result);
    }

    // Called by KINSOL, with this object as the last argument
    static int residual(N_Vector u, N_Vector out, void* self) {
        auto& solve = *static_cast<Solve*>(self);
        if (!solve.problem_->residual(values(u), values(out))) { return 1; } // recoverable
        solve.last_residual_max_ =
            largest_scaled(values(out), solve.problem_->start().residual_scale);
        return 0;
    }
    static int jvp(N_Vector v, N_Vector out, N_Vector u, sunbooleantype* /*new_u*/, void* self) {
        static_cast<Solve*>(self)->problem_->jvp(values(u), values(v), values(out));
        return 0;
    }
    static int setup_preconditioner(N_Vector u, N_Vector, N_Vector, N_Vector, void* self) {
        auto& solve = *static_cast<Solve*>(self);
        solve.problem_->jacobian_diagonal(values(u), solve.diagonal_);
        return 0;
    }
    static int precondition(N_Vector, N_Vector, N_Vector, N_Vector, N_Vector v, void* self) {
        const auto& diagonal = static_cast<Solve*>(self)->diagonal_;
        for (std::size_t i = 0; i < diagonal.size(); ++i) { values(v)[i] /= diagonal[i]; }
        return 0;
    }

    // Replaces SUNLinSolSolve_SPGMR, which has no argument for an object of our own.
    static int solve_linear_system(SUNLinearSolver solver, SUNMatrix matrix, N_Vector x, N_Vector b,
                                   double tolerance) {
        try {
            active->start_iteration(b, tolerance);
            const int code = SUNLinSolSolve_SPGMR(solver, matrix, x, b, tolerance);
            Iteration& now = active->iterations_.back();
            now.linear_residual = SUNLinSolResNorm(solver) / now.residual_norm;
            now.linear_iterations = SUNLinSolNumIters(solver);
            now.linear_converged = code == SUN_SUCCESS;
            return code;
        } catch (...) { // must not pass through KINSOL, which is written in C
            active->failure_ = std::current_exception();
            return SUN_ERR_ARG_CORRUPT;
        }
    }

    void start_iteration(N_Vector b, double tolerance) {
        finish_iteration();
        std::ranges::copy(values(u_.get()), u_before_.begin());
        const int setups = count(KINGetNumPrecEvals);
        Iteration now{};
        now.number = count(KINGetNumNonlinSolvIters);
        now.residual_norm = N_VWL2Norm(b, residual_scale_.get());
        now.residual_max = largest_scaled(values(b), problem_->start().residual_scale);
        now.linear_tolerance = tolerance / now.residual_norm;
        now.setup = setups > setups_before_;
        iterations_.push_back(now);
        setups_before_ = setups;
        residuals_before_ = count(KINGetNumFuncEvals);
        jvps_before_ = count(KINGetNumJtimesEvals);
    }

    // Fills in what is only known after the step
    void finish_iteration() {
        if (iterations_.empty()) { return; }
        Iteration& last = iterations_.back();
        check(KINGetStepLength(kinsol_.get(), &last.step_length));
        // KINSOL updates the vector that it was given for u in every iteration.
        double squares = 0.0;
        for (std::size_t i = 0; i < u_before_.size(); ++i) {
            const double change = values(u_.get())[i] - u_before_[i];
            squares += std::pow(change * problem_->start().unknown_scale[i], 2);
        }
        last.step_factor = std::sqrt(squares) / last.step_length;
        last.residual_evaluations = count(KINGetNumFuncEvals) - residuals_before_;
        last.jvp_evaluations = count(KINGetNumJtimesEvals) - jvps_before_;
    }

    struct FreeContext {
        void operator()(SUNContext context) const { SUNContext_Free(&context); }
    };
    struct FreeKinsol {
        void operator()(void* kinsol) const { KINFree(&kinsol); }
    };
    struct FreeLinearSolver {
        void operator()(SUNLinearSolver solver) const { SUNLinSolFree(solver); }
    };
    static SUNContext make_context() {
        SUNContext context = nullptr;
        check(SUNContext_Create(SUN_COMM_NULL, &context));
        // KINSOL reports every failure on stderr, also the expected ones.
        check(SUNContext_ClearErrHandlers(context));
        return context;
    }

    static inline Solve* active = nullptr; // the one that runs

    Case what_;
    std::unique_ptr<Problem> problem_;
    std::unique_ptr<SUNContext_, FreeContext> context_{make_context()};
    std::unique_ptr<void, FreeKinsol> kinsol_{check_pointer(KINCreate(context_.get()))};
    Vector u_;
    Vector unknown_scale_;
    Vector residual_scale_;
    std::unique_ptr<_generic_SUNLinearSolver, FreeLinearSolver> linear_solver_;
    std::vector<double> diagonal_;
    std::vector<double> u_before_;
    std::vector<Iteration> iterations_;
    std::string return_name_;
    std::exception_ptr failure_;
    double last_residual_max_ = 0.0;
    int setups_before_ = 0;
    int residuals_before_ = 0;
    int jvps_before_ = 0;
};

std::string_view to_string(Forcing forcing) {
    switch (forcing) {
    case Forcing::choice_1: return "Forcing::choice_1";
    case Forcing::choice_2: return "Forcing::choice_2";
    case Forcing::constant: return "Forcing::constant";
    }
    throw std::invalid_argument("unknown forcing term");
}

void print_iterations(const Run& run) {
    std::println("inline constexpr Iteration {}_iterations[]{{", run.name);
    for (const Iteration& i : run.iterations) {
        std::println("    {{.number = {}, .residual_norm = {:.10g}, .residual_max = {:.10g},\n"
                     "     .linear_tolerance = {:.10g}, .linear_residual = {:.10g},\n"
                     "     .linear_iterations = {}, .linear_converged = {}, .setup = {},\n"
                     "     .step_length = {:.10g}, .step_factor = {:.6g},\n"
                     "     .residual_evaluations = {}, .jvp_evaluations = {}}},",
                     i.number, i.residual_norm, i.residual_max, i.linear_tolerance,
                     i.linear_residual, i.linear_iterations, i.linear_converged, i.setup,
                     i.step_length, i.step_factor, i.residual_evaluations, i.jvp_evaluations);
    }
    std::println("}};\n");
}

void print_run(const Run& run) {
    const Settings& s = run.settings;
    std::println("    {{.name = \"{}\",\n     .problem = \"{}\",", run.name, run.problem);
    std::println("     .settings = {{.strategy = {},\n                  .forcing = {},",
                 s.strategy == line_search ? "Strategy::line_search" : "Strategy::full_newton",
                 to_string(s.forcing));
    const auto setting = [](std::string_view name, auto value, std::string_view end = ",") {
        std::println("                  .{} = {}{}", name, value, end);
    };
    setting("forcing_constant", s.forcing_constant);
    setting("forcing_gamma", s.forcing_gamma);
    setting("forcing_alpha", s.forcing_alpha);
    setting("residual_tolerance", s.residual_tolerance);
    setting("step_tolerance", s.step_tolerance);
    setting("max_step_length", s.max_step_length);
    setting("max_iterations", s.max_iterations);
    setting("max_iterations_between_setups", s.max_iterations_between_setups);
    setting("max_beta_failures", s.max_beta_failures);
    setting("minimum_linear_tolerance", s.minimum_linear_tolerance);
    setting("precondition", s.precondition);
    setting("krylov_dimension", s.krylov_dimension);
    setting("max_restarts", s.max_restarts, "},");
    std::println("     .return_name = \"{}\",\n     .iterations = {}_iterations,\n"
                 "     .final_residual_norm = {:.10g},\n     .final_residual_max = {:.10g},\n"
                 "     .return_code = {},\n     .residual_evaluations = {},\n"
                 "     .jvp_evaluations = {},\n     .linear_iterations = {},\n"
                 "     .preconditioner_setups = {},\n     .preconditioner_solves = {},\n"
                 "     .line_search_steps = {},\n     .beta_failures = {}}},",
                 run.return_name, run.name, run.final_residual_norm, run.final_residual_max,
                 run.return_code, run.residual_evaluations, run.jvp_evaluations,
                 run.linear_iterations, run.preconditioner_setups, run.preconditioner_solves,
                 run.line_search_steps, run.beta_failures);
}

void print_header(const std::vector<Run>& runs) {
    std::array<char, 32> version{};
    check(SUNDIALSGetVersion(version.data(), static_cast<int>(version.size())));
    std::println("// Written by tools/kinsol/generate.cmake. Do not edit.\n#pragma once\n\n"
                 "#include \"reference.hpp\"\n\n#include <string_view>\n\n"
                 "namespace kinsol {{\n\n"
                 "/// The release of SUNDIALS whose KINSOL produced these results\n"
                 "inline constexpr std::string_view sundials_version = \"{}\";\n",
                 version.data());
    for (const Run& run : runs) { print_iterations(run); }
    std::println("inline constexpr Run runs[]{{");
    for (const Run& run : runs) { print_run(run); }
    std::println("}};\n\n}} // namespace kinsol");
}

} // namespace

int main() {
    try {
        std::vector<std::unique_ptr<Solve>> solves; // they own what the runs point to
        std::vector<Run> runs;
        for (const Case& what : cases) {
            solves.push_back(std::make_unique<Solve>(what, true));
            runs.push_back(solves.back()->run());
            // Finds a default in Settings that is not KINSOL's, if it changes this run. No run
            // depends on those of max_iterations and max_beta_failures.
            Solve with_defaults{what, false};
            if (!std::ranges::equal(runs.back().iterations, with_defaults.run().iterations)) {
                throw std::runtime_error(std::string{what.name} + ": a default is not KINSOL's");
            }
        }
        print_header(runs);
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
}
