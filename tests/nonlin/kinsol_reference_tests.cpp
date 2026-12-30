#include <boost/ut.hpp>

#include "kinsol/problems.hpp"
#include "kinsol/reference_data.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <ranges>
#include <string_view>
#include <vector>

// Checks that the stored results of KINSOL fit the problems and are complete, so that they can
// be trusted without running KINSOL.
namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
using kinsol::Forcing;
using kinsol::Iteration;
using kinsol::Run;
using kinsol::runs;
using kinsol::Strategy;

const suite<"kinsol_reference"> kinsol_reference_suite = [] {
    tag("fn:kinsol::runs") / "start with the residual at the initial guess"_test = [] {
        constexpr double relative_tolerance = 1e-9; // ten digits are stored
        for (const Run& run : runs) {
            const auto problem = kinsol::make_problem(run.problem);
            const auto& start = problem->start();
            std::vector<double> residual(problem->size());
            expect(problem->residual(start.initial_guess, residual)) << run.name;
            double squares = 0.0;
            double largest = 0.0;
            for (std::size_t i = 0; i < residual.size(); ++i) {
                const double scaled = std::abs(residual[i] * start.residual_scale[i]);
                squares += scaled * scaled;
                largest = std::max(largest, scaled);
            }
            const Iteration& first = run.iterations.front();
            const double norm = std::sqrt(squares);
            expect(approx(first.residual_norm, norm, relative_tolerance * norm)) << run.name;
            expect(approx(first.residual_max, largest, relative_tolerance * largest)) << run.name;
        }
    };

    tag("fn:kinsol::runs") / "succeed exactly when the residual is below the tolerance"_test = [] {
        for (const Run& run : runs) {
            const double tolerance = run.settings.residual_tolerance;
            const bool succeeded = run.return_name == "KIN_SUCCESS"sv;
            expect(that % (run.return_code == 0) == succeeded) << run.name;
            expect(that % (run.final_residual_max <= tolerance) == succeeded) << run.name;
            for (const Iteration& iteration : run.iterations) {
                expect(that % iteration.residual_max > tolerance) << run.name << iteration.number;
            }
        }
    };

    tag("fn:kinsol::runs") / "have totals that match their iterations"_test = [] {
        for (const Run& run : runs) {
            int residuals = 1; // at the initial guess
            int jvps = 0;
            int linear_iterations = 0;
            int setups = 0;
            for (const Iteration& iteration : run.iterations) {
                residuals += iteration.residual_evaluations;
                jvps += iteration.jvp_evaluations;
                linear_iterations += iteration.linear_iterations;
                setups += iteration.setup ? 1 : 0;
            }
            expect(that % run.residual_evaluations == residuals) << run.name;
            expect(that % run.jvp_evaluations == jvps) << run.name;
            expect(that % run.linear_iterations == linear_iterations) << run.name;
            expect(that % run.preconditioner_setups == setups) << run.name;
        }
    };

    // By hand: GMRES gives the step (-0.6, -0.3), which the line search doubles. That is too
    // long, and the middle between the two lengths is accepted.
    tag("fn:kinsol::runs") / "have the step lengths worked out by hand"_test = [] {
        constexpr double tolerance = 1e-9;
        const auto* const run = std::ranges::find(runs, "short_step"sv, &Run::name);
        expect(run != std::ranges::end(runs)) << fatal;
        const Iteration& first = run->iterations.front();
        expect(approx(first.step_length, std::sqrt(0.45), tolerance));
        expect(approx(first.step_factor, 1.5, tolerance));
        expect(that % first.residual_evaluations == 3);
    };

    // The line search gets stuck, and then takes a step in the same iteration.
    tag("fn:kinsol::runs") / "have a retry with a new preconditioner that succeeds"_test = [] {
        const auto* const run = std::ranges::find(runs, "freudenstein_roth_retry"sv, &Run::name);
        expect(run != std::ranges::end(runs)) << fatal;
        std::vector<int> recovered;
        for (const auto& [stuck, retry] : std::views::pairwise(run->iterations)) {
            if (retry.number != stuck.number) { continue; }
            expect(not stuck.setup) << retry.number;
            expect(that % stuck.step_factor == 0.0) << retry.number;
            expect(retry.setup) << retry.number;
            if (retry.step_factor > 0.0) { recovered.push_back(retry.number); }
        }
        expect(that % recovered == std::vector{9, 12});
    };

    tag("fn:kinsol::runs") / "cover both strategies with every forcing term"_test = [] {
        for (const Strategy strategy : {Strategy::full_newton, Strategy::line_search}) {
            for (const Forcing forcing :
                 {Forcing::choice_1, Forcing::choice_2, Forcing::constant}) {
                expect(std::ranges::any_of(runs, [&](const Run& run) {
                    return run.settings.strategy == strategy && run.settings.forcing == forcing &&
                           run.return_code == 0;
                })) << static_cast<int>(strategy) << static_cast<int>(forcing);
            }
        }
    };
};
} // namespace
