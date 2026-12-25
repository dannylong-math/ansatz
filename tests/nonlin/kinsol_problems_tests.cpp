#include <boost/ut.hpp>

#include "kinsol/problems.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string_view>
#include <vector>

namespace {
using namespace boost::ut;
using kinsol::make_problem;

constexpr std::array<std::string_view, 8> problem_names{
    "rosenbrock",        "freudenstein_roth", "robertson",    "bratu",
    "bratu_large_scale", "logarithm",         "logarithm_far",     "short_step"};

// A state at which no term of any problem vanishes, near the size of the unknowns.
std::vector<double> typical_state(const kinsol::Problem& problem) {
    std::vector<double> u(problem.size());
    for (std::size_t i = 0; i < u.size(); ++i) {
        u[i] = (1.0 + 0.1 * static_cast<double>(i)) / problem.start().unknown_scale[i];
    }
    return u;
}

double largest(const std::vector<double>& values) {
    double result = 0.0;
    for (const double value : values) { result = std::max(result, std::abs(value)); }
    return result;
}

void expect_root(std::string_view name, const std::vector<double>& root) {
    constexpr double tolerance = 1e-14;
    const auto problem = make_problem(name);
    std::vector<double> residual(problem->size());
    expect(problem->residual(root, residual)) << name;
    expect(that % largest(residual) < tolerance) << name;
}

// The solution of the differential equation at evenly spaced inner points of (0, 1):
// u(x) = -2 ln(cosh((x - 1/2) a / 2) / cosh(a / 4)) with a = sqrt(6) cosh(a / 4).
std::vector<double> exact_bratu_solution(std::size_t points) {
    double a = 1.0;
    for (int i = 0; i < 200; ++i) { a = std::sqrt(6.0) * std::cosh(a / 4.0); }
    std::vector<double> u(points);
    for (std::size_t i = 0; i < points; ++i) {
        const double x = static_cast<double>(i + 1) / static_cast<double>(points + 1);
        u[i] = -2.0 * std::log(std::cosh((x - 0.5) * a / 2.0) / std::cosh(a / 4.0));
    }
    return u;
}

const suite<"kinsol_problems"> kinsol_problems_suite = [] {
    tag("fn:kinsol::Problem::residual") / "vanishes at the known roots"_test = [] {
        expect_root("rosenbrock", {1.0, 1.0});
        expect_root("freudenstein_roth", {5.0, 4.0});
        expect_root("logarithm", {1.0, std::numbers::e, std::numbers::e * std::numbers::e});
        expect_root("short_step", {0.0, -(1.0 + std::sqrt(19.0)) / 18.0});
    };

    tag("fn:kinsol::Problem::residual") /
        "of the Bratu problem is small at the solution of the differential equation"_test = [] {
        constexpr double discretization_error = 0.1; // the two terms of F are up to 10 here
        const auto problem = make_problem("bratu");
        const auto u = exact_bratu_solution(problem->size());
        std::vector<double> residual(u.size());
        expect(problem->residual(u, residual));
        expect(that % largest(residual) < discretization_error);
    };

    // At the start only the first reaction runs, at the rate 0.04, for a step of 0.1.
    tag("fn:kinsol::Problem::residual") /
        "of the Robertson problem starts with the first reaction"_test = [] {
        const auto problem = make_problem("robertson");
        std::vector<double> residual(3);
        expect(problem->residual(problem->start().initial_guess, residual));
        constexpr double tolerance = 1e-16;
        expect(approx(residual[0], 0.004, tolerance));
        expect(approx(residual[1], -0.004, tolerance));
        expect(that % residual[2] == 0.0);
    };

    tag("fn:kinsol::Problem::residual") /
        "of the logarithm fails without positive unknowns"_test = [] {
        const auto problem = make_problem("logarithm");
        std::vector<double> residual(3);
        expect(not problem->residual(std::vector{1.0, 1.0, 0.0}, residual));
        expect(not problem->residual(std::vector{1.0, -1.0, 1.0}, residual));
    };

    tag("fn:kinsol::Problem::jvp") / "is the derivative of the residual"_test =
        [](std::string_view name) {
        constexpr double relative_step = 1e-5;
        constexpr double tolerance = 1e-7;
        const auto problem = make_problem(name);
        const std::size_t size = problem->size();
        const auto u = typical_state(*problem);
        std::vector<double> after(size);
        std::vector<double> before(size);
        std::vector<double> jvp(size);
        for (std::size_t column = 0; column < size; ++column) {
            const double typical = 1.0 / problem->start().unknown_scale[column];
            std::vector<double> direction(size, 0.0);
            direction[column] = typical;
            auto shifted = u;
            shifted[column] = u[column] + relative_step * typical;
            expect(problem->residual(shifted, after));
            shifted[column] = u[column] - relative_step * typical;
            expect(problem->residual(shifted, before));
            problem->jvp(u, direction, jvp);
            for (std::size_t row = 0; row < size; ++row) {
                const double difference = (after[row] - before[row]) / (2.0 * relative_step);
                const double size_of_entry = std::max(1.0, std::abs(jvp[row]));
                expect(approx(jvp[row], difference, tolerance * size_of_entry))
                    << name << "row" << row << "column" << column;
            }
        }
    } | problem_names;

    tag("fn:kinsol::Problem::jacobian_diagonal") / "agrees with jvp"_test =
        [](std::string_view name) {
        const auto problem = make_problem(name);
        const auto u = typical_state(*problem);
        std::vector<double> diagonal(u.size());
        std::vector<double> column(u.size());
        problem->jacobian_diagonal(u, diagonal);
        for (std::size_t i = 0; i < u.size(); ++i) {
            constexpr double tolerance = 1e-12;
            std::vector<double> direction(u.size(), 0.0);
            direction[i] = 1.0;
            problem->jvp(u, direction, column);
            expect(approx(diagonal[i], column[i], tolerance)) << name << "row" << i;
        }
    } | problem_names;

    tag("fn:kinsol::make_problem") / "gives every unknown a scale"_test =
        [](std::string_view name) {
        const auto problem = make_problem(name);
        const auto& start = problem->start();
        expect(that % start.unknown_scale.size() == start.initial_guess.size());
        expect(that % start.residual_scale.size() == start.initial_guess.size());
        expect(std::ranges::all_of(start.unknown_scale, [](double scale) { return scale > 0.0; }));
        expect(std::ranges::all_of(start.residual_scale, [](double scale) { return scale > 0.0; }));
    } | problem_names;
};
} // namespace
