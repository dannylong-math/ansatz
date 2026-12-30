// Nonlinear systems F(u) = 0 on which the Newton solver is compared with KINSOL.
//
// The generator of the reference data (tools/kinsol) and the tests both use the definitions
// below, so the two solvers get exactly the same equations. They depend on nothing else.
#pragma once

#include <cmath>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kinsol {

using Values = std::span<double>;
using ConstValues = std::span<const double>;

/// Where a solve starts, and the weights that make the entries of u and F(u) comparable.
struct StartAndScales {
    std::vector<double> initial_guess;
    std::vector<double> unknown_scale;  ///< multiplies u, about 1 / its typical size
    std::vector<double> residual_scale; ///< multiplies F(u)
};

/// A system F(u) = 0 with its exact Jacobian J(u).
class Problem {
public:
    explicit Problem(StartAndScales start) : start_{std::move(start)} {}
    Problem(const Problem&) = delete;
    Problem& operator=(const Problem&) = delete;
    virtual ~Problem() = default;

    /// Computes out = F(u). Returns false if F is not defined at u, which is a recoverable
    /// failure: a shorter step may work. `out` is then unspecified.
    [[nodiscard]] virtual bool residual(ConstValues u, Values out) const = 0;
    /// Computes out = J(u) v
    virtual void jvp(ConstValues u, ConstValues v, Values out) const = 0;
    /// Computes the diagonal of J(u). Dividing by it is the preconditioner of every problem.
    virtual void jacobian_diagonal(ConstValues u, Values out) const = 0;

    [[nodiscard]] std::size_t size() const { return start_.initial_guess.size(); }
    [[nodiscard]] const StartAndScales& start() const { return start_; }

private:
    StartAndScales start_;
};

/// Rosenbrock's function as a system: F = (10 (y - x^2), 1 - x), with the root (1, 1).
///
/// The full Newton step from the usual start (-1.2, 1) increases |F| a lot, so a line search
/// has to follow the curved valley y = x^2 instead.
class Rosenbrock final : public Problem {
public:
    Rosenbrock() : Problem{{{-1.2, 1.0}, {1.0, 1.0}, {1.0, 1.0}}} {}

    [[nodiscard]] bool residual(ConstValues u, Values out) const override {
        out[0] = 10.0 * (u[1] - u[0] * u[0]);
        out[1] = 1.0 - u[0];
        return true;
    }
    void jvp(ConstValues u, ConstValues v, Values out) const override {
        out[0] = 10.0 * (v[1] - 2.0 * u[0] * v[0]);
        out[1] = -v[0];
    }
    /// The second entry of the diagonal is 0, so this problem has no preconditioner.
    void jacobian_diagonal(ConstValues u, Values out) const override {
        out[0] = -20.0 * u[0];
        out[1] = 0.0;
    }
};

/// Function of Freudenstein and Roth, with the root (5, 4):
/// F = (x - 13 + ((5 - y) y - 2) y, x - 29 + ((y + 1) y - 14) y).
///
/// |F| also has a local minimum of about 7 near (11.41, -0.897), where J is singular. A line
/// search from the usual start (0.5, -2) gets stuck there.
class FreudensteinRoth final : public Problem {
public:
    FreudensteinRoth() : Problem{{{0.5, -2.0}, {1.0, 1.0}, {1.0, 1.0}}} {}

    [[nodiscard]] bool residual(ConstValues u, Values out) const override {
        out[0] = u[0] - 13.0 + ((5.0 - u[1]) * u[1] - 2.0) * u[1];
        out[1] = u[0] - 29.0 + ((u[1] + 1.0) * u[1] - 14.0) * u[1];
        return true;
    }
    void jvp(ConstValues u, ConstValues v, Values out) const override {
        out[0] = v[0] + ((10.0 - 3.0 * u[1]) * u[1] - 2.0) * v[1];
        out[1] = v[0] + ((3.0 * u[1] + 2.0) * u[1] - 14.0) * v[1];
    }
    void jacobian_diagonal(ConstValues u, Values out) const override {
        out[0] = 1.0;
        out[1] = (3.0 * u[1] + 2.0) * u[1] - 14.0;
    }
};

/// One backward Euler step, of size 0.1, for Robertson's chemical kinetics:
/// F1 = y1 - 1 + dt (0.04 y1 - 1e4 y2 y3)
/// F2 = y2 - dt (0.04 y1 - 1e4 y2 y3 - 3e7 y2^2)
/// F3 = y1 + y2 + y3 - 1
///
/// The concentration y2 stays near 4e-5 while the others are up to 1, which the scales undo.
class Robertson final : public Problem {
public:
    Robertson() : Problem{{{1.0, 0.0, 0.0}, {1.0, 1e5, 1.0}, {1.0, 1e5, 1.0}}} {}

    [[nodiscard]] bool residual(ConstValues u, Values out) const override {
        const double forward = 0.04 * u[0] - 1e4 * u[1] * u[2];
        out[0] = u[0] - 1.0 + step * forward;
        out[1] = u[1] - step * (forward - 3e7 * u[1] * u[1]);
        out[2] = u[0] + u[1] + u[2] - 1.0;
        return true;
    }
    void jvp(ConstValues u, ConstValues v, Values out) const override {
        const double forward = 0.04 * v[0] - 1e4 * (v[1] * u[2] + u[1] * v[2]);
        out[0] = v[0] + step * forward;
        out[1] = v[1] - step * (forward - 6e7 * u[1] * v[1]);
        out[2] = v[0] + v[1] + v[2];
    }
    void jacobian_diagonal(ConstValues u, Values out) const override {
        out[0] = 1.0 + step * 0.04;
        out[1] = 1.0 + step * (1e4 * u[2] + 6e7 * u[1]);
        out[2] = 1.0;
    }

private:
    static constexpr double step = 0.1;
};

/// Bratu's problem u'' + 3 e^u = 0 on (0, 1) with u = 0 at both ends, on 20 inner points of an
/// even grid with central differences: F_i = (u_{i-1} - 2 u_i + u_{i+1}) / h^2 + 3 e^{u_i}.
///
/// The initial guess x (1 - x^2) is not symmetric, so that GMRES needs all 20 dimensions.
class Bratu final : public Problem {
public:
    explicit Bratu(double unknown_scale)
        : Problem{{initial_guess(), std::vector<double>(points, unknown_scale),
                   std::vector<double>(points, 1.0)}} {}

    [[nodiscard]] bool residual(ConstValues u, Values out) const override {
        for (std::size_t i = 0; i < points; ++i) {
            out[i] = second_difference(u, i) + strength * std::exp(u[i]);
        }
        return true;
    }
    void jvp(ConstValues u, ConstValues v, Values out) const override {
        for (std::size_t i = 0; i < points; ++i) {
            out[i] = second_difference(v, i) + strength * std::exp(u[i]) * v[i];
        }
    }
    void jacobian_diagonal(ConstValues u, Values out) const override {
        for (std::size_t i = 0; i < points; ++i) {
            out[i] = -2.0 * inverse_h_squared + strength * std::exp(u[i]);
        }
    }

private:
    static constexpr std::size_t points = 20;
    static constexpr double inverse_h_squared = 21.0 * 21.0;
    static constexpr double strength = 3.0;

    static std::vector<double> initial_guess() {
        std::vector<double> u(points);
        for (std::size_t i = 0; i < points; ++i) {
            const double x = static_cast<double>(i + 1) / static_cast<double>(points + 1);
            u[i] = x * (1.0 - x * x);
        }
        return u;
    }
    static double second_difference(ConstValues u, std::size_t i) {
        const double left = i == 0 ? 0.0 : u[i - 1];
        const double right = i + 1 == points ? 0.0 : u[i + 1];
        return (left - 2.0 * u[i] + right) * inverse_h_squared;
    }
};

/// F_i = ln(u_i) - i for i = 0, 1, 2, with the root u_i = e^i. Not defined unless all u_i > 0.
///
/// Newton steps from a start far above the root lead to negative values, and must be shortened.
class Logarithm final : public Problem {
public:
    Logarithm(double initial_guess, double unknown_scale)
        : Problem{{std::vector<double>(3, initial_guess), std::vector<double>(3, unknown_scale),
                   std::vector<double>(3, 1.0)}} {}

    [[nodiscard]] bool residual(ConstValues u, Values out) const override {
        for (std::size_t i = 0; i < u.size(); ++i) {
            if (!(u[i] > 0.0)) { return false; }
            out[i] = std::log(u[i]) - static_cast<double>(i);
        }
        return true;
    }
    void jvp(ConstValues u, ConstValues v, Values out) const override {
        for (std::size_t i = 0; i < u.size(); ++i) { out[i] = v[i] / u[i]; }
    }
    void jacobian_diagonal(ConstValues u, Values out) const override {
        for (std::size_t i = 0; i < u.size(); ++i) { out[i] = 1.0 / u[i]; }
    }
};

/// F = (x, 1/2 - y - 9 y^2), with roots at x = 0 and 18 y = -1 - sqrt(19) or -1 + sqrt(19).
///
/// After a single iteration of GMRES, the first step from (1, 0) is much shorter than the best
/// one in its direction. The line search then has to lengthen it.
class ShortStep final : public Problem {
public:
    ShortStep() : Problem{{{1.0, 0.0}, {1.0, 1.0}, {1.0, 1.0}}} {}

    [[nodiscard]] bool residual(ConstValues u, Values out) const override {
        out[0] = u[0];
        out[1] = 0.5 - (1.0 + 9.0 * u[1]) * u[1];
        return true;
    }
    void jvp(ConstValues u, ConstValues v, Values out) const override {
        out[0] = v[0];
        out[1] = -(1.0 + 18.0 * u[1]) * v[1];
    }
    void jacobian_diagonal(ConstValues u, Values out) const override {
        out[0] = 1.0;
        out[1] = -(1.0 + 18.0 * u[1]);
    }
};

/// Returns the problem that the reference data calls `name`.
[[nodiscard]] inline std::unique_ptr<Problem> make_problem(std::string_view name) {
    if (name == "rosenbrock") { return std::make_unique<Rosenbrock>(); }
    if (name == "freudenstein_roth") { return std::make_unique<FreudensteinRoth>(); }
    if (name == "robertson") { return std::make_unique<Robertson>(); }
    if (name == "bratu") { return std::make_unique<Bratu>(1.0); }
    if (name == "bratu_large_scale") { return std::make_unique<Bratu>(10.0); }
    if (name == "logarithm") { return std::make_unique<Logarithm>(13.0, 10.0); }
    if (name == "short_step") { return std::make_unique<ShortStep>(); }
    if (name == "logarithm_far") { return std::make_unique<Logarithm>(1e8, 1.0); }
    throw std::invalid_argument("unknown problem: " + std::string{name});
}

} // namespace kinsol
