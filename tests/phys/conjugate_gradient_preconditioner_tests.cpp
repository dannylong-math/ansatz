#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/conjugate_gradient_preconditioner.hpp>
#include <ansatz/phys/steps.hpp>

#include "implicit_simulation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <numbers>
#include <ranges>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
using namespace implicit_simulation;

using Line = Simulation<1, 1>;
using Preconditioner = phys::ConjugateGradientPreconditioner<Line::Diffusion>;
static_assert(ode::Preconditioner<Preconditioner, Line::Vector>);
static_assert(ode::HasStateUpdate<Preconditioner, Line::Vector>);
static_assert(ode::HasShiftUpdate<Preconditioner>);

// Applies a function to the values at the first node of each cell. With linear functions on a
// periodic line, these are all nodes.
template <class F>
struct AtFirstNode {
  F function;
  core::EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    out[0] = std::apply([&](const auto&... values) { return function(values[0]...); }, in);
    out[1] = 0.0;
    return core::EvaluationError::none;
  }
};
auto pass(auto function, auto reads, auto result) {
  return std::tuple(phys::cell_pass<core::Combine::add>(AtFirstNode{function}, reads, result));
}

// The equation (1 + u) u' + t u^2 / 2 = 0 at each node, without neighbors or a mass matrix. The
// time, the state and its time derivative are all in its Jacobian. The setup computes 1 + u.
struct Factor {};
struct Pointwise {
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 1;

  [[nodiscard]] static auto auxiliary_fields() {
    return std::tuple(phys::auxiliary_field(Factor()));
  }
  [[nodiscard]] static auto implicit_residual_steps(double t) {
    return pass([t](auto u, auto u_dot) { return (1.0 + u) * u_dot + 0.5 * t * u * u; },
                phys::reads(phys::field::state, phys::field::time_derivative),
                phys::field::output);
  }
  [[nodiscard]] static auto jvp_setup_steps() {
    return pass([](auto u) { return 1.0 + u; }, phys::reads(phys::field::state), Factor());
  }
  [[nodiscard]] static auto jvp_steps(double t) {
    return pass(
        [t](auto u, auto u_dot, auto factor, auto v, auto v_dot) {
          return factor * v_dot + (u_dot + t * u) * v;
        },
        phys::reads(phys::field::state, phys::field::time_derivative, Factor(),
                    phys::field::state_change, phys::field::time_derivative_change),
        phys::field::output);
  }
  [[nodiscard]] static auto mass_inverse_steps() {
    return pass([](auto r) { return r; }, phys::reads(phys::field::state), phys::field::output);
  }
};

const suite<"CG preconditioner"> preconditioner_suite = [] {
  // For linear functions on cells of length h, sin(w x) is an eigenvector of the diffusion matrix
  // with the eigenvalue 2 k (1 - cos(w h)) / h, and the mass matrix is h.
  tag("fn:ansatz::phys::ConjugateGradientPreconditioner") /
      tag("fn:ansatz::phys::AdvectionDiffusion::without_advection") /
      "solves with the mass matrix and the diffusion"_test = [] {
        constexpr double h = 1.0 / 16;
        constexpr double diffusivity = 0.3;
        constexpr double wave = 2 * std::numbers::pi * 3;
        Line line({.cells = {16}}, {.velocity = {5}, .diffusivity = diffusivity},
                  implicit_steps(0, 1, 1));
        Preconditioner preconditioner({.relative_tolerance = 1e-12}, line.diffusion, line.layout);
        line.registry.connect(preconditioner);
        auto z = line.layout.create_vector<double>(core::Lifetime::persistent);
        line.registry.allocate();
        line.set([](const auto& x) { return std::sin(wave * x[0]); });
        expect(static_cast<bool>(preconditioner.update_state(0.0, line.u, line.u)));
        for (const double shift : {2.0, 100.0}) {
          expect(static_cast<bool>(preconditioner.update_shift(shift)));
          expect(static_cast<bool>(preconditioner.apply(line.u, z)));
          const double eigenvalue = shift * h + 2 * diffusivity * (1 - std::cos(wave * h)) / h;
          constexpr double tolerance = 1e-10;
          for (std::size_t i = 0; i < z.owned_values().size(); ++i) {
            expect(approx(z.owned_values()[i], line.u.owned_values()[i] / eigenvalue, tolerance));
          }
        }
      };

  // Without diffusion, only the mass matrix is left. The first iteration divides by it, and so
  // solves the system.
  tag("fn:ansatz::phys::ConjugateGradientPreconditioner") /
      "starts from the inverse of the mass matrix"_test = [] {
    constexpr double h = 0.25;
    Simulation<1, 2> line({.cells = {4}}, {.velocity = {0}, .diffusivity = 0},
                          implicit_steps(0, 1, 1));
    phys::ConjugateGradientPreconditioner preconditioner(
        {.relative_tolerance = 1e-12, .max_iterations = 1}, line.diffusion, line.layout);
    line.registry.connect(preconditioner);
    auto z = line.layout.create_vector<double>(core::Lifetime::persistent);
    line.registry.allocate();
    std::ranges::fill(line.u.values(), 1.0);
    expect(static_cast<bool>(preconditioner.update_state(0.0, line.u, line.u)));
    expect(static_cast<bool>(preconditioner.update_shift(2.0)));
    expect(static_cast<bool>(preconditioner.apply(line.u, z)));
    std::vector<double> got(z.owned_values().begin(), z.owned_values().end());
    std::ranges::sort(got);
    constexpr double tolerance = 1e-12;
    expect(approx(got.front(), 1 / (2 * h * 4 / 6), tolerance)) << "in the middle of a cell";
    expect(approx(got.back(), 1 / (2 * h * 2 / 6), tolerance)) << "between two cells";
  };

  tag("fn:ansatz::phys::ConjugateGradientPreconditioner::update_state") /
      "takes the Jacobian at the time, the state and its time derivative"_test = [] {
        Line line({.cells = {5}}, {.velocity = {0}, .diffusivity = 0}, implicit_steps(0, 1, 1));
        phys::CellResidual residual(Pointwise(), line.space, line.layout);
        phys::ConjugateGradientPreconditioner preconditioner({.relative_tolerance = 1e-13},
                                                             residual, line.layout);
        line.registry.connect(residual);
        line.registry.connect(preconditioner);
        auto u_dot = line.layout.create_vector<double>(core::Lifetime::persistent);
        auto ones = line.layout.create_vector<double>(core::Lifetime::persistent);
        auto z = line.layout.create_vector<double>(core::Lifetime::persistent);
        line.registry.allocate();
        std::ranges::copy(std::array{1.0, 2.0, 3.0, 4.0, 5.0}, line.u.values().begin());
        std::ranges::copy(std::array{2.0, 1.0, 7.0, 0.0, 3.0}, u_dot.values().begin());
        std::ranges::fill(ones.values(), 1.0);
        constexpr double t = 3;
        constexpr double shift = 10;
        expect(static_cast<bool>(preconditioner.update_state(t, line.u, u_dot)));
        expect(static_cast<bool>(preconditioner.update_shift(shift)));
        expect(static_cast<bool>(preconditioner.apply(ones, z)));
        constexpr double tolerance = 1e-12;
        for (const std::size_t i : std::views::iota(0UZ, z.owned_values().size())) {
          const double u = line.u.values()[i];
          const double want = 1 / ((1 + u) * shift + u_dot.values()[i] + t * u);
          expect(approx(z.values()[i], want, tolerance)) << "node" << i;
        }
      };

  tag("fn:ansatz::phys::ConjugateGradientPreconditioner::update_state") /
      "stops if it was not connected to the registry"_test = [] {
        Line line({.cells = {5}}, {.velocity = {0}, .diffusivity = 1}, implicit_steps(0, 1, 1));
        Preconditioner preconditioner({}, line.diffusion, line.layout);
        line.registry.allocate();
        std::ranges::fill(line.u.values(), 1.0);
        expect(throws<core::FatalError>(
            [&] { static_cast<void>(preconditioner.update_state(0.0, line.u, line.u)); }));
      };

  // One step is 640,000 times the square of the size of a cell over the diffusivity. The residual
  // of CG grows at first, so a solve that is cut short looks worse than none.
  tag("fn:ansatz::phys::ConjugateGradientPreconditionerSettings::max_iterations") /
      "the default is enough for a very long step, but fewer can fail"_test = [] {
        Simulation<1, 2> line({.cells = {800}}, {.velocity = {1}, .diffusivity = 1},
                              implicit_steps(0, 1, 1));
        phys::ConjugateGradientPreconditioner short_one({.max_iterations = 100}, line.diffusion,
                                                        line.layout);
        line.registry.connect(short_one);
        auto z = line.layout.create_vector<double>(core::Lifetime::persistent);
        line.registry.allocate();
        line.set([](const auto& x) { return std::exp(-200 * (x[0] - 0.5) * (x[0] - 0.5)); });
        const auto apply = [&](auto& preconditioner) {
          expect(static_cast<bool>(preconditioner.update_state(0.0, line.u, line.u)));
          expect(static_cast<bool>(preconditioner.update_shift(1.0)));
          return static_cast<bool>(preconditioner.apply(line.u, z));
        };
        expect(apply(line.preconditioner));
        expect(not apply(short_one));
      };

  // The step is 41 times the square of the distance between nodes over the diffusivity.
  tag("fn:ansatz::phys::ConjugateGradientPreconditioner") / tag("slow") /
      "saves most iterations of a step with strong diffusion"_test = [](int nodes) {
        const auto solve = [&](bool has_preconditioner) {
          Simulation<2, 4> square({.cells = {8, 8}}, {.velocity = {1, 0.5}, .diffusivity = 0.4},
                                  implicit_steps(nodes, 0.2, 0.1), has_preconditioner);
          square.set([](const auto& x) {
            return 1 + std::sin(2 * std::numbers::pi * (x[0] + x[1])) +
                   0.3 * std::sin(20 * x[0] * x[1]);
          });
          square.run();
          expect(that % square.stepper.statistics().rejected_steps == 0_ul);
          return std::pair(std::vector<double>(square.u.owned_values().begin(),
                                               square.u.owned_values().end()),
                           square.stepper.statistics().linear_iterations);
        };
        const auto [with, iterations] = solve(true);
        const auto [without, more_iterations] = solve(false);
        expect(that % (4 * iterations) < more_iterations);
        constexpr double tolerance = 1e-8;
        for (std::size_t i = 0; i < with.size(); ++i) {
          expect(approx(with[i], without[i], tolerance)) << "node" << i;
        }
      } | std::vector{0, 2};

  tag("fn:ansatz::phys::ConjugateGradientPreconditioner") /
      "reports what it cannot solve"_test = [] {
    Line line({.cells = {16}}, {.velocity = {5}, .diffusivity = 1}, implicit_steps(0, 1, 1));
    auto z = line.layout.create_vector<double>(core::Lifetime::persistent);
    line.registry.allocate();
    std::ranges::fill(line.u.values(), 1.0);
    expect(static_cast<bool>(line.preconditioner.update_state(0.0, line.u, line.u)));
    expect(static_cast<bool>(line.preconditioner.update_shift(1.0)));
    line.u.values()[3] = std::numeric_limits<double>::quiet_NaN();
    const auto result = line.preconditioner.apply(line.u, z);
    expect(not static_cast<bool>(result)) << fatal;
    expect(result.error().error_code == core::EvaluationError::inner_solve_failed);
  };
};
}  // namespace
