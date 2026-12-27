// Whole simulations of advection and diffusion with implicit steps.
#include <boost/ut.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/ode/time_stepper.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>

#include "implicit_simulation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <type_traits>
#include <vector>

namespace {
using namespace boost::ut;
using namespace implicit_simulation;
namespace tensor = ansatz::tensor;
using Point = std::array<double, 2>;

constexpr Point velocity{1.0, 0.5};
constexpr double diffusivity = 0.02;

// A wave that moves with the velocity, while diffusion makes it smaller.
constexpr double wave_number = 2 * std::numbers::pi;  // in both directions
auto wave(double t) {
  return [t](const Point& x) {
    const double decay = std::exp(-2 * diffusivity * wave_number * wave_number * t);
    const double phase = x[0] + x[1] - (velocity[0] + velocity[1]) * t;
    return 1 + decay * std::sin(wave_number * phase);
  };
}

template <int Order>
class Square : public Simulation<2, Order> {
public:
  Square(core::GlobalIndex cells_per_side, const ode::TimeStepperSettings& settings)
      : Simulation<2, Order>({.cells = {cells_per_side, cells_per_side}},
                             {.velocity = velocity, .diffusivity = diffusivity}, settings) {}

  // The square root of the integral of the squared error, with Gauss points.
  [[nodiscard]] double error(const auto& exact) {
    constexpr std::size_t line_nodes = std::size_t{Order} + 1;
    constexpr std::size_t line_points = line_nodes + 1;
    using Rule = tensor::LagrangeBasis<sbp::Lobatto, line_nodes, sbp::Gauss, line_points>;
    const auto& shapes = Rule::interpolation();
    const Point& size = this->cells.cell_size();
    double sum = 0;
    for (core::LocalIndex cell = 0; cell < this->cells.owned_cells().end; ++cell) {
      for (std::size_t q = 0; q < line_points * line_points; ++q) {
        const std::array along{q % line_points, q / line_points};
        double value = 0;
        for (std::size_t i = 0; i < line_nodes * line_nodes; ++i) {
          value += shapes[along[0], i % line_nodes] * shapes[along[1], i / line_nodes] *
                   this->u.values()[static_cast<std::size_t>(
                       this->space.index_map()(cell, static_cast<int>(i)))];
        }
        Point x = this->cells.lower_corner(cell);
        for (std::size_t d = 0; d < 2; ++d) { x[d] += Rule::points()[along[d]] * size[d]; }
        const double difference = value - exact(x);
        sum += Rule::weights()[along[0]] * Rule::weights()[along[1]] * size[0] * size[1] *
               difference * difference;
      }
    }
    return std::sqrt(sum);
  }

  [[nodiscard]] std::vector<double> values() const {
    return {this->u.owned_values().begin(), this->u.owned_values().end()};
  }

  // The integral of the state with the quadrature of the method.
  [[nodiscard]] double total() {
    auto one = this->layout.template create_vector<double>(core::Lifetime::persistent);
    auto inverse_mass = this->layout.template create_vector<double>(core::Lifetime::persistent);
    std::ranges::fill(one.values(), 1.0);
    expect(static_cast<bool>(this->residual.divide_by_mass(one, inverse_mass)));
    double sum = 0;
    for (std::size_t i = 0; i < one.owned_values().size(); ++i) {
      sum += this->u.owned_values()[i] / inverse_mass.owned_values()[i];
    }
    return sum;
  }
};

double order_between(double coarse, double fine) { return std::log2(coarse / fine); }

const suite<"implicit advection-diffusion"> implicit_runs_suite = [] {
  tag("fn:ansatz::phys::AdvectionDiffusion") / tag("fn:ansatz::phys::CellResidual") / tag("slow") /
      "the error shrinks at the expected rate"_test = []<class Order>() {
        constexpr int p = Order::value;
        constexpr double end_time = 0.2;
        std::vector<double> errors;
        for (const int refinement : {1, 2, 4}) {
          const core::GlobalIndex cells = refinement * std::array{12, 5, 4, 3}[p - 1];
          Square<p> square(cells, implicit_steps(3, end_time, end_time / (4 * refinement)));
          square.set(wave(0));
          square.run();
          errors.push_back(square.error(wave(end_time)));
        }
        // Between the nodes, the error is that of the best polynomial of degree p.
        constexpr double tolerance = 0.4;
        for (std::size_t i = 0; i < 2; ++i) {
          const double order = order_between(errors[i], errors[i + 1]);
          expect(approx(order, p + 1.0, tolerance)) << "grid" << i;
        }
        expect(that % errors[2] < 0.01);
      } | std::tuple<std::integral_constant<int, 1>, std::integral_constant<int, 2>,
                     std::integral_constant<int, 3>, std::integral_constant<int, 4>>{};

  tag("fn:ansatz::phys::CellResidual") / tag("slow") /
      "implicit runs approach the explicit one as the steps shrink"_test = [](int nodes) {
        constexpr double end_time = 0.1;
        const auto solve = [](const ode::TimeStepperSettings& settings) {
          Square<2> square(4, settings);
          square.set(wave(0));
          square.run();
          return square.values();
        };
        const std::vector<double> explicit_run =
            solve({.end_time = end_time, .time_step = end_time / 1000});
        std::vector<double> differences;
        for (const int steps : {2, 4, 8}) {
          const std::vector<double> implicit_run =
              solve(implicit_steps(nodes, end_time, end_time / steps));
          double largest = 0;
          for (std::size_t i = 0; i < implicit_run.size(); ++i) {
            largest = std::max(largest, std::abs(implicit_run[i] - explicit_run[i]));
          }
          differences.push_back(largest);
        }
        // A slab with n nodes is of order 2 n - 1, and backward Euler is that with one node.
        const double order = 2.0 * std::max(nodes, 1) - 1;
        constexpr double tolerance = 0.15;
        expect(approx(order_between(differences[1], differences[2]), order, tolerance));
        expect(that % differences[2] < 0.06);
      } | std::vector{0, 1, 2, 3};

  // On a square that is 10,000 times smaller, the state is the same if the velocity and the
  // diffusivity fit. But the residual is 1e8 times smaller. Without its scale, it would count as
  // solved at once.
  tag("fn:ansatz::phys::CellResidual::residual_scale") /
      "the unit of length does not change a step"_test = [](int nodes) {
        const auto solve = [&](double unit) {
          Simulation<2, 2> square({.cells = {4, 4}, .upper = {unit, unit}},
                                  {.velocity = {unit * velocity[0], unit * velocity[1]},
                                   .diffusivity = unit * unit * diffusivity},
                                  implicit_steps(nodes, 0.1, 0.05));
          square.set([&](const Point& x) { return wave(0)({x[0] / unit, x[1] / unit}); });
          square.run();
          return std::vector<double>(square.u.owned_values().begin(),
                                     square.u.owned_values().end());
        };
        const std::vector<double> large = solve(1);
        const std::vector<double> small = solve(1e-4);
        constexpr double tolerance = 1e-8;
        for (std::size_t i = 0; i < large.size(); ++i) {
          expect(approx(small[i], large[i], tolerance)) << "node" << i;
        }
      } | std::vector{0, 2};

  // What leaves a cell enters its neighbors, so only the solver changes the total: it stops when
  // the error of each value is small compared to 1e-6.
  tag("fn:ansatz::phys::AdvectionDiffusion") /
      "the total stays constant as far as steps are solved"_test =
      [](int nodes) {
        Square<3> square(4, implicit_steps(nodes, 0.2, 0.05));
        // Rough, so that its total does not stay constant by symmetry.
        square.set([](const Point& x) { return 1 + std::sin(40 * x[0] + 300 * x[1]); });
        const double before = square.total();
        const std::vector<double> start = square.values();
        square.run();
        double change = 0;
        for (std::size_t i = 0; i < start.size(); ++i) {
          change = std::max(change, std::abs(square.u.owned_values()[i] - start[i]));
        }
        expect(that % change > 0.1) << "the state changes";
        constexpr double tolerance = 1e-9;
        expect(approx(square.total(), before, tolerance));
      } | std::vector{0, 1, 2, 3};
};
}  // namespace
