// Whole simulations of compressible flow on a periodic box with backward Euler and time slabs.
#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/ode/time_stepper.hpp>
#include <ansatz/phys/compressible_flow.hpp>
#include <ansatz/phys/valid_states.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>

#include "flow_on_box.hpp"
#include "implicit_flow.hpp"
#include "manufactured_flow.hpp"
#include "perfect_gas.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;
using flow_on_box::Flow;
using flow_on_box::Point;
using flow_on_box::State;
using manufactured_flow::Method;
using test_fluids::PerfectGas;

constexpr PerfectGas gas;
constexpr double wave_number = 2 * std::numbers::pi;

double order_between(double coarse, double fine) { return std::log2(coarse / fine); }

double length(const State<2>& x) {
  double squares = 0;
  for (const double component : x) { squares += component * component; }
  return std::sqrt(squares);
}

double largest_difference(const std::vector<double>& a, const std::vector<double>& b) {
  double largest = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { largest = std::max(largest, std::abs(a[i] - b[i])); }
  return largest;
}

// The flow with a source that has a known solution.
template <class M>
class Manufactured {
public:
  explicit Manufactured(int cells) : mesh_(flow_on_box::box<2>(cells)) {
    flow.set([](const Point<2>& x) { return manufactured_flow::solution<2>.exact(x, 0); });
  }

private:
  ansatz::mesh::CartesianMesh<2> mesh_;

public:
  Flow<typename M::Physics, 2, M::order> flow{mesh_, M::create(mesh_)};
};

template <int D, int Order, class PointRule = sbp::Lobatto>
struct Setup {
  static constexpr int dimension = D;
  static constexpr int order = Order;
  using Basis = ansatz::tensor::LagrangeBasis<sbp::Lobatto, Order + 1, PointRule, Order + 1>;
  using Physics = phys::CompressibleFlow<Basis, D, PerfectGas>;
};

const suite<"implicit flow runs"> implicit_flow_runs_suite = [] {
  // The orders are those of the explicit method: p + 1 for odd degrees p, and p for even ones, as
  // the density has no diffusion. Slabs with 3 nodes are of order 5, so their error is small: with
  // twice as many steps, the errors change by about 1 percent at most.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("fn:ansatz::phys::CellResidual") / tag("slow") /
      "the error shrinks at the expected rate in space"_test = []<class M>() {
        constexpr double end_time = 0.1;
        constexpr int p = M::order;
        constexpr std::array coarsest{8, 4, 4, 2};
        std::vector<double> errors;
        for (const int refinement : {1, 2, 3}) {
          Manufactured<M> run(refinement * coarsest[p - 1]);
          const int steps = refinement == 3 ? 2 : 1;
          implicit_flow::Stepper(run.flow, implicit_flow::steps(3, end_time, end_time / steps))
              .run();
          errors.push_back(length(run.flow.error(
              [](const Point<2>& x) { return manufactured_flow::solution<2>.exact(x, end_time); })));
        }
        const double expected = p % 2 == 0 ? p : p + 1;
        expect(that % order_between(errors[0], errors[1]) > expected - 0.4);
        const double order = order_between(errors[1], errors[2]) / std::log2(1.5);
        expect(approx(order, expected, 0.4)) << errors[2];
      } | std::tuple<Method<1>, Method<2>, Method<3>, Method<4>, Method<2, sbp::Gauss>>{};

  // On one mesh, against explicit steps that are so small that their error is about 3e-10. Both
  // solve the same equations in space, so only the error in time is left. The source changes in
  // time, so each node of a slab has to be computed at the right time.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("fn:ansatz::ode::TimeStepper") / tag("slow") /
      "the error in time shrinks with the order of the method"_test = [] {
        using M = Method<2>;
        constexpr int cells = 3;
        constexpr double end_time = 0.4;
        Manufactured<M> reference(cells);
        reference.flow.run(end_time, 2000);
        struct Case {
          int nodes;  // 0 for backward Euler
          int steps;
          double order;
        };
        for (const auto& [nodes, steps, order] :
             {Case{0, 64, 1}, Case{2, 8, 3}, Case{3, 4, 5}}) {
          std::vector<double> errors;
          for (const int refinement : {1, 2, 4}) {
            Manufactured<M> run(cells);
            implicit_flow::Stepper(
                run.flow, implicit_flow::steps(nodes, end_time, end_time / (steps * refinement)))
                .run();
            errors.push_back(largest_difference(run.flow.values(), reference.flow.values()));
          }
          expect(approx(order_between(errors[0], errors[1]), order, 0.3))
              << nodes << "nodes, error" << errors[0];
          expect(approx(order_between(errors[1], errors[2]), order, 0.1))
              << nodes << "nodes, error" << errors[1];
        }
      };

  // The waves are too short for the mesh, so nothing cancels by symmetry or by good resolution.
  // What leaves a cell enters its neighbors, so only the solver changes the totals. It stops when
  // the errors are small compared to 1e-6 of each unknown.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("slow") /
      "mass, momentum and energy stay constant as far as steps are solved"_test = []<class S>() {
        constexpr int D = S::dimension;
        const auto mesh = flow_on_box::box<D>(4);
        const auto wave = [](const Point<D>& x, int number, double phase) {
          double sum = 0;
          for (std::size_t d = 0; d < x.size(); ++d) { sum += (number - 2 * (d % 2)) * x[d]; }
          return std::sin(wave_number * sum + phase);
        };
        const auto start = [&](const Point<D>& x) {
          const double density = 1 + 0.2 * wave(x, 3, 0);
          State<D> u{density};
          u[D + 1] = density * gas.heat_capacity * (1 + 0.1 * wave(x, 2, 5));
          for (std::size_t d = 0; d < x.size(); ++d) {
            const double velocity = 0.2 + 0.2 * wave(x, 3, 1.0 + static_cast<double>(d));
            u[1 + d] = density * velocity;
            u[D + 1] += density * velocity * velocity / 2;
          }
          return u;
        };
        for (const int nodes : {0, 2}) {
          for (const double viscosity : {0.0, 0.01}) {
            Flow<typename S::Physics, D, S::order> flow(
                mesh, typename S::Physics(gas, {.viscosity = viscosity, .conductivity = viscosity},
                                          mesh.cell_size()));
            flow.set(start);
            const State<D> before = flow.totals();
            const std::vector<double> values = flow.values();
            implicit_flow::Stepper(flow, implicit_flow::steps(nodes, 0.2, 0.05)).run();
            const State<D> after = flow.totals();
            expect(that % largest_difference(flow.values(), values) > 0.1) << "the flow changes";
            constexpr double tolerance = 1e-12;
            for (std::size_t c = 0; c < before.size(); ++c) {
              expect(approx(after[c], before[c], tolerance))
                  << "component" << c << "viscosity" << viscosity << "nodes" << nodes;
            }
          }
        }
      } | std::tuple<Setup<1, 4>, Setup<2, 3, sbp::Gauss>, Setup<3, 2>>{};

  // The gas flows apart so fast that the solver cannot find the state after a large step: a density
  // or an energy gets negative on the way. Smaller steps have a solution.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("fn:ansatz::ode::TimeStepper") /
      "a step that leads to an impossible state is repeated with a smaller size"_test =
      [](int nodes) {
        const auto mesh = flow_on_box::box<1>(12);
        const double step = nodes == 0 ? 0.4 : 0.2;
        const auto run = [&](double smallest, auto check) {
          Flow<Setup<1, 1>::Physics, 1, 1> flow(
              mesh, Setup<1, 1>::Physics(gas, {.viscosity = 0.1, .conductivity = 0.1},
                                         mesh.cell_size()));
          flow.set([](const Point<1>& x) {
            const double velocity = 6 * std::sin(wave_number * (x[0] - 0.3));
            return State<1>{1, velocity, gas.heat_capacity + velocity * velocity / 2};
          });
          auto settings = implicit_flow::steps(nodes, step, step);
          settings.min_time_step = smallest;
          implicit_flow::Stepper stepper(flow, settings);
          check(flow, stepper.stepper);
        };
        run(step, [](auto& flow, auto& stepper) {
          const std::vector<double> start = flow.values();
          std::string message;
          try {
            stepper.solve(flow.state()).ignore();
          } catch (const ansatz::core::FatalError& error) { message = error.what(); }
          expect(message.contains("invalid_state")) << message;
          expect(flow.values() == start) << "the last good state";
        });
        run(0, [](auto& flow, auto& stepper) {
          expect(static_cast<bool>(stepper.solve(flow.state())));
          expect(that % stepper.statistics().rejected_steps == 1UZ);
          expect(static_cast<bool>(phys::RequireValidStates(gas)(0, flow.state())));
        });
      } | std::vector{0, 2};
};
}  // namespace
