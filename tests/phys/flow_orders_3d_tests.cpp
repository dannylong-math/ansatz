// The orders of accuracy of flows in 3D, with every method in time. These runs take minutes, so they
// are only built with ANSATZ_LONG_TESTS. They print the errors: ctest -L long -V
#include <boost/ut.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "flow_on_box.hpp"
#include "implicit_flow.hpp"
#include "manufactured_flow.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
using flow_on_box::Point;
using flow_on_box::State;
using manufactured_flow::Solution;
namespace sbp = ansatz::sbp;

template <int Order>
using Method = manufactured_flow::Method<Order, sbp::Lobatto, 3>;

// The waves of the flow stand still, but the gas moves through them.
constexpr Solution<3> steady = [] {
  Solution<3> result = manufactured_flow::solution<3>;
  result.density.frequency = 0;
  result.temperature.frequency = 0;
  for (auto& wave : result.velocity) { wave.frequency = 0; }
  return result;
}();

template <class M>
class Manufactured {
public:
  explicit Manufactured(int cells, const Solution<3>& solution = manufactured_flow::solution<3>)
      : solution_(solution), mesh_(flow_on_box::box<3>(cells)) {
    flow.set([&](const Point<3>& x) { return solution_.exact(x, 0); });
  }

  // The norm of the errors of all components.
  [[nodiscard]] double error(double t) const {
    double squares = 0;
    for (const double part : flow.error([&](const Point<3>& x) { return solution_.exact(x, t); })) {
      squares += part * part;
    }
    return std::sqrt(squares);
  }

private:
  Solution<3> solution_;
  ansatz::mesh::CartesianMesh<3> mesh_;

public:
  flow_on_box::Flow<typename M::Physics, 3, M::order> flow{mesh_, M::create(mesh_, solution_)};
};

struct Range {
  double lowest;
  double highest;
};

// Checks the order between the last two errors, and prints all of them. `refinements` says how much
// finer each mesh, or how much smaller each step is than the first one.
void expect_order(const std::string& what, const std::vector<int>& refinements,
                  const std::vector<double>& errors, const Range& allowed) {
  std::printf("%s:", what.c_str());
  double order = 0;
  for (std::size_t i = 0; i < errors.size(); ++i) {
    std::printf(" %.3e", errors[i]);
    if (i == 0) { continue; }
    order = std::log(errors[i - 1] / errors[i]) /
            std::log(static_cast<double>(refinements[i]) / refinements[i - 1]);
    std::printf(" (%.2f)", order);
  }
  std::printf("\n");
  std::fflush(stdout);
  expect(that % order > allowed.lowest) << what;
  expect(that % order < allowed.highest) << what;
}

const suite<"orders of flows in 3D"> flow_orders_3d_suite = [] {
  // The order is p + 1 for odd degrees p. For even ones it is p, as the density has no diffusion,
  // but it comes down from p + 1 while the mesh gets finer. Explicit runs are cheap enough to show
  // that, and the other methods have the same error on the coarser meshes.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("slow") /
      "the error shrinks at the expected rate in space"_test = []<class M>() {
        constexpr int p = M::order;
        constexpr bool is_even = p % 2 == 0;
        constexpr double end_time = 0.1;
        constexpr std::array coarsest{8, 4, 4, 2};
        constexpr Solution<3> moving = manufactured_flow::solution<3>;
        const std::string degree = " degree " + std::to_string(p);
        const std::vector<int> refinements{1, 2, 3};
        std::vector<double> with_ssprk3;
        std::vector<double> with_backward_euler;
        std::vector<double> with_slabs;

        const auto run_explicit = [&](int refinement, const Solution<3>& solution) {
          const int cells = refinement * coarsest[p - 1];
          Manufactured<M> simulation(cells, solution);
          // Stable steps, for sound and for friction, with a much smaller error than that in space.
          const double h = 1.0 / (cells * p * p);
          const double step = std::min(0.3 * p * h, 12 * h * h);
          simulation.flow.run(end_time, static_cast<int>(std::ceil(end_time / step)));
          return simulation.error(end_time);
        };
        for (const int refinement : refinements) {
          const int cells = refinement * coarsest[p - 1];
          with_ssprk3.push_back(run_explicit(refinement, moving));

          // Slabs with 3 nodes are of order 5, so a few large ones are accurate enough.
          Manufactured<M> slabs(cells);
          implicit_flow::Stepper(slabs.flow, implicit_flow::steps(3, end_time, end_time / 2)).run();
          with_slabs.push_back(slabs.error(end_time));
          expect(approx(with_slabs.back(), with_ssprk3.back(), 0.01 * with_ssprk3.back()));

          // Order 1 would need far too many steps for a small error. But if the exact solution does
          // not change, the numerical one changes only by its error in space, so the error of the
          // steps is a fraction of that.
          Manufactured<M> standing(cells, steady);
          implicit_flow::Stepper(standing.flow, implicit_flow::steps(0, end_time, end_time / 4))
              .run();
          with_backward_euler.push_back(standing.error(end_time));
          // The error of the start has the same orders, but is at least 20 percent larger.
          const double explicit_error = run_explicit(refinement, steady);
          expect(approx(with_backward_euler.back(), explicit_error, 0.15 * explicit_error))
              << "backward_euler" << degree;
        }
        const Range allowed{.lowest = is_even ? p : p + 0.8, .highest = p + 1.2};
        expect_order("ssprk3" + degree, refinements, with_ssprk3, allowed);
        expect_order("radau_slab" + degree, refinements, with_slabs, allowed);
        expect_order("backward_euler" + degree, refinements, with_backward_euler, allowed);
        if constexpr (is_even) {
          expect_order("ssprk3 on finer meshes," + degree, {4, 6},
                       {run_explicit(4, moving), run_explicit(6, moving)},
                       {.lowest = p - 0.1, .highest = p + 0.3});
        }
      } | std::tuple<Method<1>, Method<2>, Method<3>, Method<4>>{};

  // On one mesh, against a run with steps that are so small that their error does not matter. Both
  // solve the same equations in space, so only the error in time is left.
  tag("fn:ansatz::ode::TimeStepper") / tag("slow") /
      "the error in time shrinks with the order of the method"_test = [] {
        constexpr double end_time = 0.4;
        const auto run = [&](const auto& advance) {
          Manufactured<Method<2>> simulation(2);
          advance(simulation.flow);
          return simulation.flow.values();
        };
        const auto reference = run([](auto& flow) { flow.run(end_time, 1000); });
        struct Case {
          std::string name;
          int nodes;  // of a slab, 0 for backward Euler, -1 for SSPRK3
          int steps;
          double order;
        };
        for (const auto& [name, nodes, steps, order] :
             {Case{"ssprk3", -1, 10, 3}, Case{"backward_euler", 0, 64, 1},
              Case{"radau_slab, 2 nodes,", 2, 8, 3}, Case{"radau_slab, 3 nodes,", 3, 4, 5}}) {
          const std::vector<int> refinements{1, 2, 4};
          std::vector<double> errors;
          for (const int refinement : refinements) {
            const int count = steps * refinement;
            const auto values = run([&](auto& flow) {
              if (nodes < 0) {
                flow.run(end_time, count);
              } else {
                implicit_flow::Stepper(flow,
                                       implicit_flow::steps(nodes, end_time, end_time / count))
                    .run();
              }
            });
            double largest = 0;
            for (std::size_t i = 0; i < values.size(); ++i) {
              largest = std::max(largest, std::abs(values[i] - reference[i]));
            }
            errors.push_back(largest);
          }
          expect_order(name + " in time", refinements, errors,
                       {.lowest = order - 0.2, .highest = order + 0.2});
        }
      };
};
}  // namespace
