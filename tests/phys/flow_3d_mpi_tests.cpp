// Flows in 3D on several ranks, with every method in time and every way to share memory.
#include <boost/ut.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/phys/compressible_flow.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include "../pretended_nodes.hpp"
#include "../ways_to_share.hpp"
#include "flow_on_box.hpp"
#include "implicit_flow.hpp"
#include "perfect_gas.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace mesh = ansatz::mesh;
using flow_on_box::Point;
using flow_on_box::State;

constexpr test_fluids::PerfectGas gas;
constexpr int order = 2;
constexpr mesh::CartesianBox<3> box{.cells = {3, 2, 2}};
constexpr double step = 0.005;  // small, as each iteration of the solver sends messages

using Physics = ansatz::phys::CompressibleFlow<
    ansatz::sbp::PolynomialOperator<ansatz::sbp::Lobatto, order + 1>, 3, test_fluids::PerfectGas>;
using Flow = flow_on_box::Flow<Physics, 3, order, PretendedNodes>;

// Waves that are too short for the mesh, so that no total stays constant by symmetry, neither that
// of a component nor that of the part of a rank.
State<3> rough(const Point<3>& x) {
  const auto wave = [&](double phase) {
    return std::sin(2 * std::numbers::pi * (2 * x[0] + 3 * x[1] - x[2]) + phase);
  };
  const double density = 1 + 0.2 * wave(0);
  State<3> u{density};
  u[4] = density * gas.heat_capacity * (1 + 0.1 * wave(5));
  for (std::size_t d = 0; d < 3; ++d) {
    const double velocity = 0.2 + 0.2 * wave(1.0 + static_cast<double>(d));
    u[1 + d] = density * velocity;
    u[4] += density * velocity * velocity / 2;
  }
  return u;
}

struct TimeMethod {
  std::string name;
  int nodes;  // of a slab, 0 for backward Euler, -1 for SSPRK3
};
const std::vector<TimeMethod> methods{{"ssprk3", -1}, {"backward_euler", 0}, {"radau_slab", 2}};

void advance(Flow& flow, const TimeMethod& method, int steps, double tolerance) {
  if (method.nodes < 0) {
    flow.run(steps * step, steps);
  } else {
    implicit_flow::Stepper(flow,
                           implicit_flow::steps(method.nodes, steps * step, step, tolerance))
        .run();
  }
}

Physics physics_on(const mesh::CartesianMesh<3>& cells) {
  return {gas, {.viscosity = 0.01, .conductivity = 0.01}, cells.cell_size()};
}

const suite<"flows in 3D on several ranks"> flow_3d_mpi_suite = [] {
  tag("fn:ansatz::phys::CompressibleFlow") / tag("fn:ansatz::ode::TimeStepper") / tag("slow") /
      "all ways to share memory give the same bits"_test = [] {
        for (const TimeMethod& method : methods) {
          const auto run = [&](const core::LayoutOptions& options) {
            const PretendedNodes ranks(1);
            const mesh::CartesianMesh<3> cells(ranks, box);
            Flow flow(cells, physics_on(cells), ranks, options);
            flow.set(rough);
            advance(flow, method, 1, 1e-3);
            // Without the ghosts, which passes do not fill if they read the values of other ranks.
            const auto values = flow.state().owned_values();
            return std::vector<double>(values.begin(), values.end());
          };
          const std::vector<double> sent = run(sends_messages);
          expect(std::ranges::all_of(sent, [](double u) { return std::isfinite(u); }));
          int way = 0;
          for (const core::LayoutOptions& options : ways_with_shared_memory) {
            expect(std::ranges::equal(run(options), sent)) << method.name << "way" << ++way;
          }
        }
      };

  tag("fn:ansatz::phys::CompressibleFlow") / tag("slow") /
      "mass, momentum and energy stay constant"_test = [] {
        for (const TimeMethod& method : methods) {
          const PretendedNodes ranks(1);
          const mesh::CartesianMesh<3> cells(ranks, box);
          Flow flow(cells, physics_on(cells), ranks);
          flow.set(rough);
          const State<3> before = flow.totals();
          const std::vector<double> start = flow.values();
          advance(flow, method, 2, 1e-4);
          const State<3> after = flow.totals();

          double change = 0;
          for (std::size_t i = 0; i < flow.state().owned_values().size(); ++i) {
            change = std::max(change, std::abs(flow.state().owned_values()[i] - start[i]));
          }
          expect(that % change > 0.01) << "the flow changes" << method.name;
          // Explicit steps do so up to rounding, the others as far as they are solved.
          const double tolerance = method.nodes < 0 ? 2e-14 : 1e-12;
          for (std::size_t c = 0; c < before.size(); ++c) {
            expect(that % std::abs(before[c]) > 0.01) << "component" << c;
            expect(approx(after[c], before[c], tolerance)) << method.name << "component" << c;
          }
        }
      };
};
}  // namespace
