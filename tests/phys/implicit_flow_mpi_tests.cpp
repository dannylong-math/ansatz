// Implicit steps of compressible flow on several ranks.
#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/ode/time_stepper.hpp>
#include <ansatz/phys/compressible_flow.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include "../mesh/function_space_checks.hpp"
#include "flow_on_box.hpp"
#include "implicit_flow.hpp"
#include "perfect_gas.hpp"
#include "ranks_and_one_rank.hpp"

#include <array>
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
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;
using flow_on_box::Point;
using flow_on_box::State;

constexpr test_fluids::PerfectGas gas;
constexpr double wave_number = 2 * std::numbers::pi;

template <int D>
State<D> state(double density, const Point<D>& velocity, double T) {
  State<D> u{density};
  u[D + 1] = density * gas.heat_capacity * T;
  for (std::size_t d = 0; d < velocity.size(); ++d) {
    u[1 + d] = density * velocity[d];
    u[D + 1] += density * velocity[d] * velocity[d] / 2;
  }
  return u;
}

// What all ranks have together at the end of a run.
template <int D>
struct Outcome {
  std::vector<double> values;
  State<D> before{};
  State<D> after{};
  std::size_t rejected_steps = 0;
  std::string message;  // of a fatal error
};

template <int D, int Order, class C>
Outcome<D> run(const mesh::CartesianBox<D>& box, double viscosity,
               const ansatz::ode::TimeStepperSettings& settings, const auto& start,
               C communication) {
  using Physics = phys::CompressibleFlow<sbp::PolynomialOperator<sbp::Lobatto, Order + 1>, D,
                                         test_fluids::PerfectGas>;
  const mesh::CartesianMesh<D> cells(communication, box);
  flow_on_box::Flow<Physics, D, Order, C> flow(
      cells,
      Physics(gas, {.viscosity = viscosity, .conductivity = viscosity}, cells.cell_size()),
      std::move(communication));
  flow.set(start);
  Outcome<D> outcome;
  outcome.before = flow.totals();
  implicit_flow::Stepper implicit(flow, settings);
  try {
    implicit.run();
  } catch (const core::FatalError& error) { outcome.message = error.what(); }
  outcome.after = flow.totals();
  outcome.rejected_steps = implicit.stepper.statistics().rejected_steps;
  outcome.values = collect(flow.context(), cells, flow.space(), NodeGrid<D>(box.cells, Order),
                           flow.state());
  return outcome;
}

const suite<"implicit flow on several ranks"> implicit_flow_mpi_suite = [] {
  // Rough waves, so that the totals do not stay constant by symmetry.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("fn:ansatz::phys::CellResidual") /
      "steps agree with one rank and keep mass, momentum and energy"_test = [](int nodes) {
        const mesh::CartesianBox<2> box{.cells = {5, 3}};
        const auto start = [](const Point<2>& x) {
          const auto wave = [&](double phase) {
            return std::sin(wave_number * (3 * x[0] + x[1]) + phase);
          };
          return state<2>(1 + 0.2 * wave(0), {0.2 + 0.2 * wave(1), 0.2 * wave(2)},
                          1 + 0.1 * wave(3));
        };
        const auto settings = implicit_flow::steps(nodes, 0.1, 0.05);
        const auto got =
            run<2, 2>(box, 0.01, settings, start, pretend(core::comm::Mpi()));
        const auto want = run<2, 2>(box, 0.01, settings, start, core::comm::Single());
        // The solver stops when the errors are small compared to 1e-6.
        expect_close(got.values, want.values, 1e-9, "nodes " + std::to_string(nodes));
        for (std::size_t c = 0; c < got.before.size(); ++c) {
          expect(approx(got.after[c], got.before[c], 1e-12)) << "component" << c;
        }
      } | std::vector{0, 2};

  // The gas flows apart at one place, so the state gets impossible on some of the ranks only.
  // All of them have to notice.
  tag("fn:ansatz::phys::CompressibleFlow") / tag("fn:ansatz::ode::TimeStepper") /
      "all ranks repeat a step that leads to an impossible state"_test = [] {
        const mesh::CartesianBox<1> box{.cells = {12}};
        const auto start = [](const Point<1>& x) {
          return state<1>(1, {6 * std::sin(wave_number * (x[0] - 0.3))}, 1);
        };
        auto settings = implicit_flow::steps(0, 0.4, 0.4);
        const auto got = run<1, 1>(box, 0.1, settings, start, pretend(core::comm::Mpi()));
        const auto want = run<1, 1>(box, 0.1, settings, start, core::comm::Single());
        expect(that % got.message == std::string());
        expect(that % got.rejected_steps == 1UZ);
        expect_close(got.values, want.values, 1e-8, "after a failure");

        settings.min_time_step = settings.time_step;
        const auto failed = run<1, 1>(box, 0.1, settings, start, pretend(core::comm::Mpi()));
        expect(failed.message.contains("invalid_state")) << failed.message;
        // Only the ranks where it happened know the cells.
        std::array ranks{failed.message.contains("cells") ? 1 : 0};
        const core::comm::Mpi all;
        all.sum(ranks);
        expect(that % ranks[0] >= 1);
        expect(that % (ranks[0] == all.size()) == (all.size() == 1)) << ranks[0] << "ranks";
      };
};
}  // namespace
