// Implicit steps of advection and diffusion on several ranks.
#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/phys/advection_diffusion.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/steps.hpp>

#include "../mesh/cartesian_checks.hpp"
#include "../mesh/function_space_checks.hpp"
#include "../mesh/ranks_checks.hpp"
#include "implicit_simulation.hpp"
#include "ranks_and_one_rank.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
using namespace implicit_simulation;
using core::EvaluationError;
using Result = core::Result<void, EvaluationError>;

// The nodes of a time slab, or 0 for backward Euler, and the cells along each direction.
struct Run {
  int nodes;
  std::array<core::GlobalIndex, 3> cells;
};

template <int D>
phys::AdvectionDiffusionParameters<D> parameters() {
  phys::AdvectionDiffusionParameters<D> result{.velocity = {}, .diffusivity = 0.02};
  for (std::size_t d = 0; d < result.velocity.size(); ++d) {
    result.velocity[d] = 1.0 - (0.7 * static_cast<double>(d));
  }
  return result;
}

// When a preparation fails. Ranks count their calls.
struct Fault {
  enum class Place { mass, product_setup };
  Place place = Place::product_setup;
  int call = 1;      // the first call that fails
  int failures = 0;  // how many fail after each other
  int calls = 0;

  Result count(Place here) {
    if (here != place) { return core::ok(); }
    ++calls;
    if (calls < call || calls >= call + failures) { return core::ok(); }
    return core::recoverable(EvaluationError::other, "no");
  }
};

// Advection and diffusion whose preparations can fail on this rank.
struct MassChecked {};
struct ProductChecked {};
template <int Dimension, int Order>
struct Fragile : phys::AdvectionDiffusion<LineBasis<Order>, Dimension> {
  using Base = phys::AdvectionDiffusion<LineBasis<Order>, Dimension>;
  using Base::Base;
  std::shared_ptr<Fault> fault = std::make_shared<Fault>();

  [[nodiscard]] static auto auxiliary_fields() {
    return std::tuple_cat(Base::auxiliary_fields(), std::tuple(phys::auxiliary_field(MassChecked()),
                                     phys::auxiliary_field(ProductChecked())));
  }
  [[nodiscard]] auto setup_steps() const {
    return std::tuple_cat(Base::setup_steps(), std::tuple(phys::field_operation(
        [fault = fault](auto& /*out*/) { return fault->count(Fault::Place::mass); },
        phys::reads(), MassChecked())));
  }
  [[nodiscard]] auto jvp_setup_steps() const {
    return std::tuple(phys::field_operation(
        [fault = fault](auto& /*out*/) { return fault->count(Fault::Place::product_setup); },
        phys::reads(), ProductChecked()));
  }
};

// All runs share these types, as more of them would take long to compile.
using Line = Simulation<1, 2, PretendedNodes, Fragile<1, 2>>;

// The state after an implicit step from a rough one.
template <class Case, core::Communication C>
std::vector<double> run_step(const Run& run, const core::LayoutOptions& options, C communication) {
  constexpr int D = Case::dimension;
  // With few iterations, as each sends messages, which takes long if other programs run.
  constexpr double time_step = 0.005;
  ode::TimeStepperSettings settings = implicit_steps(run.nodes, time_step, time_step);
  settings.relative_tolerance = 1e-3;
  settings.absolute_tolerance = 1e-3;
  const mesh::CartesianBox<D> box = box_with<D>(run.cells);
  Simulation<D, Case::order, C, Fragile<D, Case::order>> simulation(
      box, parameters<D>(), settings, true, std::move(communication), options);
  const NodeGrid<D> grid(box.cells, Case::order);
  for_each_owned_value(simulation.cells, simulation.space, grid,
                       [&](std::size_t here, std::size_t global) {
                         simulation.u.values()[here] = std::sin(1.7 * static_cast<double>(global));
                       });
  simulation.run();
  return collect(simulation.context, simulation.cells, simulation.space, grid, simulation.u);
}

const suite<"implicit steps on several ranks"> implicit_steps_mpi_suite = [] {
  tag("fn:ansatz::phys::CellResidual") / tag("fn:ansatz::phys::AdvectionDiffusion") /
      tag("fn:ansatz::phys::ConjugateGradientPreconditioner") / tag("slow") /
      "all ways to share memory give the same bits, close to those of one rank"_test =
      []<class Case>() {
        constexpr int D = Case::dimension;
        // On 4 ranks, some have no part of the two cells.
        const std::vector<Run> runs = D == 1 ? std::vector<Run>{{3, {5}}, {1, {2}}, {0, {5}}}
                                             : std::vector<Run>{{2, {5, 3}}};
        for (const Run& run : runs) {
          const std::string what =
              describe(box_with<D>(run.cells)) + " nodes " + std::to_string(run.nodes);
          [[maybe_unused]] const std::vector<double> got = run_with_every_sharing(
              [&](const core::LayoutOptions& options, const auto& communication) {
                return run_step<Case>(run, options, pretend(communication));
              },
              what);
#ifndef NDEBUG  // one rank does not wait, and takes as long to compile as all others
          // The solver stops when the error of each value is small compared to 1e-3.
          constexpr double tolerance = 1e-5;
          expect_close(got, run_step<Case>(run, {}, core::comm::Single()), tolerance, what);
#endif
        }
      } | std::tuple<Case<1, 2>, Case<2, 2>>{};

  // If all ranks agree on a failure, it does not matter on which of them it happens.
  tag("fn:ansatz::phys::CellResidual::jvp_setup") / tag("fn:ansatz::phys::CellResidual") /
      "a preparation that fails on one rank rejects the step on all"_test = [](Fault::Place place) {
        const core::comm::Mpi all;
        for (const int nodes : {0, 2}) {
          const auto run = [&](auto fails) {
            Line line({.cells = {5}}, parameters<1>(), implicit_steps(nodes, 0.04, 0.02), true,
                      pretend(all));
            if (fails(all.rank())) {
              const int call = place == Fault::Place::mass ? 1 : 2;
              *line.physics.fault = {.place = place, .call = call, .failures = 1};
            }
            line.set([](const auto& x) { return std::sin(40 * x[0]); });
            line.run();
            std::vector<double> result(line.u.owned_values().begin(), line.u.owned_values().end());
            result.push_back(static_cast<double>(line.stepper.statistics().rejected_steps));
            return result;
          };
          const std::vector<double> want = run([](int /*rank*/) { return true; });
          expect(that % want.back() > 0.0) << "nodes" << nodes;
          for (int bad = 0; bad < all.size(); ++bad) {
            expect(that % run([&](int rank) { return rank == bad; }) == want)
                << "nodes" << nodes << "rank" << bad << "fails";
          }
        }
      } | std::vector{Fault::Place::mass, Fault::Place::product_setup};

  tag("fn:ansatz::phys::CellResidual::jvp_setup") /
      "all ranks give up if one can never prepare"_test = [](Fault::Place place) {
        const core::comm::Mpi all;
        for (int bad = 0; bad < all.size(); ++bad) {
          ode::TimeStepperSettings settings = implicit_steps(2, 0.04, 0.02);
          settings.min_time_step = 0.004;
          Line line({.cells = {5}}, parameters<1>(), settings, true, pretend(all));
          if (all.rank() == bad) { *line.physics.fault = {.place = place, .failures = 1'000'000}; }
          line.set([](const auto& x) { return std::sin(40 * x[0]); });
          expect(throws<core::FatalError>([&] { line.stepper.solve(line.u).ignore(); }))
              << "rank" << bad << "fails";
        }
      } | std::vector{Fault::Place::mass, Fault::Place::product_setup};
};
}  // namespace
