// Implicit steps for a flow on a periodic box.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include <functional>
#include <type_traits>
#include <utility>

namespace implicit_flow {
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;
namespace ode = ansatz::ode;

// The same settings for backward Euler (0 nodes) and slabs.
inline ode::TimeStepperSettings steps(int nodes, double end_time, double time_step,
                                      double tolerance = 1e-6) {
  return {.end_time = end_time,
          .time_step = time_step,
          .method = nodes == 0 ? ode::Method::backward_euler : ode::Method::radau_slab,
          .slab_nodes = nodes == 0 ? 2 : nodes,
          .relative_tolerance = tolerance,
          .absolute_tolerance = tolerance};
}

// Advances a flow_on_box::Flow.
template <class Flow>
class Stepper {
  using Vector = std::remove_reference_t<decltype(std::declval<Flow&>().state())>;
  using Slab = linalg::BlockVector<Vector>;

public:
  Stepper(Flow& flow, const ode::TimeStepperSettings& settings)
      : flow_(&flow), stepper(settings, flow.layout()) {
    newton_.add_linear_solver(gmres_);
    stepper.template add_implicit_residual<ode::Overwrite>(std::ref(flow.residual()))
        .template add_jvp<ode::Overwrite>(flow.residual().jvp())
        .add_nonlinear_solver(newton_);
    flow.registry().connect(gmres_);
    flow.registry().connect(newton_);
    flow.registry().connect(stepper);
    flow.registry().allocate();
  }

  void run() {
    boost::ut::expect(static_cast<bool>(stepper.solve(flow_->state())))
        << "the simulation failed";
  }

private:
  Flow* flow_;

public:
  ode::TimeStepper<Vector> stepper;

private:
  linalg::Gmres<Slab> gmres_{{.start_from_zero = true}, stepper.slab_layout()};
  nonlin::NewtonSolver<Slab> newton_{{}, stepper.slab_layout()};
};

}  // namespace implicit_flow
