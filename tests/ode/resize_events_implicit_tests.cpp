#include <boost/ut.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/schedule.hpp>
#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "halves.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;
namespace ode = ansatz::ode;
using Vector = linalg::Vector<double>;

constexpr std::array methods{ode::Method::backward_euler, ode::Method::radau_slab};

// Implicit steps for u' = sin(t) - k u^2, with data that the setup for the products computes.
struct Run : Halves {
  explicit Run(ode::Method method)
      : stepper({.end_time = 1, .time_step = 0.125, .method = method, .slab_nodes = 2}, layout) {
    newton.add_linear_solver(gmres);
    // For all nodes of a slab, or for a single one.
    stepper
        .add_implicit_residual([this](double t, const Vector& state, const Vector& u_dot,
                                      Vector& out) -> ode::EvaluationResult {
          for (std::size_t i = 0; i < out.owned_values().size(); ++i) {
            const double value = state.owned_values()[i];
            out.owned_values()[i] +=
                u_dot.owned_values()[i] - std::sin(t) + k.owned_values()[i] * value * value;
          }
          return core::ok();
        })
        .add_jvp_setup([this](double, const Vector& state, const Vector&) -> ode::EvaluationResult {
          set_slopes(state, jacobian);
          return core::ok();
        })
        .add_jvp([this](double, const Vector&, const Vector&, const Vector& v, const Vector& v_dot,
                        Vector& out) -> ode::EvaluationResult {
          for (std::size_t i = 0; i < out.owned_values().size(); ++i) {
            out.owned_values()[i] +=
                v_dot.owned_values()[i] + jacobian.owned_values()[i] * v.owned_values()[i];
          }
          return core::ok();
        })
        .add_nonlinear_solver(newton);
    registry.connect(gmres);
    registry.connect(newton);
    registry.connect(stepper);
  }
  void set_slopes(const Vector& state, Vector& slopes) const {
    for (std::size_t i = 0; i < slopes.owned_values().size(); ++i) {
      slopes.owned_values()[i] = 2 * k.owned_values()[i] * state.owned_values()[i];
    }
  }

  Vector jacobian{layout.create_vector<double>(core::Lifetime::scratch)};
  ode::TimeStepper<Vector> stepper;
  linalg::Gmres<linalg::BlockVector<Vector>> gmres{{.start_from_zero = true}, stepper.slab_layout()};
  nonlin::NewtonSolver<linalg::BlockVector<Vector>> newton{{}, stepper.slab_layout()};
};

// The inverse of the Jacobian for backward Euler, in a vector that no resize converts.
struct Inverse {
  ode::EvaluationResult update_state(double t, const Vector& state, const Vector&) {
    times.push_back(t);
    run.set_slopes(state, slopes);
    return core::ok();
  }
  ode::EvaluationResult update_shift(double new_shift) {
    shift = new_shift;
    return core::ok();
  }
  ode::EvaluationResult apply(const Vector& r, Vector& z) const {
    for (std::size_t i = 0; i < z.owned_values().size(); ++i) {
      z.owned_values()[i] = r.owned_values()[i] / (shift + slopes.owned_values()[i]);
    }
    return core::ok();
  }
  Run& run;
  Vector slopes = run.layout.create_vector<double>(core::Lifetime::scratch);
  double shift = 0;
  std::vector<double> times{};
};

// Divides by what a resize changes, and counts how often it is updated.
struct ShiftOnly {
  ode::EvaluationResult update_shift(double new_shift) {
    shift = new_shift;
    ++updates;
    return core::ok();
  }
  ode::EvaluationResult apply(const Vector& r, Vector& z) const {
    for (std::size_t i = 0; i < z.owned_values().size(); ++i) { z.owned_values()[i] = r.owned_values()[i] / shift; }
    return core::ok();
  }
  double shift = 0;
  int updates = 0;
};

struct Never {
  static bool is_due(const ode::StepStatistics&) { return false; }
};

const suite<"resize events in implicit runs"> resize_events_implicit_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::add_resize_event") /
      "implicit steps find the same solution when the size changes"_test = [] {
    for (const ode::Method method : methods) {
      Run fixed(method);
      fixed.start();
      expect(static_cast<bool>(fixed.stepper.solve(fixed.u)));

      // Whether the size is the old one after each event, although the vectors have moved.
      for (const bool returns : {true, false}) {
        Run changing(method);
        core::LocalIndex size = 10;
        changing.stepper.add_resize_event([&](double, Vector&) -> ode::EvaluationResult {
          size = size == 10 ? 40 : 10;
          changing.resize(size);
          if (returns) { changing.resize(size = 10); }
          return core::ok();
        }, core::Always());
        changing.start();
        expect(static_cast<bool>(changing.stepper.solve(changing.u)));
        for (std::size_t i = 0; i < 2; ++i) {
          const double got = changing.values().at(i);
          const double want = fixed.values().at(i);
          if (returns) {
            expect(that % got == want) << "the same bits, method" << ode::to_string(method);
          } else { // the solvers add up other numbers
            constexpr double tolerance = 1e-7;
            expect(approx(got, want, tolerance)) << "method" << ode::to_string(method);
          }
        }
        expect(that % changing.stepper.statistics().step == 8U);
      }
    }
  };

  tag("fn:ansatz::ode::TimeStepper::add_resize_event") / tag("fn:ansatz::ode::TimeStepper::after_resize") /
      "the preconditioner is updated after a resize"_test = [] {
    for (const ode::Method method : methods) {
      Run run(method);
      Inverse inverse{.run = run};
      run.stepper.add_preconditioner(inverse, Never(), Never())
          .add_resize_event([&](double, Vector&) -> ode::EvaluationResult {
            run.resize(run.layout.shape().owned + 10);
            return core::ok();
          }, core::AtTimes{0.25, 0.625});
      run.start();
      expect(static_cast<bool>(run.stepper.solve(run.u)));
      expect(that % inverse.times == std::vector{0.125, 0.375, 0.75}) << "for the next step";
      expect(that % run.stepper.statistics().state_updates == 3U);
      expect(that % run.stepper.statistics().shift_updates == 3U);
      expect(that % run.stepper.statistics().rejected_steps == 0U);

      Run with_shift(method);
      ShiftOnly shift_only;
      with_shift.stepper.add_preconditioner(shift_only, Never(), Never())
          .add_resize_event([&](double, Vector&) -> ode::EvaluationResult {
            with_shift.resize(with_shift.layout.shape().owned + 10);
            return core::ok();
          }, core::AtTimes{0.25, 0.625});
      with_shift.start();
      expect(static_cast<bool>(with_shift.stepper.solve(with_shift.u)));
      expect(that % shift_only.updates == 3) << "also without update_state";
    }
  };
};
}  // namespace
