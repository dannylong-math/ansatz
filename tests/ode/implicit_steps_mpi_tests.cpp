#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "../linalg/ring.hpp"
#include "stepper_setup.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace nonlin = ansatz::nonlin;
namespace ode = ansatz::ode;
using Vector = Ring::Vector<double>;

constexpr ode::TimeStepperSettings settings{
    .end_time = 1, .time_step = 0.125, .method = ode::Method::backward_euler};
constexpr int entries = Ring::entries;
constexpr int components = Ring::components;

double start_value(int entry, int component) { return 1 + (0.1 * entry) + component; }

// The time derivative of a value, from those of the entries before and after it.
double derivative(double t, double before, double here, double after) {
  return before - here + (0.1 * std::sin(t) * here * after);
}

// All values after steps of these sizes, computed on this rank alone. Fixed-point iterations solve
// u = start + dt f(t, u), as the steps are short enough for that.
std::vector<double> reference(const std::vector<double>& sizes) {
  constexpr int size = entries * components;
  std::vector<double> u(size);
  for (int i = 0; i < size; ++i) {
    u[static_cast<std::size_t>(i)] = start_value(i / components, i % components);
  }
  double t = 0;
  for (const double dt : sizes) {
    t += dt;
    const std::vector<double> start = u;
    for (int iteration = 0; iteration < 200; ++iteration) {
      const std::vector<double> last = u;
      const auto value = [&](int k) { return last[static_cast<std::size_t>((k + size) % size)]; };
      for (int i = 0; i < size; ++i) {
        const auto place = static_cast<std::size_t>(i);
        u[place] = start[place] +
                   dt * derivative(t, value(i - components), value(i), value(i + components));
      }
    }
  }
  return u;
}

enum class Function {
  none,
  residual,
  jvp_setup,
  jvp,
  error_weights,
  residual_scale,
  limit,
  step,
  update_state,
  update_shift,
  precondition
};

// Where one function reports failures, after it did all its work: from a call on, for steps that
// are too long, and when the preconditioner is too old.
struct Fault {
  Function function = Function::none;
  int rank = 0;
  int call = 0;
  double above_dt = -1;
  std::size_t from_age = 0;
};

// Always due, or never.
struct Due {
  bool is_always;
  [[nodiscard]] bool is_due(const ode::StepStatistics&) const { return is_always; }
};

// The equation on a ring that is divided among the ranks. Every function exchanges messages.
class DividedRing {
 public:
  explicit DividedRing(bool some_ranks_empty, const Fault& fault = {})
      : ring_(some_ranks_empty), own_(ring_.owned(ring_.rank())), local_(own_), fault_(fault) {
    std::ranges::copy(ring_.ghosts(ring_.rank()), std::back_inserter(local_));
    for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
      u.owned_values()[i] = start_value(own_[i / components], static_cast<int>(i % components));
    }
    newton_.add_linear_solver(gmres_);
    stepper
        .add_implicit_residual([this](double t, const Vector& state, const Vector& u_dot, Vector& out) {
          state.refresh_ghosts();
          for (std::size_t i = 0; i < out.owned_values().size(); ++i) {
            const auto [before, here, after] = around(state, i);
            out.owned_values()[i] += u_dot.owned_values()[i] - derivative(t, before, here, after);
          }
          return check(Function::residual);
        })
        .add_jvp_setup([this](double, const Vector& state, const Vector&) {
          state.refresh_ghosts();
          return check(Function::jvp_setup);
        })
        .add_jvp([this](double t, const Vector& state, const Vector&, const Vector& v,
                        const Vector& v_dot, Vector& out) {
          v.refresh_ghosts();
          for (std::size_t i = 0; i < out.owned_values().size(); ++i) {
            const auto [before, here, after] = around(state, i);
            const auto [d_before, d_here, d_after] = around(v, i);
            out.owned_values()[i] += v_dot.owned_values()[i] - d_before + d_here -
                                     0.1 * std::sin(t) * (d_here * after + here * d_after);
          }
          return check(Function::jvp);
        })
        .add_error_weights([this](const Vector& state, Vector& weights) {
          state.refresh_ghosts();
          weights.set_error_weights(state, 1e-6, 1e-6);
          return check(Function::error_weights);
        })
        .add_residual_scale([this](double dt, const Vector& state, const Vector& weights, Vector& scale) {
          state.refresh_ghosts();
          scale += dt * weights;
          return check(Function::residual_scale);
        })
        .add_time_step_limit([this](double, const Vector& state, double&) {
          state.refresh_ghosts();
          return check(Function::limit);
        })
        .add_step_postprocessor([this](double, const Vector& state) {
          state.refresh_ghosts();
          return check(Function::step);
        })
        .add_postprocessor([this](double, const Vector&) -> ode::EvaluationResult {
          if (stepper.statistics().step > 0) { sizes.push_back(stepper.statistics().dt); }
          return core::ok();
        })
        .add_preconditioner(diagonal_, Due{fault.from_age == 0}, Due{fault.from_age == 0})
        .add_nonlinear_solver(newton_);
    ring_.connect(gmres_);
    ring_.connect(newton_);
    ring_.connect(stepper);
  }

  // Compares the state on this rank with that after the steps so far.
  void expect_state() const {
    const std::vector<double> want = reference(sizes);
    for (std::size_t i = 0; i < u.owned_values().size(); ++i) {
      const auto global = (static_cast<std::size_t>(own_[i / components]) * components) + (i % components);
      expect(approx(u.owned_values()[i], want[global], 1e-9))
          << "i=" << i << "steps=" << sizes.size();
    }
  }
  [[nodiscard]] int rank() const { return ring_.rank(); }

 private:
  // Ignores the neighbors, but waits for them.
  struct Diagonal {
    ode::EvaluationResult update_state(double, const Vector& state, const Vector& u_dot) {
      state.refresh_ghosts();
      u_dot.refresh_ghosts();
      return ring.check(Function::update_state);
    }
    ode::EvaluationResult update_shift(double new_shift) {
      shift = new_shift;
      std::ignore = ring.u.norm();  // needs all ranks
      return ring.check(Function::update_shift);
    }
    ode::EvaluationResult apply(const Vector& r, Vector& z) {
      r.refresh_ghosts();
      z = 1 / (1 + shift) * r;
      return ring.check(Function::precondition);
    }
    DividedRing& ring;
    double shift = 0;
  };

  // A value with those of the entries before and after it.
  [[nodiscard]] std::array<double, 3> around(const Vector& vector, std::size_t i) const {
    const int entry = own_[i / components];
    const auto value = [&](int other) {
      const auto place = std::ranges::find(local_, (other + entries) % entries) - local_.begin();
      return vector.values()[(static_cast<std::size_t>(place) * components) + (i % components)];
    };
    return {value(entry - 1), value(entry), value(entry + 1)};
  }

  ode::EvaluationResult check(Function called) {
    if (called == fault_.function and ++calls_ >= fault_.call and rank() == fault_.rank and
        stepper.statistics().dt > fault_.above_dt and
        stepper.statistics().steps_since_state_update >= fault_.from_age) {
      return core::recoverable(core::EvaluationError::invalid_state, "negative density");
    }
    return core::ok();
  }

  Ring ring_;
  std::vector<int> own_;    // the global numbers of the entries of this rank
  std::vector<int> local_;  // and then those of its ghosts
  Fault fault_;
  int calls_ = 0;  // of the function that fails
  Diagonal diagonal_{.ring = *this};
  linalg::Gmres<Vector> gmres_{{.start_from_zero = true}, ring_.layout()};
  nonlin::NewtonSolver<Vector> newton_{{}, ring_.layout()};

 public:
  std::vector<double> sizes;  // of all steps so far
  Vector u = ring_.create_vector<double>();
  ode::TimeStepper<Vector> stepper{settings, ring_.layout()};
};

// Whether all ranks have the same number.
bool is_same(double number) {
  std::vector<double> range{number, -number};
  core::comm::Mpi().max(range);
  return range[0] == -range[1];
}

const suite<"implicit steps on several ranks"> implicit_steps_mpi_suite = [] {
  tag("fn:ansatz::ode::TimeStepper::solve") / "implicit steps find the solution of one rank"_test =
      [](bool some_ranks_empty) {
        DividedRing divided(some_ranks_empty);
        expect(static_cast<bool>(divided.stepper.solve(divided.u))) << fatal;
        expect(that % divided.stepper.statistics().step == 8U);
        divided.expect_state();
      } | std::vector{false, true};

  tag("fn:ansatz::ode::TimeStepper::solve") /
      "all ranks see a failure in an implicit step"_test = [](Function function) {
    // The solver calls these several times in each step, and the others are called once.
    const bool is_of_solver = function == Function::residual or function == Function::jvp_setup or
                              function == Function::jvp or function == Function::precondition;
    const int last_call = is_of_solver ? 9 : 3;
    const int last_rank = core::comm::Mpi().size() - 1;
    for (const int bad_rank : std::set{0, last_rank}) {
      for (const int call : {1, last_call}) {
        DividedRing divided(false, {.function = function, .rank = bad_rank, .call = call});
        // It also fails for each smaller step.
        const FailedRun run = failed_run(divided.stepper, divided.u);
        const bool is_at_start = function == Function::error_weights or function == Function::limit;
        expect(that % run.is_fatal == not is_at_start)
            << "bad_rank=" << bad_rank << "call=" << call;
        const std::string expected =
            divided.rank() == bad_rank ? "negative density" : "rank " + std::to_string(bad_rank);
        expect(run.message.contains(expected)) << run.message;
        const ode::StepStatistics& statistics = divided.stepper.statistics();
        expect(is_same(static_cast<double>(statistics.step)));
        expect(is_same(static_cast<double>(statistics.implicit_residual_evaluations)));
        expect(that % statistics.time == static_cast<double>(statistics.step) * settings.time_step);
        if (not is_of_solver) {
          expect(that % statistics.step == static_cast<std::size_t>(call - 1));
        }
        divided.expect_state();
      }
    }
  } | std::vector{Function::residual,      Function::jvp_setup,      Function::jvp,
                  Function::error_weights, Function::residual_scale, Function::limit,
                  Function::step,          Function::update_state,   Function::update_shift,
                  Function::precondition};

  tag("fn:ansatz::ode::TimeStepper::solve") /
      "all ranks repeat an implicit step that failed on one"_test = [](Function function) {
    const int last_rank = core::comm::Mpi().size() - 1;
    for (const int bad_rank : std::set{0, last_rank}) {
      DividedRing divided(false, {.function = function, .rank = bad_rank, .above_dt = 0.1});
      expect(static_cast<bool>(divided.stepper.solve(divided.u)))
          << "bad_rank=" << bad_rank << fatal;
      const ode::StepStatistics& statistics = divided.stepper.statistics();
      expect(that % statistics.time == 1.0);
      expect(that % statistics.rejected_steps > 1U) << "when the steps have grown again";
      expect(is_same(static_cast<double>(statistics.step)));
      expect(is_same(static_cast<double>(statistics.rejected_steps)));
      expect(is_same(static_cast<double>(statistics.implicit_residual_evaluations)));
      divided.expect_state();
    }
  } | std::vector{Function::residual,       Function::jvp_setup,   Function::jvp,
                  Function::residual_scale, Function::step,        Function::update_state,
                  Function::update_shift,   Function::precondition};

  tag("fn:ansatz::ode::TimeStepper::add_preconditioner") /
      "all ranks update a preconditioner that is too old for one"_test = [](Function function) {
    const int last_rank = core::comm::Mpi().size() - 1;
    for (const int bad_rank : std::set{0, last_rank}) {
      DividedRing divided(false, {.function = function, .rank = bad_rank, .from_age = 3});
      expect(static_cast<bool>(divided.stepper.solve(divided.u)))
          << "bad_rank=" << bad_rank << fatal;
      const ode::StepStatistics& statistics = divided.stepper.statistics();
      expect(that % divided.sizes == std::vector<double>(8, 0.125)) << "no smaller step";
      expect(that % statistics.rejected_steps == 2U) << "in the fourth and the seventh step";
      expect(that % statistics.state_updates == 3U);
      expect(that % statistics.shift_updates == 3U);
      divided.expect_state();
    }
  } | std::vector{Function::residual, Function::jvp_setup, Function::jvp, Function::precondition};
};
}  // namespace
