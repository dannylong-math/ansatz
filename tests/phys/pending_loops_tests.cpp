// Residuals of a program whose loops nobody waits for.
#include <boost/ut.hpp>
#include <ansatz/core/alpaka.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/block_basis.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/gmres.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/nonlin/newton_solver.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/ode/time_stepper.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/concepts.hpp>
#include <ansatz/phys/conjugate_gradient_preconditioner.hpp>
#include <ansatz/phys/steps.hpp>

#include "../held_alpaka.hpp"

#include <functional>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace nonlin = ansatz::nonlin;
namespace ode = ansatz::ode;
namespace phys = ansatz::phys;
using core::EvaluationError;
using core::LocalIndex;
using phys::field::output;
using phys::field::state;
using phys::field::state_change;
using phys::field::time_derivative;
using phys::field::time_derivative_change;
using Result = core::Result<void, EvaluationError>;
using Space = mesh::FunctionSpace<1, mesh::ContinuousNodes<1>>;
using Early = core::backend::Alpaka<alpaka::queueKind::NonBlocking>;

const double* data(const auto& vector) { return vector.owned_values().data(); }

// Starts to set each value to `value(index)`, and does not wait.
void start_to_set(auto& vector, const auto& value) {
  vector.layout().context().backend().for_each(
      {.begin = 0, .end = static_cast<LocalIndex>(vector.owned_values().size())},
      [value, to = vector.owned_values().data()](LocalIndex i) { to[i] = value(i); });
}
void start_to_add(double factor, const auto& from, auto& to) {
  start_to_set(to, [factor, x = data(from), y = data(to)](LocalIndex i) {
    return y[i] + factor * x[i];
  });
}

struct Differences {
  EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [u] = in;
    out[0] = u[0] - u[1];
    out[1] = u[1] - u[0];
    return EvaluationError::none;
  }
};

struct Common {
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 2;
};

struct OnePass : Common {
  [[nodiscard]] static auto auxiliary_fields() { return std::tuple(); }
  [[nodiscard]] static auto explicit_residual_steps() {
    return std::tuple(
        phys::cell_pass<core::Combine::add>(Differences(), phys::reads(state), output));
  }
};

// Starts with an operation instead of a pass.
struct OneOperation : Common {
  [[nodiscard]] static auto auxiliary_fields() { return std::tuple(); }
  [[nodiscard]] static auto explicit_residual_steps() {
    return std::tuple(phys::field_operation(
        [](const auto& u, auto& out) -> Result {
          start_to_add(-1, u, out);
          return core::ok();
        },
        phys::reads(state), output));
  }
};

// The first step reads the field of the last residual, which the second one replaces.
struct Last {};
struct Lagged : Common {
  [[nodiscard]] static auto auxiliary_fields() { return std::tuple(phys::auxiliary_field(Last())); }
  [[nodiscard]] static auto explicit_residual_steps() {
    return std::tuple(
        phys::field_operation(
            [](const auto& last, auto& out) -> Result {
              start_to_add(0.5, last, out);
              return core::ok();
            },
            phys::reads(Last()), output),
        phys::cell_pass<core::Combine::add>(Differences(), phys::reads(state), Last()),
        phys::cell_pass<core::Combine::add>(Differences(), phys::reads(Last()), output));
  }
};

// The state and its derivative after steps whose loops are the program's own.
template <class Physics, core::Backend B>
std::vector<double> run_euler() {
  const core::Context context{B()};
  const mesh::CartesianMesh<1> cells(context.communication(), {.cells = {7}});
  const Space space(cells);
  core::MemoryRegistry registry(context);
  const linalg::Layout layout(registry.create_layout(space.shape()), space.ghost_neighbors());
  auto u = layout.template create_vector<double>(core::Lifetime::persistent);
  auto u_dot = layout.template create_vector<double>(core::Lifetime::scratch);
  phys::CellResidual residual(Physics(), space, layout);
  registry.connect(residual);
  registry.allocate();
  double number = 0;
  for (double& value : u.owned_values()) {
    value = number * number;
    ++number;
  }
  for (int step = 0; step < 4; ++step) {
    expect(static_cast<bool>(residual(0, u, u_dot)));
    start_to_add(-0.1, std::as_const(u_dot), u);
  }
  context.backend().wait();
  std::vector<double> result(u.owned_values().begin(), u.owned_values().end());
  result.append_range(u_dot.owned_values());
  return result;
}

// `run` is called with a backend.
void expect_like_serial(const auto& run, int repetitions = 20) {
  const std::vector<double> want = run(core::backend::Serial());
  expect(that % want[1] != 1.0) << "the state changes";
  expect(that % run(HeldAlpaka()) == want);
  for (int repetition = 0; repetition < repetitions; ++repetition) {
    expect(that % run(Early()) == want) << "repetition" << repetition;
  }
}

// 0.1 u' + 2 u[i] - u[i - 1] - u[i + 1] + u^3 = 0. Every list of steps starts loops that nobody
// waits for, and the preparations consist only of such loops.
struct Mass {};
struct Slope {};
struct Diffusion : Common {
  [[nodiscard]] static auto auxiliary_fields() {
    return std::tuple(phys::auxiliary_field(Mass()), phys::auxiliary_field(Slope()));
  }
  [[nodiscard]] static auto setup_steps() {
    return std::tuple(phys::field_operation(
        [](auto& mass) -> Result {
          start_to_set(mass, [](LocalIndex /*i*/) { return 0.1; });
          return core::ok();
        },
        phys::reads(), Mass()));
  }
  [[nodiscard]] static auto implicit_residual_steps() {
    return std::tuple(
        phys::cell_pass<core::Combine::add>(Differences(), phys::reads(state), output),
        phys::field_operation(
            [](const auto& mass, const auto& u, const auto& u_dot, auto& out) -> Result {
              start_to_set(out, [m = data(mass), x = data(u), y = data(u_dot),
                                 z = data(out)](LocalIndex i) {
                return z[i] + m[i] * y[i] + x[i] * x[i] * x[i];
              });
              return core::ok();
            },
            phys::reads(Mass(), state, time_derivative), output));
  }
  [[nodiscard]] static auto jvp_setup_steps() {
    return std::tuple(phys::field_operation(
        [](const auto& u, auto& slope) -> Result {
          start_to_set(slope, [x = data(u)](LocalIndex i) { return 3 * x[i] * x[i]; });
          return core::ok();
        },
        phys::reads(state), Slope()));
  }
  [[nodiscard]] static auto jvp_steps() {
    return std::tuple(
        phys::cell_pass<core::Combine::add>(Differences(), phys::reads(state_change), output),
        phys::field_operation(
            [](const auto& mass, const auto& slope, const auto& v, const auto& v_dot,
               auto& out) -> Result {
              start_to_set(out, [m = data(mass), s = data(slope), x = data(v), y = data(v_dot),
                                 z = data(out)](LocalIndex i) {
                return z[i] + m[i] * y[i] + s[i] * x[i];
              });
              return core::ok();
            },
            phys::reads(Mass(), Slope(), state_change, time_derivative_change), output));
  }
  [[nodiscard]] static auto mass_inverse_steps() {
    return std::tuple(phys::field_operation(
        [](const auto& mass, const auto& r, auto& out) -> Result {
          start_to_set(out, [m = data(mass), x = data(r)](LocalIndex i) { return x[i] / m[i]; });
          return core::ok();
        },
        phys::reads(Mass(), state), output));
  }
};

// The state after implicit steps, each followed by a loop of the program.
template <core::Backend B>
std::vector<double> run_implicit(ode::Method method) {
  using Vector = linalg::Vector<double, B>;
  constexpr int nodes = 2;
  const core::Context context{B()};
  const mesh::CartesianMesh<1> cells(context.communication(), {.cells = {7}});
  const Space space(cells);
  core::MemoryRegistry registry(context);
  const linalg::Layout layout(registry.create_layout(space.shape()), space.ghost_neighbors());
  auto u = layout.template create_vector<double>(core::Lifetime::persistent);
  phys::CellResidual residual(Diffusion(), space, layout, nodes);
  phys::CellResidual simpler(Diffusion(), space, layout);
  phys::ConjugateGradientPreconditioner preconditioner({}, simpler, layout);
  ode::TimeStepper<Vector> stepper({.end_time = 0.1,
                                    .time_step = 0.02,
                                    .method = method,
                                    .slab_nodes = nodes,
                                    .relative_tolerance = 1e-6,
                                    .absolute_tolerance = 1e-6},
                                   layout);
  linalg::Gmres<linalg::BlockVector<Vector>> gmres({.start_from_zero = true},
                                                   stepper.slab_layout());
  nonlin::NewtonSolver<linalg::BlockVector<Vector>> newton({}, stepper.slab_layout());
  newton.add_linear_solver(gmres);
  stepper.template add_implicit_residual<ode::Overwrite>(std::ref(residual))
      .add_jvp_setup(residual.jvp_setup())
      .template add_jvp<ode::Overwrite>(residual.jvp())
      .add_nonlinear_solver(newton)
      .add_preconditioner(preconditioner)
      .add_step_postprocessor([](double /*t*/, Vector& solution) -> Result {
        start_to_set(solution, [x = data(solution)](LocalIndex i) { return 0.9 * x[i]; });
        return core::ok();
      });
  registry.connect(residual);
  registry.connect(simpler);
  registry.connect(preconditioner);
  registry.connect(gmres);
  registry.connect(newton);
  registry.connect(stepper);
  registry.allocate();
  start_to_set(u, [](LocalIndex i) { return 0.1 * i; });
  expect(static_cast<bool>(stepper.solve(u)));
  context.backend().wait();
  std::vector<double> result(u.owned_values().begin(), u.owned_values().end());
  result.push_back(static_cast<double>(newton.last_statistics().linear_iterations));
  return result;
}

const suite<"residuals and pending loops"> pending_loops_suite = [] {
  tag("fn:ansatz::phys::CellResidual") /
      "a loop still reads the last result when a pass replaces it"_test = [] {
        expect_like_serial([]<class B>(B) { return run_euler<OnePass, B>(); });
      };
  tag("fn:ansatz::phys::CellResidual") /
      "a loop still reads the last result when an operation replaces it"_test = [] {
        expect_like_serial([]<class B>(B) { return run_euler<OneOperation, B>(); });
      };
  tag("fn:ansatz::phys::CellResidual") /
      "the loop of a step still reads a field that the next step replaces"_test = [] {
        expect_like_serial([]<class B>(B) { return run_euler<Lagged, B>(); });
      };
  tag("fn:ansatz::phys::ConjugateGradientPreconditioner") / tag("fn:ansatz::phys::CellResidual") /
      tag("fn:ansatz::ode::TimeStepper::solve") /
      "implicit steps whose functions start loops"_test = [](ode::Method method) {
        expect_like_serial([&]<class B>(B) { return run_implicit<B>(method); }, 3);
      } | std::vector{ode::Method::backward_euler, ode::Method::radau_slab};
};
}  // namespace
