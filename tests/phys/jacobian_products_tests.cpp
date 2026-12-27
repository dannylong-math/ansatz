// Products with the Jacobian of an implicit residual, whose setup keeps data for the state.
#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/concepts.hpp>
#include <ansatz/phys/steps.hpp>

#include "quadratic_diffusion.hpp"

#include <algorithm>
#include <cstddef>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace mesh = ansatz::mesh;
namespace ode = ansatz::ode;
namespace phys = ansatz::phys;
using core::EvaluationError;
using quadratic_diffusion::Problem;
using quadratic_diffusion::product;
using quadratic_diffusion::rates;
using quadratic_diffusion::states;
using quadratic_diffusion::times;
using quadratic_diffusion::Vector;
using In = std::span<const Vector>;
using Setup = decltype(std::declval<Problem::Residual&>().jvp_setup());
using Product = decltype(std::declval<Problem::Residual&>().jvp());

static_assert(ode::JacobianVectorProductSetup<Setup, Vector>);
static_assert(ode::SlabJacobianVectorProductSetup<Setup, Vector>);
static_assert(ode::JacobianVectorProduct<Product, Vector>);
static_assert(ode::SlabJacobianVectorProduct<Product, Vector>);

// Products need steps for them.
struct WithoutProducts {
  using Method = quadratic_diffusion::Method;
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 2;

  [[nodiscard]] static auto auxiliary_fields() { return Method::auxiliary_fields(); }
  [[nodiscard]] static auto implicit_residual_steps(double t) {
    return Method::implicit_residual_steps(t);
  }
  static void jvp_steps() {}
};
static_assert(not phys::CellPhysics<WithoutProducts>);

// The same method with a preparation, which fails as often as a number says. Its products read the
// factors from a field on another space, which has values of its own for each cell.
struct Prepared {};
struct FactorOfCell {};
struct NodesOfCell {
  static constexpr int end_nodes = 0;
  static constexpr int inner_nodes = 2;
};
struct Copy {
  EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [factor] = in;
    out[0] = factor[0];
    out[1] = factor[1];
    return EvaluationError::none;
  }
};
struct FailsToPrepare {
  using Method = quadratic_diffusion::Method;
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 2;
  int* failures;
  const mesh::FunctionSpace<1, NodesOfCell>* nodes_of_cells;

  [[nodiscard]] auto auxiliary_fields() const {
    return std::tuple_cat(Method::auxiliary_fields(),
                          std::tuple(phys::auxiliary_field(Prepared()),
                                     phys::auxiliary_field(FactorOfCell(), *nodes_of_cells)));
  }
  [[nodiscard]] auto setup_steps() const {
    return std::tuple(phys::field_operation(
        [failures = failures](Vector& /*out*/) -> core::Result<void, EvaluationError> {
          if (*failures == 0) { return core::ok(); }
          --*failures;
          return core::recoverable(EvaluationError::other, "no");
        },
        phys::reads(), Prepared()));
  }
  [[nodiscard]] static auto implicit_residual_steps(double t) {
    return Method::implicit_residual_steps(t);
  }
  [[nodiscard]] static auto jvp_setup_steps(double t) {
    return std::tuple_cat(Method::jvp_setup_steps(t),
                          std::tuple(phys::cell_pass<core::Combine::add>(
                              Copy(), phys::reads(quadratic_diffusion::Factor()), FactorOfCell())));
  }
  [[nodiscard]] static auto jvp_steps(double t) {
    return std::tuple(phys::cell_pass<core::Combine::add>(
        quadratic_diffusion::ProductKernel{t},
        phys::reads(phys::field::state_change, phys::field::time_derivative_change, FactorOfCell()),
        phys::field::output));
  }
};

const suite<"products with the Jacobian"> jacobian_products_suite = [] {
  tag("fn:ansatz::phys::CellResidual::jvp") / tag("fn:ansatz::phys::CellResidual::jvp_setup") /
      "a product uses the state of the last setup"_test = [] {
        Problem problem;
        auto setup = problem.residual.jvp_setup();
        auto jvp = problem.residual.jvp();
        for (const std::size_t k : std::views::iota(0UZ, times.size())) {
          expect(static_cast<bool>(setup(times[k], problem.u[k], problem.u_dot[k])));
          // Solvers compute residuals of other states between a setup and its products.
          expect(static_cast<bool>(
              problem.residual(times[k], problem.u[2 - k], problem.u_dot[k], problem.out[k])));
          for (std::size_t direction = 0; direction < 2; ++direction) {
            expect(static_cast<bool>(jvp(times[k], problem.u[k], problem.u_dot[k],
                                         problem.u[direction], problem.u_dot[direction],
                                         problem.out[k])));
            expect(that % Problem::values(problem.out[k]) ==
                   product(times[k], states[k], states[direction], rates[direction]))
                << "state" << k << "direction" << direction;
          }
        }
      };

  tag("fn:ansatz::phys::CellResidual::jvp") / tag("fn:ansatz::phys::CellResidual::jvp_setup") /
      "one setup serves all products at the nodes of a slab"_test = [] {
        Problem problem(3);
        auto setup = problem.residual.jvp_setup();
        auto jvp = problem.residual.jvp();
        const std::span<const double> t(times);
        expect(static_cast<bool>(setup(t, In(problem.u), In(problem.u_dot))));
        for (int call = 0; call < 2; ++call) {
          expect(static_cast<bool>(jvp(t, In(problem.u), In(problem.u_dot), In(problem.u_dot),
                                       In(problem.u), std::span<Vector>(problem.out))));
          for (const std::size_t k : std::views::iota(0UZ, times.size())) {
            expect(that % Problem::values(problem.out[k]) ==
                   product(times[k], states[k], rates[k], states[k]))
                << "node" << k << "call" << call;
          }
        }
      };

  tag("fn:ansatz::phys::CellResidual::jvp_setup") /
      "a failure does not stop other nodes"_test = [] {
    Problem problem(3);
    problem.u[0].values()[1] = -1;
    const std::span<const double> t(times);
    const auto result = problem.residual.jvp_setup()(t, In(problem.u), In(problem.u_dot));
    expect(not static_cast<bool>(result)) << fatal;
    expect(result.error().error_code == EvaluationError::invalid_state);
    // The stepper can ask for a product before it knows of the failure.
    expect(static_cast<bool>(problem.residual.jvp()(t, In(problem.u), In(problem.u_dot),
                                                    In(problem.u_dot), In(problem.u),
                                                    std::span<Vector>(problem.out))));
    expect(that % Problem::values(problem.out[2]) ==
           product(times[2], states[2], rates[2], states[2]));
  };

  tag("fn:ansatz::phys::CellResidual::jvp") / "rejects products without a setup"_test = [] {
    Problem problem(2);
    const auto prepare = [&](std::size_t nodes) {
      expect(static_cast<bool>(problem.residual.jvp_setup()(
          std::span<const double>(times).first(nodes), In(problem.u).first(nodes),
          In(problem.u_dot).first(nodes))));
    };
    const auto multiply = [&](std::size_t nodes) {
      expect(static_cast<bool>(problem.residual.jvp()(std::span<const double>(times).first(nodes),
                                   In(problem.u).first(nodes), In(problem.u_dot).first(nodes),
                                   In(problem.u).first(nodes), In(problem.u_dot).first(nodes),
                                   std::span<Vector>(problem.out).first(nodes))));
    };
    expect(throws<core::FatalError>([&] { multiply(1); })) << "no setup yet";
    prepare(1);
    expect(nothrow([&] { multiply(1); }));
    expect(throws<core::FatalError>([&] { multiply(2); })) << "a setup for fewer nodes";
    prepare(2);
    expect(nothrow([&] { multiply(2); }));
    expect(throws<core::FatalError>([&] { prepare(3); })) << "more nodes than there is memory for";

    // What the setup computed does not fit another mesh.
    problem.residual.replace_physics(quadratic_diffusion::Method());
    expect(throws<core::FatalError>([&] { multiply(1); })) << "other physics";
    prepare(2);
    problem.space = Problem::LinearSpace({problem.context.communication(), {.cells = {4}}});
    problem.registry.resize(problem.layout, problem.space.shape(),
                            []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {});
    expect(throws<core::FatalError>([&] { multiply(1); })) << "another size";
    prepare(2);
    expect(nothrow([&] { multiply(2); }));
  };

  // Solvers may ask for a product also after a setup that failed.
  tag("fn:ansatz::phys::CellResidual::jvp") / tag("fn:ansatz::phys::CellResidual::jvp_setup") /
      "products fail as long as the method could not prepare"_test = [] {
        Problem problem;
        int failures = 1;
        const mesh::FunctionSpace<1, NodesOfCell> nodes_of_cells(
            {problem.context.communication(), {.cells = {Problem::size}}});
        phys::CellResidual residual(FailsToPrepare{&failures, &nodes_of_cells}, problem.space,
                                    problem.layout, 3);
        problem.registry.connect(residual);
        problem.registry.allocate();
        const std::span<const double> t(times);
        const auto prepare = [&] {
          return static_cast<bool>(residual.jvp_setup()(t, In(problem.u), In(problem.u_dot)));
        };
        const auto multiply = [&] {
          return static_cast<bool>(residual.jvp()(t, In(problem.u), In(problem.u_dot),
                                                  In(problem.u_dot), In(problem.u),
                                                  std::span<Vector>(problem.out)));
        };
        expect(not prepare());
        expect(not multiply()) << "there are no data for it";
        expect(prepare());
        expect(multiply());
        for (const std::size_t k : std::views::iota(0UZ, times.size())) {
          expect(that % Problem::values(problem.out[k]) ==
                 product(times[k], states[k], rates[k], states[k]))
              << "node" << k;
        }
      };

  tag("fn:ansatz::phys::CellResidual") / "rejects a slab without nodes"_test = [] {
    expect(throws<core::FatalError>([] { const Problem problem(0); }));
  };
};
}  // namespace
