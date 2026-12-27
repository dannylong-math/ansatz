// Residuals of equations in the form F(t, u, u') = 0.
#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/phys/concepts.hpp>

#include "quadratic_diffusion.hpp"

#include <cstddef>
#include <functional>
#include <span>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace ode = ansatz::ode;
namespace phys = ansatz::phys;
using core::EvaluationError;
using quadratic_diffusion::Problem;
using quadratic_diffusion::rates;
using quadratic_diffusion::states;
using quadratic_diffusion::times;
using quadratic_diffusion::Vector;
using Residual = quadratic_diffusion::Problem::Residual;

// A method without an explicit residual is physics too, but cannot give one.
static_assert(phys::CellPhysics<quadratic_diffusion::Method>);
static_assert(not ode::ExplicitResidual<Residual, Vector>);
static_assert(ode::ImplicitResidual<Residual, Vector>);
static_assert(ode::SlabImplicitResidual<Residual, Vector>);
static_assert(ode::SlabImplicitResidual<std::reference_wrapper<Residual>, Vector>);

// A list that can only be created by a physics that is not constant is a mistake.
struct NotConst {
  using Method = quadratic_diffusion::Method;
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 2;
  int calls = 0;

  [[nodiscard]] static auto auxiliary_fields() { return Method::auxiliary_fields(); }
  [[nodiscard]] auto implicit_residual_steps(double t) {
    ++calls;
    return Method::implicit_residual_steps(t);
  }
  [[nodiscard]] static auto explicit_residual_steps() { return std::tuple(); }
};
static_assert(not phys::CellPhysics<NotConst>);

const suite<"implicit residual"> implicit_residual_suite = [] {
  tag("fn:ansatz::phys::CellResidual") / "takes the state and its time derivative"_test = [] {
    Problem problem;
    for (const std::size_t node : std::views::iota(0UZ, times.size())) {
      expect(static_cast<bool>(problem.residual(times[node], problem.u[node], problem.u_dot[node],
                                                problem.out[node])));
      expect(that % Problem::values(problem.out[node]) ==
             quadratic_diffusion::residual(times[node], states[node], rates[node]))
          << "state" << node;
    }
  };

  tag("fn:ansatz::phys::CellResidual") / "computes all nodes of a slab in one call"_test = [] {
    Problem problem;
    expect(static_cast<bool>(problem.residual(std::span<const double>(times),
                                              std::span<const Vector>(problem.u),
                                              std::span<const Vector>(problem.u_dot),
                                              std::span<Vector>(problem.out))));
    for (const std::size_t node : std::views::iota(0UZ, times.size())) {
      expect(that % Problem::values(problem.out[node]) ==
             quadratic_diffusion::residual(times[node], states[node], rates[node]))
          << "node" << node;
    }
  };

  tag("fn:ansatz::phys::CellResidual") / "computes the other nodes after a failure"_test = [] {
    Problem problem;
    problem.u[0].values()[2] = -1;
    const auto result = problem.residual(
        std::span<const double>(times), std::span<const Vector>(problem.u),
        std::span<const Vector>(problem.u_dot), std::span<Vector>(problem.out));
    expect(not static_cast<bool>(result)) << fatal;
    expect(result.error().error_code == EvaluationError::invalid_state);
    expect(that % Problem::values(problem.out[2]) ==
           quadratic_diffusion::residual(times[2], states[2], rates[2]));
  };

  tag("fn:ansatz::phys::CellResidual") / "rejects vectors that do not fit"_test = [] {
    Problem problem;
    const linalg::Layout<> other(problem.registry.create_layout({.owned = Problem::size}));
    Vector wrong = other.create_vector<double>(core::Lifetime::scratch);
    problem.registry.allocate();
    Vector& u = problem.u[0];
    Vector& out = problem.out[0];
    expect(throws<core::FatalError>([&] { problem.residual(0.0, wrong, u, out).ignore(); }));
    expect(throws<core::FatalError>([&] { problem.residual(0.0, u, wrong, out).ignore(); }));
    expect(throws<core::FatalError>([&] { problem.residual(0.0, u, u, wrong).ignore(); }));
    expect(throws<core::FatalError>([&] {
      const auto two_times = std::span<const double>(times).first(2);
      problem
          .residual(two_times, std::span<const Vector>(problem.u),
                    std::span<const Vector>(problem.u_dot), std::span<Vector>(problem.out))
          .ignore();
    })) << "fewer times than vectors";
  };
};
}  // namespace
