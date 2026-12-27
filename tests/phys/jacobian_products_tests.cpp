// Products with the Jacobian of an implicit residual.
#include <boost/ut.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/ode/callbacks.hpp>
#include <ansatz/phys/concepts.hpp>

#include "quadratic_diffusion.hpp"

#include <cstddef>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace ode = ansatz::ode;
namespace phys = ansatz::phys;
using quadratic_diffusion::Problem;
using quadratic_diffusion::product;
using quadratic_diffusion::rates;
using quadratic_diffusion::states;
using quadratic_diffusion::times;
using quadratic_diffusion::Vector;
using In = std::span<const Vector>;
using Product = decltype(std::declval<Problem::Residual&>().jvp());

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

const suite<"products with the Jacobian"> jacobian_products_suite = [] {
  tag("fn:ansatz::phys::CellResidual::jvp") / "is the derivative at one state"_test = [] {
    Problem problem;
    auto jvp = problem.residual.jvp();
    for (const std::size_t k : std::views::iota(0UZ, times.size())) {
      for (std::size_t direction = 0; direction < 2; ++direction) {
        expect(static_cast<bool>(jvp(times[k], problem.u[k], problem.u_dot[k], problem.u[direction],
                                     problem.u_dot[direction], problem.out[k])));
        expect(that % Problem::values(problem.out[k]) ==
               product(times[k], states[k], states[direction], rates[direction]))
            << "state" << k << "direction" << direction;
      }
    }
  };

  tag("fn:ansatz::phys::CellResidual::jvp") / "computes all nodes of a slab in one call"_test = [] {
    Problem problem;
    const std::span<const double> t(times);
    expect(static_cast<bool>(problem.residual.jvp()(t, In(problem.u), In(problem.u_dot),
                                                    In(problem.u_dot), In(problem.u),
                                                    std::span<Vector>(problem.out))));
    for (const std::size_t k : std::views::iota(0UZ, times.size())) {
      expect(that % Problem::values(problem.out[k]) == product(times[k], states[k], rates[k], states[k]))
          << "node" << k;
    }
    expect(throws<core::FatalError>([&] {
      problem.residual
          .jvp()(t, In(problem.u), In(problem.u_dot), In(problem.u_dot).first(2), In(problem.u),
                 std::span<Vector>(problem.out))
          .ignore();
    })) << "one vector is missing";
  };
};
}  // namespace
