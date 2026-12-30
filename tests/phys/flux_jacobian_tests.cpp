// Jacobians of implicit residuals that Enzyme takes from the flux at a point, compared with
// differences of residuals.
#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/phys/advection_diffusion.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>

#include "nonlinear_flux.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace phys = ansatz::phys;
namespace sbp = ansatz::sbp;
namespace tensor = ansatz::tensor;
using nonlinear_flux::Nonlinear;

template <int Dimension, int Order, class Points = sbp::Lobatto, class Number = double>
struct Case {
  static constexpr int dimension = Dimension;
  static constexpr int order = Order;
  using T = Number;
  static constexpr auto nodes = std::size_t{Order} + 1;
  using Basis = tensor::LagrangeBasis<sbp::Lobatto, nodes, Points, nodes>;
};

// The product at one state on a small box whose cells have sides of different lengths, and what it
// should be: the difference quotient F(1) - F(-1) - (F(2) - F(-2)) / 8, times 2 / 3, where F(s) is
// the residual at (u + s v, u_dot + s v_dot). It has no error, as F is at most a cubic function.
struct Products {
  std::vector<double> got;
  std::vector<double> want;
  double residual_size = 0;
};
template <class C, class Physics>
Products compute(const auto& create_physics, bool hides_state = false) {
  constexpr int D = C::dimension;
  using T = C::T;
  mesh::CartesianBox<D> box{};
  std::copy_n(std::array<core::GlobalIndex, 3>{3, 2, 1}.begin(), D, box.cells.begin());
  std::copy_n(std::array{1.5, 1.4, 0.8}.begin(), D, box.upper.begin());
  const core::Context context;
  const mesh::CartesianMesh<D> cells(context.communication(), box);
  const mesh::FunctionSpace<D, mesh::ContinuousNodes<C::order>> space(cells);
  core::MemoryRegistry registry(context);
  const linalg::Layout layout(registry.create_layout(space.shape()));
  const auto create = [&] { return layout.template create_vector<T>(core::Lifetime::persistent); };
  linalg::Vector u = create();
  linalg::Vector u_dot = create();
  linalg::Vector v = create();
  linalg::Vector v_dot = create();
  linalg::Vector out = create();
  const Physics physics = create_physics(cells.cell_size());
  phys::CellResidual residual(physics, space, layout);
  registry.connect(residual);
  registry.allocate();

  const auto set = [](auto& x, double step, double at, double along) {
    for (std::size_t i = 0; i < x.owned_values().size(); ++i) {
      const double place = 1.7 * static_cast<double>(i);
      const double value = std::sin(at + place) + step * std::cos(along + 2 * place);
      x.owned_values()[i] = static_cast<T>(value);
    }
  };
  Products result;
  result.want.resize(out.owned_values().size());
  for (const auto& [step, factor] : {std::pair(1.0, 2.0 / 3), std::pair(-1.0, -2.0 / 3),
                                     std::pair(2.0, -1.0 / 12), std::pair(-2.0, 1.0 / 12)}) {
    set(u, step, 0.1, 0.5);
    set(u_dot, step, 0.7, 0.9);
    expect(static_cast<bool>(residual(0.0, u, u_dot, out)));
    for (std::size_t i = 0; i < result.want.size(); ++i) {
      const double value = out.owned_values()[i];
      result.want[i] += factor * value;
      result.residual_size = std::max(result.residual_size, std::abs(value));
    }
  }
  set(u, 0, 0.1, 0.5);
  set(u_dot, 0, 0.7, 0.9);
  if (hides_state) { std::ranges::fill(u.values(), std::numeric_limits<T>::quiet_NaN()); }
  for (const auto& [x, along] : {std::pair(&v, 0.5), std::pair(&v_dot, 0.9)}) {
    for (std::size_t i = 0; i < x->owned_values().size(); ++i) {
      x->owned_values()[i] = static_cast<T>(std::cos(along + 3.4 * static_cast<double>(i)));
    }
  }
  std::ranges::fill(out.values(), T(100));
  expect(static_cast<bool>(residual.jvp()(0.0, u, u_dot, v, v_dot, out)));
  result.got.assign(out.owned_values().begin(), out.owned_values().end());
  return result;
}

void expect_equal(const Products& products, bool is_single) {
  expect(that % products.residual_size > 0.01) << "there is something to compare";
  const double tolerance = (is_single ? 1e-5 : 1e-13) * products.residual_size;
  for (std::size_t i = 0; i < products.got.size(); ++i) {
    expect(approx(products.got[i], products.want[i], tolerance)) << "node" << i;
  }
}

const suite<"Jacobians of fluxes"> flux_jacobian_suite = [] {
  tag("fn:ansatz::phys::AdvectionDiffusion") / tag("fn:ansatz::phys::CellResidual::jvp") /
      "that of advection-diffusion does not depend on the state"_test = []<class C>() {
        using Physics = phys::AdvectionDiffusion<typename C::Basis, C::dimension, typename C::T>;
        const auto create = [](const auto& cell_size) {
          phys::AdvectionDiffusionParameters<C::dimension> parameters{.velocity = {},
                                                                      .diffusivity = 0.3};
          std::copy_n(std::array{1.0, -0.7, 0.4}.begin(), C::dimension,
                      parameters.velocity.begin());
          return Physics(parameters, cell_size);
        };
        expect_equal(compute<C, Physics>(create, true), std::same_as<typename C::T, float>);
      } | std::tuple<Case<1, 1>, Case<1, 2>, Case<1, 3>, Case<1, 4>, Case<2, 1>, Case<2, 2>,
                     Case<2, 3>, Case<2, 4>, Case<3, 1>, Case<3, 2>, Case<3, 3>, Case<3, 4>,
                     Case<2, 3, sbp::Gauss>, Case<2, 2, sbp::Lobatto, float>>{};

  tag("fn:ansatz::phys::flux_jvp_pass") / tag("fn:ansatz::phys::CellResidual::jvp") /
      "that of a nonlinear flux is taken at the state"_test = []<class C>() {
        using Physics = Nonlinear<typename C::Basis, C::dimension, typename C::T>;
        const auto create = [](const auto& cell_size) { return Physics(cell_size); };
        expect_equal(compute<C, Physics>(create), std::same_as<typename C::T, float>);
      } | std::tuple<Case<1, 4>, Case<2, 3>, Case<3, 2>, Case<2, 2, sbp::Gauss>,
                     Case<2, 1, sbp::Lobatto, float>>{};
};
}  // namespace
