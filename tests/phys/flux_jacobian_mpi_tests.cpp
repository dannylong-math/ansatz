// Products with the Jacobian of a nonlinear flux on several ranks.
#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include "../mesh/cartesian_checks.hpp"
#include "../mesh/function_space_checks.hpp"
#include "../mesh/ranks_checks.hpp"
#include "nonlinear_flux.hpp"
#include "ranks_and_one_rank.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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

// The product with the Jacobian of a nonlinear flux at a rough state.
template <class Case, core::Communication C>
std::vector<double> product(const mesh::CartesianBox<Case::dimension>& box,
                            const core::LayoutOptions& options, C communication) {
  constexpr int D = Case::dimension;
  using Basis = sbp::PolynomialOperator<sbp::Lobatto, std::size_t{Case::order} + 1>;
  const core::Context<core::backend::Serial, C> context(core::backend::Serial(),
                                                        std::move(communication));
  const mesh::CartesianMesh<D> cells(context.communication(), box);
  const mesh::FunctionSpace<D, mesh::ContinuousNodes<Case::order>> space(cells);
  core::MemoryRegistry registry(context);
  const linalg::Layout layout(registry.create_layout(space.shape(), options),
                              space.ghost_neighbors());
  phys::CellResidual residual(nonlinear_flux::Nonlinear<Basis, D, double>(cells.cell_size()), space,
                              layout);
  std::array<linalg::Vector<double, core::backend::Serial, C>, 5> vectors{
      layout.template create_vector<double>(core::Lifetime::persistent),
      layout.template create_vector<double>(core::Lifetime::persistent),
      layout.template create_vector<double>(core::Lifetime::persistent),
      layout.template create_vector<double>(core::Lifetime::persistent),
      layout.template create_vector<double>(core::Lifetime::persistent)};
  registry.connect(residual);
  registry.allocate();
  const NodeGrid<D> grid(box.cells, Case::order);
  auto& [u, u_dot, v, v_dot, out] = vectors;
  double factor = 1.1;
  for (auto& vector : vectors) {
    std::ranges::fill(vector.values(), 1000.0);  // ghosts are wrong until a pass refreshes them
    factor += 0.3;
    for_each_owned_value(cells, space, grid, [&](std::size_t here, std::size_t global) {
      vector.values()[here] = std::sin(factor * static_cast<double>(global));
    });
  }
  expect(static_cast<bool>(residual.jvp()(0.0, u, u_dot, v, v_dot, out)));
  return collect(context, cells, space, grid, out);
}

const suite<"Jacobians on several ranks"> flux_jacobian_mpi_suite = [] {
  tag("fn:ansatz::phys::CellResidual::jvp") / tag("fn:ansatz::phys::flux_jvp_pass") /
      "products with a Jacobian agree with one rank"_test = []<class Case>() {
        const auto box = box_with<Case::dimension>({7, 3, 2});
        const std::vector<double> got = run_with_every_sharing(
            [&](const core::LayoutOptions& options, const auto& communication) {
              return product<Case>(box, options, pretend(communication));
            },
            describe(box));
        constexpr double tolerance = 1e-11;
        expect_close(got, product<Case>(box, {}, core::comm::Single()), tolerance, describe(box));
      } | std::tuple<Case<1, 4>, Case<2, 3>, Case<3, 2>>{};
};
}  // namespace
