// The code shown in website/src/content/docs/guides/tensor.mdx, between the markers //! [tag]. The
// Jacobian is in tensor_derivatives_tests.cpp.

#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>

#include <algorithm>
#include <cstddef>
#include <vector>
//! [evaluator]
#include <ansatz/core/simd.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>

namespace core = ansatz::core;
namespace eval = ansatz::tensor::eval;
namespace sbp = ansatz::sbp;
namespace tensor = ansatz::tensor;

using Real = core::Simd<double, 4>; // four cells at once

// Polynomials through 3 nodes, integrated with 4 points, along each of 2 directions.
using Basis = tensor::LagrangeBasis<sbp::Lobatto, 3, sbp::Gauss, 4>;
using InCells = tensor::CellEvaluator<Basis, 2, 1, Real>; // for a field with 1 component
//! [evaluator]

//! [kernel]
// Diffusion, and decay with the rate u^2.
template <class Evaluator> struct Residual {
  using Scratch = Evaluator::template Fields<eval::value + eval::gradient>;
  Evaluator evaluator;
  double diffusivity;

  core::EvaluationError operator()(const auto& /*batch*/, const auto& in, Scratch& fields,
                                   auto& out) const {
    const auto& [u] = in;
    evaluator.evaluate(u, fields);
    evaluator.for_each_point(fields, [this](const Scratch::Input& at_point) {
      const auto value = at_point.value();
      typename Scratch::Output result;
      result.set_source(value.dot(value) * value);
      result.set_flux(diffusivity * at_point.gradient());
      return result;
    });
    evaluator.integrate(eval::value + eval::gradient, fields, out);
    return core::EvaluationError::none;
  }
};
//! [kernel]

//! [pass]
#include <ansatz/core/run_pass.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>

#include <tuple>

using Mesh = ansatz::mesh::CartesianMesh<2>;
using Space = ansatz::mesh::FunctionSpace<2, ansatz::mesh::ContinuousNodes<2>>;
using Vector = ansatz::linalg::Vector<double>;

core::Result<void, core::EvaluationError>
add_residual(const core::Context<>& context, const Mesh& mesh, const Space& space,
             core::KernelScratch<Residual<InCells>>& scratch, const Vector& u, Vector& residual) {
  const Residual<InCells> kernel{.evaluator = InCells(mesh.cell_size()), .diffusivity = 0.1};
  return core::run_pass(context, space.batches<Real::size>(), kernel, scratch,
                        std::tuple{core::gather_from(u, space.index_map())},
                        core::scatter_into<core::Combine::add>(residual, space.index_map()));
}
//! [pass]

//! [sum]
// The integral of u^2 over each cell.
template <class Evaluator> struct Energy {
  using Scratch = Evaluator::template Fields<eval::value>;
  Evaluator evaluator;

  core::EvaluationError operator()(const auto& /*batch*/, const auto& in, Scratch& fields,
                                   auto& out) const {
    const auto& [u] = in;
    evaluator.evaluate(u, fields);
    out[0] = evaluator.sum([&](std::size_t q) {
      const auto value = fields.value(q);
      return evaluator.weight(q) * value.dot(value);
    });
    return core::EvaluationError::none;
  }
};
//! [sum]

//! [points]
#include <ansatz/tensor/point_evaluator.hpp>

#include <array>
#include <span>
#include <type_traits>

using InCutCells = tensor::PointEvaluator<Basis, 2, 1, Real, 32>; // at most 32 points

// The points of one cell, and their weights as parts of the volume of the whole cell.
struct CellPoints {
  std::vector<std::array<double, 2>> places; // from 0 to 1 along each direction
  std::vector<double> weights;
};

// Runs a kernel in cells with points of their own.
template <class CreateKernel> struct CutCells {
  using Kernel = std::invoke_result_t<const CreateKernel&, const InCutCells&>;
  struct Scratch {
    std::array<InCutCells::Place, InCutCells::max_point_count> places;
    std::array<Real, InCutCells::max_point_count> weights;
    Kernel::Scratch fields;
  };
  std::array<double, 2> cell_size;
  std::span<const CellPoints> points; // of each cell
  CreateKernel create_kernel;         // makes the kernel from an evaluator

  core::EvaluationError operator()(const auto& batch, const auto& in, Scratch& scratch,
                                   auto& out) const {
    const auto of_lane = [&](int lane) -> const CellPoints& {
      return points[static_cast<std::size_t>(batch[lane])];
    };
    std::size_t count = 0;
    for (int lane = 0; lane < Real::size; ++lane) {
      count = std::max(count, of_lane(lane).weights.size());
    }
    for (std::size_t q = 0; q < count; ++q) {
      for (std::size_t d = 0; d < 2; ++d) {
        scratch.places[q][d] = Real([&](int lane) {
          const auto& places = of_lane(lane).places;
          if (places.empty()) return 0.5;
          return places[q < places.size() ? q : 0][d]; // repeats the first point
        });
      }
      scratch.weights[q] = Real([&](int lane) {
        const auto& weights = of_lane(lane).weights;
        return q < weights.size() ? weights[q] : 0.0;
      });
    }
    const InCutCells evaluator(cell_size, std::span(scratch.places).first(count),
                               std::span(scratch.weights).first(count));
    return create_kernel(evaluator)(batch, in, scratch.fields, out);
  }
};

auto residual_in_cut_cells(const Mesh& mesh, std::span<const CellPoints> points) {
  return CutCells{.cell_size = mesh.cell_size(),
                  .points = points,
                  .create_kernel = [](const InCutCells& evaluator) {
                    return Residual<InCutCells>{.evaluator = evaluator, .diffusivity = 0.1};
                  }};
}
//! [points]

namespace {
using namespace boost::ut;

// One number for each cell.
struct PerCell {
  static constexpr int size = 1;
  core::LocalIndex operator()(core::LocalIndex cell, int /*i*/) const { return cell; }
};

// The integral of u^2 over each of 3 x 2 cells with edges of 0.5 x 2, for u = 3.
template <class Kernel>
std::vector<double> energies(const Kernel& kernel) {
  const core::Context context;
  core::MemoryRegistry registry(context);
  const Mesh mesh(context.communication(), {.cells = {3, 2}, .upper = {1.5, 4.0}});
  const Space space(mesh);
  const ansatz::linalg::Layout nodes(registry.create_layout(space.shape()));
  const auto cells = registry.create_layout({.owned = 6});
  Vector u = nodes.create_vector<double>(core::Lifetime::persistent);
  core::Array energy = cells.create_array<double>(core::Lifetime::scratch);
  core::KernelScratch<Kernel> scratch(registry);
  registry.allocate();
  std::ranges::fill(u.values(), 3.0);
  const auto status = core::run_pass(context, space.batches<Real::size>(), kernel, scratch,
                                     std::tuple{core::gather_from(u, space.index_map())},
                                     core::scatter_into<core::Combine::add>(energy, PerCell()));
  expect(static_cast<bool>(status));
  return {energy.values().begin(), energy.values().end()};
}

const suite<"tensor guide"> tensor_guide_suite = [] {
  tag("fn:ansatz::tensor::CellEvaluator") / "a pass adds the residual"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const Mesh mesh(context.communication(), {.cells = {3, 2}, .upper = {1.5, 4.0}});
    const Space space(mesh);
    const ansatz::linalg::Layout nodes(registry.create_layout(space.shape()));
    Vector u = nodes.create_vector<double>(core::Lifetime::persistent);
    Vector residual = nodes.create_vector<double>(core::Lifetime::scratch);
    core::KernelScratch<Residual<InCells>> scratch(registry);
    registry.allocate();
    std::ranges::fill(u.values(), 2.0);
    residual.zero();
    expect(static_cast<bool>(add_residual(context, mesh, space, scratch, u, residual)));
    double sum = 0;
    for (const double x : residual.values()) { sum += x; }
    expect(approx(sum, 8.0 * 6, 1e-12)) << "u^3 times the volume";
  };

  tag("fn:ansatz::tensor::CellEvaluator::sum") / "a kernel integrates over each cell"_test = [] {
    for (const double x : energies(Energy<InCells>{InCells(std::array{0.5, 2.0})})) {
      expect(approx(x, 9.0, 1e-13));
    }
  };

  tag("fn:ansatz::tensor::PointEvaluator") / "the same kernel integrates over parts of cells"_test =
      [] {
        // A whole cell, none of it, a triangle, and three more.
        const CellPoints whole{.places = {{0.5, 0.5}}, .weights = {1.0}};
        const CellPoints triangle{.places = {{1. / 6, 1. / 6}, {2. / 3, 1. / 6}, {1. / 6, 2. / 3}},
                                  .weights = {1. / 6, 1. / 6, 1. / 6}};
        const std::vector<CellPoints> points{whole, {}, triangle, triangle, whole, {}};
        const auto create = [](const InCutCells& evaluator) { return Energy<InCutCells>{evaluator}; };
        const auto got = energies(
            CutCells{.cell_size = {0.5, 2.0}, .points = points, .create_kernel = create});
        const std::vector want{9.0, 0.0, 4.5, 4.5, 9.0, 0.0};
        for (std::size_t i = 0; i < 6; ++i) { expect(approx(got[i], want[i], 1e-13)) << i; }
      };

  tag("fn:ansatz::tensor::PointEvaluator") / "whole cells have the same residual either way"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const Mesh mesh(context.communication(), {.cells = {3, 2}, .upper = {1.5, 4.0}});
    const Space space(mesh);
    CellPoints grid;
    constexpr auto line = sbp::Gauss::quadrature<4>();
    for (const std::size_t j : {0U, 1U, 2U, 3U}) {
      for (const std::size_t i : {0U, 1U, 2U, 3U}) {
        grid.places.push_back({line.nodes[i], line.nodes[j]});
        grid.weights.push_back(line.weights[i] * line.weights[j]);
      }
    }
    const std::vector<CellPoints> points(6, grid);
    const auto kernel = residual_in_cut_cells(mesh, points);
    const ansatz::linalg::Layout nodes(registry.create_layout(space.shape()));
    Vector u = nodes.create_vector<double>(core::Lifetime::persistent);
    Vector want = nodes.create_vector<double>(core::Lifetime::persistent);
    Vector got = nodes.create_vector<double>(core::Lifetime::persistent);
    core::KernelScratch<Residual<InCells>> scratch(registry);
    core::KernelScratch<std::remove_const_t<decltype(kernel)>> cut_scratch(registry);
    registry.allocate();
    int i = 0;
    for (double& x : u.values()) x = (7 * i++) % 5 - 1;
    want.zero();
    got.zero();
    expect(bool(add_residual(context, mesh, space, scratch, u, want)));
    expect(bool(core::run_pass(context, space.batches<Real::size>(), kernel, cut_scratch,
                               std::tuple{core::gather_from(u, space.index_map())},
                               core::scatter_into<core::Combine::add>(got, space.index_map()))));
    expect(that % want.max_norm() > 1.0);
    got -= want;
    expect(that % got.max_norm() < 1e-12);
  };
};
}  // namespace
