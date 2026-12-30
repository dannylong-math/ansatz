/// @file
/// A pass over the cells of a box in 3D, as in the residual of a flow with 5 unknown fields.
#pragma once

#include "ranks.hpp"

#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/kernel_scratch.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace ansatz::benchmarks {

/// Which cells a pass computes before it waits for values of other ranks.
enum class First {
  none,         ///< It waits first.
  no_neighbors, ///< Those that touch no cell of another rank, as the library does it.
  no_ghosts,    ///< Those that read no value of another rank. These are more.
};

/// Diffusion of 5 fields, and decay that couples them.
template <class Evaluator> struct Diffusion {
  using Scratch = Evaluator::template Fields<tensor::eval::value + tensor::eval::gradient>;
  Evaluator evaluator;

  core::EvaluationError operator()(const auto& /*batch*/, const auto& in, Scratch& fields,
                                   auto& out) const {
    const auto& [u] = in;
    evaluator.evaluate(u, fields);
    evaluator.for_each_point(fields, [](const Scratch::Input& at_point) {
      const auto value = at_point.value();
      typename Scratch::Output result;
      result.set_source(value.dot(value) * value);
      result.set_flux(0.1 * at_point.gradient());
      return result;
    });
    evaluator.integrate(tensor::eval::value + tensor::eval::gradient, fields, out);
    return core::EvaluationError::none;
  }
};

/// Two fields on a box, and steps that change one by a pass over the cells.
/// @tparam Order Order of the polynomials.
template <int Order, core::Backend B, core::Communication C>
class CellPass {
public:
  /// Creates the fields.
  /// @param context Where the pass runs. It has to live longer than this object.
  /// @param nodes Number of nodes of each rank in each direction, a multiple of `Order`.
  /// @param options How ranks share memory.
  CellPass(const core::Context<B, C>& context, int nodes, const core::LayoutOptions& options)
      : context_(&context), mesh_(context.communication(), box(context, nodes)), space_(mesh_),
        registry_(context),
        layout_(registry_.create_layout(space_.shape(), options), space_.ghost_neighbors()),
        u_(layout_.template create_vector<double>(core::Lifetime::persistent)),
        change_(layout_.template create_vector<double>(core::Lifetime::scratch)),
        scratch_(registry_) {
    registry_.allocate();
    list_cells();
    std::array<double, Order + 1> places{};
    for (std::size_t i = 0; i < places.size(); ++i) places[i] = static_cast<double>(i) / Order;
    const auto coordinates = space_.node_coordinates(mesh_, places);
    const auto values = u_.owned_values();
    for (std::size_t i = 0; i < values.size(); ++i) {
      const auto place = coordinates(static_cast<core::LocalIndex>(i / components));
      values[i] = 1 + std::sin(place[0] + 2 * place[1] + 3 * place[2] + static_cast<double>(i % components));
    }
  }

  /// Runs one pass, and subtracts a small part of its result from the field that it read.
  /// @param first Which cells to compute first.
  void step(First first) {
    change_.zero();
    // Without cells to compute first, the order is that of the library.
    const bool reads_ghosts = first == First::no_ghosts;
    const core::ListedCellBatches<Real::size> batches(
        reads_ghosts ? by_ghosts_ : by_neighbors_, reads_ghosts ? without_ghosts_ : without_neighbors_);
    const auto result = core::run_pass(
        *context_, batches, Kernel{Evaluator(mesh_.cell_size())}, scratch_,
        std::tuple{core::gather_from(u_, space_.index_map())},
        core::scatter_into<core::Combine::add>(change_, space_.index_map()),
        {.compute_while_waiting = first != First::none});
    if (!result) core::fatal(result.error().message);
    u_.add_scaled(-1e-4, change_);
  }

  /// Makes this rank wait before it computes any cell, as if it had only cells that need others.
  void leave_no_cells_to_compute_first() { without_ghosts_ = without_neighbors_ = 0; }

  /// The field that the steps change.
  /// @return The values of this rank.
  [[nodiscard]] std::span<const double> values() const { return std::as_const(u_).owned_values(); }

private:
  static constexpr int components = 5;
  using Real = core::Simd<double>;
  using Space = mesh::FunctionSpace<3, mesh::ContinuousNodes<Order>, components>;
  using Basis = tensor::LagrangeBasis<sbp::Lobatto, Order + 1, sbp::Gauss, Order + 1>;
  using Evaluator = tensor::CellEvaluator<Basis, 3, components, Real>;
  using Kernel = Diffusion<Evaluator>;

  static mesh::CartesianBox<3> box(const core::Context<B, C>& context, int nodes) {
    mesh::CartesianBox<3> box{.cells = {}, .ranks = arrange(context.communication().size())};
    for (std::size_t d = 0; d < 3; ++d) box.cells[d] = nodes / Order * box.ranks[d];
    return box;
  }

  void list_cells() {
    const auto batches = space_.template batches<1>();
    without_neighbors_ = batches.interior_size();
    std::vector<core::LocalIndex> others;
    const auto map = space_.index_map();
    for (core::LocalIndex i = 0; i < batches.size(); ++i) {
      const core::LocalIndex cell = batches[i][0];
      by_neighbors_.push_back(cell);
      bool reads_ghosts = false;
      for (int j = 0; j < map.size; ++j) reads_ghosts |= map(cell, j) >= std::ssize(values());
      (reads_ghosts ? others : by_ghosts_).push_back(cell);
    }
    without_ghosts_ = static_cast<core::LocalIndex>(by_ghosts_.size());
    by_ghosts_.insert(by_ghosts_.end(), others.begin(), others.end());
  }

  const core::Context<B, C>* context_;
  mesh::CartesianMesh<3> mesh_;
  Space space_;
  core::MemoryRegistry<B, C> registry_;
  linalg::Layout<B, C> layout_;
  linalg::Vector<double, B, C> u_;
  linalg::Vector<double, B, C> change_;
  core::KernelScratch<Kernel, B, C> scratch_;
  std::vector<core::LocalIndex> by_neighbors_; // all cells, first those that touch no other rank
  std::vector<core::LocalIndex> by_ghosts_;    // all cells, first those that read no ghosts
  core::LocalIndex without_neighbors_ = 0;
  core::LocalIndex without_ghosts_ = 0;
};

} // namespace ansatz::benchmarks
