// Matrices of whole grids, assembled from the matrices of textbooks for one cell. Nothing here uses
// an evaluator, so kernels can be compared with it.
#pragma once

#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_evaluator.hpp>

#include "../pass_checks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace cell_matrices {

namespace core = ansatz::core;
namespace mesh = ansatz::mesh;

using LineMatrix = std::array<std::array<double, 3>, 3>;

// The integrals of products of the basis functions on the line from 0 to 1, and of products of their
// derivatives, for polynomials through equidistant nodes.
template <int Order>
constexpr LineMatrix line_mass{};
template <>
constexpr LineMatrix line_mass<1>{{{1. / 3, 1. / 6}, {1. / 6, 1. / 3}}};
template <>
constexpr LineMatrix line_mass<2>{{{4. / 30, 2. / 30, -1. / 30},
                                   {2. / 30, 16. / 30, 2. / 30},
                                   {-1. / 30, 2. / 30, 4. / 30}}};
template <int Order>
constexpr LineMatrix line_stiffness{};
template <>
constexpr LineMatrix line_stiffness<1>{{{1, -1}, {-1, 1}}};
template <>
constexpr LineMatrix line_stiffness<2>{{{7. / 3, -8. / 3, 1. / 3},
                                        {-8. / 3, 16. / 3, -8. / 3},
                                        {1. / 3, -8. / 3, 7. / 3}}};
// With the rule of Simpson, whose points are the nodes, the mass matrix is diagonal.
constexpr LineMatrix simpson_mass{{{1. / 6, 0, 0}, {0, 4. / 6, 0}, {0, 0, 1. / 6}}};

// A small periodic grid whose cells have edges of different lengths, a space on it, and the
// evaluator for its cells. The last batch is not full.
template <int D, int P, int C, class T, int Lanes, bool Collocated = false>
struct Grid {
  static constexpr int dimension = D;
  static constexpr int order = P;
  static constexpr int components = C;
  static constexpr int lanes = Lanes;
  using Number = T;
  using Real = core::Simd<T, Lanes>;
  using Rule = std::conditional_t<Collocated, ansatz::sbp::Lobatto, ansatz::sbp::Gauss>;
  using Basis = ansatz::tensor::LagrangeBasis<ansatz::sbp::Lobatto, P + 1, Rule, P + 1>;
  using Evaluator = ansatz::tensor::CellEvaluator<Basis, D, C, Real>;

  static mesh::CartesianBox<D> box() {
    constexpr std::array<core::GlobalIndex, 3> cells{3, 2, 1};
    constexpr std::array upper{1.5, 0.5, 2.0};
    mesh::CartesianBox<D> result{};
    std::copy_n(cells.begin(), D, result.cells.begin());
    std::copy_n(upper.begin(), D, result.upper.begin());
    return result;
  }

  mesh::CartesianMesh<D> cells{core::comm::Single(), box()};
  mesh::FunctionSpace<D, mesh::ContinuousNodes<P>, C> space{cells};
  Evaluator evaluator{cells.cell_size()};

  [[nodiscard]] std::size_t size() const {
    return static_cast<std::size_t>(space.shape().owned) * C;
  }

  // The integral of the product of two basis functions of a cell, or of their derivatives along
  // `slope_along`. Without one, pass D.
  [[nodiscard]] double cell_integral(int i, int j, int slope_along) const {
    constexpr const LineMatrix& mass = Collocated ? simpson_mass : line_mass<P>;
    double product = 1;
    for (int d = 0; d < D; ++d) {
      const auto row = static_cast<std::size_t>(i % (P + 1));
      const auto column = static_cast<std::size_t>(j % (P + 1));
      const double length = cells.cell_size()[static_cast<std::size_t>(d)];
      product *= d == slope_along ? line_stiffness<P>[row][column] / length
                                  : mass[row][column] * length;
      i /= P + 1;
      j /= P + 1;
    }
    return product;
  }

  // Adds entry(i, j) for all pairs of nodes of each cell, the same for each component.
  template <class Entry>
  [[nodiscard]] std::vector<double> assemble(const Entry& entry) const {
    const auto map = space.index_map();
    const int nodes = map.size / C;
    std::vector<double> matrix(size() * size());
    for (core::LocalIndex cell = 0; cell < cells.owned_cells().end; ++cell) {
      for (int c = 0; c < C; ++c) {
        for (int i = 0; i < nodes; ++i) {
          for (int j = 0; j < nodes; ++j) {
            const auto row = static_cast<std::size_t>(map(cell, i + nodes * c));
            const auto column = static_cast<std::size_t>(map(cell, j + nodes * c));
            matrix[row * size() + column] += entry(i, j);
          }
        }
      }
    }
    return matrix;
  }

  [[nodiscard]] std::vector<double> mass_matrix() const {
    return assemble([&](int i, int j) { return cell_integral(i, j, D); });
  }
  [[nodiscard]] std::vector<double> stiffness_matrix() const {
    return assemble([&](int i, int j) {
      double sum = 0;
      for (int d = 0; d < D; ++d) { sum += cell_integral(i, j, d); }
      return sum;
    });
  }
};

// The same grid, but its evaluator gets the points of the quadrature as a list, in the reverse order.
template <class GridOfCells>
struct FromList {
  using Number = GridOfCells::Number;
  using Real = GridOfCells::Real;
  using Basis = GridOfCells::Basis;
  static constexpr int lanes = GridOfCells::lanes;
  static constexpr std::size_t count = GridOfCells::Evaluator::point_count;
  using Evaluator =
      ansatz::tensor::PointEvaluator<Basis, GridOfCells::dimension, GridOfCells::components, Real,
                                     static_cast<int>(count) + 1>;

  GridOfCells grid;
  const decltype(GridOfCells::space)& space = grid.space;
  std::vector<typename Evaluator::Place> places{count};
  std::vector<Real> weights = std::vector<Real>(count, Real(1));
  Evaluator evaluator = [this] {
    for (std::size_t q = 0; q < count; ++q) {
      std::size_t rest = count - 1 - q;
      for (std::size_t d = 0; d < places[q].size(); ++d) {
        const std::size_t along = rest % Basis::point_count;
        places[q][d] = static_cast<Number>(Basis::points()[along]);
        weights[q] *= static_cast<Number>(Basis::weights()[along]);
        rest /= Basis::point_count;
      }
    }
    return Evaluator(grid.cells.cell_size(), places, weights);
  }();

  [[nodiscard]] std::size_t size() const { return grid.size(); }
  [[nodiscard]] std::vector<double> mass_matrix() const { return grid.mass_matrix(); }
  [[nodiscard]] std::vector<double> stiffness_matrix() const { return grid.stiffness_matrix(); }
};

// The largest difference between an operator, called as apply(u, out), and a matrix. It is relative
// to the largest entry of the matrix. The operator is applied to each column of the identity.
template <class T, class Apply>
double largest_difference(const std::vector<double>& matrix, std::size_t size, const Apply& apply) {
  double largest_entry = 0;
  double difference = 0;
  for (std::size_t column = 0; column < size; ++column) {
    Numbers<T> u{std::vector<T>(size)};
    Numbers<T> out{std::vector<T>(size)};
    u.numbers[column] = 1;
    apply(u, out);
    for (std::size_t row = 0; row < size; ++row) {
      const double want = matrix[row * size + column];
      largest_entry = std::max(largest_entry, std::abs(want));
      // A comparison with NaN is false, so it is not left to std::max.
      const double error = std::abs(double{out.numbers[row]} - want);
      if (!(error <= difference)) { difference = error; }
    }
  }
  return difference / largest_entry;
}

}  // namespace cell_matrices
