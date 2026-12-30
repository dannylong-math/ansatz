// Shared by the tests of evaluators: the cells to test, and polynomials in them.
#pragma once

#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/sbp/polynomial_operator.hpp>
#include <ansatz/sbp/quadrature.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>

#include "../linalg/small_support.hpp"
#include "../sbp/all_sizes.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <tuple>

namespace cell_support {

using ansatz::core::Simd;
using ansatz::linalg::SmallMatrix;
using ansatz::linalg::SmallVector;
using ansatz::sbp::Gauss;
using ansatz::sbp::Lobatto;
using ansatz::sbp::PolynomialOperator;
using ansatz::sbp::Radau;
using ansatz::tensor::CellEvaluator;
using ansatz::tensor::LagrangeBasis;
using small_support::lane;
using small_support::lanes;
using small_support::set_lane;

template <class Real>
constexpr double tolerance = std::same_as<decltype(lane(Real(), 0)), float> ? 2e-5 : 4e-14;

// A basis that says that its points are its nodes. If an evaluation interpolates all the same,
// everything becomes NaN.
struct NoInterpolation {
  using Operator = PolynomialOperator<Lobatto, 3>;
  static constexpr std::size_t node_count = 3;
  static constexpr std::size_t point_count = 3;
  static constexpr bool is_collocated = true;
  static constexpr SmallMatrix<double, 3, 3> interpolation() {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    return SmallMatrix<double, 3, 3>({{nan, nan, nan}, {nan, nan, nan}, {nan, nan, nan}});
  }
  static constexpr SmallMatrix<double, 3, 3> derivative() { return Operator::derivative(); }
  static constexpr SmallVector<double, 3> weights() { return Operator::weights(); }
  static constexpr SmallVector<double, 3> nodes() { return Operator::nodes(); }
  static constexpr SmallVector<double, 3> points() { return Operator::nodes(); }
};

// The parameters of an evaluator, and what the tests need besides it.
template <class B, int D, int C, class R>
struct Cell {
  using Basis = B;
  using Real = R;
  static constexpr std::size_t dimension = D;
  static constexpr std::size_t components = C;
  using Evaluator = CellEvaluator<B, D, C, R>;

  // Another one in each direction and in each lane.
  static double length(std::size_t d, int l) {
    return 0.5 + 0.75 * static_cast<double>(d) + 0.25 * l;
  }
  static Evaluator evaluator() {
    std::array<Real, dimension> lengths{};
    for (std::size_t d = 0; d < dimension; ++d) {
      for (int l = 0; l < lanes<Real>; ++l) { set_lane(lengths[d], l, length(d, l)); }
    }
    return Evaluator(lengths);
  }

  // The number along each direction of one of size^dimension places, of which x changes first.
  static std::array<std::size_t, dimension> split(std::size_t place, std::size_t size) {
    std::array<std::size_t, dimension> along{};
    for (std::size_t& i : along) {
      i = place % size;
      place /= size;
    }
    return along;
  }

  // The weight of a point in an integral over a cell.
  static double weight(std::size_t q, int l) {
    const auto along = split(q, Basis::point_count);
    double result = 1;
    for (std::size_t d = 0; d < dimension; ++d) {
      result *= Basis::weights()[along[d]] * length(d, l);
    }
    return result;
  }
};

// In 1D, 2D and 3D: more points than nodes, fewer, the same, and one node. With one component and
// with several.
using MorePoints = LagrangeBasis<Lobatto, 3, Gauss, 4>;
using FewerPoints = LagrangeBasis<Lobatto, 4, Gauss, 2>;
using all_cells = std::tuple<
    Cell<MorePoints, 1, 1, double>, Cell<FewerPoints, 1, 3, double>,
    Cell<NoInterpolation, 1, 2, float>, Cell<MorePoints, 2, 3, float>,
    Cell<FewerPoints, 2, 1, Simd<double, 4>>, Cell<NoInterpolation, 2, 4, Simd<double, 2>>,
    Cell<MorePoints, 3, 5, Simd<double, 4>>, Cell<FewerPoints, 3, 1, double>,
    Cell<NoInterpolation, 3, 2, Simd<float, 8>>,
    Cell<LagrangeBasis<Gauss, 1, Gauss, 2>, 3, 2, double>,
    Cell<LagrangeBasis<Radau, 2, Radau, 3>, 3, 1, Simd<double, 2>>>;

// With as many components as directions, for the divergence.
using cells_with_divergence =
    std::tuple<Cell<MorePoints, 1, 1, double>, Cell<FewerPoints, 2, 2, float>,
               Cell<MorePoints, 3, 3, Simd<double, 4>>, Cell<NoInterpolation, 3, 3, double>>;

// A polynomial with the highest degree that the basis has in each direction, and its gradient,
// which last holds derivatives by physical coordinates. It differs between components and lanes.
template <class Cell>
struct Polynomial {
  double value = 0;
  std::array<double, Cell::dimension> gradient{};

  // At places from 0 to 1 along each direction.
  Polynomial(const std::array<double, Cell::dimension>& x, std::size_t component, int l) {
    constexpr int highest = static_cast<int>(Cell::Basis::node_count) - 1;
    for (int term = 0; term < 2; ++term) {
      const double size = term == 0 ? 1.0 + static_cast<double>(component) : 0.5 - l;
      for (std::size_t slope_of = 0; slope_of <= Cell::dimension; ++slope_of) {
        double product = size;
        for (std::size_t d = 0; d < Cell::dimension; ++d) {
          // The second term has lower degrees along some directions.
          const int lower = term == 0 ? 0 : static_cast<int>((component + d) % 3);
          const auto line = sbp_support::polynomial(std::max(highest - lower, 0), x[d]);
          product *= d == slope_of ? line.slope / Cell::length(d, l) : line.value;
        }
        double& sum = slope_of < Cell::dimension ? gradient[slope_of] : value;
        sum += product;
      }
    }
  }
};

// Its values at the nodes.
template <class Cell>
typename Cell::Evaluator::CellValues polynomial_at_nodes() {
  typename Cell::Evaluator::CellValues u{};
  constexpr std::size_t nodes = u.size() / Cell::components;
  for (std::size_t i = 0; i < u.size(); ++i) {
    const auto along = Cell::split(i % nodes, Cell::Basis::node_count);
    std::array<double, Cell::dimension> x{};
    for (std::size_t d = 0; d < x.size(); ++d) { x[d] = Cell::Basis::nodes()[along[d]]; }
    for (int l = 0; l < lanes<typename Cell::Real>; ++l) {
      set_lane(u[i], l, Polynomial<Cell>(x, i / nodes, l).value);
    }
  }
  return u;
}

// Where a point is, from 0 to 1 along each direction.
template <class Cell>
std::array<double, Cell::dimension> place_of_point(std::size_t q) {
  const auto along = Cell::split(q, Cell::Basis::point_count);
  const auto points = Cell::Basis::points();
  std::array<double, Cell::dimension> x{};
  for (std::size_t d = 0; d < x.size(); ++d) { x[d] = points[along[d]]; }
  return x;
}

}  // namespace cell_support
