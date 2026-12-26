/// @file
/// Values and gradients of a field at the quadrature points of a cell.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/tensor/apply_along.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <span>

namespace ansatz::tensor {

namespace detail {

consteval std::size_t power(std::size_t base, std::size_t exponent) {
  std::size_t result = 1;
  for (std::size_t i = 0; i < exponent; ++i) result *= base;
  return result;
}

// Whether derivatives of component `c` along the direction `part` are asked for. If `part` is the
// number of directions, whether values are.
template <std::size_t Dimension, class Targets>
ANSATZ_FUNCTION constexpr bool needs([[maybe_unused]] Targets targets, std::size_t part,
                                     std::size_t c) {
  if (part == Dimension) return Targets::contains(eval::value);
  return Targets::contains(eval::gradient) || (Targets::contains(eval::divergence) && part == c);
}

// Whether values at the points along directions up to `axis` are needed, as a result or for the
// derivatives along a later direction.
template <std::size_t Dimension, class Targets>
ANSATZ_FUNCTION constexpr bool needs_values_after(Targets targets, std::size_t axis,
                                                  std::size_t c) {
  bool needed = needs<Dimension>(targets, Dimension, c);
  for (std::size_t d = axis + 1; d < Dimension; ++d) needed |= needs<Dimension>(targets, d, c);
  return needed;
}

} // namespace detail

/// Turns the values of a field at the nodes of a cell into values, gradients and the divergence at
/// its quadrature points.
///
/// The cell is a box with its edges along the coordinate axes. Nodes and points are the products of
/// those of a basis on a line, numbered first along x, then along y and z.
///
/// ```cpp
/// using Basis = tensor::LagrangeBasis<sbp::Lobatto, 4, sbp::Gauss, 5>;
/// const tensor::CellEvaluator<Basis, 3, 1, Real> evaluator(mesh.cell_size());
/// const auto fields = evaluator.evaluate(eval::value + eval::gradient, u);
/// Real first = fields.value(0)[0];
/// ```
///
/// It works along one direction after the other. In 3D with \f$n\f$ nodes and points along each,
/// that takes a multiple of \f$n^4\f$ operations instead of \f$n^6\f$. If the points are the nodes,
/// it does not interpolate at all. Nothing allocates memory; intermediate results of one component
/// are on the stack.
///
/// The result depends linearly on the values, so its derivative along a direction is the evaluation
/// of that direction.
///
/// @tparam Basis The nodes and the quadrature along each direction.
/// @tparam Dimension Number of directions, from 1 to 3.
/// @tparam Components Number of components of the field.
/// @tparam Real Type of the numbers. With `Simd`, each lane is a cell of its own.
template <Basis1D Basis, int Dimension, int Components, core::Number Real>
  requires(Dimension >= 1 && Dimension <= 3 && Components >= 1)
class CellEvaluator {
  static constexpr std::size_t line_nodes = Basis::node_count;   ///< Nodes along each direction.
  static constexpr std::size_t line_points = Basis::point_count; ///< Points along each direction.
  static constexpr auto dimension = static_cast<std::size_t>(Dimension);        ///< `Dimension`.
  static constexpr auto component_count = static_cast<std::size_t>(Components); ///< `Components`.

public:
  /// Number of nodes of a cell.
  static constexpr std::size_t node_count = detail::power(line_nodes, dimension);

  /// Number of quadrature points of a cell.
  static constexpr std::size_t point_count = detail::power(line_points, dimension);

  /// The values of a field at the nodes: all nodes for the first component, then for the next.
  ///
  /// This is the order in which a pass over the cells of a `mesh::FunctionSpace` gives them.
  using CellValues = std::array<Real, node_count * component_count>;

  /// Results at the points, a `PointFields`.
  ///
  /// @tparam Read What `evaluate` calculates.
  /// @tparam Write What can be stored for the integration.
  template <eval::TargetSet auto Read, eval::TargetSet auto Write = Read>
  using Fields =
      PointFields<Real, Dimension, Components, static_cast<int>(point_count), Read, Write>;

  /// An evaluator for cells of the given size.
  ///
  /// @param lengths Length of the cell along each direction. These are plain numbers, or a `Simd`
  ///   if the size differs between lanes.
  /// @pre All lengths are positive.
  template <class Length>
    requires std::constructible_from<Real, Length>
  ANSATZ_FUNCTION explicit CellEvaluator(const std::array<Length, dimension>& lengths) {
    for (std::size_t d = 0; d < dimension; ++d) {
      const auto length = static_cast<Real>(lengths[d]);
      assert(core::all_of(length > Real(0)));
      inverse_lengths_[d] = Real(1) / length;
    }
  }

  /// Evaluates parts of a field at all points.
  ///
  /// @param targets What to evaluate, a sum of tags such as `eval::value + eval::gradient`.
  /// @param u The values at the nodes.
  /// @return The results. They are large for high orders, so a kernel with scratch memory calls the
  ///   other overload.
  template <eval::TargetSet Targets>
  [[nodiscard]] ANSATZ_FUNCTION Fields<Targets{}> evaluate([[maybe_unused]] Targets targets,
                                                           const CellValues& u) const {
    Fields<Targets{}> fields;
    evaluate(u, fields);
    return fields;
  }

  /// Evaluates what can be read from `fields`, and stores it there.
  ///
  /// @param u The values at the nodes.
  /// @param[out] fields The results. What was there before does not matter. Arrays that can only be
  ///   stored to, and not read, stay as they are.
  template <auto Read, auto Write>
  ANSATZ_FUNCTION void evaluate(const CellValues& u, Fields<Read, Write>& fields) const {
    if constexpr (Read.contains(eval::divergence)) {
      for (Real& divergence : fields.divergences()) divergence = 0;
    }
    for (std::size_t c = 0; c < component_count; ++c) {
      evaluate_from<0, values>(std::span(u).subspan(c * node_count).template first<node_count>(),
                               c, fields);
    }
  }

private:
  /// The type of the numbers in matrices: that of one lane.
  using Scalar = decltype(core::reduce(Real()));

  /// Matrices of the basis, which turn numbers at nodes into numbers at points.
  using ToPoints = linalg::SmallMatrix<Scalar, line_points, line_nodes>;

  /// Stands for the values, where another number stands for the derivatives along that direction.
  static constexpr std::size_t values = dimension;

  /// The number of nodes or points when the directions before `Axis` have points already, and the
  /// others still have nodes.
  template <std::size_t Axis>
  static constexpr std::size_t mixed_count =
      detail::power(line_points, Axis) * detail::power(line_nodes, dimension - Axis);

  /// Continues an evaluation along the directions from `Axis` on.
  ///
  /// So all results that differ only in later directions share the work of the earlier ones.
  ///
  /// @tparam Axis The next direction.
  /// @tparam Part What `in` holds: derivatives along an earlier direction, or `values`.
  /// @param in Numbers at the points along earlier directions and at the nodes along the others.
  /// @param c The component.
  /// @param[out] fields The results.
  template <std::size_t Axis, std::size_t Part, class PointResults>
  ANSATZ_FUNCTION void evaluate_from(std::span<const Real, mixed_count<Axis>> in, std::size_t c,
                                     PointResults& fields) const {
    constexpr auto targets = PointResults::read_targets;
    if constexpr (Part == values) {
      if (detail::needs<dimension>(targets, Axis, c)) {
        evaluate_along<Axis, Axis, false>(derivative_, in, c, fields);
      }
      if (!detail::needs_values_after<dimension>(targets, Axis, c)) return;
    }
    evaluate_along<Axis, Part, Basis::is_collocated>(interpolation_, in, c, fields);
  }

  /// Goes from nodes to points along one direction, then along all later ones.
  ///
  /// @tparam Axis The direction.
  /// @tparam Part What the result of this step is.
  /// @tparam Skip Whether the matrix is the identity, so that there is nothing to do.
  /// @param matrix The matrix for this step.
  /// @param in Numbers at the points along earlier directions and at the nodes along the others.
  /// @param c The component.
  /// @param[out] fields The results.
  template <std::size_t Axis, std::size_t Part, bool Skip, class PointResults>
  ANSATZ_FUNCTION void evaluate_along(const ToPoints& matrix,
                                      std::span<const Real, mixed_count<Axis>> in, std::size_t c,
                                      PointResults& fields) const {
    constexpr std::size_t before = detail::power(line_points, Axis);
    constexpr std::size_t after = detail::power(line_nodes, dimension - Axis - 1);
    if constexpr (Axis + 1 == dimension) {
      const auto store = [&](std::size_t q, const Real& result) {
        store_at_point<Part>(q, c, result, fields);
      };
      if constexpr (Skip) {
        for (std::size_t q = 0; q < point_count; ++q) store(q, in[q]);
      } else {
        apply_along<before, after>(matrix, in, store);
      }
    } else if constexpr (Skip) {
      evaluate_from<Axis + 1, Part>(in, c, fields);
    } else {
      std::array<Real, mixed_count<Axis + 1>> out;
      apply_along<before, after>(
          matrix, in, [&](std::size_t place, const Real& result) { out[place] = result; });
      evaluate_from<Axis + 1, Part>(out, c, fields);
    }
  }

  /// Stores one result, with derivatives by physical coordinates.
  ///
  /// @tparam Part What it is.
  /// @param q The point.
  /// @param c The component.
  /// @param result The result on the cell with edges of length 1.
  /// @param[out] fields Where to store it.
  template <std::size_t Part, class PointResults>
  ANSATZ_FUNCTION void store_at_point(std::size_t q, std::size_t c, const Real& result,
                                      PointResults& fields) const {
    constexpr auto targets = PointResults::read_targets;
    if constexpr (Part == values) {
      if constexpr (targets.contains(eval::value)) fields.values(c)[q] = result;
    } else {
      const Real slope = result * inverse_lengths_[Part];
      if constexpr (targets.contains(eval::gradient)) fields.derivatives(c, Part)[q] = slope;
      if constexpr (targets.contains(eval::divergence)) {
        if (c == Part) fields.divergences()[q] += slope;
      }
    }
  }

  static constexpr ToPoints interpolation_{Basis().interpolation()}; ///< Values from values.
  static constexpr ToPoints derivative_{Basis().derivative()};       ///< Derivatives from values.

  std::array<Real, dimension> inverse_lengths_{}; ///< 1 over the length along each direction.
};

} // namespace ansatz::tensor
