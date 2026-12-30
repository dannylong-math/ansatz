/// @file
/// Values and gradients of a field at any points of a cell.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>

namespace ansatz::tensor {

namespace detail {

// 1 over the product of the distances from each node to all others.
template <class T, std::size_t Nodes>
consteval std::array<T, Nodes> node_scales(const linalg::SmallVector<double, Nodes>& nodes) {
  std::array<T, Nodes> result{};
  for (std::size_t i = 0; i < Nodes; ++i) {
    double product = 1;
    for (std::size_t j = 0; j < Nodes; ++j) {
      if (j != i) product *= nodes[i] - nodes[j];
    }
    result[i] = static_cast<T>(1 / product);
  }
  return result;
}

} // namespace detail

/// Turns the values of a field at the nodes of a cell into values, gradients and the divergence at
/// points that are given while the program runs.
///
/// The points need not form a grid. For example, those in the part of a cell on one side of a
/// curved wall do not.
///
/// The largest number of points is fixed at compile time, as it gives the size of the scratch
/// memory. The number of points can be anything up to it, also 0.
///
/// With `Simd`, each lane has places and weights of its own, but the number of points is the same.
/// A lane with fewer points than others gets more with the weight 0. The functions of a kernel are
/// called for them too, so their places must have a valid state. Repeat a point of the same cell,
/// or take its center if it has none.
///
/// What differs from `CellEvaluator`:
///
/// - The number of points is `point_count()`, and `max_point_count` is known at compile time.
/// - With \f$n\f$ nodes along each direction in 3D, each point takes a multiple of \f$n^3\f$
///   operations. With as many points as nodes, that is \f$n^6\f$ instead of \f$n^4\f$.
/// - At the points of a `CellEvaluator`, the results agree up to rounding errors, but not in every
///   digit, as the numbers are added in another order.
///
/// @tparam Basis The nodes along each direction. The points of its quadrature are not used.
/// @tparam Dimension Number of directions, from 1 to 3.
/// @tparam Components Number of components of the field.
/// @tparam Real Type of the numbers. With `Simd`, each lane is a cell of its own.
/// @tparam MaxPoints The largest number of points.
template <PolynomialBasis1D Basis, int Dimension, int Components, core::Number Real, int MaxPoints>
  requires(Dimension >= 1 && Dimension <= 3 && Components >= 1 && MaxPoints >= 1)
class PointEvaluator {
  static constexpr std::size_t line_nodes = Basis::node_count; ///< Nodes along each direction.
  static constexpr auto dimension = static_cast<std::size_t>(Dimension);        ///< `Dimension`.
  static constexpr auto component_count = static_cast<std::size_t>(Components); ///< `Components`.

public:
  /// Number of nodes of a cell.
  static constexpr std::size_t node_count = detail::power(line_nodes, dimension);

  /// The largest number of points.
  static constexpr auto max_point_count = static_cast<std::size_t>(MaxPoints);

  /// The values of a field at the nodes: all nodes for the first component, then for the next.
  using CellValues = std::array<Real, node_count * component_count>;

  /// Where a point is: from 0 to 1 along each direction of the cell.
  using Place = linalg::SmallVector<Real, dimension>;

  /// Results at the points, a `PointFields` with room for `max_point_count` points.
  ///
  /// @tparam Read What `evaluate` calculates.
  /// @tparam Write What can be stored for the integration.
  template <eval::TargetSet auto Read, eval::TargetSet auto Write = Read>
  using Fields = PointFields<Real, Dimension, Components, MaxPoints, Read, Write>;

  /// How many bytes the results at the points take, for all lanes together.
  ///
  /// @tparam Read What `evaluate` calculates.
  /// @tparam Write What can be stored for the integration.
  template <eval::TargetSet auto Read, eval::TargetSet auto Write = Read>
  static constexpr std::size_t scratch_bytes = sizeof(Fields<Read, Write>);

  /// An evaluator for cells of the given size, with the given points.
  ///
  /// It refers to the places and weights and does not copy them, so they have to live as long.
  ///
  /// @param lengths Length of the cell along each direction. These are plain numbers, or a `Simd`
  ///   if the size differs between lanes.
  /// @param places Where the points are.
  /// @param weights The weight of each point, as a part of the volume of the whole cell. For
  ///   integrals over a part of the cell, they add up to the share of the volume in this part.
  /// @pre All lengths are positive.
  /// @pre There are as many weights as places, and at most `max_point_count`.
  template <class Length>
    requires std::constructible_from<Real, Length>
  ANSATZ_FUNCTION PointEvaluator(const std::array<Length, dimension>& lengths,
                                 std::span<const Place> places [[clang::lifetimebound]],
                                 std::span<const Real> weights [[clang::lifetimebound]])
      : places_(places), weights_(weights) {
    assert(places.size() == weights.size() && places.size() <= max_point_count);
    for (std::size_t d = 0; d < dimension; ++d) {
      const auto length = static_cast<Real>(lengths[d]);
      assert(core::all_of(length > Real(0)));
      inverse_lengths_[d] = Real(1) / length;
      volume_ *= length;
    }
  }

  /// Number of points, the same for all lanes.
  ///
  /// @return It is at least 0 and at most `max_point_count`.
  [[nodiscard]] ANSATZ_FUNCTION std::size_t point_count() const { return places_.size(); }

  /// Evaluates parts of a field at all points.
  ///
  /// @param targets What to evaluate, a sum of tags such as `eval::value + eval::gradient`.
  /// @param u The values at the nodes.
  /// @return The results. They are large for many points, so a kernel with scratch memory calls the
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
  ///   stored to, and not read, stay as they are, and so do places beyond `point_count()`.
  template <auto Read, auto Write>
  ANSATZ_FUNCTION void evaluate(const CellValues& u, Fields<Read, Write>& fields) const {
    for (std::size_t q = 0; q < point_count(); ++q) {
      const Functions functions = functions_at(q);
      if constexpr (Read.contains(eval::divergence)) fields.divergences()[q] = 0;
      for (std::size_t c = 0; c < component_count; ++c) {
        evaluate_from<0, values>(functions,
                                 std::span(u).subspan(c * node_count).template first<node_count>(),
                                 q, c, fields);
      }
    }
  }

  /// The weight of a point in an integral over the cell.
  ///
  /// @param q Number of the point.
  /// @return The weight that the constructor got, times the volume of the cell.
  /// @pre `q` is less than `point_count()`.
  [[nodiscard]] ANSATZ_FUNCTION Real weight(std::size_t q) const {
    assert(q < point_count());
    return weights_[q] * volume_;
  }

private:
  /// The type of the numbers of a basis: that of one lane.
  using Scalar = decltype(core::reduce(Real()));

  /// One number for each node along a direction.
  using Line = std::array<Real, line_nodes>;

  /// The functions of the basis at one point.
  struct Functions {
    /// For each direction, the value of each function.
    std::array<Line, dimension> values;
    /// For each direction, the derivative of each function by the physical coordinate.
    std::array<Line, dimension> derivatives;
  };

  /// Stands for the values, where another number stands for the derivatives along that direction.
  static constexpr std::size_t values = dimension;

  /// The number of nodes along the directions from `Axis` on.
  template <std::size_t Axis>
  static constexpr std::size_t rest_count = detail::power(line_nodes, dimension - Axis);

  /// Evaluates the functions of the basis along each direction.
  ///
  /// Each is a product of distances to the other nodes. Those to earlier nodes and those to later
  /// ones are multiplied in one loop each, without any division, so a point may be at a node.
  ///
  /// @param q Number of the point.
  /// @return The functions there.
  ANSATZ_FUNCTION Functions functions_at(std::size_t q) const {
    Functions result;
    for (std::size_t d = 0; d < dimension; ++d) {
      const Real x = places_[q][d];
      Line& value = result.values[d];
      Line& derivative = result.derivatives[d];
      Real product = 1;
      Real slope = 0;
      for (std::size_t i = 0; i < line_nodes; ++i) {
        value[i] = product;
        derivative[i] = slope;
        const Real distance = x - Real(nodes_[i]);
        slope = slope * distance + product;
        product *= distance;
      }
      product = 1;
      slope = 0;
      for (std::size_t i = line_nodes; i-- > 0;) {
        const Real scale(scales_[i]);
        derivative[i] =
            (derivative[i] * product + value[i] * slope) * (scale * inverse_lengths_[d]);
        value[i] *= product * scale;
        const Real distance = x - Real(nodes_[i]);
        slope = slope * distance + product;
        product *= distance;
      }
    }
    return result;
  }

  /// Continues the evaluation at one point along the directions from `Axis` on.
  ///
  /// @tparam Axis The next direction.
  /// @tparam Part What `in` holds: derivatives along an earlier direction, or `values`.
  /// @param functions The functions of the basis at the point.
  /// @param in Numbers at the point along earlier directions and at the nodes along the others.
  /// @param q The point.
  /// @param c The component.
  /// @param[out] fields The results.
  template <std::size_t Axis, std::size_t Part, class PointResults>
  ANSATZ_FUNCTION void evaluate_from(const Functions& functions,
                                     std::span<const Real, rest_count<Axis>> in, std::size_t q,
                                     std::size_t c, PointResults& fields) const {
    constexpr auto targets = PointResults::read_targets;
    if constexpr (Axis == dimension) {
      if constexpr (Part == values) {
        if constexpr (targets.contains(eval::value)) fields.values(c)[q] = in[0];
      } else {
        if constexpr (targets.contains(eval::gradient)) fields.derivatives(c, Part)[q] = in[0];
        if constexpr (targets.contains(eval::divergence)) {
          if (c == Part) fields.divergences()[q] += in[0];
        }
      }
    } else {
      const auto go_on = [&]<std::size_t Next>(std::integral_constant<std::size_t, Next> /*part*/,
                                               const Line& line) {
        std::array<Real, rest_count<Axis + 1>> out;
        for (std::size_t rest = 0; rest < out.size(); ++rest) {
          out[rest] = line[0] * in[rest * line_nodes];
          for (std::size_t i = 1; i < line_nodes; ++i) {
            out[rest] += line[i] * in[rest * line_nodes + i];
          }
        }
        evaluate_from<Axis + 1, Next>(functions, out, q, c, fields);
      };
      if constexpr (Part == values) {
        if (detail::needs<dimension>(targets, Axis, c)) {
          go_on(std::integral_constant<std::size_t, Axis>(), functions.derivatives[Axis]);
        }
        if (!detail::needs_values_after<dimension>(targets, Axis, c)) return;
      }
      go_on(std::integral_constant<std::size_t, Part>(), functions.values[Axis]);
    }
  }

  /// Where the nodes are.
  static constexpr linalg::SmallVector<Scalar, line_nodes> nodes_{Basis().nodes()};
  /// What makes each function 1 at its node.
  static constexpr std::array<Scalar, line_nodes> scales_ =
      detail::node_scales<Scalar, line_nodes>(Basis().nodes());

  std::span<const Place> places_;                 ///< Where the points are.
  std::span<const Real> weights_;                 ///< Their weights in a cell of volume 1.
  Real volume_ = 1;                               ///< Volume of the cell.
  std::array<Real, dimension> inverse_lengths_{}; ///< 1 over the length along each direction.
};

} // namespace ansatz::tensor
