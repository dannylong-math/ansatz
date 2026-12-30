/// @file
/// Values and gradients of a field at the quadrature points of a cell.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/tensor/apply_along.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>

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

template <class T, std::size_t Rows, std::size_t Columns>
consteval linalg::SmallMatrix<T, Columns, Rows>
transpose(const linalg::SmallMatrix<T, Rows, Columns>& matrix) {
  linalg::SmallMatrix<T, Columns, Rows> result;
  for (std::size_t i = 0; i < Rows; ++i) {
    for (std::size_t j = 0; j < Columns; ++j) result[j, i] = matrix[i, j];
  }
  return result;
}

// The products of the weights along each direction, of which the first changes fastest.
template <class T, std::size_t Points, std::size_t N>
consteval std::array<T, Points> products(const linalg::SmallVector<double, N>& weights) {
  std::array<T, Points> result{};
  for (std::size_t q = 0; q < Points; ++q) {
    double product = 1;
    for (std::size_t rest = q, count = Points; count > 1; rest /= N, count /= N) {
      product *= weights[rest % N];
    }
    result[q] = static_cast<T>(product);
  }
  return result;
}

// What can be added over all points. A `core::LinearCombination` cannot, as it refers to vectors
// that are gone after the call for a point. Nor can `bool`, whose sum is at most 1, or an integer
// that is so small that the sum overflows.
template <class T>
concept Summable = std::is_trivially_copyable_v<T> &&
                   !(std::integral<T> && sizeof(T) < sizeof(int)) && requires(T& total, const T& other) {
                     { total += other } -> std::same_as<T&>;
                   };

} // namespace detail

/// Turns the values of a field at the nodes of a cell into values, gradients and the divergence at
/// its quadrature points, and integrates results at the points.
///
/// The cell is a box with its edges along the coordinate axes. Nodes and points are the products of
/// those of a basis on a line, numbered first along x, then along y and z.
///
/// ```cpp
/// using Basis = tensor::LagrangeBasis<sbp::Lobatto, 4, sbp::Gauss, 5>;
/// const tensor::CellEvaluator<Basis, 3, 1, Real> evaluator(mesh.cell_size());
/// auto fields = evaluator.evaluate(eval::gradient, u);
/// evaluator.for_each_point(fields, [&](const auto& in) {
///   typename decltype(fields)::Output out;
///   out.set_flux(diffusivity * in.gradient());
///   return out;
/// });
/// evaluator.integrate(eval::gradient, fields, out);
/// ```
///
/// The results at the points are large for high orders. A kernel for `core::run_pass` therefore
/// has them in its scratch memory, which `core::KernelScratch` allocates once:
///
/// ```cpp
/// template <class Evaluator> struct Laplace {
///   using Scratch = Evaluator::template Fields<eval::gradient>;
///   Evaluator evaluator;
///
///   core::EvaluationError operator()(const auto& batch, const auto& in, Scratch& fields,
///                                    auto& out) const {
///     const auto& [u] = in;
///     evaluator.evaluate(u, fields);
///     evaluator.for_each_point(fields, [](const Scratch::Input& at_point) {
///       typename Scratch::Output result;
///       result.set_flux(at_point.gradient());
///       return result;
///     });
///     evaluator.integrate(eval::gradient, fields, out);
///     return core::EvaluationError::none;
///   }
/// };
/// ```
///
/// If it needs several, its `Scratch` is a struct of them.
///
/// It works along one direction after the other. In 3D with \f$n\f$ nodes and points along each,
/// that takes a multiple of \f$n^4\f$ operations instead of \f$n^6\f$. If the points are the nodes,
/// it does not interpolate at all. Nothing allocates memory; intermediate results of one component
/// are on the stack.
///
/// `evaluate` and `integrate` are linear, so the derivative of each along a direction is the same
/// function, called with the direction. Only what happens at a point has to be differentiated. The
/// Jacobian of a residual at `u`, times a direction `v`, is
///
/// ```cpp
/// evaluator.evaluate(u, at_u);
/// evaluator.evaluate(v, fields);
/// evaluator.for_each_point([&](std::size_t q) {
///   // `flux` is the function that the residual gives to for_each_point.
///   fields.store(q, core::jvp(flux, at_u.read(q), fields.read(q)).derivative);
/// });
/// evaluator.integrate(targets, fields, out);
/// ```
///
/// where `at_u` and `fields` are `Fields` of the same type.
///
/// For points that do not form a grid, `ansatz::tensor::PointEvaluator` has the same members.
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

  /// How many bytes the results at the points take, for all lanes together.
  ///
  /// This is what a kernel needs as scratch memory if it has these `Fields` in its `Scratch`. The
  /// report of the `core::MemoryRegistry` counts it. The intermediate results of one component,
  /// which are smaller, stay on the stack.
  ///
  /// @tparam Read What `evaluate` calculates.
  /// @tparam Write What can be stored for the integration.
  template <eval::TargetSet auto Read, eval::TargetSet auto Write = Read>
  static constexpr std::size_t scratch_bytes = sizeof(Fields<Read, Write>);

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
      volume_ *= length;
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

  /// Calls a function for each point.
  ///
  /// @param function Called as `function(q)` with the number of the point. It may only change
  ///   results of its own point, so that a GPU can work on all points at once. Use `sum` to add
  ///   something over all points.
  template <std::invocable<std::size_t> Function>
  ANSATZ_FUNCTION void for_each_point(const Function& function) const {
    for (std::size_t q = 0; q < point_count; ++q) function(q);
  }

  /// Replaces what was evaluated at each point by what a function makes of it.
  ///
  /// The function gets a copy, and its result is stored after it has returned, so it can use what
  /// was evaluated in any order. What it does not set is stored as 0.
  ///
  /// @param[in,out] fields What was evaluated, then what to integrate.
  /// @param function Called as `function(in)` with a `Fields::Input`. Returns a `Fields::Output`.
  template <auto Read, auto Write, class Function>
    requires std::same_as<
        std::invoke_result_t<const Function&, const typename Fields<Read, Write>::Input&>,
        typename Fields<Read, Write>::Output>
  ANSATZ_FUNCTION void for_each_point(Fields<Read, Write>& fields,
                                      const Function& function) const {
    for (std::size_t q = 0; q < point_count; ++q) fields.store(q, function(fields.read(q)));
  }

  /// Adds what a function returns for each point.
  ///
  /// ```cpp
  /// // The integral of u^2 over the cell.
  /// const Real integral = evaluator.sum([&](std::size_t q) {
  ///   const Real u = fields.value(q)[0];
  ///   return evaluator.weight(q) * u * u;
  /// });
  /// ```
  ///
  /// This is the only way for a kernel to combine results of several points, as a GPU has to do it
  /// in another way than a loop. With `Simd`, each lane has a sum of its own.
  ///
  /// @param function Called as `function(q)` with the number of the point. It returns a number, or
  ///   something else with `+=`, such as a `linalg::SmallVector` for several sums at once. To count
  ///   points, return 0 or 1 as an `int`, as `bool` and integers smaller than `int` do not compile.
  /// @return The sum, without any weights but those that the function includes. Its last digits
  ///   depend on the order of the points, which can differ between backends.
  // TODO: a maximum over the points, for limits of the time step.
  template <std::invocable<std::size_t> Function>
    requires detail::Summable<std::invoke_result_t<const Function&, std::size_t>>
  [[nodiscard]] ANSATZ_FUNCTION auto sum(const Function& function) const {
    auto total = function(std::size_t{0});
    for (std::size_t q = 1; q < point_count; ++q) total += function(q);
    return total;
  }

  /// The weight of a point in an integral over the cell.
  ///
  /// @param q Number of the point.
  /// @return Its part of the volume of the cell, which is the sum of all weights.
  /// @pre `q` is less than `point_count`.
  [[nodiscard]] ANSATZ_FUNCTION Real weight(std::size_t q) const {
    assert(q < point_count);
    return weights_[q] * volume_;
  }

  /// Integrates what was stored at the points, multiplied with each test function.
  ///
  /// There is one test function \f$\varphi\f$ for each value at the nodes: the field in which it is
  /// 1 and all others are 0. The integrals, listed in point_fields.hpp, are sums over the points with
  /// their weights. So this is the transpose of `evaluate`: with the same targets, the dot product
  /// of the result with values \f$u\f$ is the weighted sum over all points of what is stored, times
  /// what `evaluate` gives for \f$u\f$.
  ///
  /// @param targets What the result is tested with, a sum of tags. It may be a part of what can be
  ///   stored.
  /// @param fields What was stored.
  /// @param[in,out] out The integrals are added to these numbers, one for each value at the nodes.
  /// @pre At each point, something was stored for each of the targets. Otherwise the integral is
  ///   that of what `evaluate` left there. The form of `for_each_point` with `fields` ensures it.
  template <eval::TargetSet Targets, auto Read, auto Write>
    requires(Write.contains(Targets{}))
  ANSATZ_FUNCTION void integrate([[maybe_unused]] Targets targets,
                                 const Fields<Read, Write>& fields, CellValues& out) const {
    for (std::size_t c = 0; c < component_count; ++c) {
      integrate_from<0, values, Targets{}>(
          fields, c, std::span(out).subspan(c * node_count).template first<node_count>());
    }
  }

private:
  /// The type of the numbers in matrices: that of one lane.
  using Scalar = decltype(core::reduce(Real()));

  /// Matrices of the basis, which turn numbers at nodes into numbers at points.
  using ToPoints = linalg::SmallMatrix<Scalar, line_points, line_nodes>;
  /// Their transposes.
  using ToNodes = linalg::SmallMatrix<Scalar, line_nodes, line_points>;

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

  /// Integrates along the directions from `Axis` on. The reverse of `evaluate_from`.
  ///
  /// @tparam Axis The first of these directions.
  /// @tparam Part What `out` is multiplied with later: derivatives along an earlier direction, or
  ///   `values`.
  /// @tparam Targets What to integrate.
  /// @param fields What is stored at the points.
  /// @param c The component.
  /// @param[in,out] out The results are added to it. These are numbers at the points along earlier
  ///   directions and at the nodes along the others.
  template <std::size_t Axis, std::size_t Part, auto Targets, class PointResults>
  ANSATZ_FUNCTION void integrate_from(const PointResults& fields, std::size_t c,
                                      std::span<Real, mixed_count<Axis>> out) const {
    if constexpr (Part == values) {
      if (detail::needs<dimension>(Targets, Axis, c)) {
        integrate_along<Axis, Axis, false, Targets>(derivative_transposed_, fields, c, out);
      }
      if (!detail::needs_values_after<dimension>(Targets, Axis, c)) return;
    }
    integrate_along<Axis, Part, Basis::is_collocated, Targets>(interpolation_transposed_, fields, c,
                                                               out);
  }

  /// Integrates along all directions after `Axis`, then goes from points to nodes along `Axis`.
  ///
  /// @tparam Axis The direction.
  /// @tparam Part What the numbers that this step starts with are multiplied with.
  /// @tparam Skip Whether the matrix is the identity.
  /// @tparam Targets What to integrate.
  /// @param matrix The matrix for this step.
  /// @param fields What is stored at the points.
  /// @param c The component.
  /// @param[in,out] out The results are added to it.
  template <std::size_t Axis, std::size_t Part, bool Skip, auto Targets, class PointResults>
  ANSATZ_FUNCTION void integrate_along(const ToNodes& matrix, const PointResults& fields,
                                       std::size_t c,
                                       std::span<Real, mixed_count<Axis>> out) const {
    constexpr bool is_last = Axis + 1 == dimension;
    if constexpr (Skip && is_last) {
      add_weighted<Part, Targets>(fields, c, out);
    } else if constexpr (Skip) {
      integrate_from<Axis + 1, Part, Targets>(fields, c, out);
    } else {
      std::array<Real, mixed_count<Axis + 1>> in{};
      if constexpr (is_last) {
        add_weighted<Part, Targets>(fields, c, in);
      } else {
        integrate_from<Axis + 1, Part, Targets>(fields, c, in);
      }
      constexpr std::size_t before = detail::power(line_points, Axis);
      constexpr std::size_t after = detail::power(line_nodes, dimension - Axis - 1);
      apply_along<before, after>(
          matrix, std::span(in),
          [&](std::size_t place, const Real& result) { out[place] += result; });
    }
  }

  /// Adds what is stored at the points, times their weights. The reverse of `store_at_point`.
  ///
  /// @tparam Part What it is multiplied with later: derivatives along a direction, or `values`.
  /// @tparam Targets What to integrate.
  /// @param fields What is stored at the points.
  /// @param c The component.
  /// @param[in,out] out One number for each point.
  template <std::size_t Part, auto Targets, class PointResults>
  ANSATZ_FUNCTION void add_weighted(const PointResults& fields, std::size_t c,
                                    std::span<Real, point_count> out) const {
    if constexpr (Part == values) {
      if constexpr (Targets.contains(eval::value)) {
        const auto sources = fields.values(c);
        for (std::size_t q = 0; q < point_count; ++q) out[q] += sources[q] * weight(q);
      }
    } else {
      const Real scale = volume_ * inverse_lengths_[Part];
      if constexpr (Targets.contains(eval::gradient)) {
        const auto fluxes = fields.derivatives(c, Part);
        for (std::size_t q = 0; q < point_count; ++q) out[q] += fluxes[q] * (weights_[q] * scale);
      }
      if constexpr (Targets.contains(eval::divergence)) {
        if (c != Part) return;
        const auto pressures = fields.divergences();
        for (std::size_t q = 0; q < point_count; ++q) {
          out[q] += pressures[q] * (weights_[q] * scale);
        }
      }
    }
  }

  static constexpr ToPoints interpolation_{Basis().interpolation()}; ///< Values from values.
  static constexpr ToPoints derivative_{Basis().derivative()};       ///< Derivatives from values.

  /// From points to nodes, for values.
  static constexpr ToNodes interpolation_transposed_ = detail::transpose(interpolation_);
  /// From points to nodes, for derivatives.
  static constexpr ToNodes derivative_transposed_ = detail::transpose(derivative_);
  /// The weight of each point in a cell with edges of length 1.
  static constexpr std::array<Scalar, point_count> weights_ =
      detail::products<Scalar, point_count, line_points>(Basis().weights());

  Real volume_ = 1;                               ///< Volume of the cell.
  std::array<Real, dimension> inverse_lengths_{}; ///< 1 over the length along each direction.
};

} // namespace ansatz::tensor
