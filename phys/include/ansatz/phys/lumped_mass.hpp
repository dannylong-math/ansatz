/// @file
/// A diagonal mass matrix, for explicit time stepping and as an approximation for implicit one.
///
/// With a method of Galerkin type, the time derivative of the state follows from
/// \f$M \dot u = r\f$. If \f$M\f$ is replaced by a diagonal matrix with the same sums of rows, no
/// system has to be solved. The method computes it once, and divides by it at the end of each
/// residual:
///
/// ```cpp
/// [[nodiscard]] static auto auxiliary_fields() {
///   return std::tuple(phys::auxiliary_field(phys::LumpedMass()));
/// }
/// [[nodiscard]] auto setup_steps() const {
///   return std::tuple(phys::compute_lumped_mass(evaluator_));
/// }
/// [[nodiscard]] auto explicit_residual_steps() const {
///   return std::tuple(phys::cell_pass<core::Combine::add>(...), phys::divide_by_lumped_mass());
/// }
/// ```
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/phys/steps.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include <cstddef>

namespace ansatz::phys {

namespace detail {

// Whether neighboring cells can share nodes. A basis that does not tell its nodes is trusted.
template <class Basis>
inline constexpr bool has_nodes_at_both_ends = [] {
  if constexpr (requires { Basis().nodes(); }) {
    return Basis().nodes()[0] == 0 && Basis().nodes()[Basis::node_count - 1] == 1;
  } else {
    return true;
  }
}();

} // namespace detail

/// Name of an auxiliary field for the diagonal of the mass matrix, on the space of the state.
struct LumpedMass {};

/// Computes the integral of each test function over a cell, which is the part of this cell in the
/// sum of a row of the mass matrix.
///
/// It is positive if the nodes are those of `ansatz::sbp::Lobatto`. With them, the diagonal matrix
/// does not lower the order of the error.
///
/// @tparam Evaluator Type of the `ansatz::tensor::CellEvaluator` for the state.
template <class Evaluator> struct LumpedMassKernel {
  /// What is integrated at the points.
  using Scratch = Evaluator::template Fields<tensor::eval::value>;

  Evaluator evaluator; ///< Integrates over a cell.

  /// Computes a batch of cells.
  ///
  /// @param batch The cells.
  /// @param in Nothing, as the mass does not depend on any field.
  /// @param fields Scratch memory.
  /// @param[in,out] out The integrals are added to it.
  /// @return No failure.
  ANSATZ_FUNCTION core::EvaluationError operator()([[maybe_unused]] const auto& batch,
                                                   [[maybe_unused]] const auto& in, Scratch& fields,
                                                   auto& out) const {
    evaluator.for_each_point(fields, [](const Scratch::Input& /*at_point*/) {
      typename Scratch::Output one;
      for (std::size_t c = 0; c < one.size(); ++c) one[c] = 1;
      return one;
    });
    evaluator.integrate(tensor::eval::value, fields, out);
    return core::EvaluationError::none;
  }
};

/// The step that computes `LumpedMass`, for the setup of a method.
///
/// @param evaluator The evaluator of the state.
/// @return The step.
template <class Evaluator> [[nodiscard]] auto compute_lumped_mass(const Evaluator& evaluator) {
  return cell_pass<core::Combine::add>(LumpedMassKernel<Evaluator>{evaluator}, reads(),
                                       LumpedMass());
}

/// The step that divides the output by `LumpedMass`, after the passes that add to it.
///
/// @return The step.
[[nodiscard]] inline auto divide_by_lumped_mass() {
  return field_operation(
      [](const auto& mass, auto& out) -> core::Result<void, core::EvaluationError> {
        out.set_quotient(out, mass);
        return core::ok();
      },
      reads(LumpedMass()), field::output);
}

/// The step that divides `field::state` by `LumpedMass`, for `mass_inverse_steps` of a method.
///
/// @return The step.
[[nodiscard]] inline auto apply_inverse_lumped_mass() {
  return field_operation(
      [](const auto& mass, const auto& r, auto& out) -> core::Result<void, core::EvaluationError> {
        out.set_quotient(r, mass);
        return core::ok();
      },
      reads(LumpedMass(), field::state), field::output);
}

} // namespace ansatz::phys
