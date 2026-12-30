/// @file
/// Transport of a quantity with a constant velocity, and its diffusion.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/phys/lumped_mass.hpp>
#include <ansatz/phys/steps.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <tuple>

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

/// The parameters of `AdvectionDiffusion`, in units that the application chooses. All have to be
/// set.
///
/// @tparam Dimension Number of directions.
template <int Dimension> struct AdvectionDiffusionParameters {
  /// The velocity \f$a\f$ along each direction.
  std::array<double, static_cast<std::size_t>(Dimension)> velocity = [] {
    std::array<double, static_cast<std::size_t>(Dimension)> unset{};
    unset.fill(std::numeric_limits<double>::quiet_NaN());
    return unset;
  }();
  /// The diffusivity \f$\kappa\f$, at least 0.
  double diffusivity = std::numeric_limits<double>::quiet_NaN();
};

/// The flux \f$a u - \kappa \nabla u\f$, integrated with the gradient of each test function.
///
/// @tparam Evaluator Type of the `ansatz::tensor::CellEvaluator`.
/// @tparam Real Type of the numbers in the evaluator.
/// @tparam Dimension Number of directions.
template <class Evaluator, core::Number Real, int Dimension> struct AdvectionDiffusionKernel {
  /// The state and its gradient at the points, then the flux.
  using Scratch = Evaluator::template Fields<tensor::eval::value + tensor::eval::gradient,
                                             tensor::eval::gradient>;

  Evaluator evaluator;                                                    ///< For the state.
  linalg::SmallVector<Real, static_cast<std::size_t>(Dimension)> velocity; ///< The velocity.
  Real diffusivity;                                                       ///< The diffusivity.

  /// Computes a batch of cells.
  ///
  /// @param batch The cells.
  /// @param in The state.
  /// @param fields Scratch memory.
  /// @param[in,out] out The integrals are added to it.
  /// @return No failure.
  ANSATZ_FUNCTION core::EvaluationError operator()([[maybe_unused]] const auto& batch,
                                                   const auto& in, Scratch& fields,
                                                   auto& out) const {
    const auto& [u] = in;
    evaluator.evaluate(u, fields);
    evaluator.for_each_point(fields, [this](const Scratch::Input& at_point) {
      typename Scratch::Output result;
      result.set_flux(outer(at_point.value(), velocity) - diffusivity * at_point.gradient());
      return result;
    });
    evaluator.integrate(tensor::eval::gradient, fields, out);
    return core::EvaluationError::none;
  }
};

/// Linear advection and diffusion of one quantity:
/// \f$\partial_t u + \nabla \cdot (a u - \kappa \nabla u) = 0\f$.
///
/// The method is a continuous Galerkin method with a diagonal mass matrix, for periodic domains. It
/// has no stabilization, so the solution has to be smooth and well resolved. It keeps the total
/// \f$\sum_i m_i u_i\f$ constant, where \f$m\f$ is the `LumpedMass`.
///
/// ```cpp
/// using Basis = sbp::PolynomialOperator<sbp::Lobatto, 3>; // order 2
/// const mesh::FunctionSpace<3, mesh::ContinuousNodes<2>> space(box);
/// const phys::AdvectionDiffusion<Basis, 3> physics(
///     {.velocity = {1, 0, 0}, .diffusivity = 0.01}, box.cell_size());
/// phys::CellResidual residual(physics, space, layout);
/// ```
///
/// It satisfies `CellPhysics`.
///
/// @tparam Basis The nodes and the quadrature along each direction. The nodes include both ends.
/// @tparam Dimension Number of directions, from 1 to 3.
/// @tparam T Type of the numbers in the fields.
/// @tparam Lanes Number of cells to compute at once.
template <tensor::Basis1D Basis, int Dimension, core::RealNumber T = double, int Lanes = 4>
class AdvectionDiffusion {
  static_assert(detail::has_nodes_at_both_ends<Basis>,
                "the first node has to be 0 and the last one 1, as neighboring cells share them");

public:
  using value_type = T;                     ///< Type of the numbers in the fields.
  static constexpr int component_count = 1; ///< Number of components of the state.
  static constexpr int lanes = Lanes;       ///< Number of cells to compute at once.

  /// Checks the parameters.
  ///
  /// @param parameters The velocity and the diffusivity.
  /// @param cell_size Length of every cell along each direction.
  /// @throws core::FatalError if a parameter is missing or not finite, if it is too large for `T`,
  ///   or if the diffusivity is negative.
  /// @pre All lengths are positive.
  AdvectionDiffusion(const AdvectionDiffusionParameters<Dimension>& parameters,
                     const std::array<double, static_cast<std::size_t>(Dimension)>& cell_size)
      : flux_{.evaluator = Evaluator(cell_size), .velocity = {}, .diffusivity = {}} {
    // This is false for NaN.
    const auto is_finite = [](double x) { return std::abs(x) <= std::numeric_limits<T>::max(); };
    if (!std::ranges::all_of(parameters.velocity, is_finite)) {
      core::fatal("the velocity has to be finite, also as a number of the type of the state");
    }
    if (!is_finite(parameters.diffusivity) || parameters.diffusivity < 0) {
      core::fatal("the diffusivity has to be finite, also as a number of the type of the state, and "
                  "not negative");
    }
    flux_.diffusivity = Real(static_cast<T>(parameters.diffusivity));
    for (std::size_t d = 0; d < parameters.velocity.size(); ++d) {
      flux_.velocity[d] = Real(static_cast<T>(parameters.velocity[d]));
    }
  }

  /// The fields that the method needs.
  ///
  /// @return The mass matrix.
  [[nodiscard]] static auto auxiliary_fields() { return std::tuple(auxiliary_field(LumpedMass())); }

  /// The steps before the first residual.
  ///
  /// @return A pass that computes the mass matrix.
  [[nodiscard]] auto setup_steps() const { return std::tuple(compute_lumped_mass(flux_.evaluator)); }

  /// The steps that compute the time derivative of the state.
  ///
  /// @return One pass, and the division by the mass matrix.
  [[nodiscard]] auto explicit_residual_steps() const {
    return std::tuple(cell_pass<core::Combine::add>(flux_, reads(field::state), field::output),
                      divide_by_lumped_mass());
  }

private:
  using Real = core::Simd<T, Lanes>; ///< One number for each cell of a batch.
  /// Evaluates the state at the points.
  using Evaluator = tensor::CellEvaluator<Basis, Dimension, component_count, Real>;

  AdvectionDiffusionKernel<Evaluator, Real, Dimension> flux_; ///< The kernel of the pass.
};

} // namespace ansatz::phys
