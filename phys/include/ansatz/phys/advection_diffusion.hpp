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
#include <ansatz/phys/flux_kernels.hpp>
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

/// The flux \f$a u - \kappa \nabla u\f$ at one point.
///
/// @tparam Real Type of the numbers. With `Simd`, each lane is a point of its own.
/// @tparam Dimension Number of directions.
template <core::Number Real, int Dimension> struct AdvectionDiffusionFlux {
  /// What the flux reads and gives at a point, as the fields of an evaluator with one point.
  using Fields = tensor::PointFields<Real, Dimension, 1, 1,
                                     tensor::eval::value + tensor::eval::gradient,
                                     tensor::eval::gradient>;
  /// The state and its gradient at a point.
  using Input = Fields::Input;
  /// The flux at a point.
  using Output = Fields::Output;
  /// Products with the Jacobian do not need the state.
  static constexpr bool is_linear = true;

  linalg::SmallVector<Real, static_cast<std::size_t>(Dimension)> velocity; ///< The velocity.
  Real diffusivity;                                                       ///< The diffusivity.

  /// The flux at a point.
  ///
  /// @param in The state and its gradient.
  /// @return The flux.
  [[nodiscard]] ANSATZ_FUNCTION Output operator()(const Input& in) const {
    Output out;
    out.set_flux(outer(in.value(), velocity) - diffusivity * in.gradient());
    return out;
  }
};

/// Linear advection and diffusion of one quantity:
/// \f$\partial_t u + \nabla \cdot (a u - \kappa \nabla u) = 0\f$.
///
/// The method is a continuous Galerkin method for periodic domains. It has no stabilization, so the
/// solution has to be smooth and well resolved. It keeps the total \f$\sum_i m_i u_i\f$ constant,
/// where \f$m\f$ is the `LumpedMass`.
///
/// Polynomials of degree \f$p\f$ give errors of order \f$p + 1\f$ on uniform meshes. Without
/// diffusion, those of an even degree only give order \f$p\f$.
///
/// The same object serves explicit and implicit time stepping. The explicit residual divides by the
/// diagonal `LumpedMass`. The implicit one is \f$M \dot u - r(u)\f$ with the full mass matrix
/// \f$M\f$ of the quadrature. If the points of the basis are its nodes, both matrices are equal.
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
      : evaluator_(cell_size), flux_{} {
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

  /// The same equation with a velocity of 0.
  ///
  /// The Jacobian of its implicit residual is symmetric, which
  /// `ConjugateGradientPreconditioner` needs.
  ///
  /// @return The physics.
  [[nodiscard]] AdvectionDiffusion without_advection() const {
    AdvectionDiffusion diffusion = *this;
    diffusion.flux_.velocity = {};
    return diffusion;
  }

  /// The fields that the method needs.
  ///
  /// @return The mass matrix.
  [[nodiscard]] static auto auxiliary_fields() { return std::tuple(auxiliary_field(LumpedMass())); }

  /// The steps before the first residual.
  ///
  /// @return A pass that computes the mass matrix.
  [[nodiscard]] auto setup_steps() const { return std::tuple(compute_lumped_mass(evaluator_)); }

  /// The steps that compute the time derivative of the state.
  ///
  /// @return One pass, and the division by the mass matrix.
  [[nodiscard]] auto explicit_residual_steps() const {
    return std::tuple(cell_pass<core::Combine::add>(FluxKernel<Evaluator, Flux>{evaluator_, flux_},
                                                    reads(field::state), field::output),
                      divide_by_lumped_mass());
  }

  /// The steps that compute the residual \f$M \dot u - r(u)\f$.
  ///
  /// @return One pass.
  [[nodiscard]] auto implicit_residual_steps() const {
    return std::tuple(
        cell_pass<core::Combine::add>(ImplicitFluxKernel<Evaluator, Flux>{evaluator_, flux_},
                                      reads(field::state, field::time_derivative), field::output));
  }

  /// The steps that divide by the diagonal mass matrix.
  ///
  /// @return One operation.
  [[nodiscard]] static auto mass_inverse_steps() { return std::tuple(apply_inverse_lumped_mass()); }

  /// The steps that multiply with the Jacobian of the implicit residual. A program that uses them
  /// links to the CMake target `ansatz::derivatives`.
  ///
  /// @return One pass.
  [[nodiscard]] auto jvp_steps() const { return std::tuple(flux_jvp_pass(evaluator_, flux_)); }

private:
  using Real = core::Simd<T, Lanes>; ///< One number for each cell of a batch.
  /// Evaluates the state at the points.
  using Evaluator = tensor::CellEvaluator<Basis, Dimension, component_count, Real>;

  using Flux = AdvectionDiffusionFlux<Real, Dimension>; ///< The flux at a point.

  Evaluator evaluator_; ///< For the state.
  Flux flux_;           ///< The flux at a point.
};

} // namespace ansatz::phys
