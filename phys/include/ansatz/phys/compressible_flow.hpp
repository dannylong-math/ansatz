/// @file
/// Flow of a compressible fluid with constant viscosity and conductivity.
#pragma once

#include <ansatz/core/combine.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/phys/compressible_flux.hpp>
#include <ansatz/phys/fluid.hpp>
#include <ansatz/phys/flux_kernels.hpp>
#include <ansatz/phys/lumped_mass.hpp>
#include <ansatz/phys/steps.hpp>
#include <ansatz/tensor/basis.hpp>
#include <ansatz/tensor/cell_evaluator.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <string>
#include <tuple>

namespace ansatz::phys {

/// The parameters of `CompressibleFlow`, in units that fit those of its fluid. All have to be set.
/// With 0 for both, the equations are those of Euler.
struct CompressibleFlowParameters {
  /// The dynamic viscosity \f$\mu\f$, at least 0.
  double viscosity = std::numeric_limits<double>::quiet_NaN();
  /// The thermal conductivity \f$\lambda\f$, at least 0.
  double conductivity = std::numeric_limits<double>::quiet_NaN();
};

/// Flow of a compressible fluid: the equations of Navier and Stokes, with constant viscosity and
/// conductivity.
///
/// The state has the density, the momentum per volume along each direction, and the total energy
/// per volume, in this order. `CompressibleFlux` has the formulas.
///
/// The method is a continuous Galerkin method with a diagonal mass matrix, for periodic domains. It
/// has no stabilization, so the flow has to be smooth and well resolved. It keeps the total
/// \f$\sum_i m_i u_i\f$ of each component constant, where \f$m\f$ is the `LumpedMass`. Explicit
/// steps do so up to rounding, implicit ones up to the tolerance of the solver.
///
/// As the density has no diffusion, polynomials of an odd degree \f$p\f$ give errors of order
/// \f$p + 1\f$ on uniform meshes, but those of an even degree only of order \f$p\f$.
///
/// The same object serves explicit and implicit time stepping. The explicit residual divides by the
/// diagonal `LumpedMass`. The implicit one is \f$M \dot u - r(u)\f$ with the full mass matrix
/// \f$M\f$ of the quadrature. If the points of the basis are its nodes, both matrices are equal.
///
/// ```cpp
/// using Basis = sbp::PolynomialOperator<sbp::Lobatto, 4>; // order 3
/// const mesh::FunctionSpace<3, mesh::ContinuousNodes<3>, 5> space(box);
/// const phys::CompressibleFlow<Basis, 3, MyFluid> physics(
///     my_fluid, {.viscosity = 1.8e-5, .conductivity = 0.026}, box.cell_size());
/// phys::CellResidual residual(physics, space, layout);
/// ```
///
/// For implicit steps in units in which the unknowns differ in size, such as SI units, give the time
/// stepper `FlowErrorWeights`.
///
/// A residual fails with `core::EvaluationError::invalid_state` if the fluid cannot be in the state
/// at a quadrature point, such as one with a negative density.
///
/// It satisfies `CellPhysics`.
///
/// @tparam Basis The nodes and the quadrature along each direction. The nodes include both ends.
/// @tparam Dimension Number of directions, from 1 to 3.
/// @tparam F Type of the `Fluid`.
/// @tparam T Type of the numbers in the fields.
/// @tparam Lanes Number of cells to compute at once.
template <tensor::Basis1D Basis, int Dimension, class F, core::RealNumber T = double, int Lanes = 4>
  requires Fluid<F, core::Simd<T, Lanes>>
class CompressibleFlow {
  static_assert(detail::has_nodes_at_both_ends<Basis>,
                "the first node has to be 0 and the last one 1, as neighboring cells share them");

  using Real = core::Simd<T, Lanes>;                  ///< One number for each cell of a batch.
  using Flux = CompressibleFlux<F, Real, Dimension>; ///< The flux at a point.
  /// Evaluates the state at the points.
  using Evaluator = tensor::CellEvaluator<Basis, Dimension, Flux::component_count, Real>;

public:
  using value_type = T;                                         ///< Type of the numbers.
  static constexpr int component_count = Flux::component_count; ///< Number of components.
  static constexpr int lanes = Lanes; ///< Number of cells to compute at once.

  /// Checks the parameters.
  ///
  /// @param fluid The thermodynamics, of which this object keeps a copy.
  /// @param parameters The viscosity and the conductivity.
  /// @param cell_size Length of every cell along each direction.
  /// @throws core::FatalError if a parameter is missing or not finite, if it is too large for `T`,
  ///   or if it is negative.
  /// @pre All lengths are positive.
  CompressibleFlow(const F& fluid, const CompressibleFlowParameters& parameters,
                   const std::array<double, static_cast<std::size_t>(Dimension)>& cell_size)
      : evaluator_(cell_size),
        flux_{.fluid = fluid,
              .viscosity = checked(parameters.viscosity, "viscosity"),
              .conductivity = checked(parameters.conductivity, "conductivity")} {}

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
  // TODO(benchmarks): each product solves for the temperature again. A setup could keep it, but the
  // fields have no place for values at quadrature points yet.
  [[nodiscard]] auto jvp_steps() const { return std::tuple(flux_jvp_pass(evaluator_, flux_)); }

private:
  /// Converts a parameter.
  ///
  /// @param value The parameter.
  /// @param name What it is, for the message.
  /// @return The same number in each lane.
  /// @throws core::FatalError if it is negative or not finite.
  static Real checked(double value, const char* name) {
    if (value >= 0 && value <= std::numeric_limits<T>::max()) return Real(static_cast<T>(value));
    core::fatal(std::string("the ") + name +
                " has to be finite, also as a number of the type of the state, and not negative");
  }

  Evaluator evaluator_; ///< For the state.
  Flux flux_;           ///< The flux at a point.
};

} // namespace ansatz::phys
