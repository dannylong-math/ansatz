/// @file
/// The flux of mass, momentum and energy in a compressible fluid, at one point.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>
#include <ansatz/phys/fluid.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include <cstddef>

namespace ansatz::phys {

/// The flux in the equations of Navier and Stokes for a compressible fluid.
///
/// The state has `Dimension + 2` components: the density \f$\rho\f$, the momentum per volume
/// \f$\rho u\f$ along each direction, and the energy per volume \f$E\f$, which is the internal
/// energy \f$e\f$ plus the kinetic energy \f$\rho |u|^2 / 2\f$. Their fluxes are
///
/// \f[ \rho u, \qquad \rho u \otimes u + p I - \tau, \qquad
///     (E + p) u - \tau u - \lambda \nabla T \f]
///
/// with the viscous stress \f$\tau = \mu (\nabla u + \nabla u^T - \frac{2}{3} \nabla \cdot u\, I)\f$.
/// The factor 2/3 holds in fewer than three directions too: nothing changes along the others then,
/// but the fluid still has them.
///
/// It maps what `ansatz::tensor` evaluates at a point to what it integrates. For a Jacobian,
/// `ansatz::core::jvp` differentiates it:
///
/// ```cpp
/// const auto change = core::jvp(flux, at_u.read(q), fields.read(q)).derivative;
/// ```
///
/// @tparam F Type of the `Fluid`.
/// @tparam Real Type of the numbers. With `Simd`, each lane is a point of its own.
/// @tparam Dimension Number of directions, from 1 to 3.
template <class F, core::Number Real, int Dimension>
  requires Fluid<F, Real> && (Dimension >= 1 && Dimension <= 3)
struct CompressibleFlux {
  /// Number of components of the state.
  static constexpr int component_count = Dimension + 2;

  /// What the flux reads and gives at a point, as the fields of an evaluator with one point.
  using Fields = tensor::PointFields<Real, Dimension, component_count, 1,
                                     tensor::eval::value + tensor::eval::gradient,
                                     tensor::eval::gradient>;
  /// The state and its gradient at a point.
  using Input = Fields::Input;
  /// The flux at a point.
  using Output = Fields::Output;

  F fluid;           ///< The thermodynamics.
  Real viscosity;    ///< The dynamic viscosity \f$\mu\f$.
  Real conductivity; ///< The thermal conductivity \f$\lambda\f$.

  /// The flux at a point whose state is known to be valid.
  ///
  /// @param in The state and its gradient.
  /// @return The flux. It means nothing if the fluid cannot be in the state.
  [[nodiscard]] ANSATZ_FUNCTION Output operator()(const Input& in) const {
    bool is_valid = false;
    return (*this)(in, is_valid);
  }

  /// The flux at a point, and whether the fluid can be in its state.
  ///
  /// @param in The state and its gradient.
  /// @param[out] is_valid Whether the density and the energy are possible, in all lanes. If not,
  ///   the flux means nothing.
  /// @return The flux.
  [[nodiscard]] ANSATZ_FUNCTION Output operator()(const Input& in, bool& is_valid) const {
    const auto u = in.value();
    const auto slope = in.gradient();
    const Real& density = u[0];
    const Real& total_energy = u[energy];

    linalg::SmallVector<Real, n> velocity;
    Real kinetic = 0; // of a mass
    for (std::size_t i = 0; i < n; ++i) {
      velocity[i] = u[1 + i] / density;
      kinetic += Real(0.5) * velocity[i] * velocity[i];
    }
    const FluidState<Real> state = fluid.state(density, total_energy - density * kinetic);
    is_valid = core::all_of(state.is_valid);

    // Row i has the derivatives of velocity i.
    linalg::SmallMatrix<Real, n, n> velocity_slope;
    Real divergence = 0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t d = 0; d < n; ++d) {
        velocity_slope[i, d] = (slope[1 + i, d] - velocity[i] * slope[0, d]) / density;
      }
      divergence += velocity_slope[i, i];
    }

    linalg::SmallMatrix<Real, n + 2, n> flux;
    for (std::size_t d = 0; d < n; ++d) {
      // The internal energy is E - |rho u|^2 / (2 rho).
      Real energy_slope = slope[energy, d] + kinetic * slope[0, d];
      for (std::size_t i = 0; i < n; ++i) energy_slope -= velocity[i] * slope[1 + i, d];
      const Real temperature_slope =
          state.temperature_by_density * slope[0, d] + state.temperature_by_energy * energy_slope;

      flux[0, d] = u[1 + d];
      flux[energy, d] =
          (total_energy + state.pressure) * velocity[d] - conductivity * temperature_slope;
      for (std::size_t i = 0; i < n; ++i) {
        Real stress = viscosity * (velocity_slope[i, d] + velocity_slope[d, i]);
        if (i == d) stress -= viscosity * Real(2.0 / 3) * divergence;
        flux[1 + i, d] = u[1 + i] * velocity[d] - stress;
        if (i == d) flux[1 + i, d] += state.pressure;
        flux[energy, d] -= stress * velocity[i];
      }
    }
    Output out;
    out.set_flux(flux);
    return out;
  }

private:
  static constexpr auto n = static_cast<std::size_t>(Dimension); ///< `Dimension`.
  static constexpr std::size_t energy = n + 1; ///< The component with the total energy.
};

} // namespace ansatz::phys
