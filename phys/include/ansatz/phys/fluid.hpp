/// @file
/// What the equations of a flow need to know about a fluid.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>

#include <concepts>
#include <utility>

namespace ansatz::phys {

/// The pressure and the temperature of a fluid at one point, from its density and energy.
///
/// Derivatives by the density are those at a constant internal energy per volume, and the other way
/// round. With them, a flow knows the gradient of the temperature.
///
/// @tparam Real Type of the numbers. With `Simd`, each lane is a point of its own.
template <core::Number Real> struct FluidState {
  Real pressure{};               ///< Pressure \f$p\f$.
  Real temperature{};            ///< Temperature \f$T\f$.
  Real temperature_by_density{}; ///< Derivative of the temperature by the density.
  Real temperature_by_energy{};  ///< Derivative of the temperature by the energy.
  /// Whether the fluid can be in this state, a `bool` or a `SimdMask`. If not, the numbers mean
  /// nothing.
  decltype(std::declval<Real>() > std::declval<Real>()) is_valid{};
};

/// The thermodynamics of a fluid with one density, as a flow needs it.
///
/// - `state(density, energy)` returns the `FluidState` for the mass per volume and the internal
///   energy per volume, both without the kinetic energy of the flow. It is a template over the type
///   of number:
///
/// ```cpp
/// template <core::Number Real>
/// ANSATZ_FUNCTION phys::FluidState<Real> state(const Real& density, const Real& energy) const;
/// ```
///
/// It gets every state that a simulation comes to, also a negative density or NaN, and says so in
/// `is_valid`. It must follow the rules for kernels, see `ansatz::core::Simd`. For an implicit
/// method, `ansatz::core::jvp` differentiates it once more.
///
/// The units are up to the application, as long as they fit each other.
///
/// @tparam F Type of the fluid.
/// @tparam Real Type of the numbers.
template <class F, class Real = double>
concept Fluid = core::Number<Real> && std::copy_constructible<F> &&
                requires(const F& fluid, const Real& density, const Real& energy) {
                  { fluid.state(density, energy) } -> std::same_as<FluidState<Real>>;
                };

} // namespace ansatz::phys
