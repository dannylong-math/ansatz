/// @file
/// Acceptable errors of density, momentum and energy, for implicit steps of a flow.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/for_each.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/phys/fluid.hpp>

#include <cmath>
#include <cstddef>
#include <utility>

namespace ansatz::phys {

/// Tells the solver of implicit steps how much an error in each unknown of a flow matters.
///
/// In SI units, the energy of air is about 1e5 times its density, and it can be 0, as it counts
/// from a reference state. The tolerances of `ansatz::ode::TimeStepperSettings` do not know that.
/// The solver then works on errors that do not matter, and may never reach its tolerance because of
/// rounding. This is an `ansatz::ode::ErrorWeights` with errors that fit each other:
///
/// ```cpp
/// stepper.add_error_weights(phys::FlowErrorWeights(fluid, 1e-6));
/// ```
///
/// At each node, the acceptable error is a fraction of
///
/// - the density \f$\rho\f$,
/// - \f$\sqrt{\rho E}\f$ for each momentum per volume, also for one that is 0,
/// - \f$E = \rho c_v T + \rho |u|^2 / 2\f$ for the energy per volume, where \f$c_v\f$ is the heat
///   capacity of a mass at constant volume. This does not depend on the reference state.
///
/// At a small Mach number \f$\mathrm{Ma}\f$, the relative error of the momentum can so be larger than
/// the fraction, by about \f$1 / \mathrm{Ma}\f$.
///
/// If the state at the start of a step is impossible, the time stepper reports the failure without
/// trying a smaller step. `RequireValidStates` prevents that, as it rejects the step before.
///
/// @tparam F Type of the `Fluid`.
template <Fluid F> class FlowErrorWeights {
public:
  /// Creates the function.
  ///
  /// @param fluid The thermodynamics, of which this object keeps a copy.
  /// @param relative_tolerance The fraction. It replaces both tolerances of the time stepper.
  ///   Rounding limits it: its product with the `residual_tolerance` in `nonlin::NewtonSettings`
  ///   should be at least 100 times the machine epsilon of the numbers. With the default there, 1e-8
  ///   works in `double`, but nothing useful in `float`. For 1e-2 in `float`, set
  ///   `residual_tolerance` to 1e-3.
  /// @throws core::FatalError if the fraction is not positive and finite.
  FlowErrorWeights(F fluid, double relative_tolerance)
      : fluid_(std::move(fluid)), relative_tolerance_(relative_tolerance) {
    if (!(relative_tolerance > 0 && std::isfinite(relative_tolerance))) {
      core::fatal("the relative tolerance of a flow has to be positive and finite");
    }
  }

  /// Computes the weights of the nodes of this rank.
  ///
  /// @param u The state, with the components of a `CompressibleFlow`.
  /// @param[in,out] weights 1 / (acceptable error) is added to each entry.
  /// @return A success, or `core::EvaluationError::invalid_state` and the number of the first node
  ///   in whose state the fluid cannot be.
  /// @throws core::FatalError if the state has fewer than three components.
  template <class T, class B, class C>
    requires Fluid<F, T>
  core::Result<void, core::EvaluationError> operator()(const linalg::Vector<T, B, C>& u,
                                                       linalg::Vector<T, B, C>& weights) const {
    const core::Shape& shape = u.layout().shape();
    if (shape.components < 3) {
      core::fatal("a flow has at least a density, a momentum and an energy");
    }
    const T* const values = u.values().data();
    T* const results = weights.values().data();
    const auto components = static_cast<std::size_t>(shape.components);
    return core::for_each(
        u.layout().context(), {.begin = 0, .end = shape.owned},
        [fluid = fluid_, factor = static_cast<T>(1 / relative_tolerance_), values, results,
         components] ANSATZ_FUNCTION(core::LocalIndex node) {
          const std::size_t first = static_cast<std::size_t>(node) * components;
          const T* const state = values + first;
          T* const weight = results + first;
          const T density = state[0];
          T squares = 0;
          for (std::size_t c = 1; c + 1 < components; ++c) squares += state[c] * state[c];
          const T kinetic = squares / (2 * density);
          const FluidState<T> at_node = fluid.state(density, state[components - 1] - kinetic);
          if (!at_node.is_valid) return core::EvaluationError::invalid_state;
          // The derivative of the temperature by the energy is 1 / (density c_v).
          const T energy = at_node.temperature / at_node.temperature_by_energy + kinetic;
          weight[0] += factor / density;
          for (std::size_t c = 1; c + 1 < components; ++c) {
            weight[c] += factor / std::sqrt(density * energy);
          }
          weight[components - 1] += factor / energy;
          return core::EvaluationError::none;
        });
  }

private:
  F fluid_;                   ///< The thermodynamics.
  double relative_tolerance_; ///< The acceptable errors as a fraction.
};

} // namespace ansatz::phys
