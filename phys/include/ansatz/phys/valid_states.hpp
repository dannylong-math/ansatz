/// @file
/// A check that a fluid can be in the states of a flow.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/for_each.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/phys/fluid.hpp>

#include <cstddef>
#include <utility>

namespace ansatz::phys {

/// Fails if the fluid cannot be in the state of a node, such as one with a negative density.
///
/// A residual notices such a state too, but an explicit method calls it only in the next step, when
/// the state has been accepted, and then the run ends. This is an
/// `ansatz::ode::StatePostprocessor` that finds it before, so that the time stepper repeats the
/// step with a smaller size:
///
/// ```cpp
/// stepper.add_step_postprocessor(phys::RequireValidStates(fluid));
/// ```
///
/// Added as a stage postprocessor, it also looks at the states within a step.
///
/// An implicit step evaluates the residual at its final state, so it is repeated without this
/// check if the state is impossible at a quadrature point. If those are the nodes, the check finds
/// nothing more.
///
/// It checks the nodes. If the quadrature points are others, the state there can be impossible even
/// so. The residual reports it, which is too late for a smaller step.
///
/// @tparam F Type of the `Fluid`.
template <Fluid F> class RequireValidStates {
public:
  /// Creates the check.
  ///
  /// @param fluid The thermodynamics, of which this object keeps a copy.
  explicit RequireValidStates(F fluid) : fluid_(std::move(fluid)) {}

  /// Looks at all nodes of this rank.
  ///
  /// @param t The time, which does not matter.
  /// @param u The state, with the components of a `CompressibleFlow`.
  /// @return A success, or `core::EvaluationError::invalid_state` and the number of the first such
  ///   node.
  /// @throws core::FatalError if the state has fewer than three components.
  template <class T, class B, class C>
    requires Fluid<F, T>
  core::Result<void, core::EvaluationError>
  operator()([[maybe_unused]] double t, const linalg::Vector<T, B, C>& u) const {
    const core::Shape& shape = u.layout().shape();
    if (shape.components < 3) {
      core::fatal("a flow has at least a density, a momentum and an energy");
    }
    const T* const values = u.values().data();
    const auto components = static_cast<std::size_t>(shape.components);
    return core::for_each(
        u.layout().context(), {.begin = 0, .end = shape.owned},
        [fluid = fluid_, values, components] ANSATZ_FUNCTION(core::LocalIndex node) {
          const T* const state = values + static_cast<std::size_t>(node) * components;
          const T density = state[0];
          T squares = 0;
          for (std::size_t c = 1; c + 1 < components; ++c) squares += state[c] * state[c];
          const T energy = state[components - 1] - squares / (2 * density);
          return fluid.state(density, energy).is_valid ? core::EvaluationError::none
                                                       : core::EvaluationError::invalid_state;
        });
  }

private:
  F fluid_; ///< The thermodynamics.
};

} // namespace ansatz::phys
