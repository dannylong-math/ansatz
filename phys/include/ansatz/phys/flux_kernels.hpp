/// @file
/// Kernels for conservation laws \f$\partial_t u + \nabla \cdot f(u, \nabla u) = 0\f$ in a
/// continuous Galerkin method without stabilization.
///
/// A method only has to say what the flux \f$f\f$ is at one point. The kernels turn it into the
/// parts of a residual, for explicit and for implicit time stepping, so both solve the same
/// equations.
///
/// The flux is an object like `AdvectionDiffusionFlux` or `CompressibleFlux`:
///
/// - `flux(in)` takes a `Flux::Input` with the state and its gradient at a point, and returns the
///   flux as a `Flux::Output`. These are the types of `ansatz::tensor::PointFields` for values and
///   gradients that are read, and gradients that are stored.
/// - What else it needs, such as a diffusivity, are its members.
/// - If some states are impossible, `flux(in, is_valid)` also sets a `bool` that says whether the
///   state is possible in all lanes. Residuals then fail with
///   `ansatz::core::EvaluationError::invalid_state`.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/tensor/point_fields.hpp>

#include <concepts>
#include <cstddef>
#include <functional>

namespace ansatz::phys {

namespace detail {

// Replaces the state and its gradient at each point by finish(flux). Fails if a state is
// impossible.
template <class Evaluator, class Flux, class Fields, class Finish>
ANSATZ_FUNCTION core::EvaluationError store_fluxes(const Evaluator& evaluator, const Flux& flux,
                                                   Fields& fields, const Finish& finish) {
  using Input = Flux::Input;
  if constexpr (std::invocable<const Flux&, const Input&, bool&>) {
    const int invalid_points = evaluator.sum([&](std::size_t q) {
      bool is_valid = false;
      fields.store(q, finish(flux(fields.read(q), is_valid)));
      return is_valid ? 0 : 1;
    });
    return invalid_points == 0 ? core::EvaluationError::none : core::EvaluationError::invalid_state;
  } else {
    evaluator.for_each_point(fields, [&](const Input& in) { return finish(flux(in)); });
    return core::EvaluationError::none;
  }
}

} // namespace detail

/// Adds \f$\int f(u, \nabla u) \cdot \nabla \varphi\f$ for each test function \f$\varphi\f$, which
/// is the time derivative of the state times the mass matrix.
///
/// @tparam Evaluator Type of the `ansatz::tensor::CellEvaluator` for the state.
/// @tparam Flux Type of the flux at a point.
template <class Evaluator, class Flux> struct FluxKernel {
  /// The state and its gradient at the points, then the flux.
  using Scratch = Evaluator::template Fields<tensor::eval::value + tensor::eval::gradient,
                                             tensor::eval::gradient>;

  Evaluator evaluator; ///< For the state.
  Flux flux;           ///< The flux at a point.

  /// Computes a batch of cells.
  ///
  /// @param batch The cells.
  /// @param in The state.
  /// @param fields Scratch memory.
  /// @param[in,out] out The integrals are added to it.
  /// @return `invalid_state` if the flux says that the state at a point is impossible.
  ANSATZ_FUNCTION core::EvaluationError operator()([[maybe_unused]] const auto& batch,
                                                   const auto& in, Scratch& fields,
                                                   auto& out) const {
    const auto& [u] = in;
    evaluator.evaluate(u, fields);
    const core::EvaluationError error =
        detail::store_fluxes(evaluator, flux, fields, std::identity());
    evaluator.integrate(tensor::eval::gradient, fields, out);
    return error;
  }
};

/// Adds \f$\int \dot u \, \varphi - f(u, \nabla u) \cdot \nabla \varphi\f$ for each test function
/// \f$\varphi\f$, which is a residual for implicit time stepping.
///
/// The first term is the mass matrix that belongs to the quadrature, times \f$\dot u\f$. It is
/// diagonal only if the points are the nodes.
///
/// @tparam Evaluator Type of the `ansatz::tensor::CellEvaluator` for the state.
/// @tparam Flux Type of the flux at a point.
template <class Evaluator, class Flux> struct ImplicitFluxKernel {
  /// What the kernel has at the points.
  struct Scratch {
    FluxKernel<Evaluator, Flux>::Scratch state;                         ///< Then the flux.
    Evaluator::template Fields<tensor::eval::value> time_derivative; ///< Of the state.
  };

  Evaluator evaluator; ///< For the state.
  Flux flux;           ///< The flux at a point.

  /// Computes a batch of cells.
  ///
  /// @param batch The cells.
  /// @param in The state and its time derivative.
  /// @param scratch Scratch memory.
  /// @param[in,out] out The integrals are added to it.
  /// @return `invalid_state` if the flux says that the state at a point is impossible.
  ANSATZ_FUNCTION core::EvaluationError operator()([[maybe_unused]] const auto& batch,
                                                   const auto& in, Scratch& scratch,
                                                   auto& out) const {
    const auto& [u, u_dot] = in;
    evaluator.evaluate(u_dot, scratch.time_derivative);
    evaluator.integrate(tensor::eval::value, scratch.time_derivative, out);

    evaluator.evaluate(u, scratch.state);
    const auto negate = [](Flux::Output result) {
      for (std::size_t i = 0; i < result.size(); ++i) result[i] = -result[i];
      return result;
    };
    const core::EvaluationError error =
        detail::store_fluxes(evaluator, flux, scratch.state, negate);
    evaluator.integrate(tensor::eval::gradient, scratch.state, out);
    return error;
  }
};

} // namespace ansatz::phys
