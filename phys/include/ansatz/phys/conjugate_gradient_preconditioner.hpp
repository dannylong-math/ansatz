/// @file
/// A preconditioner for implicit time steps, which solves a simpler equation in each application.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/conjugate_gradient.hpp>
#include <ansatz/linalg/inner_solve.hpp>

#include <memory>
#include <optional>
#include <utility>

namespace ansatz::phys {

/// The options of `ConjugateGradientPreconditioner`.
struct ConjugateGradientPreconditionerSettings {
  /// How small the residual of the simpler equation has to get, as a fraction of its right-hand
  /// side. More accuracy saves few iterations of the outer solver.
  double relative_tolerance = 0.1;
  /// Most iterations in one application. A result that has not reached the tolerance by then is
  /// used all the same if its residual is smaller than that of 0. Otherwise the application fails,
  /// and the step is repeated with a smaller size. The residual can grow for many iterations, so a
  /// small limit costs more than it saves if a step is long compared to the time in which the
  /// diffusion crosses a cell.
  // TODO: accept each result that is cut short, as CG makes the error smaller in every iteration.
  // ConjugateGradient would have to return it though its residual is larger than that of the guess.
  int max_iterations = 1000;
};

/// Preconditions implicit time steps with a simpler equation, whose Jacobian is symmetric and
/// positive definite. It is an `ansatz::ode::Preconditioner`.
///
/// Diffusion makes the systems of long time steps hard to solve: the number of iterations grows
/// with the square root of (diffusivity * time step / square of the distance between nodes). This
/// object solves for the diffusion alone, roughly, with the method of conjugate gradients (CG). The
/// outer solver then only has to correct for the rest of the equation:
///
/// ```cpp
/// phys::CellResidual residual(physics, space, layout);
/// phys::CellResidual diffusion(physics.without_advection(), space, layout);
/// phys::ConjugateGradientPreconditioner preconditioner({}, diffusion, layout);
/// stepper.add_preconditioner(preconditioner);
/// registry.connect(diffusion);
/// registry.connect(preconditioner);
/// ```
///
/// It hardly helps if advection dominates, that is, if the time step is long compared to the time
/// in which the velocity crosses a cell, but diffusion is weak.
///
/// CG itself is preconditioned with the diagonal mass matrix of the simpler physics. Each
/// application is a slightly different operator, so the outer solver has to be flexible, as
/// `ansatz::linalg::Gmres` is by default. For a time slab, it is applied to each node.
///
/// After a change of the mesh, the simpler residual needs new physics as well, see `CellResidual`.
///
/// @tparam Residual Type of the `CellResidual`.
template <class Residual> class ConjugateGradientPreconditioner {
public:
  using vector_type = Residual::vector_type; ///< Type of the vectors.
  using value_type = Residual::value_type;   ///< Type of the numbers.
  using layout_type = Residual::layout_type; ///< Type of the layout.
  /// What functions return.
  using result_type = core::Result<void, core::EvaluationError>;

  /// Refers to the residual of the simpler equation.
  ///
  /// @param settings The options.
  /// @param simpler The residual. It has to live longer than this object. Its physics have
  ///   `jvp_steps` and `mass_inverse_steps`.
  /// @param layout The layout of the state.
  /// @throws core::FatalError if the tolerance is not at least 0 and less than 1, or if there are
  ///   no iterations.
  ConjugateGradientPreconditioner(const ConjugateGradientPreconditionerSettings& settings,
                                  Residual& simpler, const layout_type& layout)
      : jacobian_{&simpler}, mass_{&simpler}, layout_(layout),
        solver_({.max_iterations = settings.max_iterations,
                 .start_from_zero = true,
                 .flexible = false},
                layout),
        inverse_({.relative_tolerance = settings.relative_tolerance, .accept_any_progress = true},
                 solver_, jacobian_, mass_) {}

  ConjugateGradientPreconditioner(const ConjugateGradientPreconditioner&) = delete;
  ConjugateGradientPreconditioner& operator=(const ConjugateGradientPreconditioner&) = delete;

  /// Creates the vectors. Programs call `registry.connect(preconditioner)` instead, which calls
  /// this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry> void create_storage(Registry& registry) {
    const auto create = [this] {
      return layout_.template create_vector<value_type>(core::Lifetime::scratch);
    };
    jacobian_.vectors.emplace(Vectors{create(), create(), create()});
    solver_.create_storage(registry);
  }

  /// Sets the state at which the Jacobian is taken. The time stepper calls it.
  ///
  /// @param t The time.
  /// @param u The state, of which this object keeps a copy.
  /// @param u_dot Its time derivative, likewise.
  /// @return A success, or the first failure on this rank.
  /// @throws core::FatalError if this object was not connected to the registry.
  /// @pre The registry has allocated the vectors.
  result_type update_state(double t, const vector_type& u, const vector_type& u_dot) {
    Vectors& vectors = jacobian_.connected_vectors();
    jacobian_.time = t;
    vectors.state = u;
    vectors.time_derivative = u_dot;
    return jacobian_.simpler->jvp_setup()(t, u, u_dot);
  }

  /// Sets how the time derivative follows from the state. The time stepper calls it.
  ///
  /// @param shift The shift, which is 1 / (size of the step) for the backward Euler method.
  /// @return A success.
  result_type update_shift(double shift) {
    jacobian_.shift = shift;
    return core::ok();
  }

  /// Solves the simpler equation roughly. All ranks call it together.
  ///
  /// @param r The right-hand side.
  /// @param[out] z The solution.
  /// @return A success, or `core::EvaluationError::inner_solve_failed` on all ranks.
  /// @pre `update_state` and `update_shift` were called. `r` and `z` are different vectors.
  result_type apply(const vector_type& r, vector_type& z) { return inverse_.apply(r, z); }

private:
  /// What a product needs.
  struct Vectors {
    vector_type state;           ///< The state at which the Jacobian is taken.
    vector_type time_derivative; ///< Its time derivative.
    vector_type shifted;         ///< The shift times the vector of a product.
  };

  /// The matrix of the simpler equation, as an operator.
  struct ShiftedJacobian {
    Residual* simpler;                ///< Does the work.
    std::optional<Vectors> vectors{}; ///< Once there is a registry.
    double time = 0;                  ///< The time of the state.
    double shift = 0;                 ///< How the time derivative follows from the state.

    /// Vectors of this object.
    ///
    /// @return The vectors.
    /// @throws core::FatalError if there are none yet.
    Vectors& connected_vectors() {
      if (!vectors) {
        core::fatal("a preconditioner has no memory: connect it to the registry before use");
      }
      return *vectors;
    }

    /// Multiplies with a vector.
    ///
    /// @param v The vector.
    /// @param[out] out The product.
    /// @return What the product of the residual returns.
    result_type apply(const vector_type& v, vector_type& out) {
      auto& [state, time_derivative, shifted] = connected_vectors();
      shifted = static_cast<value_type>(shift) * v;
      return simpler->jvp()(time, state, time_derivative, v, shifted, out);
    }
  };

  /// Preconditions CG.
  struct InverseMass {
    Residual* simpler; ///< Does the work.

    /// Divides by the mass.
    ///
    /// @param r The vector.
    /// @param[out] z The result.
    /// @return What the residual returns.
    result_type apply(const vector_type& r, vector_type& z) {
      return simpler->divide_by_mass(r, z);
    }
  };

  using Solver = linalg::ConjugateGradient<vector_type>; ///< The inner solver.

  ShiftedJacobian jacobian_; ///< The matrix.
  InverseMass mass_;         ///< Roughly its inverse for short time steps.
  layout_type layout_;       ///< The layout of the state.
  Solver solver_;            ///< Solves with the matrix.
  linalg::InnerSolve<Solver&, ShiftedJacobian&, InverseMass&> inverse_; ///< All of it together.
};

} // namespace ansatz::phys
