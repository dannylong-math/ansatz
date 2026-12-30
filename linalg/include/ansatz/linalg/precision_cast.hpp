/// @file
/// An operator that works in another precision than the vectors around it.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/operator_parts.hpp>

#include <utility>

namespace ansatz::linalg {

/// Applies an operator in another precision, usually `float` for vectors of `double`.
///
/// A preconditioner is only an approximation, so it can work in `float`, which takes half of the
/// memory. The solution is still as accurate as `double` allows, because the outer solver computes
/// the residual in `double`:
///
/// ```cpp
/// linalg::Gmres outer({}, layout);
/// linalg::Gmres<linalg::Vector<float>> inner({.start_from_zero = true}, layout);
/// linalg::PrecisionCast preconditioner(
///     linalg::InnerSolve({.accept_any_progress = true}, inner, a), layout);
/// registry.connect(outer);
/// registry.connect(inner);
/// registry.connect(preconditioner);
/// auto result = outer.solve(a, preconditioner, b, x, tolerance);
/// ```
///
/// Here, `a` has to work with vectors of both types. Beyond a condition number of about 1e6, rounding
/// errors can keep the inner solver from its tolerance. With `accept_any_progress`, its result is
/// used all the same, and the outer solver needs more iterations. Far beyond that, about 1e10, the
/// outer solver can fail as well.
///
/// It copies each vector into one of its own, and the result back. Numbers beyond 3e38 become
/// infinite in `float`, and those below 1e-45 become 0.
///
/// An operator that has a name is only referred to, has to live longer, and is connected to the
/// registry by itself if it needs memory. A temporary one is moved into this object, which connects
/// it as well.
///
/// @tparam A Type of the operator, or a reference to it if this object does not own it.
/// @tparam V Type of the vectors that the operator works with. Found from the layout, with values of
///   type `float`.
template <class A, core::DistributedVector V>
  requires LinearOperator<A, V>
class PrecisionCast {
public:
  /// Adds the conversions to an operator.
  ///
  /// @param a The operator.
  /// @param layout Size of the vectors, in both precisions.
  PrecisionCast(A&& a, const typename V::layout_type& layout)
      : a_(std::forward<A>(a)), input_(layout), output_(layout) {}

  /// Creates the two vectors in the other precision, and those of the operator if this object owns
  /// it. Programs call `registry.connect(cast)` instead, which calls this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry> void create_storage(Registry& registry) {
    detail::create_storage_of<A>(a_, registry);
    input_.create();
    output_.create();
  }

  /// Tells the operator that a layout has changed its size. The registry calls it.
  void after_resize()
    requires detail::ResizablePart<A>
  {
    detail::resize_part<A>(a_);
  }

  /// Computes \f$y = A x\f$ in the precision of the operator. All ranks call it together.
  ///
  /// @param x The vector to apply it to.
  /// @param[out] y The result.
  /// @return Whether the operator succeeded on this rank.
  /// @throws core::FatalError if it was not connected to the registry.
  template <class In, class Out>
    requires requires(V& inside, const V& result, const In& x, Out& y) {
      inside.copy(x);
      y.copy(result);
    }
  core::Result<void, core::EvaluationError> apply(const In& x, Out& y) {
    V& input = input_.get();
    V& output = output_.get();
    input.copy(x);
    auto result = a_.apply(std::as_const(input), output);
    y.copy(output);
    return result;
  }

private:
  A a_;                          ///< The operator.
  detail::WorkVector<V> input_;  ///< What the operator is applied to.
  detail::WorkVector<V> output_; ///< What the operator returns.
};

/// Refers to an operator that has a name, and owns a temporary one. It works in `float`.
template <class A, class L>
PrecisionCast(A&&, const L&) -> PrecisionCast<A, detail::VectorOver<L, float>>;

} // namespace ansatz::linalg
