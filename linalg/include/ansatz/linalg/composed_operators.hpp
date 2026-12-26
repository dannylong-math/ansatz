/// @file
/// Operators that are made of others: multiples, sums and products.
///
/// ```cpp
/// linalg::ScaledOperator shift(1 / dt, mass);
/// linalg::SumOperator system(shift, jacobian, layout); // mass / dt + jacobian
/// registry.connect(system);                            // creates its work vector
/// ```
///
/// They can also be built from each other. The compiler knows the types of all parts, so it can
/// inline them.
///
/// - A part that has a name is only referred to. It has to live longer, and is connected to the
///   registry by itself if it needs memory.
/// - A temporary part is moved into the new operator, which connects it as well.
///
/// Connect each operator that the program names. One without vectors, such as a `ScaledOperator`,
/// has to be connected only if it holds a temporary part with vectors, and otherwise can be.
///
/// If a part fails, on one rank or on all, the others are still applied, as other ranks may wait for
/// their messages. Then the first failure is returned.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/operator_parts.hpp>

#include <utility>

namespace ansatz::linalg {

/// A multiple of an operator: \f$c A\f$.
///
/// @tparam A Type of the operator, or a reference to it if this object does not own it.
template <class A> class ScaledOperator {
public:
  /// Combines a number and an operator.
  ///
  /// @param factor The number \f$c\f$.
  /// @param a The operator \f$A\f$.
  ScaledOperator(double factor, A&& a) : factor_(factor), a_(std::forward<A>(a)) {}

  /// Replaces the number, for example after a change of the time step.
  ///
  /// @param factor The new number.
  void set_factor(double factor) noexcept { factor_ = factor; }

  /// Creates the vectors of the operator if this object owns it. Programs call
  /// `registry.connect(scaled)` instead, which calls this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry> void create_storage(Registry& registry) {
    detail::create_storage_of<A>(a_, registry);
  }

  /// Tells the operator that a layout has changed its size. The registry calls it.
  void after_resize()
    requires detail::ResizablePart<A>
  {
    detail::resize_part<A>(a_);
  }

  /// Computes \f$y = c A x\f$. All ranks call it together.
  ///
  /// @param x The vector to apply it to.
  /// @param[out] y The result.
  /// @return Whether the operator succeeded on this rank.
  /// @pre `x` and `y` are different vectors.
  template <class In, core::Vector Out>
    requires LinearOperator<A, In, Out>
  core::Result<void, core::EvaluationError> apply(const In& x, Out& y) {
    auto result = a_.apply(x, y);
    y *= static_cast<typename Out::value_type>(factor_);
    return result;
  }

private:
  double factor_; ///< The number.
  A a_;           ///< The operator.
};

/// Refers to an operator that has a name, and owns a temporary one.
template <class A> ScaledOperator(double, A&&) -> ScaledOperator<A>;

/// The sum of two operators: \f$A + B\f$.
///
/// It needs one work vector. For more than two, add a sum to another operator.
///
/// @tparam A Type of the first operator, or a reference to it if this object does not own it.
/// @tparam B Type of the second operator, or a reference to it.
/// @tparam V Type of the result. Found from the layout, with values of type `double`.
template <class A, class B, core::DistributedVector V> class SumOperator {
public:
  /// Combines two operators.
  ///
  /// @param a The operator \f$A\f$.
  /// @param b The operator \f$B\f$.
  /// @param layout Size of the result.
  SumOperator(A&& a, B&& b, const typename V::layout_type& layout)
      : a_(std::forward<A>(a)), b_(std::forward<B>(b)), work_(layout) {}

  /// Creates the work vector, and those of the operators that this object owns. Programs call
  /// `registry.connect(sum)` instead, which calls this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry> void create_storage(Registry& registry) {
    detail::create_storage_of<A>(a_, registry);
    detail::create_storage_of<B>(b_, registry);
    work_.create();
  }

  /// Tells the operators that a layout has changed its size. The registry calls it.
  void after_resize()
    requires(detail::ResizablePart<A> || detail::ResizablePart<B>)
  {
    detail::resize_part<A>(a_);
    detail::resize_part<B>(b_);
  }

  /// Computes \f$y = A x + B x\f$. All ranks call it together.
  ///
  /// @param x The vector to apply it to.
  /// @param[out] y The result.
  /// @return Whether both operators succeeded on this rank.
  /// @throws core::FatalError if it was not connected to the registry.
  /// @pre `x` and `y` are different vectors.
  template <class In>
    requires LinearOperator<A, In, V> && LinearOperator<B, In, V>
  core::Result<void, core::EvaluationError> apply(const In& x, V& y) {
    V& work = work_.get();
    auto result = a_.apply(x, y).and_also([&] { return b_.apply(x, work); });
    y += work;
    return result;
  }

private:
  A a_;                        ///< The first operator.
  B b_;                        ///< The second operator.
  detail::WorkVector<V> work_; ///< What the second operator returns.
};

/// Refers to operators that have a name, and owns temporary ones. The result has numbers of type
/// `double`.
template <class A, class B, class L>
SumOperator(A&&, B&&, const L&) -> SumOperator<A, B, detail::VectorOver<L, double>>;

/// The product of two operators: \f$A B\f$, which applies \f$B\f$ first.
///
/// It needs one work vector. For more than two, multiply a product by another operator.
///
/// @tparam A Type of the operator that is applied last, or a reference to it if this object does not
///   own it.
/// @tparam B Type of the operator that is applied first, or a reference to it.
/// @tparam V Type of the vector between them. Found from the layout, with values of type `double`.
template <class A, class B, core::DistributedVector V> class ComposedOperator {
public:
  /// Combines two operators.
  ///
  /// @param a The operator \f$A\f$, which is applied last.
  /// @param b The operator \f$B\f$, which is applied first.
  /// @param layout Size of the vector between them, which can differ from those of the other two. If
  ///   \f$A\f$ needs ghost values, it is a layout that knows the neighbors.
  ComposedOperator(A&& a, B&& b, const typename V::layout_type& layout)
      : a_(std::forward<A>(a)), b_(std::forward<B>(b)), work_(layout) {}

  /// Creates the work vector, and those of the operators that this object owns. Programs call
  /// `registry.connect(product)` instead, which calls this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry> void create_storage(Registry& registry) {
    detail::create_storage_of<A>(a_, registry);
    detail::create_storage_of<B>(b_, registry);
    work_.create();
  }

  /// Tells the operators that a layout has changed its size. The registry calls it.
  void after_resize()
    requires(detail::ResizablePart<A> || detail::ResizablePart<B>)
  {
    detail::resize_part<A>(a_);
    detail::resize_part<B>(b_);
  }

  /// Computes \f$y = A B x\f$. All ranks call it together.
  ///
  /// @param x The vector to apply it to.
  /// @param[out] y The result.
  /// @return Whether both operators succeeded on this rank. After a failure of \f$B\f$, \f$A\f$ is
  ///   applied to whatever that one left.
  /// @throws core::FatalError if it was not connected to the registry.
  /// @pre `x` and `y` are different vectors.
  template <class In, class Out>
    requires LinearOperator<B, In, V> && LinearOperator<A, V, Out>
  core::Result<void, core::EvaluationError> apply(const In& x, Out& y) {
    V& work = work_.get();
    return b_.apply(x, work).and_also([&] { return a_.apply(std::as_const(work), y); });
  }

private:
  A a_;                        ///< The operator that is applied last.
  B b_;                        ///< The operator that is applied first.
  detail::WorkVector<V> work_; ///< What the first one returns.
};

/// Refers to operators that have a name, and owns temporary ones. The vector between them has
/// numbers of type `double`.
template <class A, class B, class L>
ComposedOperator(A&&, B&&, const L&) -> ComposedOperator<A, B, detail::VectorOver<L, double>>;

} // namespace ansatz::linalg
