/// @file
/// An approximate inverse that only applies an operator: the Neumann series.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/linear_solver.hpp>
#include <ansatz/linalg/operator_parts.hpp>

#include <utility>

namespace ansatz::linalg {

/// The first terms of the Neumann series of an operator: \f$\sum_{j=0}^m N^j\f$.
///
/// If the powers of \f$N\f$ get small, this is close to \f$(I - N)^{-1}\f$. So it is a preconditioner
/// for \f$A = I - N\f$ that needs no dot products, and no message except those of \f$N\f$. For
/// a matrix that is close to \f$c I\f$ instead, take \f$N = I - A / c\f$. The result then has to be
/// divided by \f$c\f$ to be close to \f$A^{-1}\f$, for example by a `ScaledOperator`. As a
/// preconditioner, it works as well without that.
///
/// It is the same linear operator each time if \f$N\f$ is, so `GmresSettings::flexible` can be `false`.
///
/// ```cpp
/// linalg::NeumannSeries preconditioner(n, 7, layout);
/// registry.connect(preconditioner);
/// ```
///
/// An \f$N\f$ that has a name is only referred to, has to live longer, and is connected to the registry
/// by itself if it needs memory. A temporary one is moved into this object, which connects it as well.
///
/// The hyper-power iteration \f$X_{k+1} = X_k (2 I - A X_k)\f$ with \f$X_0 = I\f$ gives the same
/// operator as the degree \f$2^k - 1\f$.
///
/// @tparam N Type of the operator, or a reference to it if this object does not own it.
/// @tparam V Type of the vectors. Found from the layout, with values of type `double`.
template <class N, core::DistributedVector V>
  requires LinearOperator<N, V>
class NeumannSeries {
public:
  /// Combines an operator and the number of terms.
  ///
  /// @param n The operator \f$N\f$.
  /// @param degree The highest power \f$m\f$. The operator is applied this many times.
  /// @param layout Size of the vectors.
  /// @throws core::FatalError if the degree is negative.
  NeumannSeries(N&& n, int degree, const typename V::layout_type& layout)
      : n_(std::forward<N>(n)), degree_(degree), work_(layout) {
    if (degree < 0) core::fatal("the degree of a Neumann series cannot be negative");
  }

  /// Creates the work vector, and those of the operator if this object owns it. Programs call
  /// `registry.connect(series)` instead, which calls this.
  ///
  /// @param registry The registry of the layout.
  template <class Registry> void create_storage(Registry& registry) {
    detail::create_storage_of<N>(n_, registry);
    work_.create();
  }

  /// Tells the operator that a layout has changed its size. The registry calls it.
  void after_resize()
    requires detail::ResizablePart<N>
  {
    detail::resize_part<N>(n_);
  }

  /// Computes \f$z = \sum_{j=0}^m N^j r\f$. All ranks call it together.
  ///
  /// @param r The vector to apply it to.
  /// @param[out] z The result.
  /// @return Whether the operator succeeded each time on this rank. It is applied as often after a
  ///   failure, as other ranks may wait for its messages.
  /// @throws core::FatalError if it was not connected to the registry.
  /// @pre `r` and `z` are different vectors.
  core::Result<void, core::EvaluationError> apply(const V& r, V& z) {
    V& work = work_.get();
    core::Result<void, core::EvaluationError> result = core::ok();
    z = r;
    for (int j = 0; j < degree_; ++j) { // Horner's rule
      result = std::move(result).and_also([&] { return n_.apply(std::as_const(z), work); });
      z = r + work;
    }
    return result;
  }

private:
  N n_;                        ///< The operator.
  int degree_;                 ///< The highest power.
  detail::WorkVector<V> work_; ///< What the operator returns.
};

/// Refers to an operator that has a name, and owns a temporary one. The vectors have numbers of type
/// `double`.
template <class N, class L>
NeumannSeries(N&&, int, const L&) -> NeumannSeries<N, detail::VectorOver<L, double>>;

} // namespace ansatz::linalg
