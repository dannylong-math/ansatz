/// @file
/// What algorithms can expect from a vector: the vector concepts.
///
/// `Vector` is the algebra. `DistributedVector` adds what vectors as large as the solution have,
/// and `SmallVector` what those inside a kernel have. An algorithm asks for `Vector` where that is
/// enough, and then works with both kinds.
#pragma once

#include <ansatz/core/combine.hpp>
#include <ansatz/core/max_over_ranks.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/static_size.hpp>
#include <ansatz/core/sum_over_ranks.hpp>
#include <ansatz/core/vector_operators.hpp>

#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>

namespace ansatz::core {

/// A type with the algebra of vectors.
///
/// `value_type` is the type of its numbers, and of the results of `dot` and the norms. If that is
/// a `Simd`, each lane is a separate problem with its own results. The functions are, for vectors
/// `x`, `y` and `w` of the same size and numbers `a` and `b`:
///
/// | Function | Operator | Meaning |
/// | --- | --- | --- |
/// | `y.zero()` | | \f$y_i = 0\f$ |
/// | `y.copy(x)` | `y = x` | \f$y_i = x_i\f$ |
/// | `y.scale(a)` | `y *= a` | \f$y_i = a y_i\f$ |
/// | `y.add_scaled(a, x)` | `y += a * x` | \f$y_i = y_i + a x_i\f$ |
/// | `y.set_linear_combination(c, v)` | `y = a * x + b * w` | \f$y_i = \sum_k c_k (v_k)_i\f$ |
/// | `x.dot(y)` | | \f$\sum_i x_i y_i\f$ |
/// | `x.norm()` | | \f$\sqrt{\sum_i x_i^2}\f$ |
/// | `x.wrms_norm(w)` | | \f$\sqrt{\frac{1}{n} \sum_i (x_i w_i)^2}\f$ for \f$n\f$ values |
/// | `x.weighted_max_norm(w)` | | \f$\max_i \lvert x_i w_i \rvert\f$ |
///
/// `set_linear_combination` takes a `std::span` of coefficients and one of pointers to as many
/// vectors. If their size is known at compile time, as it is when an operator calls it, the
/// function makes one pass over the memory and allocates nothing. Other sizes work as well, but
/// may cost more.
///
/// Every vector on the right may be the one on the left.
///
/// `ansatz::core::VectorOperators` provides the operators. Differences, changed signs and
/// `y -= a * x` work as well.
template <class V>
concept Vector =
    requires { typename V::value_type; } &&
    requires(V& y, const V& x, const V& w, const typename V::value_type& a,
             std::span<const typename V::value_type> coefficients,
             std::span<const V* const> vectors,
             std::span<const typename V::value_type, 2> two_coefficients,
             std::span<const V* const, 2> two_vectors) {
      y.zero();
      y.copy(x);
      y.scale(a);
      y.add_scaled(a, x);
      y.set_linear_combination(coefficients, vectors);
      y.set_linear_combination(two_coefficients, two_vectors);

      y = x;
      y = a * x + a * w;
      y = -x - w;
      y += a * x;
      y -= a * x;
      y *= a;

      { x.dot(w) } -> std::same_as<typename V::value_type>;
      { x.norm() } -> std::same_as<typename V::value_type>;
      { x.wrms_norm(w) } -> std::same_as<typename V::value_type>;
      { x.weighted_max_norm(w) } -> std::same_as<typename V::value_type>;
    };

/// A vector that is as large as the solution, of which each rank holds a part.
///
/// - `x.layout()` is what determines its size. Copies of a layout refer to the same one.
/// - `layout.create_vector<T>(lifetime)` creates a vector. There is no copy constructor, so that
///   no large memory is used by accident. All ranks create the same vectors in the same order.
/// - It can be moved, which allocates nothing.
///
/// - `x.refresh_ghosts()` gives the ghost entries on every rank the values of their owners.
/// - `y.combine_ghosts(combine)` adds the values of ghost entries to those of their owners, or
///   finds the largest, as an `ansatz::core::Combine` says.
/// - `y.reset_ghosts(combine)` prepares the ghost entries for results that will be combined.
///
/// `start_refresh_ghosts()` and `start_combine_ghosts(combine)` do the same without waiting.
/// They return an object whose `wait()` returns once it is done, as does its destructor.
/// Each vector can only be in one such exchange at a time.
///
/// `y.set_product(w, x)` and `y.set_quotient(x, w)` work entry by entry: \f$y_i = w_i x_i\f$ and
/// \f$y_i = x_i / w_i\f$. An algorithm uses them to give each unknown a scale of its own. Every
/// vector on the right may be the one on the left.
///
/// `y.set_error_weights(x, relative, absolute)` sets
/// \f$y_i = 1 / (\mathrm{relative} \lvert x_i \rvert + \mathrm{absolute})\f$. The tolerances
/// are of type `double`. An error multiplied by these weights is 1 if it is as large as its tolerance.
///
/// `x.max_norm()` is \f$\max_i \lvert x_i \rvert\f$.
///
/// `dot` and the norms are those of the whole vector: every rank calls them, and gets the same
/// result. Each needs one message. To get several results with one, give what this rank adds to
/// them, `x.local_dot(y)`, `x.local_norm()` and `x.local_wrms_norm(w)`, to
/// `ansatz::core::sum_over_ranks` or `ansatz::core::start_sum_over_ranks`, together with
/// `layout.context()`. In the same way, `x.local_max_norm()` and `x.local_weighted_max_norm(w)` go
/// to `ansatz::core::max_over_ranks`.
template <class V>
concept DistributedVector =
    Vector<V> && std::movable<V> && !std::copy_constructible<V> &&
    std::copy_constructible<typename V::layout_type> &&
    requires(const V& x, const typename V::layout_type& layout) {
      { x.layout() } -> std::convertible_to<const typename V::layout_type&>;
      {
        layout.template create_vector<typename V::value_type>(Lifetime::scratch)
      } -> std::same_as<V>;
    } &&
    requires(V& y, const V& x, const typename V::layout_type& layout, Combine combine) {
      y.set_product(x, x);
      y.set_quotient(x, x);
      y.set_error_weights(x, 1e-3, 1e-6);
      { x.max_norm() } -> std::same_as<typename V::value_type>;
      x.refresh_ghosts();
      x.start_refresh_ghosts().wait();
      y.reset_ghosts(combine);
      y.combine_ghosts(combine);
      y.start_combine_ghosts(combine).wait();
      {
        sum_over_ranks(layout.context(), x.local_dot(y), x.local_norm(), x.local_wrms_norm(y))
      } -> std::same_as<std::tuple<typename V::value_type, typename V::value_type,
                                   typename V::value_type>>;
      start_sum_over_ranks(layout.context(), x.local_dot(y)).wait();
      {
        max_over_ranks(layout.context(), x.local_max_norm())
      } -> std::same_as<typename V::value_type>;
      {
        max_over_ranks(layout.context(), x.local_weighted_max_norm(y))
      } -> std::same_as<typename V::value_type>;
    };

/// A vector for use inside a kernel, with a size known at compile time.
///
/// - `ansatz::core::static_size` gives its size.
/// - `x[i]` is one of its values.
/// - It is copied like a number.
template <class V>
concept SmallVector =
    Vector<V> && std::semiregular<V> && std::is_trivially_copyable_v<V> &&
    requires(V& y, const V& x, std::size_t i) {
      static_size<V>;
      { y[i] } -> std::same_as<typename V::value_type&>;
      { x[i] } -> std::convertible_to<const typename V::value_type&>;
    };

} // namespace ansatz::core
