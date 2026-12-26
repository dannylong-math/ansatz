/// @file
/// Nodes on a line and their weights, for integration.
///
/// Everything here is on the interval from 0 to 1. On another one of length \f$h\f$ that starts at
/// \f$a\f$, the nodes are \f$a + h x_i\f$ and the weights are \f$h w_i\f$.
#pragma once

#include <ansatz/linalg/small_vector.hpp>

#include <concepts>
#include <cstddef>
#include <limits>

/// Summation by parts: derivative matrices for which integration by parts holds exactly, and the
/// nodes, weights and polynomials that they are made from.
namespace ansatz::sbp {

/// Nodes in the interval from 0 to 1, and their weights.
///
/// \f$\sum_i w_i f(x_i)\f$ approximates the integral of \f$f\f$.
///
/// @tparam N Number of nodes.
template <std::size_t N>
struct Quadrature {
  linalg::SmallVector<double, N> nodes;   ///< The nodes \f$x_i\f$, in increasing order.
  linalg::SmallVector<double, N> weights; ///< The weight \f$w_i\f$ of each node.
};

/// A way to choose `N` nodes, such as `Gauss`.
///
/// `R::quadrature<N>()` returns them as a `Quadrature`, and can be called at compile time. It does
/// not exist for numbers of nodes that are not possible.
///
/// @tparam R The rule.
/// @tparam N Number of nodes.
template <class R, std::size_t N>
concept QuadratureRule = requires {
  { R::template quadrature<N>() } -> std::same_as<Quadrature<N>>;
};

namespace detail {

// Calculations use more digits than the results have, where the target offers a wider type, so
// that rounding errors do not add up. They run at compile time, so their speed does not matter.
using Precise = long double;

// A polynomial at one place.
struct ValueAndSlope {
  Precise value;
  Precise slope;

  friend constexpr ValueAndSlope operator-(const ValueAndSlope& a, const ValueAndSlope& b) {
    return {a.value - b.value, a.slope - b.slope};
  }
};

// The Legendre polynomial of a degree, at z between -1 and 1.
constexpr ValueAndSlope legendre(std::size_t degree, Precise z) {
  ValueAndSlope before{0, 0}; // that of one degree less
  ValueAndSlope p{1, 0};
  for (std::size_t k = 1; k <= degree; ++k) {
    const auto n = static_cast<Precise>(k);
    const ValueAndSlope next{((2 * n - 1) * z * p.value - (n - 1) * before.value) / n,
                             (2 * n - 1) * p.value + before.slope};
    before = p;
    p = next;
  }
  return p;
}

// cos(pi t) for t from 0 to 1, with an error below 0.002, and none at the ends and in the middle.
// It is a formula of Bhaskara, used because std::cos cannot be called at compile time.
constexpr Precise rough_cosine(Precise t) {
  return t > 0.5 ? -rough_cosine(1 - t) : (1 - 4 * t * t) / (1 + t * t);
}

// The root of a function near z, by Newton's method. It stops when rounding errors keep the steps
// from getting smaller.
template <class Function>
constexpr Precise root_near(Precise z, const Function& f) {
  Precise last_size = std::numeric_limits<Precise>::infinity();
  while (true) {
    const auto [value, slope] = f(z);
    const Precise step = value / slope;
    const Precise size = step < 0 ? -step : step;
    if (!(size < last_size)) return z;
    z -= step;
    last_size = size;
  }
}

// Nodes at the N roots of a polynomial, all of them between -1 and 1. Counted from the right, root
// number k is near cos(pi angle(k)). The weight of the node at z is weight(z, p), where p is the
// value of the Legendre polynomial of degree N - 1 there.
template <std::size_t N, class Polynomial, class Angle, class Weight>
constexpr Quadrature<N> quadrature_at_roots(const Polynomial& polynomial, const Angle& angle,
                                            const Weight& weight) {
  Quadrature<N> result;
  for (std::size_t k = 0; k < N; ++k) {
    const Precise z = root_near(rough_cosine(angle(static_cast<Precise>(k))), polynomial);
    result.nodes[N - 1 - k] = static_cast<double>((1 + z) / 2);
    result.weights[N - 1 - k] = static_cast<double>(weight(z, legendre(N - 1, z).value));
  }
  return result;
}

} // namespace detail

/// Gauss nodes, all of them inside the interval.
///
/// With `N` nodes, polynomials up to degree \f$2N - 1\f$ are integrated exactly. That is the
/// highest degree possible.
struct Gauss {
  /// The nodes and weights.
  ///
  /// This also works at compile time, tested up to 16 nodes with the default limits of the
  /// compiler.
  ///
  /// @tparam N Number of nodes, at least 1.
  /// @return The nodes and weights, up to rounding errors.
  template <std::size_t N>
    requires(N >= 1)
  [[nodiscard]] static constexpr Quadrature<N> quadrature() {
    constexpr detail::Precise n = N;
    return detail::quadrature_at_roots<N>(
        [](detail::Precise z) { return detail::legendre(N, z); },
        [](detail::Precise k) { return (k + 0.75) / (n + 0.5); },
        [](detail::Precise z, detail::Precise p) { return (1 - z * z) / (n * n * p * p); });
  }
};

/// Radau nodes: the end of the interval is one of them, the start is not.
///
/// With `N` nodes, polynomials up to degree \f$2N - 2\f$ are integrated exactly. These are the
/// nodes of the Radau IIA methods for differential equations.
struct Radau {
  /// The nodes and weights.
  ///
  /// This also works at compile time, tested up to 16 nodes with the default limits of the
  /// compiler.
  ///
  /// @tparam N Number of nodes, at least 1.
  /// @return The nodes and weights, up to rounding errors. The last node is exactly 1.
  template <std::size_t N>
    requires(N >= 1)
  [[nodiscard]] static constexpr Quadrature<N> quadrature() {
    constexpr detail::Precise n = N;
    return detail::quadrature_at_roots<N>(
        [](detail::Precise z) { return detail::legendre(N, z) - detail::legendre(N - 1, z); },
        [](detail::Precise k) { return k == 0 ? 0 : (k + 0.25) / n; },
        [](detail::Precise z, detail::Precise p) { return (1 + z) / (2 * n * n * p * p); });
  }
};

/// Lobatto nodes, with both ends of the interval among them.
///
/// With `N` nodes, polynomials up to degree \f$2N - 3\f$ are integrated exactly. Cells of a mesh
/// share the nodes at their ends if a field is continuous.
struct Lobatto {
  /// The nodes and weights.
  ///
  /// This also works at compile time, tested up to 16 nodes with the default limits of the
  /// compiler.
  ///
  /// @tparam N Number of nodes, at least 2.
  /// @return The nodes and weights, up to rounding errors. The first node is exactly 0 and the
  ///   last one exactly 1.
  template <std::size_t N>
    requires(N >= 2)
  [[nodiscard]] static constexpr Quadrature<N> quadrature() {
    constexpr detail::Precise n = N;
    return detail::quadrature_at_roots<N>(
        [](detail::Precise z) { return detail::legendre(N, z) - detail::legendre(N - 2, z); },
        [](detail::Precise k) { return k == 0 ? 0 : k == n - 1 ? 1 : (k + 0.25) / (n - 0.5); },
        [](detail::Precise, detail::Precise p) { return 1 / (n * (n - 1) * p * p); });
  }
};

} // namespace ansatz::sbp
