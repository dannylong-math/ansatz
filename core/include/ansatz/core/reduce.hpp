/// @file
/// Sums, maxima and other reductions that run on the backend of a context.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>

#include <cassert>
#include <concepts>
#include <type_traits>
#include <utility>

namespace ansatz::core {

/// Computes a value for each index of a range, and combines all of them into one, on the backend
/// of the context.
///
/// ```cpp
/// const double mass = core::reduce(context, {0, cells}, 0.0, std::plus<>(),
///                                  [=](core::LocalIndex i) { return density[i] * volume; });
/// ```
///
/// The values can be combined in any order. A sum of floating-point numbers can therefore be
/// rounded differently on another backend.
///
/// Only the values of this rank are combined, and not those of other ranks.
///
/// @param context Where to run.
/// @param range The indices.
/// @param identity The result for an empty range. Combining it with a value gives that value, so
///   it is 0 for a sum.
/// @param combine Makes one value out of two, in a way that does not depend on their order.
/// @param transform Called once with each index, in any order. Returns the value for it. It is
///   copied and called as `const`.
/// @return All values combined.
/// @pre `range.begin` is not larger than `range.end`.
/// @pre `combine` and `transform` do not throw.
template <Backend B, Communication C, class T, std::copy_constructible Combine,
          std::copy_constructible Transform>
  requires std::is_invocable_r_v<T, const Combine&, T, T> &&
           std::is_invocable_v<const Transform&, LocalIndex>
[[nodiscard]] T reduce(const Context<B, C>& context, IndexRange range, T identity, Combine combine,
                       Transform transform) {
  assert(range.begin <= range.end);
  return context.backend().reduce(range, std::move(identity), combine, transform);
}

} // namespace ansatz::core
