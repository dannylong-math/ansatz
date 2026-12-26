/// @file
/// The size of small arrays and vectors, which is part of their type.
#pragma once

#include <cstddef>
#include <tuple>
#include <type_traits>

namespace ansatz::core {

namespace detail {

template <class A>
concept TellsItsSize =
    requires { typename std::integral_constant<std::size_t, A::size()>; };

template <class A>
concept HasTupleSize = requires { std::tuple_size<A>::value; };

template <class A> consteval std::size_t size_from_type() {
  if constexpr (TellsItsSize<A>) {
    return A::size();
  } else {
    return std::tuple_size<A>::value;
  }
}

} // namespace detail

/// Number of values in a small array or vector, known at compile time.
///
/// It exists for two kinds of types. Those of the standard library, such as
/// `std::array<double, 3>`, have a `std::tuple_size`. A class of your own can instead have a
/// function that needs no object, which also works for a class template:
///
/// ```cpp
/// static constexpr std::size_t size() { return 3; }
/// ```
///
/// @tparam A Type of the array.
template <class A>
  requires detail::TellsItsSize<A> || detail::HasTupleSize<A>
inline constexpr std::size_t static_size = detail::size_from_type<A>();

} // namespace ansatz::core
