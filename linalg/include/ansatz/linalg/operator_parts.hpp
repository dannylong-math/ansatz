/// @file
/// What operators that are made of others share: how they hold their parts, and work vectors.
#pragma once

#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/vector.hpp>

#include <optional>
#include <type_traits>
#include <utility>

namespace ansatz::linalg::detail {

// The type of a part says how it is held: `A&` for an object that has a name, which belongs to the
// caller, and `A` for a temporary one, which is moved into the operator.
//
// The operator stands for the parts that it holds itself wherever the registry is concerned, as
// nobody else can reach them.
template <class A>
concept OwnedPart = !std::is_reference_v<A>;

template <class A>
concept ResizablePart = OwnedPart<A> && requires(A& part) { part.after_resize(); };

template <class A, class Registry>
void create_storage_of([[maybe_unused]] A& part, [[maybe_unused]] Registry& registry) {
  if constexpr (OwnedPart<A> && core::MemoryClient<A, Registry>) part.create_storage(registry);
}

template <class A> void resize_part([[maybe_unused]] A& part) {
  if constexpr (ResizablePart<A>) part.after_resize();
}

// A scratch vector that exists once the operator is connected to the registry.
template <core::DistributedVector V> class WorkVector {
public:
  explicit WorkVector(const typename V::layout_type& layout) : layout_(layout) {}

  void create() {
    vector_.emplace(layout_.template create_vector<typename V::value_type>(core::Lifetime::scratch));
  }

  [[nodiscard]] V& get() {
    if (!vector_) core::fatal("an operator has no memory: connect it to the registry before use");
    return *vector_;
  }

private:
  typename V::layout_type layout_;
  std::optional<V> vector_;
};

// The vectors of a layout with numbers of type T.
template <class L, class T>
using VectorOver = std::remove_cvref_t<
    decltype(std::declval<const L&>().template create_vector<T>(core::Lifetime::scratch))>;

} // namespace ansatz::linalg::detail
