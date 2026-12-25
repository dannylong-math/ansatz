/// @file
/// Vectors that are distributed over the ranks of a run, and the layouts that create them.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/memory.hpp>

#include <cassert>
#include <cstddef>
#include <span>
#include <utility>

namespace ansatz::linalg {

template <core::RealNumber T, core::Backend B = core::backend::Serial,
          core::Communication C = core::comm::Single>
class Vector;

/// The size of one kind of vector, and the only way to create one.
///
/// ```cpp
/// const linalg::Layout layout(registry.create_layout({.owned = cells, .components = 5}));
/// linalg::Vector u = layout.create_vector<double>(core::Lifetime::persistent);
/// ```
///
/// Like `ansatz::core::Layout`, it is a handle: copies are cheap and refer to the same layout,
/// so solvers keep a copy. It can be passed wherever that one is expected.
///
/// @tparam B Type of the backend.
/// @tparam C Type of the communication.
// TODO: hold the communication pattern, which says what is sent to which rank.
template <core::Backend B = core::backend::Serial, core::Communication C = core::comm::Single>
class Layout : public core::Layout<B, C> {
public:
  /// Adds the creation of vectors to a layout of the registry.
  ///
  /// @param sizes How much of a vector this rank holds.
  explicit Layout(core::Layout<B, C> sizes) noexcept : core::Layout<B, C>(std::move(sizes)) {}

  /// Creates a vector and registers it.
  ///
  /// It gets its memory from `ansatz::core::MemoryRegistry::allocate`, or at once if that was
  /// called before. All ranks create the same vectors in the same order.
  ///
  /// @tparam T Type of the numbers.
  /// @param lifetime Whether its contents survive a change of the layout's size.
  /// @return The vector. All values are 0 once it has memory.
  /// @throws core::FatalError if it is allocated at once and there is not enough memory, or if a
  ///   `ansatz::core::LocalIndex` cannot count its values.
  template <core::RealNumber T>
  [[nodiscard]] Vector<T, B, C> create_vector(core::Lifetime lifetime) const {
    return Vector<T, B, C>(*this, this->template create_array<T>(lifetime));
  }
};

/// A vector of which each rank holds a part.
///
/// `Layout::create_vector` creates one. There is no copy constructor, so that no large memory
/// is used without a plan. Moving a vector hands over its memory and allocates nothing.
///
/// @tparam T Type of the numbers.
/// @tparam B Type of the backend.
/// @tparam C Type of the communication.
template <core::RealNumber T, core::Backend B, core::Communication C>
class Vector {
public:
  using value_type = T;             ///< Type of the numbers.
  using layout_type = Layout<B, C>; ///< Type of the layout.

  /// Not possible. Create a vector with the layout, and assign to it.
  Vector(const Vector&) = delete;

  /// Takes over the memory and the registration of another vector.
  ///
  /// @param other The vector, which can then only be assigned to by a move, or end.
  Vector(Vector&& other) noexcept = default;

  /// Copies the values of the entries that this rank owns.
  ///
  /// Ghost values are not copied, so exchange them before they are read.
  ///
  /// @param other The vector to copy.
  /// @return This vector.
  /// @pre Both vectors have the same layout and have memory, and neither was moved from.
  Vector& operator=(const Vector& other) {
    // Comes first, as it reports a vector that was moved from or has no memory.
    const std::span<const T> from = other.owned_values();
    const std::span<T> to = owned_values();
    assert(layout_ == other.layout_ && "a vector was copied to one with another layout");
    if (this != &other) {
      layout_.context().backend().copy(from.data(), from.size(), to.data());
    }
    return *this;
  }

  /// Takes over the memory and the registration of another vector, and gives up its own.
  ///
  /// @param other The vector, which can then only be assigned to by a move, or end.
  /// @return This vector.
  Vector& operator=(Vector&& other) noexcept = default;

  /// Releases the memory and removes the vector from the registry.
  ~Vector() = default;

  /// What determines its size.
  ///
  /// @return The layout that created it.
  [[nodiscard]] const layout_type& layout() const noexcept { return layout_; }

  /// @name Values
  /// The numbers on this rank. Get them anew for each loop instead of keeping them, as a change
  /// of the layout's size replaces the memory.
  /// @{

  /// All values: first those of the entries this rank owns, then those of the ghost entries.
  ///
  /// @return The values.
  /// @pre `ansatz::core::MemoryRegistry::allocate` was called, and the vector was not moved from.
  [[nodiscard]] std::span<T> values() { return array_.values(); }

  /// All values, to read only.
  ///
  /// @return The values.
  /// @pre `ansatz::core::MemoryRegistry::allocate` was called, and the vector was not moved from.
  [[nodiscard]] std::span<const T> values() const { return array_.values(); }

  /// The values of the entries that this rank owns.
  ///
  /// @return The values, without those of ghost entries.
  /// @pre `ansatz::core::MemoryRegistry::allocate` was called, and the vector was not moved from.
  [[nodiscard]] std::span<T> owned_values() { return values().first(owned_size()); }

  /// The values of the entries that this rank owns, to read only.
  ///
  /// @return The values, without those of ghost entries.
  /// @pre `ansatz::core::MemoryRegistry::allocate` was called, and the vector was not moved from.
  [[nodiscard]] std::span<const T> owned_values() const { return values().first(owned_size()); }

  /// @}

private:
  friend class Layout<B, C>;

  /// Combines a layout with an array over it.
  ///
  /// @param layout The layout.
  /// @param array Holds the values.
  Vector(layout_type layout, core::Array<T, B, C> array) noexcept
      : layout_(std::move(layout)), array_(std::move(array)) {}

  /// How many values belong to this rank.
  ///
  /// @return The number of values, without those of ghost entries.
  [[nodiscard]] std::size_t owned_size() const {
    const core::Shape& shape = layout_.shape();
    return static_cast<std::size_t>(shape.owned) * static_cast<std::size_t>(shape.components);
  }

  layout_type layout_;         ///< Determines the size.
  core::Array<T, B, C> array_; ///< Holds the values.
};

} // namespace ansatz::linalg
