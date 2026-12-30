/// @file
/// Many vectors in one block of memory, for Krylov methods.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/ranks_in_step.hpp>
#include <ansatz/linalg/block_kernels.hpp>
#include <ansatz/linalg/vector.hpp>

#include <cassert>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace ansatz::linalg {

/// Several vectors over one layout, stored one behind the other, such as the basis of a Krylov
/// method.
///
/// `Layout::create_basis` creates one, for which this header has to be included:
///
/// ```cpp
/// linalg::Basis basis = layout.template create_basis<float>(restart + 1);
/// ```
///
/// All its vectors are scratch, and the registry counts them as a single array.
///
/// `basis[j]` is a `Vector` to read from. It can be given to an operator, and its ghost values can
/// be refreshed. Only `set` changes it.
///
/// `multi_dot` and `Vector::add_scaled_basis` combine a vector with many of the basis at once. That
/// is faster than a loop over the vectors, as main memory is used less.
///
/// The numbers may be less precise than those of the vectors that it works with, to save memory
/// and time.
///
/// @tparam T Type of the numbers.
/// @tparam B Type of the backend.
/// @tparam C Type of the communication.
template <core::RealNumber T, core::Backend B = core::backend::Serial,
          core::Communication C = core::comm::Single>
class Basis {
public:
  using value_type = T;             ///< Type of the numbers.
  using layout_type = Layout<B, C>; ///< Type of the layout.

  /// Not possible, as it needs much memory. Create another one with the layout.
  Basis(const Basis&) = delete;
  Basis& operator=(const Basis&) = delete;

  /// Takes over the memory and the registration of another basis.
  ///
  /// @param other The basis, which can then only be assigned to by a move, or end.
  Basis(Basis&& other) noexcept = default;

  /// Takes over the memory and the registration of another basis, and gives up its own.
  ///
  /// @param other The basis, which can then only be assigned to by a move, or end.
  /// @return This basis.
  Basis& operator=(Basis&& other) noexcept = default;

  /// Releases the memory and removes the basis from the registry.
  ~Basis() = default;

  /// How many vectors there is room for.
  ///
  /// @return The number of vectors, as given to `Layout::create_basis`.
  [[nodiscard]] int size() const noexcept { return static_cast<int>(vectors_.size()); }

  /// What determines the size of the vectors.
  ///
  /// @return The layout that created the basis.
  [[nodiscard]] const layout_type& layout() const noexcept { return layout_; }

  /// One of the vectors, to read only.
  ///
  /// @param j Its place, starting at 0.
  /// @return The vector. All values are 0 until it is set. It ends with the basis.
  /// @pre `j` is less than `size()`.
  [[nodiscard]] const Vector<T, B, C>& operator[](int j) const { return vectors_[place(j)]; }

  /// Sets one of the vectors to a multiple of another vector: \f$v_j = a x\f$.
  ///
  /// Like all algebra, it leaves the ghost values alone.
  ///
  /// @tparam S Type of the numbers of the other vector.
  /// @param j The place of the vector that is set, starting at 0.
  /// @param a What `x` is multiplied by.
  /// @param x The other vector. It may be one of this basis.
  /// @pre `j` is less than `size()`, and `x` has the same layout.
  template <core::RealNumber S> void set(int j, double a, const Vector<S, B, C>& x) {
    T* const v = vectors_[place(j)].owned_values().data();
    const std::span<const S> values = x.owned_values();
    check_layout(x);
    const B& backend = layout().context().backend();
    backend.for_each({.begin = 0, .end = static_cast<core::LocalIndex>(values.size())},
                     [v, a, from = values.data()](core::LocalIndex i) {
                       v[i] = static_cast<T>(a * static_cast<double>(from[i]));
                     });
    backend.wait();
  }

  /// The dot products of a vector with the first vectors of the basis.
  ///
  /// It reads the vector from main memory once for up to 32 products, which takes less time than
  /// as many calls of `Vector::dot`. It allocates nothing.
  ///
  /// One message is sent, however many products there are. All ranks call it together, with the
  /// same number of products, and all get the same results.
  ///
  /// @tparam S Type of the numbers of the vector.
  /// @param x The vector. It may be one of this basis.
  /// @param[out] products The product with vector `j` at place `j`. Its size says how many are
  ///   computed. They are computed and returned in `double`, whatever the precision of the vectors.
  /// @pre `products` has at most `size()` numbers, and `x` has the same layout.
  template <core::RealNumber S>
  void multi_dot(const Vector<S, B, C>& x, std::span<double> products) const {
    local_multi_dot(x, products);
    const auto& communication = layout().context().communication();
    core::detail::check_in_step(communication, core::detail::Step::sum);
    communication.sum(products);
  }

  /// The part of this rank in `multi_dot`, to send more numbers with the same message.
  ///
  /// This also computes the norm of `w`, all with one message:
  ///
  /// ```cpp
  /// const std::span sums(numbers.data(), k + 1); // numbers is a std::vector<double>
  /// basis.local_multi_dot(w, sums.first(k));
  /// sums[k] = w.local_norm().numbers[0];
  /// context.communication().sum(sums);
  /// const double norm = std::sqrt(sums[k]);
  /// ```
  ///
  /// @tparam S Type of the numbers of the vector.
  /// @param x The vector. It may be one of this basis.
  /// @param[out] products The sum of the products on this rank, with vector `j` at place `j`.
  /// @pre `products` has at most `size()` numbers, and `x` has the same layout.
  template <core::RealNumber S>
  void local_multi_dot(const Vector<S, B, C>& x, std::span<double> products) const {
    check_layout(x);
    assert(products.size() <= vectors_.size() && "there are more products than vectors");
    detail::multiply_transposed(layout().context().backend(), block(), x.owned_values(), products);
  }

private:
  friend class Layout<B, C>;
  template <core::RealNumber, core::Backend, core::Communication>
  friend class Vector;

  /// Makes a basis of vectors that lie in one block.
  ///
  /// @param layout The layout.
  /// @param vectors The vectors over it, at least one.
  Basis(layout_type layout, std::vector<Vector<T, B, C>> vectors) noexcept
      : layout_(std::move(layout)), vectors_(std::move(vectors)) {}

  /// Checks the place of a vector.
  ///
  /// @param j The place.
  /// @return The same number, as `std::vector` takes it.
  [[nodiscard]] std::size_t place(int j) const {
    assert(j >= 0 && j < size() && "there is no such vector in the basis");
    return static_cast<std::size_t>(j);
  }

  /// Where the values are.
  ///
  /// @return All vectors, for the loops that go through many of them.
  [[nodiscard]] detail::Block<const T> block() const {
    const T* const first = vectors_.front().values().data();
    const T* const next = vectors_[vectors_.size() > 1 ? 1 : 0].values().data();
    return {.first = first, .distance = static_cast<std::size_t>(next - first)};
  }

  /// Checks that a vector can be combined with those of the basis.
  ///
  /// @param x The vector, of any precision.
  template <core::RealNumber S>
  void check_layout([[maybe_unused]] const Vector<S, B, C>& x) const {
    assert(layout() == x.layout() && "a basis was combined with a vector of a different layout");
  }

  layout_type layout_;                   ///< Determines the size of the vectors.
  std::vector<Vector<T, B, C>> vectors_; ///< At the same distance from each other in memory.
};

} // namespace ansatz::linalg
