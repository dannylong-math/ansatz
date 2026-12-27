/// @file
/// Many block vectors in a few pieces of memory, for Krylov methods.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/ranks_in_step.hpp>
#include <ansatz/linalg/basis.hpp>
#include <ansatz/linalg/block_kernels.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/vector.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace ansatz::linalg {

/// Several block vectors over one layout, such as the basis of a Krylov method.
///
/// It is for a `BlockVector` what `Basis` is for a `Vector`, and has the same functions.
/// `BlockLayout::create_basis` creates one, for which this header has to be included. With it, the
/// solvers of `ansatz::linalg` work with block vectors:
///
/// ```cpp
/// const linalg::BlockLayout slab(layout, 3);
/// linalg::Gmres solver({.restart = 20}, slab);
/// ```
///
/// All vectors are scratch. For each block of the layout, there is one piece of memory, in which
/// this block of all vectors lies one behind the other. The registry counts it as one array.
///
/// @tparam T Type of the numbers.
/// @tparam B Type of the backend.
/// @tparam C Type of the communication.
template <core::RealNumber T, core::Backend B = core::backend::Serial,
          core::Communication C = core::comm::Single>
class BlockBasis {
public:
  using value_type = T;                          ///< Type of the numbers.
  using layout_type = BlockLayout<Layout<B, C>>; ///< Type of the layout.

  /// How many vectors there is room for.
  ///
  /// @return The number of vectors, as given to `BlockLayout::create_basis`.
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
  [[nodiscard]] const BlockVector<Vector<T, B, C>>& operator[](int j) const {
    return vectors_[place(j)];
  }

  /// Sets one of the vectors to a multiple of another vector: \f$v_j = a x\f$.
  ///
  /// Like all algebra, it leaves the ghost values alone.
  ///
  /// @tparam S Type of the numbers of the other vector.
  /// @param j The place of the vector that is set, starting at 0.
  /// @param a What `x` is multiplied by.
  /// @param x The other vector. It may be one of this basis.
  /// @pre `j` is less than `size()`, and `x` has the same layout.
  template <core::RealNumber S>
  void set(int j, double a, const BlockVector<Vector<S, B, C>>& x) {
    BlockVector<Vector<T, B, C>>& v = vectors_[place(j)];
    check_layout(x);
    for (std::size_t k = 0; k < v.blocks().size(); ++k) {
      detail::set_multiple(layout_.context().backend(), a, x[k].owned_values(),
                           v[k].owned_values());
    }
  }

  /// The dot products of a vector with the first vectors of the basis.
  ///
  /// One message is sent, however many products and blocks there are. All ranks call it together,
  /// with the same number of products, and all get the same results. It allocates nothing.
  ///
  /// @tparam S Type of the numbers of the vector.
  /// @param x The vector. It may be one of this basis.
  /// @param[out] products The product with vector `j` at place `j`. Its size says how many are
  ///   computed.
  /// @pre `products` has at most `size()` numbers, and `x` has the same layout.
  template <core::RealNumber S>
  void multi_dot(const BlockVector<Vector<S, B, C>>& x, std::span<double> products) const {
    local_multi_dot(x, products);
    const auto& communication = layout_.context().communication();
    core::detail::check_in_step(communication, core::detail::Step::sum);
    communication.sum(products);
  }

  /// The part of this rank in `multi_dot`, to send more numbers with the same message. See
  /// `Basis::local_multi_dot`.
  ///
  /// @tparam S Type of the numbers of the vector.
  /// @param x The vector. It may be one of this basis.
  /// @param[out] products The sum of the products on this rank, with vector `j` at place `j`.
  /// @pre `products` has at most `size()` numbers, and `x` has the same layout.
  template <core::RealNumber S>
  void local_multi_dot(const BlockVector<Vector<S, B, C>>& x, std::span<double> products) const {
    check_layout(x);
    assert(products.size() <= vectors_.size() && "there are more products than vectors");
    std::ranges::fill(products, 0.0);
    const std::span part = std::span(part_).first(products.size());
    for (std::size_t k = 0; k < x.blocks().size(); ++k) {
      detail::multiply_transposed(layout_.context().backend(), block(k), x[k].owned_values(), part);
      std::ranges::transform(products, part, products.begin(), std::plus<>());
    }
  }

private:
  friend layout_type;
  template <core::DistributedVector>
  friend class BlockVector;

  /// Makes a basis out of one for each block.
  ///
  /// @param layout The layout.
  /// @param bases A basis over each block of the layout, all with the same number of vectors.
  BlockBasis(layout_type layout, std::vector<Basis<T, B, C>> bases)
      : layout_(std::move(layout)), part_(bases.front().vectors_.size()) {
    vectors_.reserve(part_.size());
    for (std::size_t j = 0; j < part_.size(); ++j) {
      std::vector<Vector<T, B, C>> blocks;
      blocks.reserve(bases.size());
      for (Basis<T, B, C>& basis : bases) blocks.push_back(std::move(basis.vectors_[j]));
      vectors_.push_back(BlockVector<Vector<T, B, C>>(layout_, std::move(blocks)));
    }
  }

  /// Checks the place of a vector.
  ///
  /// @param j The place.
  /// @return The same number, as `std::vector` takes it.
  [[nodiscard]] std::size_t place(int j) const {
    assert(j >= 0 && j < size() && "there is no such vector in the basis");
    return static_cast<std::size_t>(j);
  }

  /// Where the values of one block of all vectors are.
  ///
  /// @param k The number of the block.
  /// @return The memory, for the loops that go through many vectors.
  [[nodiscard]] detail::Block<const T> block(std::size_t k) const {
    const T* const first = vectors_.front()[k].values().data();
    const T* const next = vectors_[vectors_.size() > 1 ? 1 : 0][k].values().data();
    return {.first = first, .distance = static_cast<std::size_t>(next - first)};
  }

  /// Checks that a vector can be combined with those of the basis.
  ///
  /// @param x The vector, of any precision.
  template <core::RealNumber S>
  void check_layout([[maybe_unused]] const BlockVector<Vector<S, B, C>>& x) const {
    assert(layout_ == x.layout() && "a basis was combined with a vector of a different layout");
  }

  layout_type layout_;                                ///< Determines the size of the vectors.
  std::vector<BlockVector<Vector<T, B, C>>> vectors_; ///< Each block in memory of its own.
  mutable std::vector<double> part_; ///< Products of one block, to work with. One for each vector.
};

} // namespace ansatz::linalg
