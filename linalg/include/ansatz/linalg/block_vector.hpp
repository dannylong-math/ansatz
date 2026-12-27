/// @file
/// Several vectors that solvers treat as one, such as the solution at all nodes of a time slab.
///
/// ```cpp
/// const linalg::BlockLayout slab(layout, 3); // three vectors over the same layout
/// linalg::BlockVector u = slab.create_vector<double>(core::Lifetime::persistent);
/// u[2] = u[0];                               // each block is a vector
/// const double length = u.norm();            // of all blocks together, with one message
/// ```
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/max_over_ranks.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/sum_over_ranks.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/core/vector_operators.hpp>
#include <ansatz/linalg/block_kernels.hpp>
#include <ansatz/linalg/operator_parts.hpp>
#include <ansatz/linalg/random.hpp>
#include <ansatz/linalg/vector.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace ansatz::linalg {

template <core::DistributedVector V> class BlockVector;

template <core::RealNumber T, core::Backend B, core::Communication C> class BlockBasis;

namespace detail {

// The basis over several blocks that takes the place of a basis for each of them.
template <class> struct BasisOfBlocks {};
template <core::RealNumber T, core::Backend B, core::Communication C>
struct BasisOfBlocks<Basis<T, B, C>> {
  using type = BlockBasis<T, B, C>;
};
template <class L, class T>
using BlockBasisOver = BasisOfBlocks<
    decltype(std::declval<const L&>().template create_basis<T>(1))>::type;

} // namespace detail

/// The layouts of the blocks of a `BlockVector`, and the only way to create one.
///
/// Like other layouts it is a handle: copies are cheap, so solvers keep one. To change the size of
/// the vectors, give the layouts of the blocks another size with
/// `ansatz::core::MemoryRegistry::resize`, and new neighbors with `Layout::replace_neighbors` if
/// they have ghost entries.
///
/// @tparam L Type of the layout of a block, such as `Layout`.
template <class L> class BlockLayout {
public:
  /// Blocks of the same size, such as one for each node of a time slab.
  ///
  /// @param block The layout of each block.
  /// @param count How many blocks there are. The same on all ranks.
  /// @throws core::FatalError if there are none.
  BlockLayout(const L& block, int count)
      : BlockLayout(std::vector<L>(static_cast<std::size_t>(std::max(count, 0)), block)) {}

  /// Blocks that can have different sizes, such as one for each part of a domain.
  ///
  /// @param blocks The layout of each block. All ranks give them in the same order.
  /// @throws core::FatalError if there are none, or if their contexts differ.
  explicit BlockLayout(std::vector<L> blocks)
      : blocks_(std::make_shared<const std::vector<L>>(std::move(blocks))) {
    if (blocks_->empty()) core::fatal("a block vector needs at least one block");
    for (const L& block : *blocks_) {
      if (&block.context() != &context()) {
        core::fatal("the blocks of a vector need layouts with the same context");
      }
    }
  }

  /// The layouts of the blocks.
  ///
  /// @return One for each block.
  [[nodiscard]] std::span<const L> blocks() const noexcept { return *blocks_; }

  /// Where loops over the vectors run.
  ///
  /// @return The context of all blocks.
  [[nodiscard]] const auto& context() const { return blocks_->front().context(); }

  /// Creates a vector and registers each of its blocks.
  ///
  /// The blocks get their memory like other vectors, and the report of the registry counts each as
  /// an array. All ranks create the same vectors in the same order.
  ///
  /// @tparam T Type of the numbers.
  /// @param lifetime Whether its contents survive a change of the size.
  /// @return The vector. All values are 0 once it has memory.
  /// @throws core::FatalError if it is allocated at once and there is not enough memory.
  template <core::RealNumber T>
  [[nodiscard]] BlockVector<detail::VectorOver<L, T>>
  create_vector(core::Lifetime lifetime) const {
    std::vector<detail::VectorOver<L, T>> vectors;
    vectors.reserve(blocks_->size());
    for (const L& block : *blocks_) vectors.push_back(block.template create_vector<T>(lifetime));
    return BlockVector<detail::VectorOver<L, T>>(*this, std::move(vectors));
  }

  /// Creates several scratch vectors, for Krylov methods. It needs the header
  /// `ansatz/linalg/block_basis.hpp`, and blocks with a `Layout`.
  ///
  /// The registry counts them as one array for each block. All ranks create the same vectors and
  /// bases in the same order.
  ///
  /// @tparam T Type of the numbers, which may be less precise than those of other vectors.
  /// @param count How many vectors there are.
  /// @return The basis. All values are 0 once it has memory.
  /// @throws core::FatalError if it is allocated at once and there is not enough memory.
  /// @pre `count` is at least 1.
  template <core::RealNumber T>
  [[nodiscard]] detail::BlockBasisOver<L, T> create_basis(int count) const {
    std::vector<decltype(blocks_->front().template create_basis<T>(count))> bases;
    bases.reserve(blocks_->size());
    for (const L& block : *blocks_) bases.push_back(block.template create_basis<T>(count));
    return detail::BlockBasisOver<L, T>(*this, std::move(bases));
  }

  /// Whether both have the same blocks.
  ///
  /// @param a A layout.
  /// @param b Another one.
  /// @return True if each block has the same layout in both.
  [[nodiscard]] friend bool operator==(const BlockLayout& a, const BlockLayout& b)
    requires std::equality_comparable<L>
  {
    return std::ranges::equal(a.blocks(), b.blocks());
  }

private:
  std::shared_ptr<const std::vector<L>> blocks_; ///< Shared by all copies. Not empty.
};

/// The exchanges of ghost values of all blocks of a vector.
///
/// `BlockVector::start_refresh_ghosts` and `BlockVector::start_combine_ghosts` return one. The
/// exchanges also end with it.
///
/// @tparam E Type of the exchange of one block, such as `GhostExchange`.
template <class E> class [[nodiscard]] BlockExchange {
public:
  /// Combines exchanges that were started. Programs do not call it.
  ///
  /// @param exchanges One for each block.
  explicit BlockExchange(std::vector<E> exchanges) noexcept : exchanges_(std::move(exchanges)) {}

  /// Waits for the exchanges of all blocks.
  void wait() {
    for (E& exchange : exchanges_) exchange.wait();
  }

private:
  std::vector<E> exchanges_; ///< One for each block.
};

/// Several vectors that together are one unknown.
///
/// It satisfies `ansatz::core::DistributedVector`, so solvers and operators take it like any other
/// vector. `BlockLayout::create_vector` creates one.
///
/// Each block is a vector of its own, `u[k]`, with its own ghost values. So everything that works
/// with a single vector, such as a pass over cells, works with a block.
///
/// The algebra runs the loops of one block after the other. `dot` and the norms are those of one
/// long vector with the values of all blocks, and each still needs only one message. The mean in
/// `wrms_norm` is that over all values, so larger blocks count more.
///
/// @tparam V Type of the blocks, any `ansatz::core::DistributedVector`.
template <core::DistributedVector V>
class BlockVector : public core::VectorOperators<BlockVector<V>> {
public:
  using value_type = typename V::value_type;                  ///< Type of the numbers.
  using block_type = V;                                       ///< Type of the blocks.
  using layout_type = BlockLayout<typename V::layout_type>;   ///< Type of the layout.

  /// Computes a sum of vectors, as in `y = a * x + b * z`.
  using core::VectorOperators<BlockVector>::operator=;

  /// Not possible. Create a vector with the layout, and assign to it.
  BlockVector(const BlockVector&) = delete;

  /// Takes over the blocks of another vector, and allocates nothing.
  ///
  /// @param other The vector, which can then only be assigned to by a move, or end.
  BlockVector(BlockVector&& other) noexcept
      : BlockVector(other.layout_, std::exchange(other.blocks_, {})) {}

  /// Copies the values of the entries that this rank owns.
  ///
  /// @param other The vector to copy.
  /// @return This vector.
  /// @pre Both vectors have the same layout.
  BlockVector& operator=(const BlockVector& other) {
    if (this != &other) copy(other);
    return *this;
  }

  /// Copies the values of the entries that this rank owns, and rounds them if necessary.
  ///
  /// @tparam W Type of the blocks of the other vector, which have another precision.
  /// @param other The vector to copy.
  /// @return This vector.
  /// @pre Both vectors have the same layout.
  template <class W>
    requires(!std::same_as<W, V>) && requires(V& y, const W& x) { y.copy(x); }
  BlockVector& operator=(const BlockVector<W>& other) {
    copy(other);
    return *this;
  }

  /// Takes over the blocks of another vector, and gives up its own.
  ///
  /// @param other The vector, which can then only be assigned to by a move, or end.
  /// @return This vector.
  BlockVector& operator=(BlockVector&& other) noexcept {
    if (this != &other) {
      layout_ = other.layout_;
      blocks_ = std::exchange(other.blocks_, {});
    }
    return *this;
  }

  /// Releases the memory and removes the blocks from the registry.
  ~BlockVector() = default;

  /// What determines the number of blocks and their sizes.
  ///
  /// @return The layout that created it.
  [[nodiscard]] const layout_type& layout() const noexcept { return layout_; }

  /// @name Blocks
  /// The vectors that it consists of.
  /// @{

  /// One of the blocks.
  ///
  /// @param k Its place, starting at 0.
  /// @return The vector.
  /// @pre `k` is less than the number of blocks.
  [[nodiscard]] V& operator[](std::size_t k) {
    assert(k < blocks_.size() && "there is no such block");
    return blocks_[k];
  }

  /// One of the blocks, to read only.
  ///
  /// @param k Its place, starting at 0.
  /// @return The vector.
  /// @pre `k` is less than the number of blocks.
  [[nodiscard]] const V& operator[](std::size_t k) const {
    assert(k < blocks_.size() && "there is no such block");
    return blocks_[k];
  }

  /// All blocks.
  ///
  /// If their number is known at compile time, `blocks().first<N>()` is a span that has it in its
  /// type.
  ///
  /// @return The vectors, valid until this one moves or ends.
  [[nodiscard]] std::span<V> blocks() noexcept { return blocks_; }

  /// All blocks, to read only.
  ///
  /// @return The vectors, valid until this one moves or ends.
  [[nodiscard]] std::span<const V> blocks() const noexcept { return blocks_; }

  /// @}

  /// @name Ghost values
  /// The exchanges of all blocks, which are on their way at the same time. See `Vector` for what
  /// each function does, and when to call it.
  /// @{

  /// Gives each ghost entry the values that its owner has now.
  void refresh_ghosts() const { start_refresh_ghosts().wait(); }

  /// Starts what `refresh_ghosts` does, and returns without waiting.
  ///
  /// @return Waits for the ghost values of all blocks.
  /// @pre No other exchange of a block is on its way.
  auto start_refresh_ghosts() const {
    check_not_moved();
    return start_exchanges(blocks(), [](const V& block) { return block.start_refresh_ghosts(); });
  }

  /// Gives the ghost entries values that change nothing in `combine_ghosts`.
  ///
  /// @param combine How the results will be combined.
  void reset_ghosts(core::Combine combine) {
    check_not_moved();
    for (V& block : blocks_) block.reset_ghosts(combine);
  }

  /// Combines the values of ghost entries into those of their owners.
  ///
  /// @param combine How they are combined.
  void combine_ghosts(core::Combine combine) { start_combine_ghosts(combine).wait(); }

  /// Starts what `combine_ghosts` does, and returns without waiting.
  ///
  /// @param combine How they are combined.
  /// @return Waits for the values of all blocks, and then combines them.
  /// @pre No other exchange of a block is on its way.
  auto start_combine_ghosts(core::Combine combine) {
    check_not_moved();
    return start_exchanges(blocks(),
                           [combine](V& block) { return block.start_combine_ghosts(combine); });
  }

  /// @}

  /// @name Algebra
  /// The named functions behind the operators, and reductions. All vectors have the same layout.
  /// @{

  /// Sets all values that this rank owns to 0.
  void zero() {
    for_each_block([](V& y) { y.zero(); });
  }

  /// Copies the values of the entries that this rank owns, like `y = x`.
  ///
  /// @param x The vector to copy.
  void copy(const BlockVector& x) {
    for_each_block([](V& y, const V& x_k) { y.copy(x_k); }, x);
  }

  /// Copies values from a vector of another precision, like `y = x`.
  ///
  /// @tparam W Type of its blocks.
  /// @param x The vector to copy. Values too large for this one become infinite.
  template <class W>
    requires(!std::same_as<W, V>) && requires(V& y, const W& x) { y.copy(x); }
  void copy(const BlockVector<W>& x) {
    for_each_block([](V& y, const W& x_k) { y.copy(x_k); }, x);
  }

  /// Multiplies all values by a number, like `y *= a`.
  ///
  /// @param a The number.
  void scale(value_type a) {
    for_each_block([a](V& y) { y.scale(a); });
  }

  /// Adds a multiple of a vector, like `y += a * x`.
  ///
  /// @param a What `x` is multiplied by.
  /// @param x The vector to add. It may be this one.
  void add_scaled(value_type a, const BlockVector& x) {
    for_each_block([a](V& y, const V& x_k) { y.add_scaled(a, x_k); }, x);
  }

  /// Computes a sum of vectors, like `y = a * x + b * z`, in one loop for each block.
  ///
  /// It allocates memory only if the number of terms is not known at compile time.
  ///
  /// @tparam N Number of terms, or `std::dynamic_extent`.
  /// @param coefficients What each vector is multiplied by. Without any, the result is 0.
  /// @param vectors The vectors to add. This one may be among them.
  /// @pre There are as many vectors as coefficients.
  template <std::size_t N>
  void set_linear_combination(std::span<const value_type, N> coefficients,
                              std::span<const BlockVector* const, N> vectors) {
    check_not_moved();
    assert(coefficients.size() == vectors.size() && "each vector needs one coefficient");
    for (const BlockVector* vector : vectors) check_block_count(*vector);
    using Terms = std::conditional_t<N == std::dynamic_extent, std::vector<const V*>,
                                     std::array<const V*, N == std::dynamic_extent ? 0 : N>>;
    Terms terms{};
    if constexpr (N == std::dynamic_extent) terms.resize(vectors.size());
    for (std::size_t k = 0; k < blocks_.size(); ++k) {
      for (std::size_t j = 0; j < vectors.size(); ++j) terms[j] = &vectors[j]->blocks_[k];
      blocks_[k].set_linear_combination(coefficients, std::span<const V* const, N>(terms));
    }
  }

  /// Multiplies two vectors entry by entry: \f$y_i = w_i x_i\f$.
  ///
  /// @param w The first vector. It may be this one.
  /// @param x The second vector. It may be this one.
  void set_product(const BlockVector& w, const BlockVector& x) {
    for_each_block([](V& y, const V& w_k, const V& x_k) { y.set_product(w_k, x_k); }, w, x);
  }

  /// Divides a vector by another one, entry by entry: \f$y_i = x_i / w_i\f$.
  ///
  /// @param x The vector to divide. It may be this one.
  /// @param w What it is divided by. It may be this one.
  void set_quotient(const BlockVector& x, const BlockVector& w) {
    for_each_block([](V& y, const V& x_k, const V& w_k) { y.set_quotient(x_k, w_k); }, x, w);
  }

  /// Sets each entry to 1 / (acceptable error of that entry of another vector), as
  /// `Vector::set_error_weights` does. All blocks have the same tolerances.
  ///
  /// @param x The other vector. It may be this one.
  /// @param relative Acceptable error as a fraction of the size of the entry.
  /// @param absolute Acceptable error in addition to that, in the unit of the entries.
  void set_error_weights(const BlockVector& x, double relative, double absolute) {
    for_each_block([=](V& y, const V& x_k) { y.set_error_weights(x_k, relative, absolute); }, x);
  }

  /// Sets each value to a random number between -1 and 1, as `Vector::set_random` does.
  ///
  /// @param seed Where the numbers start. Each block makes another seed from it.
  void set_random(std::uint64_t seed) {
    check_not_moved();
    for (std::size_t k = 0; k < blocks_.size(); ++k) {
      blocks_[k].set_random(detail::random_seed(seed, k));
    }
  }

  /// Adds a multiple of each of the first vectors of a basis: \f$y = y + \sum_j c_j v_j\f$.
  ///
  /// It is a single loop for each block. It needs the header `ansatz/linalg/block_basis.hpp`. See
  /// `Vector::add_scaled_basis`.
  ///
  /// @tparam S Type of the numbers of the basis.
  /// @param coefficients What each vector is multiplied by. Without any, nothing changes.
  /// @param basis The basis.
  /// @pre There are at most `basis.size()` coefficients, and the basis has the same layout.
  template <core::RealNumber S, core::Backend B, core::Communication C>
  void add_scaled_basis(std::span<const double> coefficients, const BlockBasis<S, B, C>& basis) {
    basis.check_layout(*this);
    assert(coefficients.size() <= basis.vectors_.size() &&
           "there are more coefficients than vectors");
    for (std::size_t k = 0; k < blocks_.size(); ++k) {
      detail::add_multiplied(layout_.context().backend(), coefficients, basis.block(k),
                             blocks_[k].owned_values());
    }
  }

  /// The sum of the products of all values, over all blocks and ranks.
  ///
  /// @param x The other vector. It may be this one.
  /// @return The dot product.
  [[nodiscard]] value_type dot(const BlockVector& x) const { return over_ranks(local_dot(x)); }

  /// The 2-norm.
  ///
  /// @return The square root of the sum of all squares.
  [[nodiscard]] value_type norm() const { return over_ranks(local_norm()); }

  /// The weighted root mean square norm, over the values of all blocks and ranks.
  ///
  /// @param weights What each value is multiplied by.
  /// @return The norm, or 0 for a vector without values.
  [[nodiscard]] value_type wrms_norm(const BlockVector& weights) const {
    return over_ranks(local_wrms_norm(weights));
  }

  /// The largest absolute value after multiplication with the weights, in any block.
  ///
  /// @param weights What each value is multiplied by.
  /// @return The norm, or 0 for a vector without values. NaN if one of the products is.
  [[nodiscard]] value_type weighted_max_norm(const BlockVector& weights) const {
    return core::max_over_ranks(layout_.context(), local_weighted_max_norm(weights));
  }

  /// The largest absolute value in any block.
  ///
  /// @return The norm, or 0 for a vector without values. NaN if one of the values is.
  [[nodiscard]] value_type max_norm() const {
    return core::max_over_ranks(layout_.context(), local_max_norm());
  }

  /// @}

  /// @name Parts of shared reductions
  /// What the blocks on this rank add to a dot product or norm. They have the same types and sizes
  /// as those of a block, and are used in the same way, see `Vector::local_dot`.
  /// @{

  /// The part of this rank in `dot`.
  ///
  /// @param x The other vector. It may be this one.
  /// @return The sum of the products on this rank.
  [[nodiscard]] auto local_dot(const BlockVector& x) const {
    check_block_count(x);
    return add_up([&](std::size_t k) { return blocks_[k].local_dot(x.blocks_[k]); });
  }

  /// The part of this rank in `norm`.
  ///
  /// @return The sum of the squares on this rank.
  [[nodiscard]] auto local_norm() const {
    return add_up([&](std::size_t k) { return blocks_[k].local_norm(); });
  }

  /// The part of this rank in `wrms_norm`.
  ///
  /// @param weights What each value is multiplied by.
  /// @return The sum of the squares on this rank, and how many there are.
  [[nodiscard]] auto local_wrms_norm(const BlockVector& weights) const {
    check_block_count(weights);
    return add_up([&](std::size_t k) { return blocks_[k].local_wrms_norm(weights.blocks_[k]); });
  }

  /// The part of this rank in `max_norm`.
  ///
  /// @return The largest absolute value on this rank.
  [[nodiscard]] core::LocalMaxNorm<value_type> local_max_norm() const {
    check_not_moved();
    core::LocalMaxNorm<value_type> part;
    for (const V& block : blocks_) part.include(block.local_max_norm());
    return part;
  }

  /// The part of this rank in `weighted_max_norm`.
  ///
  /// @param weights What each value is multiplied by.
  /// @return The largest absolute value on this rank after the multiplication.
  [[nodiscard]] core::LocalMaxNorm<value_type>
  local_weighted_max_norm(const BlockVector& weights) const {
    check_block_count(weights);
    core::LocalMaxNorm<value_type> part;
    for (std::size_t k = 0; k < blocks_.size(); ++k) {
      part.include(blocks_[k].local_weighted_max_norm(weights.blocks_[k]));
    }
    return part;
  }

  /// @}

private:
  friend class BlockLayout<typename V::layout_type>;
  template <core::RealNumber, core::Backend, core::Communication>
  friend class BlockBasis;

  /// Combines blocks that were created with a layout.
  ///
  /// @param layout The layout.
  /// @param blocks One vector for each of its blocks.
  BlockVector(layout_type layout, std::vector<V> blocks) noexcept
      : layout_(std::move(layout)), blocks_(std::move(blocks)) {}

  /// Checks that this vector still has its blocks.
  void check_not_moved() const {
    assert(!blocks_.empty() && "a block vector was used after it was moved from");
  }

  /// Checks that a vector can be combined with this one. The blocks check their sizes.
  ///
  /// @param x The other vector, whose blocks can be of another type.
  void check_block_count([[maybe_unused]] const auto& x) const {
    check_not_moved();
    assert(x.blocks().size() == blocks_.size() &&
           "vectors with different numbers of blocks were combined");
  }

  /// Calls a function for each block of this vector, along with the same block of others.
  ///
  /// @param f The function.
  /// @param x The other vectors.
  void for_each_block(const auto& f, const auto&... x) {
    check_not_moved();
    (check_block_count(x), ...);
    for (std::size_t k = 0; k < blocks_.size(); ++k) f(blocks_[k], x.blocks()[k]...);
  }

  /// Starts an exchange of each block.
  ///
  /// @param blocks The blocks.
  /// @param start Starts the exchange of the block that it is given.
  /// @return Waits for all of them.
  // TODO: one message to each neighbor for all blocks, instead of one for each block.
  static auto start_exchanges(auto blocks, const auto& start) {
    std::vector<decltype(start(blocks[0]))> exchanges;
    exchanges.reserve(blocks.size());
    for (auto& block : blocks) exchanges.push_back(start(block));
    return BlockExchange(std::move(exchanges));
  }

  /// Adds the parts of all blocks in a sum over ranks.
  ///
  /// @param part_of Returns the part of the block with a number.
  /// @return The part of this vector, with the same type.
  [[nodiscard]] auto add_up(const auto& part_of) const {
    check_not_moved();
    auto sum = part_of(0);
    for (std::size_t k = 1; k < blocks_.size(); ++k) {
      const auto part = part_of(k);
      std::ranges::transform(sum.numbers, part.numbers, sum.numbers.begin(), std::plus<>());
    }
    return sum;
  }

  /// Adds one part over all ranks.
  ///
  /// @param part What this rank adds.
  /// @return The result.
  [[nodiscard]] value_type over_ranks(const core::LocalPart auto& part) const {
    return std::get<0>(core::sum_over_ranks(layout_.context(), part));
  }

  layout_type layout_;    ///< Determines the number of blocks and their sizes.
  std::vector<V> blocks_; ///< Not empty, except after a move.
};

} // namespace ansatz::linalg
