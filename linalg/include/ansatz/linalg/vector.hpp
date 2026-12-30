/// @file
/// Vectors that are distributed over the ranks of a run, and the layouts that create them.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/max_over_ranks.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/sum_over_ranks.hpp>
#include <ansatz/core/vector_operators.hpp>
#include <ansatz/linalg/block_kernels.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/random.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace ansatz::linalg {

template <core::RealNumber T, core::Backend B = core::backend::Serial,
          core::Communication C = core::comm::Single>
class Vector;

template <core::RealNumber T, core::Backend B, core::Communication C> class Basis;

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
template <core::Backend B = core::backend::Serial, core::Communication C = core::comm::Single>
class Layout : public core::Layout<B, C> {
public:
  /// Adds the creation of vectors to a layout of the registry.
  ///
  /// @param sizes How much of a vector this rank holds.
  explicit Layout(core::Layout<B, C> sizes) : core::Layout<B, C>(std::move(sizes)) {}

  /// Also says where ghost values come from, so that they can be exchanged.
  ///
  /// All ranks create it together, each with its own neighbors. If a rank lists another one, that
  /// one has to list it as well, or an exchange waits forever. Builds with assertions check this,
  /// for which all ranks communicate.
  ///
  /// The values of one entry have to be next to each other in the vectors: component `c` of entry
  /// `i` is number `i * components + c`.
  ///
  /// @param sizes How much of a vector this rank holds.
  /// @param neighbors The ranks to exchange with, in any order, each of them once.
  /// @throws core::FatalError if a rank does not exist or is listed twice, if an entry to send is
  ///   not owned, or if the entries to receive are not exactly the ghost entries.
  /// @pre Each rank expects as many entries from another one as that one sends to it.
  Layout(core::Layout<B, C> sizes, std::vector<GhostNeighbor> neighbors)
      : Layout(std::move(sizes)) {
    replace_neighbors(std::move(neighbors));
  }

  /// Says where ghost values come from after a change of the size.
  ///
  /// ```cpp
  /// registry.resize(layout, {.owned = cells, .ghost = ghosts}, transfer);
  /// layout.replace_neighbors(std::move(neighbors));
  /// ```
  ///
  /// It holds for all copies of the layout, and for all vectors over it. All ranks call it together
  /// after every `ansatz::core::MemoryRegistry::resize`, also those whose own size is the same, as
  /// the entries of their neighbors may have moved. Until then, ghost values cannot be exchanged.
  /// This includes the calls of `after_resize()`, unless a client that was connected earlier has
  /// replaced the neighbors in its own.
  ///
  /// @param neighbors The ranks to exchange with, as for the constructor.
  /// @throws core::FatalError as the constructor does. The neighbors then stay as they were.
  /// @pre Each rank expects as many entries from another one as that one sends to it.
  void replace_neighbors(std::vector<GhostNeighbor> neighbors) const {
    ghosts_->pattern = detail::make_ghost_pattern(
        this->shape(), core::detail::NodeAccess::resizes(*this), this->context().communication(),
        core::detail::NodeAccess::node(*this), std::move(neighbors));
  }

  /// Creates a vector and registers it.
  ///
  /// It gets its memory from `ansatz::core::MemoryRegistry::allocate`, or at once if that was
  /// called before. All ranks create the same vectors in the same order. If they share memory,
  /// vectors also end in the same order on all ranks, which wait for each other.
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

  /// Creates several scratch vectors in one block, for Krylov methods, and registers them as one
  /// array. It needs the header `ansatz/linalg/basis.hpp`.
  ///
  /// They get their memory like those of `create_vector`. All ranks create the same vectors and
  /// bases in the same order.
  ///
  /// @tparam T Type of the numbers, which may be less precise than those of other vectors.
  /// @param count How many vectors there are.
  /// @return The basis. All values are 0 once it has memory.
  /// @throws core::FatalError if it is allocated at once and there is not enough memory.
  /// @pre `count` is at least 1.
  template <core::RealNumber T> [[nodiscard]] Basis<T, B, C> create_basis(int count) const {
    std::vector arrays = this->template create_block<T>(count);
    std::vector<Vector<T, B, C>> vectors;
    vectors.reserve(arrays.size());
    for (core::Array<T, B, C>& array : arrays) {
      vectors.push_back(Vector<T, B, C>(*this, std::move(array)));
    }
    return Basis<T, B, C>(*this, std::move(vectors));
  }

private:
  template <core::RealNumber, core::Backend, core::Communication>
  friend class Vector;

  /// The neighbors, after a check that they were given for the current size. Its result is the same
  /// on all ranks after a resize, whatever their own sizes are.
  ///
  /// @return What to exchange with whom.
  /// @throws core::FatalError if there are ghost entries that come from nowhere.
  [[nodiscard]] const std::shared_ptr<const detail::GhostPattern>& ghosts() const {
    static const auto nobody = std::make_shared<const detail::GhostPattern>();
    const auto& pattern = ghosts_->pattern;
    if (!pattern && this->shape().ghost == 0) return nobody;
    if (!pattern || pattern->resizes != core::detail::NodeAccess::resizes(*this)) {
      core::fatal("ghost values cannot be exchanged, as the layout was created without neighbors, "
                  "or changed its size and did not get new ones from replace_neighbors()");
    }
    return pattern;
  }

  /// Where ghost values come from. Shared by all copies. Null after a move.
  std::shared_ptr<detail::LayoutGhosts> ghosts_ = std::make_shared<detail::LayoutGhosts>();
};

/// A vector of which each rank holds a part.
///
/// `Layout::create_vector` creates one. There is no copy constructor, so that no large memory
/// is used without a plan. Moving a vector hands over its memory and allocates nothing.
///
/// Algebra reads like mathematics. Each statement runs one loop over the values that this rank
/// owns, and allocates nothing:
///
/// ```cpp
/// y = a * x + b * z;
/// y += a * x;
/// const double length = y.norm();
/// ```
///
/// It satisfies `ansatz::core::DistributedVector`, which lists all functions and operators. All
/// vectors in a statement have the same layout, and the one on the left may also be on the right.
/// Ghost values are neither used nor changed. Only `y = x` also works between `float` and `double`.
///
/// `dot` and the norms are those of the whole vector. All ranks call them together, as each sends
/// one message. To get several results with a single message, see `local_dot`.
///
/// @tparam T Type of the numbers.
/// @tparam B Type of the backend.
/// @tparam C Type of the communication.
template <core::RealNumber T, core::Backend B, core::Communication C>
class Vector : public core::VectorOperators<Vector<T, B, C>> {
public:
  using value_type = T;             ///< Type of the numbers.
  using layout_type = Layout<B, C>; ///< Type of the layout.

  /// Computes a sum of vectors, as in `y = a * x + b * z`.
  using core::VectorOperators<Vector>::operator=;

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
    if (this != &other) copy(other);
    return *this;
  }

  /// Copies the values of the entries that this rank owns, and rounds them if necessary.
  ///
  /// @tparam S Type of the numbers of the other vector.
  /// @param other The vector to copy.
  /// @return This vector.
  /// @pre Both vectors have the same layout and have memory, and neither was moved from.
  template <core::RealNumber S>
    requires(!std::same_as<S, T>)
  Vector& operator=(const Vector<S, B, C>& other) {
    copy(other);
    return *this;
  }

  /// Takes over the memory and the registration of another vector, and gives up its own.
  ///
  /// @param other The vector, which can then only be assigned to by a move, or end.
  /// @return This vector.
  Vector& operator=(Vector&& other) noexcept = default;

  /// Waits for the loops on the backend, releases the memory and removes the vector from the
  /// registry.
  ~Vector() = default;

  /// What determines its size.
  ///
  /// @return The layout that created it.
  [[nodiscard]] const layout_type& layout() const noexcept { return layout_; }

  /// @name Values
  /// The numbers on this rank. Get them anew for each loop instead of keeping them, as a change
  /// of the layout's size replaces the memory.
  ///
  /// If you started a loop on the backend yourself, call its `wait()` before you use the values
  /// outside of loops. These functions do not wait, but the algebra and the exchanges below do.
  /// @{

  /// All values: first those of the entries this rank owns, then those of the ghost entries.
  ///
  /// This counts as a change of the vector, as do all functions that are not `const`. Other ranks may
  /// read it during an exchange, so it is an error then. To only read, use the `const` form, with
  /// `std::as_const` if necessary.
  ///
  /// @return The values.
  /// @throws core::FatalError in builds with assertions, during an exchange of ghost values.
  /// @pre `ansatz::core::MemoryRegistry::allocate` was called, and the vector was not moved from.
  [[nodiscard]] std::span<T> values() {
    const std::span<T> all = array_.values();
#ifndef NDEBUG
    if (*is_exchanging_) detail::fail_change_in_exchange();
#endif
    return all;
  }

  /// All values, to read only.
  ///
  /// @return The values.
  /// @pre `ansatz::core::MemoryRegistry::allocate` was called, and the vector was not moved from.
  [[nodiscard]] std::span<const T> values() const { return array_.values(); }

  /// The values of the entries that this rank owns. Counts as a change of the vector, as `values()`.
  ///
  /// @return The values, without those of ghost entries.
  /// @throws core::FatalError in builds with assertions, during an exchange of ghost values.
  /// @pre `ansatz::core::MemoryRegistry::allocate` was called, and the vector was not moved from.
  [[nodiscard]] std::span<T> owned_values() { return values().first(owned_size()); }

  /// The values of the entries that this rank owns, to read only.
  ///
  /// @return The values, without those of ghost entries.
  /// @pre `ansatz::core::MemoryRegistry::allocate` was called, and the vector was not moved from.
  [[nodiscard]] std::span<const T> owned_values() const { return values().first(owned_size()); }

  /// @}

  /// @name Ghost values
  /// The exchange of ghost values with the ranks that own them. All ranks start the same exchanges
  /// in the same order. Several can be on their way at once, but only one for each vector.
  ///
  /// The layout has to know the neighbors.
  ///
  /// Each of these functions first waits for the loops that were started on the backend before, as
  /// they may compute the values, or still use the old ones.
  /// @{

  /// Gives each ghost entry the values that its owner has now.
  ///
  /// Owners do not change their values from the refresh until the loop that reads the ghost values
  /// has ended. After a change, ghost values are not valid until the next refresh.
  ///
  /// It works for a `const` vector, as it does not change what the vector stands for.
  ///
  /// @throws core::FatalError if the layout does not know where its ghost values come from.
  void refresh_ghosts() const { start_refresh_ghosts().wait(); }

  /// Starts what `refresh_ghosts` does, and returns without waiting.
  ///
  /// Ghost values are not used until it is done. Owners do not change their values from the start
  /// until the loop that reads the ghost values has ended. After a change, ghost values are not
  /// valid until the next refresh.
  ///
  /// @return Waits for the ghost values.
  /// @throws core::FatalError if the layout does not know where its ghost values come from.
  /// @pre No other exchange of this vector is on its way.
  GhostExchange<T, C> start_refresh_ghosts() const { return start_exchange(std::nullopt); }

  /// Starts to get ghost values for a loop that finds them with `ghost_places`.
  ///
  /// `ansatz::core::run_pass` uses it, so programs do not have to. With `core::Sharing::in_place`,
  /// ghost values from the same node are not copied: the loop reads them where their owners have
  /// them. Otherwise it is the same as `start_refresh_ghosts`.
  ///
  /// The loop starts after `wait()`, and ends before the object that is returned. Then the owners
  /// can change their values, so the end of the object waits for the loops on the backend. Until
  /// then, a rank only starts to read other vectors or to refresh them, and waits only for these.
  /// Otherwise ranks could wait for each other forever.
  ///
  /// @return Waits for the ghost values. Its end says that this rank reads them no more.
  /// @throws core::FatalError if the layout does not know where its ghost values come from.
  /// @pre No other exchange of this vector is on its way.
  GhostExchange<T, C> start_reading() const {
    if (!core::detail::NodeAccess::reads_in_place(layout_)) return start_refresh_ghosts();
    core::detail::ArrayReaders& readers = core::detail::NodeAccess::readers(array_);
    readers.wait(); // for those of the last time, as there is one place to remember them
    return start_exchange(std::nullopt, &readers);
  }

  /// Where to read each ghost value after `start_reading`.
  ///
  /// @return For each ghost value, how many numbers behind the first one of `values()` it is, or in
  ///   front of it if negative. Empty if all are in `values()`. Valid until the layout changes.
  /// @throws core::FatalError if the layout does not know where its ghost values come from.
  [[nodiscard]] std::span<const core::LocalIndex> ghost_places() const {
    if (!core::detail::NodeAccess::reads_in_place(layout_)) return {};
    return detail::find_ghost_places(*layout_.ghosts(), core::detail::NodeAccess::parts(layout_),
                                     layout_.shape().components);
  }

  /// Gives the ghost entries values that change nothing in `combine_ghosts`.
  ///
  /// Call it before the first loop that writes results to ghost entries, as they may hold copies of
  /// other values. `ansatz::core::run_pass` does so itself. No message is sent.
  ///
  /// @param combine How the results will be combined.
  void reset_ghosts(core::Combine combine) {
    layout_.context().backend().wait(); // for loops that still use them
    std::ranges::fill(values().subspan(owned_size()), core::neutral_value<T>(combine));
  }

  /// Combines the values of ghost entries into those of their owners.
  ///
  /// This is for loops that write results for entries of other ranks to the ghost entries. The
  /// owner starts with its own value and takes those of the other ranks in the order of their
  /// numbers, so the result is the same each time.
  ///
  /// A loop combines its results with what the ghost entries hold, so these have to be 0 before it
  /// for `core::Combine::add`, and minus infinity for `core::Combine::max`. This function leaves
  /// them so. Call `reset_ghosts` in all other cases, or old values count as results:
  ///
  /// - after `refresh_ghosts`
  /// - after a change between `add` and `max`
  /// - for `max`, in a new vector and after a resize, as ghost values are then 0
  ///
  /// @param combine How they are combined.
  /// @throws core::FatalError if the layout does not know whom its ghost entries belong to.
  void combine_ghosts(core::Combine combine) { start_combine_ghosts(combine).wait(); }

  /// Starts what `combine_ghosts` does, and returns without waiting.
  ///
  /// Until it is done, the vector is neither read nor changed.
  ///
  /// @param combine How they are combined.
  /// @return Waits for the values, and then combines them.
  /// @throws core::FatalError if the layout does not know whom its ghost entries belong to.
  /// @pre No other exchange of this vector is on its way.
  GhostExchange<T, C> start_combine_ghosts(core::Combine combine) {
    core::detail::NodeAccess::readers(array_).wait(); // as this changes the values
    return start_exchange(combine);
  }

  /// @}

  /// @name Algebra
  /// The named functions behind the operators, and reductions.
  /// @{

  /// Sets all values that this rank owns to 0.
  void zero() {
    T* const y = owned_values().data();
    for_each_owned([y](core::LocalIndex i) { y[i] = 0; });
  }

  /// Copies the values of the entries that this rank owns, like `y = x`.
  ///
  /// @param x The vector to copy.
  /// @pre Both vectors have the same layout and have memory, and neither was moved from.
  void copy(const Vector& x) {
    // Comes first, as it reports a vector that was moved from or has no memory.
    const T* const from = x.owned_values().data();
    const std::span<T> to = owned_values();
    check_layout(x);
    if (this == &x) return;
    const B& backend = layout_.context().backend();
    backend.copy(from, to.size(), to.data());
    backend.wait();
  }

  /// Copies the values of the entries that this rank owns from a vector of another precision,
  /// like `y = x`.
  ///
  /// @tparam S Type of the numbers of the other vector.
  /// @param x The vector to copy. Values too large for this one become infinite.
  /// @pre Both vectors have the same layout and have memory, and neither was moved from.
  template <core::RealNumber S>
    requires(!std::same_as<S, T>)
  void copy(const Vector<S, B, C>& x) {
    T* const y = owned_values().data();
    const S* const from = x.owned_values().data();
    check_layout(x);
    for_each_owned([y, from](core::LocalIndex i) { y[i] = static_cast<T>(from[i]); });
  }

  /// Multiplies all values by a number, like `y *= a`.
  ///
  /// @param a The number.
  // TODO(blas): scal.
  void scale(T a) {
    T* const y = owned_values().data();
    for_each_owned([y, a](core::LocalIndex i) { y[i] *= a; });
  }

  /// Adds a multiple of a vector, like `y += a * x`.
  ///
  /// @param a What `x` is multiplied by.
  /// @param x The vector to add. It may be this one.
  /// @pre Both vectors have the same layout.
  // TODO(blas): axpy.
  void add_scaled(T a, const Vector& x) {
    T* const y = owned_values().data();
    const T* const values = x.owned_values().data();
    check_layout(x);
    for_each_owned([y, a, values](core::LocalIndex i) { y[i] += a * values[i]; });
  }

  /// Computes a sum of vectors in one loop, like `y = a * x + b * z`.
  ///
  /// It is fastest with up to 8 terms, or if their number is known at compile time, as it is for
  /// the operators.
  ///
  /// @tparam N Number of terms, or `std::dynamic_extent`.
  /// @param coefficients What each vector is multiplied by. Without any, the result is 0.
  /// @param vectors The vectors to add. This one may be among them.
  /// @pre There are as many vectors as coefficients, and all have the same layout.
  template <std::size_t N>
  void set_linear_combination(std::span<const T, N> coefficients,
                              std::span<const Vector* const, N> vectors) {
    assert(coefficients.size() == vectors.size() && "each vector needs one coefficient");
    T* const y = owned_values().data();
    for (const Vector* vector : vectors) check_layout(*vector);
    if (vectors.empty()) {
      zero();
    } else if constexpr (N == std::dynamic_extent) {
      const bool done = [&]<std::size_t... K>(std::index_sequence<K...>) {
        return ((vectors.size() == K + 1 &&
                 (set_linear_combination(coefficients.template first<K + 1>(),
                                         vectors.template first<K + 1>()),
                  true)) ||
                ...);
      }(std::make_index_sequence<8>());
      if (done) return;
      // TODO(benchmarks): this looks up the memory of each vector for every index, which is slow.
      // TODO: a GPU cannot run it, as the loop captures spans of pointers to objects on the host.
      for_each_owned([y, coefficients, vectors](core::LocalIndex i) {
        T sum = coefficients[0] * vectors[0]->owned_values().data()[i];
        for (std::size_t k = 1; k < vectors.size(); ++k) {
          sum += coefficients[k] * vectors[k]->owned_values().data()[i];
        }
        y[i] = sum;
      });
    } else {
      // TODO(benchmarks): the compiler uses SIMD only if this vector is not one of the terms, as it
      // cannot tell that sharing memory is harmless here.
      std::array<T, N> c;
      std::array<const T*, N> v;
      for (std::size_t k = 0; k < N; ++k) {
        c[k] = coefficients[k];
        v[k] = vectors[k]->owned_values().data();
      }
      for_each_owned([y, c, v](core::LocalIndex i) {
        T sum = c[0] * v[0][i];
        for (std::size_t k = 1; k < N; ++k) sum += c[k] * v[k][i];
        y[i] = sum;
      });
    }
  }

  /// Multiplies two vectors entry by entry: \f$y_i = w_i x_i\f$.
  ///
  /// @param w The first vector. It may be this one.
  /// @param x The second vector. It may be this one.
  /// @pre All vectors have the same layout.
  void set_product(const Vector& w, const Vector& x) {
    T* const y = owned_values().data();
    check_layout(w);
    check_layout(x);
    for_each_owned([y, w = w.owned_values().data(), x = x.owned_values().data()](
                       core::LocalIndex i) { y[i] = w[i] * x[i]; });
  }

  /// Divides a vector by another one, entry by entry: \f$y_i = x_i / w_i\f$.
  ///
  /// It undoes the scaling by `set_product`.
  ///
  /// @param x The vector to divide. It may be this one.
  /// @param w What it is divided by. It may be this one.
  /// @pre All vectors have the same layout.
  void set_quotient(const Vector& x, const Vector& w) {
    T* const y = owned_values().data();
    check_layout(w);
    check_layout(x);
    for_each_owned([y, w = w.owned_values().data(), x = x.owned_values().data()](
                       core::LocalIndex i) { y[i] = x[i] / w[i]; });
  }

  /// Computes how much an error in each entry matters:
  /// \f$y_i = 1 / (r \lvert x_i \rvert + a)\f$.
  ///
  /// An error multiplied by this vector is 1 if it is as large as its tolerance. Solvers and the
  /// weighted norms take such weights.
  ///
  /// @param x The values that have errors. It may be this one.
  /// @param relative Tolerance \f$r\f$ as a fraction of the value.
  /// @param absolute Tolerance \f$a\f$ in addition, which matters for values close to 0.
  /// @pre Both vectors have the same layout. The tolerances are not negative, and the absolute
  ///   one is not 0 if an entry can be 0.
  void set_error_weights(const Vector& x, double relative, double absolute) {
    T* const y = owned_values().data();
    check_layout(x);
    for_each_owned([y, x = x.owned_values().data(), r = static_cast<T>(relative),
                    a = static_cast<T>(absolute)](core::LocalIndex i) {
      y[i] = 1 / (r * std::abs(x[i]) + a);
    });
  }

  /// Sets each value to a random number between -1 and 1. All of them are equally likely.
  ///
  /// The numbers depend only on the seed, the number of the rank, and the place of the value on this
  /// rank. So a run on as many ranks, with the same entries on each, gets the same numbers every
  /// time, also with another compiler or another way to share memory. If the entries are divided in
  /// another way, they get other numbers. No message is sent.
  ///
  /// @param seed Where the numbers start. Vectors with different seeds have nothing in common.
  void set_random(std::uint64_t seed) {
    T* const y = owned_values().data();
    const auto rank = static_cast<std::uint64_t>(layout_.context().communication().rank());
    for_each_owned([y, seed = detail::random_seed(seed, rank)](core::LocalIndex i) {
      y[i] = static_cast<T>(detail::random_number(seed, static_cast<std::uint64_t>(i)));
    });
  }

  /// Adds a multiple of each of the first vectors of a basis: \f$y = y + \sum_j c_j v_j\f$.
  ///
  /// It is a single loop, which reads and writes this vector in main memory once, however many
  /// coefficients there are. It needs the header `ansatz/linalg/basis.hpp`.
  ///
  /// It computes in the more precise of both types. A `float` vector is still rounded to `float`
  /// after every few terms, so large terms that cancel can leave an error, as in a loop over
  /// `add_scaled`.
  ///
  /// To subtract projections, give it the results of `Basis::multi_dot` with the opposite sign.
  ///
  /// @tparam S Type of the numbers of the basis.
  /// @param coefficients What each vector is multiplied by. Without any, nothing changes.
  /// @param basis The basis.
  /// @pre There are at most `basis.size()` coefficients, and the basis has the same layout.
  template <core::RealNumber S>
  void add_scaled_basis(std::span<const double> coefficients, const Basis<S, B, C>& basis) {
    basis.check_layout(*this);
    assert(coefficients.size() <= basis.vectors_.size() &&
           "there are more coefficients than vectors");
    detail::add_multiplied(layout_.context().backend(), coefficients, basis.block(),
                           owned_values());
  }

  /// The sum of the products of the values of all ranks.
  ///
  /// Like the norms, it adds up in `double` also for vectors of `float`. All ranks call it
  /// together, and all get the same result.
  ///
  /// @param x The other vector. It may be this one.
  /// @return The dot product.
  /// @pre Both vectors have the same layout.
  [[nodiscard]] T dot(const Vector& x) const { return over_ranks(local_dot(x)); }

  /// The 2-norm.
  ///
  /// @return The square root of the sum of the squares on all ranks.
  [[nodiscard]] T norm() const { return over_ranks(local_norm()); }

  /// The weighted root mean square norm: that of the values of all ranks times their weights.
  ///
  /// With the weights 1 / (tolerance of the value), a norm below 1 means that an error is within
  /// its tolerance on average.
  ///
  /// @param weights What each value is multiplied by.
  /// @return The norm, or 0 for a vector without values.
  /// @pre Both vectors have the same layout.
  [[nodiscard]] T wrms_norm(const Vector& weights) const {
    return over_ranks(local_wrms_norm(weights));
  }

  /// The largest absolute value on any rank after multiplication with the weights.
  ///
  /// @param weights What each value is multiplied by.
  /// @return The norm, or 0 for a vector without values. NaN if one of the products is.
  /// @pre Both vectors have the same layout.
  [[nodiscard]] T weighted_max_norm(const Vector& weights) const {
    return core::max_over_ranks(layout_.context(), local_weighted_max_norm(weights));
  }

  /// The largest absolute value on any rank.
  ///
  /// @return The norm, or 0 for a vector without values. NaN if one of the values is.
  [[nodiscard]] T max_norm() const {
    return core::max_over_ranks(layout_.context(), local_max_norm());
  }

  /// @}

  /// @name Parts of shared reductions
  /// What this rank adds to a dot product or norm. Give several to `ansatz::core::sum_over_ranks`
  /// to get all results with one message, or to `ansatz::core::start_sum_over_ranks` to work on
  /// something else while it travels. Those of the maximum norms go to
  /// `ansatz::core::max_over_ranks`.
  /// @{

  /// The part of this rank in `dot`.
  ///
  /// @param x The other vector. It may be this one.
  /// @return The sum of the products on this rank.
  /// @pre Both vectors have the same layout.
  // TODO(blas): dot.
  [[nodiscard]] core::LocalSum<T> local_dot(const Vector& x) const {
    return {{sum_of_products(x)}};
  }

  /// The part of this rank in `norm`.
  ///
  /// @return The sum of the squares on this rank.
  // TODO(blas): nrm2.
  [[nodiscard]] core::LocalNorm<T> local_norm() const { return {{sum_of_products(*this)}}; }

  /// The part of this rank in `wrms_norm`.
  ///
  /// @param weights What each value is multiplied by.
  /// @return The sum of the squares on this rank, and how many there are.
  /// @pre Both vectors have the same layout.
  [[nodiscard]] core::LocalRootMeanSquare<T> local_wrms_norm(const Vector& weights) const {
    check_layout(weights);
    const T* const x = owned_values().data();
    const T* const w = weights.owned_values().data();
    const double sum = reduce_owned(std::plus<>(), [x, w](core::LocalIndex i) {
      const double scaled = static_cast<double>(x[i]) * static_cast<double>(w[i]);
      return scaled * scaled;
    });
    return {{sum, static_cast<double>(owned_size())}};
  }

  /// The part of this rank in `max_norm`.
  ///
  /// @return The largest absolute value on this rank.
  [[nodiscard]] core::LocalMaxNorm<T> local_max_norm() const {
    const T* const x = owned_values().data();
    return largest([x](core::LocalIndex i) { return x[i]; });
  }

  /// The part of this rank in `weighted_max_norm`.
  ///
  /// @param weights What each value is multiplied by.
  /// @return The largest absolute value on this rank after the multiplication.
  /// @pre Both vectors have the same layout.
  [[nodiscard]] core::LocalMaxNorm<T> local_weighted_max_norm(const Vector& weights) const {
    check_layout(weights);
    const T* const x = owned_values().data();
    const T* const w = weights.owned_values().data();
    return largest([x, w](core::LocalIndex i) { return x[i] * w[i]; });
  }

  /// @}

private:
  friend class Layout<B, C>;

  /// Combines a layout with an array over it.
  ///
  /// @param layout The layout.
  /// @param array Holds the values.
  Vector(layout_type layout, core::Array<T, B, C> array)
      : layout_(std::move(layout)), array_(std::move(array)) {}

  /// How many values belong to this rank.
  ///
  /// @return The number of values, without those of ghost entries.
  [[nodiscard]] std::size_t owned_size() const {
    const core::Shape& shape = layout_.shape();
    return static_cast<std::size_t>(shape.owned) * static_cast<std::size_t>(shape.components);
  }

  /// Checks that a vector can be combined with this one.
  ///
  /// @param x The other vector, of any precision.
  template <core::RealNumber S>
  void check_layout([[maybe_unused]] const Vector<S, B, C>& x) const {
    assert(layout_ == x.layout() && "vectors with different layouts were combined");
  }

  /// The local indices of the values that this rank owns.
  ///
  /// @return The range, starting at 0.
  [[nodiscard]] core::IndexRange owned_range() const {
    return {.begin = 0, .end = static_cast<core::LocalIndex>(owned_size())};
  }

  /// Starts to exchange ghost values.
  ///
  /// @param combine How they change the values of the owner, or nothing to replace them.
  /// @param readers Remembers who reads this vector, if ranks read it without a copy.
  /// @return Waits for the exchange.
  [[nodiscard]] GhostExchange<T, C>
  start_exchange(std::optional<core::Combine> combine,
                 core::detail::ArrayReaders* readers = nullptr) const {
    const B& backend = layout_.context().backend();
    backend.wait(); // the host now reads the values, and tells other ranks that they can
    core::detail::NodeAccess::readers(array_).set_exchange(is_exchanging_);
    return GhostExchange<T, C>(layout_.context().communication(),
                               {.pattern = layout_.ghosts(),
                                .values = core::detail::NodeAccess::values(array_),
                                .components = static_cast<std::size_t>(layout_.shape().components),
                                .combine = combine,
                                .is_exchanging = is_exchanging_,
                                .readers = readers,
                                .wait_for_loops = [&backend] { backend.wait(); }});
  }

  /// Adds one part over all ranks.
  ///
  /// @param part What this rank adds.
  /// @return The result.
  [[nodiscard]] T over_ranks(const core::LocalPart auto& part) const {
    return std::get<0>(core::sum_over_ranks(layout_.context(), part));
  }

  /// Finds the largest absolute value of numbers on this rank.
  ///
  /// @param number Called with each local index. Returns the number for it.
  /// @return The part of this rank in a maximum norm.
  template <class Number>
  [[nodiscard]] core::LocalMaxNorm<T> largest(const Number& number) const {
    // A comparison with NaN is false, so std::max would lose one.
    const auto larger = [](double a, double b) { return b > a || std::isnan(b) ? b : a; };
    return core::LocalMaxNorm<T>::of(reduce_owned(larger, [number](core::LocalIndex i) {
      return static_cast<double>(std::abs(number(i)));
    }));
  }

  /// Runs a loop over the values that this rank owns, and waits for it.
  ///
  /// @param body Called with each local index.
  // TODO: without waiting, once a backend gains from it. Reading values() then has to wait.
  template <class Body>
  void for_each_owned(const Body& body) {
    const B& backend = layout_.context().backend();
    backend.for_each(owned_range(), body);
    backend.wait();
  }

  /// Combines one number for each value that this rank owns.
  ///
  /// @param combine Makes one number out of two.
  /// @param transform Called with each local index. Returns the number for it.
  /// @return All numbers combined, or 0 if there are none.
  template <class Combine, class Transform>
  [[nodiscard]] double reduce_owned(const Combine& combine, const Transform& transform) const {
    return layout_.context().backend().reduce(owned_range(), 0.0, combine, transform);
  }

  /// The dot product on this rank.
  ///
  /// @param other The other vector.
  /// @return The sum of the products of the values that this rank owns.
  [[nodiscard]] double sum_of_products(const Vector& other) const {
    check_layout(other);
    const T* const x = owned_values().data();
    const T* const y = other.owned_values().data();
    return reduce_owned(std::plus<>(), [x, y](core::LocalIndex i) {
      return static_cast<double>(x[i]) * static_cast<double>(y[i]);
    });
  }

  layout_type layout_;         ///< Determines the size.
  core::Array<T, B, C> array_; ///< Holds the values.
  /// Whether an exchange of ghost values is on its way. Shared with it, as this object may move.
  std::shared_ptr<bool> is_exchanging_ = std::make_shared<bool>(false);
};

} // namespace ansatz::linalg
