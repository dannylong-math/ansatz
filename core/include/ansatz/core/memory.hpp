/// @file
/// Planned memory for everything that is as large as a field: registry, layouts and arrays.
///
/// ```cpp
/// const core::Context context;
/// core::MemoryRegistry registry(context);
/// const core::Layout layout = registry.create_layout({.owned = cells, .components = 5});
/// core::Array density = layout.create_array<double>(core::Lifetime::persistent);
/// registry.connect(solver);                              // the solver creates its arrays
/// const core::MemoryReport report = registry.allocate(); // now density.values() can be used
/// ```
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/available_memory.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory_report.hpp>
#include <ansatz/core/node_ranks.hpp>
#include <ansatz/core/ranks_in_step.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace ansatz::core {

/// The number types of fields.
template <class T>
concept RealNumber = std::same_as<T, float> || std::same_as<T, double>;

/// Whether the contents of an array matter when the size of its layout changes.
enum class Lifetime : std::uint8_t {
  persistent, ///< Carries information, such as the solution, and has to be converted.
  scratch,    ///< Carries nothing between uses, such as a work vector, and is not converted.
};

/// How much of a field one rank holds.
struct Shape {
  LocalIndex owned = 0;      ///< How many entries belong to this rank.
  LocalIndex ghost = 0;      ///< How many entries of other ranks this rank has a place for.
  LocalIndex components = 1; ///< How many numbers each entry consists of.
};

/// How ghost values get from a rank to another one on the same computer. The results are the same.
///
/// Ranks on different computers always send messages.
enum class Sharing : std::uint8_t {
  messages, ///< They are sent like those between computers. Each rank has memory of its own.
  /// Each rank copies them from the memory of the other one, which all ranks of a computer share.
  shared_copy,
  /// Passes read them in the memory of the other one, without a copy. A rank that changes a vector
  /// first waits until the others have read it. Outside of passes, `refresh_ghosts` still copies.
  in_place,
};

/// How ranks that share memory find out when they can read or change values.
///
/// The results are the same. This makes no difference for ranks that send messages.
enum class Synchronization : std::uint8_t {
  /// With barriers: each exchange of ghost values waits for all ranks that share memory.
  barrier,
  /// With counters in shared memory: a rank waits only for those that it exchanges values with. If
  /// one of them waits for a late rank before it can go on, this one still waits as well.
  counters,
};

/// Settings of a layout. They are the same on all ranks.
struct LayoutOptions {
  /// Room to grow for each array, as a share of its size. As long as it is not used up, a
  /// change of the size allocates nothing.
  double headroom = 0.2;

  /// How ranks on the same computer exchange ghost values. With anything but `Sharing::messages`,
  /// arrays are in shared memory, of which there is less than of other memory: on Linux half of it
  /// by default, and often only 64 MiB in a container. Each array fills whole pages.
  Sharing sharing = Sharing::messages;

  /// Which ranks share memory, if any do.
  SharingRanks sharing_ranks = SharingRanks::node;

  /// How these ranks wait for each other.
  // TODO(benchmarks): choose the default.
  Synchronization synchronization = Synchronization::barrier;
};

template <Backend B, Communication C>
class MemoryRegistry;

template <Backend B, Communication C>
class Layout;

template <RealNumber T, Backend B, Communication C>
class Array;

/// An object that needs arrays, such as a solver.
///
/// It gets its layout in its constructor, and creates its arrays in `create_storage(registry)`,
/// which `MemoryRegistry::connect` calls once it is configured.
///
/// It can also have a public function `after_resize()`, which is called whenever a layout has
/// changed its size, for example to mark a preconditioner as out of date. An object with this
/// function must stay at its place in memory until `MemoryRegistry::disconnect` or the last
/// change of a size.
///
/// @tparam Client Type of the object.
/// @tparam Registry Type of the `MemoryRegistry`.
template <class Client, class Registry>
concept MemoryClient = requires(Client& client, Registry& registry) {
  { client.create_storage(registry) } -> std::same_as<void>;
};

/// A function that converts the values of a field to another size, for `MemoryRegistry::resize`.
///
/// `transfer(from, to)` reads the old values and writes the new ones. A registry calls it for the
/// arrays of each number type, so it is a template, such as a lambda that takes
/// `std::span<const T>` and `std::span<T>`. It is called as `const`.
///
/// @tparam F Type of the function.
template <class F>
concept Transfer =
    requires(const F& transfer, std::span<const float> from_floats, std::span<float> to_floats,
             std::span<const double> from_doubles, std::span<double> to_doubles) {
      { transfer(from_floats, to_floats) } -> std::same_as<void>;
      { transfer(from_doubles, to_doubles) } -> std::same_as<void>;
    };

namespace detail {

// The name of a type as in the code, with its namespaces.
template <class T>
[[nodiscard]] constexpr std::string_view type_name() noexcept {
  constexpr std::string_view before = "T = ";
  std::string_view name = __PRETTY_FUNCTION__; // "... type_name() [T = the name]"
  name.remove_prefix(name.find(before) + before.size());
  name.remove_suffix(1);
  return name;
}

inline std::string local_index_limit() {
  return "does not fit a local index of " + std::to_string(ANSATZ_LOCAL_INDEX_BITS) +
         " bits, see the setting ANSATZ_LOCAL_INDEX_BITS";
}

inline LocalIndex count_values(const Shape& shape) {
  LocalIndex entries = 0;
  LocalIndex values = 0;
  if (__builtin_add_overflow(shape.owned, shape.ghost, &entries) ||
      __builtin_mul_overflow(entries, shape.components, &values)) {
    fatal("a vector with " + std::to_string(shape.owned) + " owned and " +
          std::to_string(shape.ghost) + " ghost entries of " + std::to_string(shape.components) +
          " components " + local_index_limit());
  }
  return values;
}

// How many values an array gets memory for, so that it can grow without new memory. The room to
// grow ends where the local index does. The result is a multiple of `unit`.
inline LocalIndex choose_capacity(const Shape& shape, double headroom, LocalIndex unit) {
  const LocalIndex max = std::numeric_limits<LocalIndex>::max() / unit * unit;
  const LocalIndex count = count_values(shape);
  if (count > max) {
    fatal("a vector with " + std::to_string(count) + " values " + local_index_limit());
  }
  const double extra = std::ceil(static_cast<double>(count) * headroom);
  if (extra >= static_cast<double>(max - count)) return max;
  const LocalIndex wanted = count + static_cast<LocalIndex>(extra);
  return (wanted / unit + (wanted % unit == 0 ? 0 : 1)) * unit;
}

// How many values fill whole pages, whatever their type. If each rank has a multiple of this, no
// two ranks share a page, and a rank has the same place in arrays of `float` and of `double`.
[[nodiscard]] inline LocalIndex values_per_page() {
  return static_cast<LocalIndex>(page_size() / sizeof(float));
}

// Where the ranks of a node have their values in the arrays over a layout that they share.
struct NodeParts {
  std::shared_ptr<const NodeRanks> node{}; // null if each rank has memory of its own
  std::vector<LocalIndex> begins{}; // the first value of each rank, and the end of the last one
};

// All ranks of the node call it together, each with its capacity. An index can reach the values of
// all of them. If that is not possible, says so in `problem`.
[[nodiscard]] inline NodeParts divide_among_ranks(std::shared_ptr<const NodeRanks> node,
                                                  LocalIndex capacity, std::string& problem) {
  NodeParts parts{.node = std::move(node), .begins = {0}};
  if (parts.node == nullptr) return parts;
  for (const std::uint64_t part : parts.node->gather(static_cast<std::uint64_t>(capacity))) {
    LocalIndex end = 0;
    if (__builtin_add_overflow(parts.begins.back(), part, &end)) {
      problem = "a vector that all ranks on this node share " + local_index_limit();
      end = 0;
    }
    parts.begins.push_back(end);
  }
  return parts;
}

[[noreturn]] inline void fail_too_many_bytes() {
  fatal("not enough memory: the arrays need more bytes than a program can address");
}

inline std::size_t bytes_of(LocalIndex count, std::size_t size_of_number) {
  std::size_t bytes = 0;
  if (__builtin_mul_overflow(count, size_of_number, &bytes)) fail_too_many_bytes();
  return bytes;
}

inline void add_bytes(std::size_t& sum, std::size_t bytes) {
  if (__builtin_add_overflow(sum, bytes, &sum)) fail_too_many_bytes();
}

// The only place that obtains and holds the memory of an array, or of a block of them.
template <RealNumber T, Backend B>
class ArrayMemory {
public:
  [[nodiscard]] bool is_allocated() const noexcept { return numbers_ || shared_ != nullptr; }

  // The part of this rank in one of the arrays. Null as long as there is no memory.
  [[nodiscard]] T* data(std::size_t array = 0) const noexcept {
    return data_ + array * distance_;
  }

  // That of all ranks of the node. Null if they do not share it.
  [[nodiscard]] const std::shared_ptr<const SharedMemory>& shared() const noexcept {
    return shared_;
  }

  // Writes to all of it, as the operating system places a page near the core that first does.
  // A block has room for `arrays` arrays of `count` numbers. Memory that ranks share comes from the
  // communication, and all of them call this together. A block then holds the first array of all
  // ranks, then the second one, and so on.
  void allocate(const B& backend, LocalIndex count, const NodeParts& parts,
                std::size_t arrays = 1) {
    if (parts.node != nullptr) {
      shared_ = parts.node->allocate(bytes_of(count, sizeof(T)) * arrays);
      data_ = static_cast<T*>(shared_->data()) +
              parts.begins[static_cast<std::size_t>(parts.node->rank())];
      distance_ = static_cast<std::size_t>(parts.begins.back());
    } else {
      numbers_.emplace(backend.template allocate<T>(static_cast<std::size_t>(count) * arrays));
      data_ = numbers_->get();
      distance_ = static_cast<std::size_t>(count);
    }
    fill(backend, T(0), count, arrays);
  }

  // One loop for each array, as a local index may not reach the end of a block.
  void fill(const B& backend, T value, LocalIndex count, std::size_t arrays = 1) {
    for (std::size_t k = 0; k < arrays; ++k) {
      backend.for_each({.begin = 0, .end = count},
                       [values = data(k), value] ANSATZ_FUNCTION(
                           LocalIndex i) { values[i] = value; });
    }
    backend.wait();
  }

  void release() noexcept {
    numbers_.reset();
    shared_.reset();
    data_ = nullptr;
    distance_ = 0;
  }

private:
  T* data_ = nullptr;
  std::size_t distance_ = 0; // from one array of a block to the next, in values
  std::shared_ptr<const SharedMemory> shared_;
  std::optional<decltype(std::declval<const B&>().template allocate<T>(std::size_t{}))> numbers_;
};

// An array that persistent ones over the same layout are converted into when its size changes.
// It exists as long as there are such arrays.
template <RealNumber T, Backend B>
struct SpareArray {
  ArrayMemory<T, B> memory;
  std::size_t users = 0; // how many persistent arrays there are

  [[nodiscard]] bool is_missing() const noexcept { return users > 0 && !memory.is_allocated(); }
};

// Who may still use the values of an array: other ranks that read them where they are, and an
// exchange of its ghost values.
class ArrayReaders {
public:
  // Takes over a read that this rank has ended. `check` is called once all others have as well.
  void add(std::unique_ptr<SharedRead> read, std::function<void()> check) {
    read_ = std::move(read);
    check_ = std::move(check);
  }

  // Returns once this rank can write.
  void wait() {
    if (read_ == nullptr) return;
    read_->wait_for_readers();
    read_.reset();
    if (const auto check = std::exchange(check_, nullptr)) check();
  }

  // Takes over what tells whether an exchange is on its way.
  void set_exchange(std::shared_ptr<const bool> is_exchanging) {
    is_exchanging_ = std::move(is_exchanging);
  }

  [[nodiscard]] bool is_exchanging() const {
    return is_exchanging_ != nullptr && *is_exchanging_;
  }

private:
  std::unique_ptr<SharedRead> read_;
  std::function<void()> check_;
  std::shared_ptr<const bool> is_exchanging_; // null before the first exchange
};

// What all copies of a layout share.
template <Backend B, Communication C>
struct LayoutState {
  MemoryRegistry<B, C>* registry;
  Shape shape;
  LayoutOptions options;
  LocalIndex capacity; // in values, for each of its arrays
  NodeParts parts;
  bool reads_in_place; // passes read ghost values where their owners have them
  bool uses_counters;  // ranks that share memory wait only for their neighbors
  std::tuple<SpareArray<float, B>, SpareArray<double, B>> spares{};
  bool is_transferring = false; // its arrays are being converted, and must not be used
  std::size_t resizes = 0; // how often its size was changed, the same on all ranks

  template <class T>
  [[nodiscard]] SpareArray<T, B>& spare() noexcept {
    return std::get<SpareArray<T, B>>(spares);
  }

  // For one number in each of the spares that its arrays need, or only in those without memory.
  [[nodiscard]] std::size_t spare_bytes_per_number(bool only_missing) const noexcept {
    const auto bytes = [&]<class T>(const SpareArray<T, B>& spare) {
      const bool counts = only_missing ? spare.is_missing() : spare.users > 0;
      return counts ? sizeof(T) : 0;
    };
    return std::apply([&](const auto&... spare) { return (bytes(spare) + ...); }, spares);
  }

  [[nodiscard]] std::size_t spare_bytes() const {
    return bytes_of(capacity, spare_bytes_per_number(false));
  }

  void allocate_missing_spares(const B& backend) {
    const auto allocate = [&](auto& spare) {
      if (spare.is_missing()) spare.memory.allocate(backend, capacity, parts);
    };
    std::apply([&](auto&... spare) { (allocate(spare), ...); }, spares);
  }

  void release_spares() noexcept {
    std::apply([](auto&... spare) { (spare.memory.release(), ...); }, spares);
  }
};

// Waits for the backend at its end, also if that is an exception, so that memory which loops use
// can then be released.
template <Backend B>
class WaitAtEnd {
public:
  explicit WaitAtEnd(const B& backend) noexcept : backend_(backend) {}
  WaitAtEnd(const WaitAtEnd&) = delete;
  WaitAtEnd& operator=(const WaitAtEnd&) = delete;
  ~WaitAtEnd() { backend_.wait(); }

private:
  const B& backend_;
};

// What the registry knows about an array, whatever its number type. It is registered as long
// as it exists. Its address never changes, so moving an array leaves the registry alone. The
// arrays of a block share one, which then stands for all of them.
template <Backend B, Communication C>
class ArrayRecord {
public:
  ArrayRecord(std::shared_ptr<LayoutState<B, C>> layout, Lifetime lifetime)
      : layout_(std::move(layout)), client_(layout_->registry->add(*this)), lifetime_(lifetime) {}
  ArrayRecord(const ArrayRecord&) = delete;
  ArrayRecord& operator=(const ArrayRecord&) = delete;
  virtual ~ArrayRecord() { layout_->registry->remove(*this); }

  [[nodiscard]] LayoutState<B, C>& layout() const noexcept { return *layout_; }
  [[nodiscard]] std::size_t client() const noexcept { return client_; }
  [[nodiscard]] Lifetime lifetime() const noexcept { return lifetime_; }
  [[nodiscard]] std::size_t bytes() const {
    return bytes_of(layout_->capacity, bytes_per_number());
  }
  [[nodiscard]] virtual std::size_t bytes_per_number() const noexcept = 0;
  [[nodiscard]] virtual bool is_allocated() const noexcept = 0;
  virtual void allocate(const B& backend) = 0;
  virtual void release() noexcept = 0;
  // Sets all values to NaN, so that nobody uses what they were.
  virtual void invalidate(const B& backend) = 0;
  // Returns once no other rank reads its values anymore.
  virtual void wait_for_readers() const = 0;
  // Whether an exchange of ghost values uses its memory.
  [[nodiscard]] virtual bool is_exchanging() const = 0;

private:
  std::shared_ptr<LayoutState<B, C>> layout_;
  std::size_t client_; // its place in MemoryRegistry::clients_
  Lifetime lifetime_;
};

// A base class of what can be moved, but not copied.
struct MoveOnly {
  MoveOnly() = default;
  MoveOnly(MoveOnly&&) noexcept = default;
  MoveOnly& operator=(MoveOnly&&) noexcept = default;
  ~MoveOnly() = default;
};

template <RealNumber T, Backend B, Communication C>
class TypedArrayRecord final : public ArrayRecord<B, C> {
public:
  // `arrays` is how many arrays the block consists of. Persistent ones are alone, as they are
  // converted one at a time.
  TypedArrayRecord(std::shared_ptr<LayoutState<B, C>> layout, Lifetime lifetime,
                   std::size_t arrays = 1)
      : ArrayRecord<B, C>(std::move(layout), lifetime), arrays_(arrays), readers_(arrays) {
    assert(arrays == 1 || lifetime == Lifetime::scratch);
    if (lifetime == Lifetime::persistent) ++spare().users;
  }
  TypedArrayRecord(const TypedArrayRecord&) = delete;
  TypedArrayRecord& operator=(const TypedArrayRecord&) = delete;
  ~TypedArrayRecord() override {
    // For the loops of this rank that still use the memory. They do not depend on other ranks, so
    // this is right after an exception too.
    if (is_allocated()) this->layout().registry->context().backend().wait();
    // Not if an exception ends it, as the memory then stays, see SharedMemory.
    const bool is_shared = this->layout().parts.node != nullptr && is_allocated();
    if (is_shared && std::uncaught_exceptions() == 0) {
      TypedArrayRecord::wait_for_readers();
      this->layout().registry->check_end_in_step(*this);
    }
    if (this->lifetime() == Lifetime::persistent && --spare().users == 0) spare().memory.release();
  }

  [[nodiscard]] std::size_t bytes_per_number() const noexcept override {
    return arrays_ * sizeof(T);
  }
  [[nodiscard]] bool is_allocated() const noexcept override { return memory_.is_allocated(); }
  void allocate(const B& backend) override {
    memory_.allocate(backend, this->layout().capacity, this->layout().parts, arrays_);
  }
  void release() noexcept override { memory_.release(); }
  void invalidate(const B& backend) override {
    memory_.fill(backend, std::numeric_limits<T>::quiet_NaN(), count_values(this->layout().shape),
                 arrays_);
  }

  void wait_for_readers() const override {
    for (ArrayReaders& readers : readers_) readers.wait();
  }
  [[nodiscard]] bool is_exchanging() const override {
    return std::ranges::any_of(readers_, &ArrayReaders::is_exchanging);
  }
  // Those of one of the arrays. They can change although others only see a const record.
  [[nodiscard]] ArrayReaders& readers(std::size_t array) const { return readers_[array]; }

  // Converts the values into the spare array, which then holds the old ones. Allocates nothing,
  // unless an earlier resize failed and left no spare.
  template <Transfer F>
  void convert_into_spare(const B& backend, const Shape& shape, const F& transfer) {
    ArrayMemory<T, B>& target = spare().memory;
    if (target.is_allocated()) {
      target.fill(backend, T(0), count_values(shape));
    } else {
      target.allocate(backend, this->layout().capacity, this->layout().parts);
    }
    convert(backend, target, shape, transfer);
  }

  // Converts the values into new memory, and releases the old.
  template <Transfer F>
  void convert_into_new(const B& backend, const Shape& shape, LocalIndex capacity,
                        const NodeParts& parts, const F& transfer) {
    ArrayMemory<T, B> target;
    target.allocate(backend, capacity, parts);
    convert(backend, target, shape, transfer);
  }

  // The first number of one of the arrays.
  [[nodiscard]] T* data(std::size_t array) const {
    assert(!this->layout().is_transferring && "an array was used during a transfer of its layout");
    assert(is_allocated() && "an array was used before MemoryRegistry::allocate()");
    return memory_.data(array);
  }

  [[nodiscard]] const ArrayMemory<T, B>& memory() const noexcept { return memory_; }

private:
  [[nodiscard]] SpareArray<T, B>& spare() const noexcept {
    return this->layout().template spare<T>();
  }

  // Swaps the memory only if the transfer succeeds.
  template <Transfer F>
  void convert(const B& backend, ArrayMemory<T, B>& target, const Shape& shape,
               const F& transfer) {
    const auto owned = [](T* values, const Shape& size) {
      return std::span<T>(values, static_cast<std::size_t>(size.owned) *
                                      static_cast<std::size_t>(size.components));
    };
    {
      const WaitAtEnd wait(backend);
      transfer(std::span<const T>(owned(memory_.data(), this->layout().shape)),
               owned(target.data(), shape));
    }
    std::swap(memory_, target);
  }

  ArrayMemory<T, B> memory_;
  std::size_t arrays_;
  mutable std::vector<ArrayReaders> readers_; // for each of the arrays
};

// The values of an array, and those of other ranks on the node, if they share memory. Valid as long
// as the memory of the array stays the same.
template <RealNumber T>
struct NodeValues {
  T* own;                                     // of this rank
  std::shared_ptr<const NodeRanks> node;      // null if no memory is shared
  std::shared_ptr<const SharedMemory> memory; // null as well
  std::span<const LocalIndex> begins;         // see NodeParts
  bool uses_counters;                         // ranks wait only for their neighbors

  // The first value of a rank, by its number on the node. Read only what a SharedCopy allows.
  [[nodiscard]] const T* of_rank(int rank) const {
    return own + (static_cast<std::ptrdiff_t>(begins[static_cast<std::size_t>(rank)]) -
                  begins[static_cast<std::size_t>(node->rank())]);
  }
};

// How linalg gets to the memory of other ranks.
struct NodeAccess {
  // The ranks that share the memory of the arrays over a layout, or null.
  template <Backend B, Communication C>
  [[nodiscard]] static const NodeRanks* node(const Layout<B, C>& layout) {
    return layout.state().parts.node.get();
  }

  // Where they have their values in these arrays.
  template <Backend B, Communication C>
  [[nodiscard]] static const NodeParts& parts(const Layout<B, C>& layout) {
    return layout.state().parts;
  }

  // Whether passes read ghost values where their owners have them.
  template <Backend B, Communication C>
  [[nodiscard]] static bool reads_in_place(const Layout<B, C>& layout) {
    return layout.state().reads_in_place;
  }

  // How often the size was changed. All ranks do so together, so it is the same on all of them.
  template <Backend B, Communication C>
  [[nodiscard]] static std::size_t resizes(const Layout<B, C>& layout) {
    return layout.state().resizes;
  }

  // The other ranks that read the values of an array where they are.
  template <RealNumber T, Backend B, Communication C>
  [[nodiscard]] static ArrayReaders& readers(const Array<T, B, C>& array) {
    return array.record().readers(array.place_);
  }

  // Values that can be written although the array is const: ghost values are copies, which may be
  // renewed in an array that is not changed.
  template <RealNumber T, Backend B, Communication C>
  [[nodiscard]] static NodeValues<T> values(const Array<T, B, C>& array) {
    const auto& record = array.record();
    const NodeParts& parts = record.layout().parts;
    return {.own = record.data(array.place_),
            .node = parts.node,
            .memory = record.memory().shared(),
            .begins = parts.begins,
            .uses_counters = record.layout().uses_counters};
  }
};

} // namespace detail

/// The numbers of one field on this rank. Its memory is planned by a `MemoryRegistry`.
///
/// `Layout::create_array` creates one, `Layout::create_block` several. It cannot be copied. Moving
/// it hands over the memory and the registration, and allocates nothing. Its end waits for the loops
/// on the backend, as they may still use the memory, and removes it from the registry.
///
/// Programs work with the vectors of `ansatz::linalg`, which hold an array and add algebra.
///
/// @tparam T Type of the numbers.
/// @tparam B Type of the backend.
/// @tparam C Type of the communication.
template <RealNumber T, Backend B = backend::Serial, Communication C = comm::Single>
class Array : private detail::MoveOnly {
public:
  /// All values: first those of the entries this rank owns, then those of the ghost entries.
  ///
  /// Get them anew for each loop instead of keeping them, as a change of the layout's size
  /// replaces the memory. Loops that were started on the backend may still change them, so call its
  /// `wait()` first if there are any.
  ///
  /// With `Sharing::in_place`, it first waits until no other rank reads them anymore. This is why
  /// values that were kept from before a pass must not be changed. The `const` form never waits.
  ///
  /// @return The values, all 0 after the allocation.
  /// @pre `MemoryRegistry::allocate` was called, and the array was not moved from.
  [[nodiscard]] std::span<T> values() {
    record().readers(place_).wait();
    return {record().data(place_), size()};
  }

  /// All values, to read only.
  ///
  /// @return The values, all 0 after the allocation.
  /// @pre `MemoryRegistry::allocate` was called, and the array was not moved from.
  [[nodiscard]] std::span<const T> values() const { return {record().data(place_), size()}; }

private:
  template <Backend, Communication>
  friend class Layout;
  friend detail::NodeAccess;

  /// The type that owns the memory.
  using Record = detail::TypedArrayRecord<T, B, C>;

  /// Registers a new array.
  ///
  /// @param record What the registry knows about it.
  /// @param place Its place in a block, starting at 0.
  explicit Array(std::shared_ptr<const Record> record, std::size_t place = 0) noexcept
      : record_(std::move(record)), place_(place) {}

  /// What owns the memory.
  ///
  /// @return The record of this array.
  /// @pre The array was not moved from.
  [[nodiscard]] const Record& record() const {
    assert(record_ != nullptr && "an array was used after it was moved from");
    return *record_;
  }

  /// How many values there are.
  ///
  /// @return The number of values, those of ghost entries included.
  [[nodiscard]] std::size_t size() const {
    return static_cast<std::size_t>(detail::count_values(record().layout().shape));
  }

  std::shared_ptr<const Record> record_; ///< Holds the memory. Null after a move.
  std::size_t place_;                    ///< Its place in a block.
};

/// The size of one kind of field. Arrays over the same layout have the same size.
///
/// `MemoryRegistry::create_layout` creates one. A layout is a handle: copies are cheap and
/// refer to the same size, so solvers keep a copy. Two layouts are equal if one is a copy of
/// the other, not if they happen to have the same size.
///
/// @tparam B Type of the backend.
/// @tparam C Type of the communication.
template <Backend B = backend::Serial, Communication C = comm::Single>
class Layout {
public:
  /// How much of the field this rank holds.
  ///
  /// @return The current shape.
  [[nodiscard]] const Shape& shape() const { return state().shape; }

  /// The settings it was created with, such as for another layout whose ranks share memory in the
  /// same way.
  ///
  /// @return The settings. They never change.
  [[nodiscard]] const LayoutOptions& options() const { return state().options; }

  /// Where loops over the arrays run.
  ///
  /// @return The context of the registry.
  [[nodiscard]] const Context<B, C>& context() const { return state().registry->context(); }

  /// Creates an array and registers it.
  ///
  /// It gets its memory from `MemoryRegistry::allocate`, or at once if that was called before.
  /// All ranks create the same arrays in the same order. If they share memory, arrays also end in
  /// the same order on all ranks, which wait for each other.
  ///
  /// @tparam T Type of the numbers.
  /// @param lifetime Whether its contents survive a change of the layout's size.
  /// @return The array.
  /// @throws FatalError if it is allocated at once and there is not enough memory.
  template <RealNumber T>
  [[nodiscard]] Array<T, B, C> create_array(Lifetime lifetime) const {
    auto record = std::make_shared<const detail::TypedArrayRecord<T, B, C>>(state_, lifetime);
    state().registry->after_creation();
    return Array<T, B, C>(std::move(record));
  }

  /// Creates several scratch arrays that lie behind each other in one piece of memory.
  ///
  /// The registry allocates them together and counts them as one array. From each to the next, it
  /// is the same number of values, which is at least their size and can change when the layout
  /// changes its size.
  ///
  /// All ranks create the same blocks in the same order.
  ///
  /// @tparam T Type of the numbers.
  /// @param count How many arrays there are.
  /// @return The arrays. The memory exists as long as one of them does.
  /// @throws FatalError if they are allocated at once and there is not enough memory.
  /// @pre `count` is at least 1.
  template <RealNumber T> [[nodiscard]] std::vector<Array<T, B, C>> create_block(int count) const {
    assert(count >= 1);
    const auto size = static_cast<std::size_t>(count);
    const auto record = std::make_shared<const detail::TypedArrayRecord<T, B, C>>(
        state_, Lifetime::scratch, size);
    state().registry->after_creation();
    std::vector<Array<T, B, C>> arrays;
    arrays.reserve(size);
    for (std::size_t k = 0; k < size; ++k) arrays.push_back(Array<T, B, C>(record, k));
    return arrays;
  }

  /// Whether both are the same layout.
  ///
  /// @param a A layout.
  /// @param b Another one.
  /// @return True if one is a copy of the other.
  [[nodiscard]] friend bool operator==(const Layout& a, const Layout& b) noexcept {
    return a.state_ == b.state_;
  }

private:
  friend class MemoryRegistry<B, C>;
  friend detail::NodeAccess;

  /// Creates a layout of its own.
  ///
  /// @param state What its copies share.
  explicit Layout(std::shared_ptr<detail::LayoutState<B, C>> state) noexcept
      : state_(std::move(state)) {}

  /// What all copies share.
  ///
  /// @return The shape and the registry.
  /// @pre The layout was not moved from.
  [[nodiscard]] const detail::LayoutState<B, C>& state() const {
    assert(state_ != nullptr && "a layout was used after it was moved from");
    return *state_;
  }

  std::shared_ptr<detail::LayoutState<B, C>> state_; ///< Shared by all copies. Null after a move.
};

/// Knows every array that is as large as a field, and allocates them all at one place.
///
/// Arrays are created first, and get their memory together in `allocate()`. A run that needs
/// too much memory therefore ends there, and not hours later, with an error that says so.
///
/// It has to live longer than the layouts and arrays that come from it, which is the case if
/// it is created before them.
///
/// @tparam B Type of the backend, which provides the memory.
/// @tparam C Type of the communication.
template <Backend B = backend::Serial, Communication C = comm::Single>
class MemoryRegistry {
public:
  /// Creates a registry without any arrays.
  ///
  /// @param context Where the memory is and loops run. It has to live longer than the registry.
  explicit MemoryRegistry(const Context<B, C>& context) noexcept : context_(&context) {}

  /// Not possible, as the context would end at once.
  explicit MemoryRegistry(const Context<B, C>&&) = delete;

  MemoryRegistry(const MemoryRegistry&) = delete;
  MemoryRegistry& operator=(const MemoryRegistry&) = delete;

  /// Checks in builds with assertions that no array is left.
  ~MemoryRegistry() {
    assert(records_.empty() && "a MemoryRegistry ended before an array that it had allocated");
  }

  /// Where the memory is and loops run.
  ///
  /// @return The context, as given to the constructor.
  [[nodiscard]] const Context<B, C>& context() const noexcept { return *context_; }

  /// Creates a layout, over which arrays can then be created. All ranks call this together.
  ///
  /// @param shape How much of the field this rank holds.
  /// @param options Settings, such as the room to grow.
  /// @return The layout.
  /// @pre No number in `shape` is negative, there is at least one component, and
  ///   `options.headroom` is finite and not negative.
  /// @throws FatalError if a `LocalIndex` cannot count the values of an array of this size, or
  ///   those of all ranks that share it.
  [[nodiscard]] Layout<B, C> create_layout(const Shape& shape,
                                           const LayoutOptions& options = {}) {
    assert(shape.owned >= 0 && shape.ghost >= 0 && shape.components >= 1);
    assert(options.headroom >= 0 && std::isfinite(options.headroom));
    const bool uses_counters = options.synchronization == Synchronization::counters;
    std::shared_ptr<const detail::NodeRanks> node;
    if (options.sharing != Sharing::messages) {
      check_in_step();
      node = node_ranks(options.sharing_ranks);
      if (node != nullptr && uses_counters) node->prepare_counters();
    }
    std::string problem;
    const LocalIndex capacity = count_with_others(node != nullptr, problem, [&] {
      return choose_capacity(shape, options.headroom, node != nullptr);
    });
    auto parts = detail::divide_among_ranks(std::move(node), capacity, problem);
    if (parts.node != nullptr) fail_together(problem);
    const bool in_place = parts.node != nullptr && options.sharing == Sharing::in_place;
    return Layout<B, C>(std::make_shared<LayoutState>(this, shape, options, capacity,
                                                      std::move(parts), in_place, uses_counters));
  }

  /// Lets an object create its arrays, which the report then lists under its name.
  ///
  /// Call it once the object is configured, as the settings decide how many arrays it needs.
  /// An object can connect others that it contains; they are listed on their own.
  ///
  /// @param client The object.
  /// @param name Its name in the report. Leave it out to use the name of its type.
  /// @pre The object was not connected before. Connect each object once.
  template <MemoryClient<MemoryRegistry> Client>
  void connect(Client& client, std::string name = std::string(detail::type_name<Client>())) {
    const std::size_t index = clients_.size();
    clients_.push_back({.name = std::move(name)});
    {
      const ClientScope scope(*this, index);
      client.create_storage(*this);
    }
    clients_[index].object = &client;
    clients_[index].type = detail::type_name<Client>();
    if constexpr (requires { client.after_resize(); }) {
      clients_[index].after_resize = [&client] { client.after_resize(); };
    }
  }

  /// Stops calling `after_resize()` of an object, which can then be moved or end.
  ///
  /// Its arrays stay registered as long as they exist, and are still listed under its name. Once
  /// there are none, the report leaves it out. Objects that the client connected itself have to be
  /// disconnected on their own. Does nothing if the object is not connected.
  ///
  /// @param client The object.
  template <MemoryClient<MemoryRegistry> Client>
  void disconnect(const Client& client) noexcept {
    for (ConnectedClient& connected : clients_) {
      // An object and its first member have the same address, but not the same type.
      if (connected.object == &client && connected.type == detail::type_name<Client>()) {
        connected.object = nullptr;
        connected.after_resize = nullptr;
        connected.is_connected = false;
      }
    }
  }

  /// Allocates all arrays created so far with their room to grow, and sets them to 0.
  ///
  /// It also allocates one spare array for each layout and number type with persistent arrays,
  /// into which these are converted when the size of the layout changes.
  ///
  /// From then on, a new array gets its memory at once.
  ///
  /// Each rank writes the first values to its own part, which places it near the core that the
  /// rank runs on. All ranks call this together.
  ///
  /// If ranks share memory, what all ranks of a computer need is compared with what it has, and
  /// also with the free space in shared memory, which is `/dev/shm` on Linux. If it is too little
  /// on one computer, all ranks of the run get an error. Otherwise each rank only counts what it
  /// needs itself.
  ///
  /// @return What the memory is used for, to be written to a log.
  /// @throws FatalError if there is not enough memory. If the backend can tell how much memory is
  ///   available, this is noticed before anything is allocated.
  MemoryReport allocate() {
    assert(!is_transferring_ && "memory was allocated during a transfer");
    require_available_memory();
    allocate_missing();
    is_allocated_ = true;
    return report();
  }

  /// Changes the size of a layout, and converts its persistent arrays.
  ///
  /// ```cpp
  /// registry.resize(layout, {.owned = cells + 1},
  ///                 []<class T>(std::span<const T> from, std::span<T> to) {
  ///                   std::ranges::copy(from, to.begin()); // the new cell is the last, and 0
  ///                 });
  /// ```
  ///
  /// The same transfer is applied to each persistent array over the layout, whoever created it,
  /// one after the other. The contents of scratch arrays over the layout are undefined afterwards.
  /// Builds with assertions set them to NaN, which shows a program that still uses them.
  /// All arrays, layouts and vectors stay the same objects, but their memory may be another, so
  /// get the values anew.
  ///
  /// As long as the values fit into the room to grow, nothing is allocated, also if the size
  /// shrinks and grows again. Otherwise all arrays over the layout are replaced, with new room to
  /// grow. That never needs more memory at once than the new arrays and spares do together.
  /// Memory is not given back when the size shrinks.
  ///
  /// Before `allocate()`, only the size changes, as there are no values to convert.
  ///
  /// At the end, `after_resize()` of each client that has it is called, in the order in which they
  /// were connected, whatever layouts they use. A client may resize a layout of its own there,
  /// such as that of a coarser level. This does not call the functions again. It may also create
  /// arrays and connect other clients, which are not told, as they have the new size already.
  ///
  /// `after_resize()` is also called before `allocate()`, when arrays have no memory yet. If one
  /// throws, the clients after it are not told.
  ///
  /// All ranks call this together, each with its own size. If ranks share memory and one of them
  /// has too little room, all that share it get new memory, each at least as much as before. Other
  /// ranks keep theirs.
  ///
  /// The transfer runs on all ranks for the same arrays in the same order, even if only some of
  /// them get new memory. So it may send values to other ranks, or add up numbers over them, with
  /// the communication of the context. What others send is all it can use of their values. It does
  /// not read them in shared memory, as each rank converts an array at another time.
  ///
  /// @param layout The layout. All its copies get the new size.
  /// @param shape The new size. The transfer is applied even if it is the old one, as the entries
  ///   may have a new order.
  /// @param transfer Called with the old and the new values of the entries that this rank owns.
  ///   The new ones are 0 before. There are no ghost values, as the old ones may be outdated; the
  ///   new ones are 0 until they are exchanged. It may start loops on the backend without
  ///   waiting for them.
  /// @throws FatalError if ghost values of an array over the layout are being exchanged, if there
  ///   is not enough memory, or if a `LocalIndex` cannot count the values of an array of this
  ///   size. If this is known in advance, nothing has changed. Otherwise, and after any exception
  ///   from `transfer`, the program has to end: some arrays may be converted and others not, and
  ///   scratch arrays may have no memory.
  /// @pre No number in `shape` is negative, and there is at least one component. The layout comes
  ///   from this registry. `transfer` uses no array over this layout, only its arguments. Work
  ///   space and data computed from the old values belong in memory of its own, or in arrays over
  ///   another layout. It does not create, move into, or destroy arrays, and calls neither
  ///   `allocate` nor `resize`.
  template <Transfer F>
  void resize(const Layout<B, C>& layout, const Shape& shape, const F& transfer) {
    assert(shape.owned >= 0 && shape.ghost >= 0 && shape.components >= 1);
    assert(layout.state().registry == this && "a layout was resized with another registry");
    assert(!is_transferring_ && "a layout was resized during a transfer");
    LayoutState& state = *layout.state_;
    if (state.parts.node != nullptr) check_in_step();
    for (const Record* record : records_) {
      if (is_over(state, *record) && record->is_exchanging()) {
        fatal("a layout was resized during an exchange of ghost values");
      }
    }
    // The old memory of one array can become the new one of another.
    for (const Record* record : records_) {
      if (is_over(state, *record)) record->wait_for_readers();
    }
    const bool is_shared = state.parts.node != nullptr;
    std::string problem;
    const LocalIndex count =
        count_with_others(is_shared, problem, [&] { return detail::count_values(shape); });
    const bool fits = fits_on_all(state.parts, problem.empty() && count <= state.capacity);
    const bool has_values = std::ranges::any_of(records_, [&](const Record* record) {
      return is_over(state, *record) && record->is_allocated();
    });
    if (!has_values || !fits) {
      LocalIndex capacity = count_with_others(is_shared, problem, [&] {
        return choose_capacity(shape, state.options.headroom, is_shared);
      });
      // This rank may only take part because another one has to, and never gives memory back.
      if (is_shared) capacity = std::max(capacity, state.capacity);
      auto parts = detail::divide_among_ranks(state.parts.node, capacity, problem);
      if (has_values) {
        replace_arrays(state, shape, capacity, parts, problem, transfer);
      } else if (is_shared) {
        fail_together(problem);
      }
      state.capacity = capacity;
      state.parts = std::move(parts);
    } else {
      if (is_allocated_) require_available_memory(); // for what a failed resize has released
      for_each_persistent(state, [&](auto& record) {
        record.convert_into_spare(context_->backend(), shape, transfer);
      });
    }
    state.shape = shape;
    ++state.resizes;
    if (is_allocated_) allocate_missing();
#ifndef NDEBUG
    for (Record* record : records_) {
      const bool is_scratch = record->lifetime() == Lifetime::scratch;
      if (is_scratch && is_over(state, *record) && record->is_allocated()) {
        record->invalidate(context_->backend());
      }
    }
#endif
    notify_clients();
  }

  /// What the arrays that exist now need, whether they are allocated or not.
  ///
  /// @return The memory on this rank for each client, and for the spare arrays.
  /// @throws FatalError if the size of one array in bytes is too large for a `std::size_t`.
  // TODO: add the totals of all ranks, once the communication has sums.
  [[nodiscard]] MemoryReport report() const {
    MemoryReport report;
    for (const ConnectedClient& client : clients_) {
      report.clients.push_back({.client = client.name});
    }
    for (const Record* record : records_) {
      ClientMemory& client = report.clients[record->client()];
      ++client.arrays;
      (record->lifetime() == Lifetime::persistent ? client.persistent : client.scratch) +=
          record->bytes();
    }
    for (const LayoutState* layout : layouts()) report.spare += layout->spare_bytes();
    for (std::size_t i = clients_.size(); i-- > 0;) {
      if (clients_[i].is_connected || report.clients[i].arrays > 0) continue;
      report.clients.erase(report.clients.begin() + static_cast<std::ptrdiff_t>(i));
    }
    return report;
  }

private:
  /// What it knows about an array.
  using Record = detail::ArrayRecord<B, C>;

  /// What it knows about a layout.
  using LayoutState = detail::LayoutState<B, C>;

  friend Record;
  template <RealNumber, Backend, Communication>
  friend class detail::TypedArrayRecord;
  friend class Layout<B, C>;

  /// An object that was connected.
  struct ConnectedClient {
    std::string name;                     ///< Its name in the report.
    const void* object = nullptr;         ///< Its address, to find it again.
    std::string_view type{};              ///< The name of its type.
    std::function<void()> after_resize{}; ///< Calls its `after_resize()`. Empty if it has none.
    bool is_connected = true;             ///< Whether the report lists it without arrays, too.
  };

  /// Makes new arrays belong to a client, and at its end to the one before.
  class ClientScope {
  public:
    /// Starts to count for a client.
    ///
    /// @param registry Where the arrays are created.
    /// @param client The place of the client in `clients_`.
    ClientScope(MemoryRegistry& registry, std::size_t client) noexcept
        : registry_(registry), previous_(std::exchange(registry.current_client_, client)) {}
    ClientScope(const ClientScope&) = delete;
    ClientScope& operator=(const ClientScope&) = delete;

    /// Goes back to the client before.
    ~ClientScope() { registry_.current_client_ = previous_; }

  private:
    MemoryRegistry& registry_; ///< Where the arrays are created.
    std::size_t previous_;     ///< The client before.
  };

  /// Sets a mark, and removes it at its end, also if that is an exception.
  class MarkScope {
  public:
    /// Sets the mark.
    ///
    /// @param mark The mark.
    explicit MarkScope(bool& mark) noexcept : mark_(mark) { mark_ = true; }
    MarkScope(const MarkScope&) = delete;
    MarkScope& operator=(const MarkScope&) = delete;

    /// Removes the mark.
    ~MarkScope() { mark_ = false; }

  private:
    bool& mark_; ///< The mark.
  };

  /// Registers an array.
  ///
  /// @param record The array.
  /// @return The place in `clients_` of the client that it belongs to.
  std::size_t add(Record& record) {
    assert(!is_transferring_ && "an array was created during a transfer");
    records_.push_back(&record);
    return current_client_;
  }

  /// Checks in builds with assertions that all ranks destroy the same array next. They free shared
  /// memory together, and would otherwise wait for each other forever.
  ///
  /// @param record The array.
  void check_end_in_step([[maybe_unused]] const Record& record) const {
#ifndef NDEBUG
    const auto found = std::ranges::find(records_, &record);
    const auto place = std::ranges::distance(records_.begin(), found);
    detail::check_in_step(context_->communication(), detail::Step::array_end,
                          std::source_location::current(), static_cast<std::int32_t>(place));
#endif
  }

  /// Forgets an array, and keeps the order of the others.
  ///
  /// @param record The array.
  void remove(const Record& record) noexcept {
    assert(!is_transferring_ && "an array was destroyed during a transfer");
    std::erase(records_, &record);
  }

  /// Whether an array belongs to a layout.
  ///
  /// @param layout The layout.
  /// @param record The array.
  /// @return True if the layout determines its size.
  [[nodiscard]] static bool is_over(const LayoutState& layout, const Record& record) noexcept {
    return &record.layout() == &layout;
  }

  /// Calls a function for each persistent array over a layout that has memory.
  ///
  /// @param layout The layout.
  /// @param convert Called with the record of each array, whose type tells that of the numbers.
  template <class Convert>
  void for_each_persistent(LayoutState& layout, const Convert& convert) {
    const MarkScope scope(is_transferring_);
    const MarkScope layout_scope(layout.is_transferring);
    for (Record* record : records_) {
      if (!is_over(layout, *record) || record->lifetime() != Lifetime::persistent) continue;
      if (!record->is_allocated()) continue;
      if (auto* floats = dynamic_cast<detail::TypedArrayRecord<float, B, C>*>(record)) {
        convert(*floats);
      } else {
        convert(static_cast<detail::TypedArrayRecord<double, B, C>&>(*record));
      }
    }
  }

  /// Moves the persistent arrays over a layout to new memory, one at a time, and takes the memory
  /// of its scratch arrays and spares.
  ///
  /// What carries no values is released first and allocated last. The memory in use then never
  /// exceeds what it is in the end, as the new spares need more than the old array that exists
  /// next to its replacement.
  ///
  /// @param layout The layout, which still has the old size.
  /// @param shape The new size.
  /// @param capacity How many values the new arrays have room for.
  /// @param parts Where the ranks of a node have their values in the new arrays.
  /// @param problem Why there can be no such arrays, or empty.
  /// @param transfer Converts the values.
  /// @throws FatalError if there is not enough memory.
  template <Transfer F>
  void replace_arrays(LayoutState& layout, const Shape& shape, LocalIndex capacity,
                      const detail::NodeParts& parts, const std::string& problem,
                      const F& transfer) {
    require_available_memory(&layout, capacity, problem);
    context_->backend().wait();
    layout.release_spares();
    for (Record* record : records_) {
      if (is_over(layout, *record) && record->lifetime() == Lifetime::scratch) record->release();
    }
    for_each_persistent(layout, [&](auto& record) {
      record.convert_into_new(context_->backend(), shape, capacity, parts, transfer);
    });
  }

  /// Tells the clients that a layout has another size, unless they are being told already.
  void notify_clients() {
    if (is_notifying_) return;
    const MarkScope scope(is_notifying_);
    // By index and with a copy, as a client may connect or disconnect others. New ones have
    // the new size already.
    const std::size_t count = clients_.size();
    for (std::size_t i = 0; i < count; ++i) {
      const std::function<void()> after_resize = clients_[i].after_resize;
      const ClientScope owner(*this, i); // for the arrays that it creates
      if (after_resize) after_resize();
    }
  }

  /// Allocates everything that has no memory yet.
  ///
  /// @throws FatalError if there is not enough memory.
  void allocate_missing() {
    for (Record* record : records_) {
      if (!record->is_allocated()) record->allocate(context_->backend());
    }
    for (LayoutState* layout : layouts()) layout->allocate_missing_spares(context_->backend());
  }

  /// The layouts that have arrays.
  ///
  /// @return Each of them once, in the order in which they got their first array.
  [[nodiscard]] std::vector<LayoutState*> layouts() const {
    std::vector<LayoutState*> layouts;
    for (const Record* record : records_) {
      if (!std::ranges::contains(layouts, &record->layout())) layouts.push_back(&record->layout());
    }
    return layouts;
  }

  /// Gives a new array its memory, unless `allocate()` is still to come.
  void after_creation() {
    if (is_allocated_) allocate();
  }

  /// Ends the run if the arrays without memory need more than there is.
  ///
  /// The operating system promises more memory than it has, and would otherwise end the program
  /// without a message when the arrays are first written.
  ///
  /// @param growing A layout whose arrays are about to be replaced by larger ones, if any. It
  ///   still has the old size. An array that has memory needs only the difference, as its old
  ///   memory is released.
  /// @param new_capacity How many values the new arrays over that layout have room for.
  /// @param problem Another reason to end the run, or empty.
  /// @throws FatalError if they do.
  // TODO: compare the sum over the ranks of a node also if they do not share memory. This needs a
  // message, which such runs do not send here so far.
  void require_available_memory(const LayoutState* growing = nullptr, LocalIndex new_capacity = 0,
                                const std::string& problem = {}) const {
    std::size_t needed = 0;
    std::size_t needed_shared = 0;
    // Both are the bytes of one number, added up over arrays without and with memory.
    const auto add = [&](const LayoutState& layout, std::size_t missing, std::size_t existing) {
      const LocalIndex capacity = &layout == growing ? new_capacity : layout.capacity;
      std::size_t bytes = detail::bytes_of(capacity, missing);
      detail::add_bytes(bytes, detail::bytes_of(capacity - layout.capacity, existing));
      detail::add_bytes(needed, bytes);
      if (layout.parts.node != nullptr && bytes > 0) {
        // Up to one page puts the start in place, and the MPI library keeps some data of its own.
        detail::add_bytes(needed_shared, bytes + (2 * detail::page_size()));
      }
    };
    for (const Record* record : records_) {
      const std::size_t bytes = record->bytes_per_number();
      const bool exists = record->is_allocated();
      add(record->layout(), exists ? 0 : bytes, exists ? bytes : 0);
    }
    for (const LayoutState* layout : layouts()) {
      const std::size_t missing = layout->spare_bytes_per_number(true);
      add(*layout, missing, layout->spare_bytes_per_number(false) - missing);
    }
    const bool any_shared = std::ranges::any_of(
        layouts(), [](const LayoutState* layout) { return layout->parts.node != nullptr; });
    if (any_shared) {
      check_in_step();
      const std::shared_ptr<const detail::NodeRanks> node = node_ranks(SharingRanks::node);
      // Before any comparison, as these can have another result on each rank.
      const std::size_t needed_on_node = sum_over_node(*node, needed);
      const std::size_t shared_on_node = sum_over_node(*node, needed_shared);
      std::string lack = find_lack(needed_on_node, " bytes needed on this node, ");
      if (lack.empty()) lack = find_lack_of_shared(shared_on_node);
      fail_together(problem.empty() ? lack : problem);
    } else if (const std::string lack = find_lack(needed, " bytes needed, "); !lack.empty()) {
      fatal(lack);
    }
  }

  /// Compares with the available memory.
  ///
  /// @param needed How many bytes are needed.
  /// @param words Comes behind this number in the message.
  /// @return A message if there is too little, or else nothing.
  [[nodiscard]] std::string find_lack(std::size_t needed, const char* words) const {
    if (needed == 0) return {}; // as asking for the available memory takes a while
    if constexpr (requires { context_->backend().available_memory(); }) {
      const std::optional<std::size_t> available = context_->backend().available_memory();
      if (available && needed > *available) {
        return "not enough memory: " + std::to_string(needed) + words +
               std::to_string(*available) + " available. " + describe_arrays();
      }
    }
    return {};
  }

  /// Compares with the available shared memory.
  ///
  /// @param needed How many bytes all ranks of the node need.
  /// @return A message if there is too little, or else nothing.
  [[nodiscard]] std::string find_lack_of_shared(std::size_t needed) const {
    if (needed == 0) return {};
    const std::optional<std::size_t> available = detail::available_shared_memory();
    if (!available || needed <= *available) return {};
    return "not enough shared memory: " + std::to_string(needed) +
           " bytes needed on this node, " + std::to_string(*available) +
           " available in /dev/shm. Make it larger, or use Sharing::messages. " +
           describe_arrays();
  }

  /// Describes the arrays for an error.
  ///
  /// @return What they need on this rank.
  [[nodiscard]] std::string describe_arrays() const {
    return (context_->communication().size() > 1 ? "All arrays of this rank: " : "All arrays: ") +
           to_string(report());
  }

  /// The ranks that share memory with this one.
  ///
  /// @param which The whole node, or only a socket.
  /// @return The ranks, or null if the communication does not know shared memory.
  [[nodiscard]] std::shared_ptr<const detail::NodeRanks> node_ranks(SharingRanks which) const {
    if constexpr (requires { context_->communication().node_ranks(which); }) {
      return context_->communication().node_ranks(which);
    } else {
      return nullptr;
    }
  }

  /// Adds up bytes over the ranks of a node, which call it together.
  ///
  /// @param node The ranks.
  /// @param bytes Those of this rank.
  /// @return The sum, or the largest number if that is larger.
  [[nodiscard]] static std::size_t sum_over_node(const detail::NodeRanks& node,
                                                 std::size_t bytes) {
    std::size_t sum = 0;
    for (const std::size_t part : node.gather(bytes)) {
      if (__builtin_add_overflow(sum, part, &sum)) return std::numeric_limits<std::size_t>::max();
    }
    return sum;
  }

  /// Checks in builds with assertions that all ranks work on shared memory next. Comes before the
  /// first message about it.
  void check_in_step() const {
    detail::check_in_step(context_->communication(), detail::Step::memory);
  }

  /// Counts the values of an array. If ranks share memory, an error becomes a problem that
  /// `fail_together` reports, as the others would wait for this rank.
  ///
  /// @param is_shared Whether ranks share the memory.
  /// @param problem Is set to the message of the error.
  /// @param count Returns the number, or throws a FatalError.
  /// @return The number, or 0 if there is a problem.
  template <class F>
  [[nodiscard]] static LocalIndex count_with_others(bool is_shared, std::string& problem,
                                                    const F& count) {
    if (!is_shared) return count();
    try {
      return count();
    } catch (const FatalError& error) {
      problem = error.message();
      return 0;
    }
  }

  /// Ends the run on all ranks if there is a problem on one of them. All call it together.
  ///
  /// Otherwise a rank without a problem would go on, and wait forever for the others to allocate
  /// their part.
  ///
  /// @param problem What is wrong on this rank, or empty.
  /// @throws FatalError if there is a problem on any rank.
  void fail_together(const std::string& problem) const {
    std::array<std::int32_t, 1> any_problem{problem.empty() ? 0 : 1};
    context_->communication().max(any_problem);
    if (!problem.empty()) fatal(problem);
    if (any_problem[0] != 0) fatal("there is no memory for the arrays of another rank");
  }

  /// Whether the values of all ranks that share a layout fit into the memory they have. If those of
  /// one do not, all have to take part in the allocation of new memory.
  ///
  /// @param parts The ranks, if they share it.
  /// @param fits Whether those of this rank do.
  /// @return The same on all ranks that share memory.
  [[nodiscard]] static bool fits_on_all(const detail::NodeParts& parts, bool fits) {
    if (parts.node == nullptr) return fits;
    return std::ranges::all_of(parts.node->gather(fits ? 1 : 0),
                               [](std::uint64_t other) { return other == 1; });
  }

  /// How many values an array gets memory for.
  ///
  /// @param shape The size.
  /// @param headroom Room to grow, as a share of the size.
  /// @param is_shared Whether ranks share the memory.
  /// @return The number of values.
  [[nodiscard]] static LocalIndex choose_capacity(const Shape& shape, double headroom,
                                                  bool is_shared) {
    return detail::choose_capacity(shape, headroom, is_shared ? detail::values_per_page() : 1);
  }

  const Context<B, C>* context_; ///< Provides the memory.
  std::vector<Record*> records_; ///< All arrays, in the order of creation.
  /// In the order of connecting. The first stands for arrays that no client created.
  std::vector<ConnectedClient> clients_{{.name = "(no client)", .is_connected = false}};
  std::size_t current_client_ = 0; ///< Owner of new arrays, as in `clients_`.
  bool is_allocated_ = false;      ///< Whether `allocate()` was called.
  bool is_transferring_ = false;   ///< Whether a transfer may be running.
  bool is_notifying_ = false;      ///< Whether clients are being told about a change of size.
};

} // namespace ansatz::core
