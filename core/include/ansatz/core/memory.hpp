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
#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory_report.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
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

/// Settings of a layout.
struct LayoutOptions {
  /// Room to grow for each array, as a share of its size. As long as it is not used up, a
  /// change of the size allocates nothing.
  double headroom = 0.2;
};

template <Backend B, Communication C>
class MemoryRegistry;

/// An object that needs arrays, such as a solver.
///
/// It gets its layout in its constructor, and creates its arrays in `create_storage(registry)`,
/// which `MemoryRegistry::connect` calls once it is configured.
///
/// @tparam Client Type of the object.
/// @tparam Registry Type of the `MemoryRegistry`.
template <class Client, class Registry>
concept MemoryClient = requires(Client& client, Registry& registry) {
  { client.create_storage(registry) } -> std::same_as<void>;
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

// TODO: once ranks on a node share memory, an index can reach the values of all of them, so
// the sum over the node has to fit.
inline LocalIndex count_values(const Shape& shape) {
  LocalIndex entries = 0;
  LocalIndex values = 0;
  if (__builtin_add_overflow(shape.owned, shape.ghost, &entries) ||
      __builtin_mul_overflow(entries, shape.components, &values)) {
    fatal("a vector with " + std::to_string(shape.owned) + " owned and " +
          std::to_string(shape.ghost) + " ghost entries of " + std::to_string(shape.components) +
          " components does not fit a local index of " + std::to_string(ANSATZ_LOCAL_INDEX_BITS) +
          " bits, see the setting ANSATZ_LOCAL_INDEX_BITS");
  }
  return values;
}

// How many values an array gets memory for, so that it can grow without new memory. The room to
// grow ends where the local index does.
inline LocalIndex choose_capacity(const Shape& shape, double headroom) {
  constexpr LocalIndex max = std::numeric_limits<LocalIndex>::max();
  const LocalIndex count = count_values(shape);
  const double extra = std::ceil(static_cast<double>(count) * headroom);
  if (extra >= static_cast<double>(max - count)) return max;
  return count + static_cast<LocalIndex>(extra);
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

// The only place that obtains and holds the memory of an array.
template <RealNumber T, Backend B>
class ArrayMemory {
public:
  [[nodiscard]] bool is_allocated() const noexcept { return numbers_.has_value(); }

  // Null as long as there is no memory.
  [[nodiscard]] T* data() const { return numbers_ ? numbers_->get() : nullptr; }

  // Writes to all of it, as the operating system places a page near the core that first does.
  void allocate(const B& backend, LocalIndex count) {
    numbers_.emplace(backend.template allocate<T>(static_cast<std::size_t>(count)));
    backend.for_each({.begin = 0, .end = count},
                     [values = data()] ANSATZ_FUNCTION(LocalIndex i) { values[i] = T(0); });
    backend.wait();
  }

  void release() noexcept { numbers_.reset(); }

private:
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

// What all copies of a layout share.
template <Backend B, Communication C>
struct LayoutState {
  MemoryRegistry<B, C>* registry;
  Shape shape;
  double headroom;
  LocalIndex capacity = choose_capacity(shape, headroom); // in values, for each of its arrays
  std::tuple<SpareArray<float, B>, SpareArray<double, B>> spares{};

  template <class T>
  [[nodiscard]] SpareArray<T, B>& spare() noexcept {
    return std::get<SpareArray<T, B>>(spares);
  }

  // Of all spares that its arrays need, or only of those that have no memory yet.
  [[nodiscard]] std::size_t spare_bytes(bool only_missing) const {
    std::size_t sum = 0;
    const auto add = [&]<class T>(const SpareArray<T, B>& spare) {
      const bool counts = only_missing ? spare.is_missing() : spare.users > 0;
      if (counts) add_bytes(sum, bytes_of(capacity, sizeof(T)));
    };
    std::apply([&](const auto&... spare) { (add(spare), ...); }, spares);
    return sum;
  }

  void allocate_missing_spares(const B& backend) {
    const auto allocate = [&](auto& spare) {
      if (spare.is_missing()) spare.memory.allocate(backend, capacity);
    };
    std::apply([&](auto&... spare) { (allocate(spare), ...); }, spares);
  }
};

// What the registry knows about an array, whatever its number type. It is registered as long
// as it exists. Its address never changes, so moving an array leaves the registry alone.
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
  [[nodiscard]] virtual std::size_t bytes() const = 0;
  [[nodiscard]] virtual bool is_allocated() const noexcept = 0;
  virtual void allocate(const B& backend) = 0;

private:
  std::shared_ptr<LayoutState<B, C>> layout_;
  std::size_t client_; // its place in MemoryRegistry::clients_
  Lifetime lifetime_;
};

template <RealNumber T, Backend B, Communication C>
class TypedArrayRecord final : public ArrayRecord<B, C> {
public:
  TypedArrayRecord(std::shared_ptr<LayoutState<B, C>> layout, Lifetime lifetime)
      : ArrayRecord<B, C>(std::move(layout), lifetime) {
    if (lifetime == Lifetime::persistent) ++spare().users;
  }
  TypedArrayRecord(const TypedArrayRecord&) = delete;
  TypedArrayRecord& operator=(const TypedArrayRecord&) = delete;
  ~TypedArrayRecord() override {
    if (this->lifetime() == Lifetime::persistent && --spare().users == 0) spare().memory.release();
  }

  [[nodiscard]] std::size_t bytes() const override {
    return bytes_of(this->layout().capacity, sizeof(T));
  }
  [[nodiscard]] bool is_allocated() const noexcept override { return memory_.is_allocated(); }
  void allocate(const B& backend) override {
    memory_.allocate(backend, this->layout().capacity);
  }

  // Null as long as there is no memory.
  [[nodiscard]] T* data() const {
    assert(is_allocated() && "an array was used before MemoryRegistry::allocate()");
    return memory_.data();
  }

private:
  [[nodiscard]] SpareArray<T, B>& spare() const noexcept {
    return this->layout().template spare<T>();
  }

  ArrayMemory<T, B> memory_;
};

} // namespace detail

/// The numbers of one field on this rank. Its memory is planned by a `MemoryRegistry`.
///
/// `Layout::create_array` creates one. It cannot be copied. Moving it hands over the memory
/// and the registration, and allocates nothing. Its end removes it from the registry.
///
/// Programs work with the vectors of `ansatz::linalg`, which hold an array and add algebra.
///
/// @tparam T Type of the numbers.
/// @tparam B Type of the backend.
/// @tparam C Type of the communication.
template <RealNumber T, Backend B = backend::Serial, Communication C = comm::Single>
class Array {
public:
  /// All values: first those of the entries this rank owns, then those of the ghost entries.
  ///
  /// Get them anew for each loop instead of keeping them, as a change of the layout's size
  /// replaces the memory.
  ///
  /// @return The values, all 0 after the allocation.
  /// @pre `MemoryRegistry::allocate` was called, and the array was not moved from.
  [[nodiscard]] std::span<T> values() { return {record().data(), size()}; }

  /// All values, to read only.
  ///
  /// @return The values, all 0 after the allocation.
  /// @pre `MemoryRegistry::allocate` was called, and the array was not moved from.
  [[nodiscard]] std::span<const T> values() const { return {record().data(), size()}; }

private:
  template <Backend, Communication>
  friend class Layout;

  /// The type that owns the memory.
  using Record = detail::TypedArrayRecord<T, B, C>;

  /// Registers a new array.
  ///
  /// @param record What the registry knows about it.
  explicit Array(std::unique_ptr<Record> record) noexcept : record_(std::move(record)) {}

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

  std::unique_ptr<Record> record_; ///< Holds the memory. Null after a move.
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

  /// Where loops over the arrays run.
  ///
  /// @return The context of the registry.
  [[nodiscard]] const Context<B, C>& context() const { return state().registry->context(); }

  /// Creates an array and registers it.
  ///
  /// It gets its memory from `MemoryRegistry::allocate`, or at once if that was called before.
  /// All ranks create the same arrays in the same order.
  ///
  /// @tparam T Type of the numbers.
  /// @param lifetime Whether its contents survive a change of the layout's size.
  /// @return The array.
  /// @throws FatalError if it is allocated at once and there is not enough memory.
  template <RealNumber T>
  [[nodiscard]] Array<T, B, C> create_array(Lifetime lifetime) const {
    auto record = std::make_unique<detail::TypedArrayRecord<T, B, C>>(state_, lifetime);
    state().registry->after_creation();
    return Array<T, B, C>(std::move(record));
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
/// too much memory therefore ends there, and not hours later, normally with an error that says
/// so. Limits of a batch system or a container are the exception: they are not known here, and
/// the system ends a run that exceeds them without a message.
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

  /// Creates a layout, over which arrays can then be created.
  ///
  /// @param shape How much of the field this rank holds.
  /// @param options Settings, such as the room to grow.
  /// @return The layout.
  /// @pre No number in `shape` is negative, there is at least one component, and
  ///   `options.headroom` is finite and not negative.
  /// @throws FatalError if a `LocalIndex` cannot count the values of an array of this size.
  [[nodiscard]] Layout<B, C> create_layout(const Shape& shape,
                                           const LayoutOptions& options = {}) {
    assert(shape.owned >= 0 && shape.ghost >= 0 && shape.components >= 1);
    assert(options.headroom >= 0 && std::isfinite(options.headroom));
    return Layout<B, C>(
        std::make_shared<detail::LayoutState<B, C>>(this, shape, options.headroom));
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
    clients_.push_back(std::move(name));
    const ClientScope scope(*this, clients_.size() - 1);
    client.create_storage(*this);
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
  /// If the arrays exceed a memory limit that a batch system or a container sets for the run,
  /// the system ends it here without a message. Only what the computer has is checked.
  ///
  /// @return What the memory is used for, to be written to a log.
  /// @throws FatalError if there is not enough memory. If the backend can tell how much memory is
  ///   available, this is noticed before anything is allocated.
  MemoryReport allocate() {
    require_available_memory();
    for (Record* record : records_) {
      if (!record->is_allocated()) record->allocate(context_->backend());
    }
    for (LayoutState* layout : layouts()) layout->allocate_missing_spares(context_->backend());
    is_allocated_ = true;
    return report();
  }

  /// What the arrays that exist now need, whether they are allocated or not.
  ///
  /// @return The memory on this rank for each client, and for the spare arrays.
  /// @throws FatalError if the size of one array in bytes is too large for a `std::size_t`.
  // TODO: add the totals of all ranks, once the communication has sums.
  [[nodiscard]] MemoryReport report() const {
    MemoryReport report;
    for (const std::string& name : clients_) report.clients.push_back({.client = name});
    for (const Record* record : records_) {
      ClientMemory& client = report.clients[record->client()];
      ++client.arrays;
      (record->lifetime() == Lifetime::persistent ? client.persistent : client.scratch) +=
          record->bytes();
    }
    for (const LayoutState* layout : layouts()) report.spare += layout->spare_bytes(false);
    if (report.clients.front().arrays == 0) report.clients.erase(report.clients.begin());
    return report;
  }

private:
  /// What it knows about an array.
  using Record = detail::ArrayRecord<B, C>;

  /// What it knows about a layout.
  using LayoutState = detail::LayoutState<B, C>;

  friend Record;
  friend class Layout<B, C>;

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

  /// Registers an array.
  ///
  /// @param record The array.
  /// @return The place in `clients_` of the client that it belongs to.
  std::size_t add(Record& record) {
    records_.push_back(&record);
    return current_client_;
  }

  /// Forgets an array, and keeps the order of the others.
  ///
  /// @param record The array.
  void remove(const Record& record) noexcept { std::erase(records_, &record); }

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
  /// @throws FatalError if they do.
  // TODO: compare the sum over the ranks of a node, once the communication can tell it.
  void require_available_memory() const {
    std::size_t needed = 0;
    for (const Record* record : records_) {
      if (!record->is_allocated()) detail::add_bytes(needed, record->bytes());
    }
    for (const LayoutState* layout : layouts()) {
      detail::add_bytes(needed, layout->spare_bytes(true));
    }
    if constexpr (requires { context_->backend().available_memory(); }) {
      const std::optional<std::size_t> available = context_->backend().available_memory();
      if (available && needed > *available) {
        fatal("not enough memory: " + std::to_string(needed) + " bytes needed, " +
              std::to_string(*available) + " available. All arrays: " + to_string(report()));
      }
    }
  }

  const Context<B, C>* context_;                    ///< Provides the memory.
  std::vector<Record*> records_;                    ///< All arrays, in the order of creation.
  std::vector<std::string> clients_{"(no client)"}; ///< Names, in the order of connecting.
  std::size_t current_client_ = 0;                  ///< Owner of new arrays, as in `clients_`.
  bool is_allocated_ = false;                       ///< Whether `allocate()` was called.
};

} // namespace ansatz::core
