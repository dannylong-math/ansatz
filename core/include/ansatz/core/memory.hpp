/// @file
/// Planned memory for everything that is as large as a field: registry, layouts and arrays.
///
/// ```cpp
/// const core::Context context;
/// core::MemoryRegistry registry(context);
/// const core::Layout layout = registry.create_layout({.owned = cells, .components = 5});
/// core::Array density = layout.create_array<double>(core::Lifetime::persistent);
/// registry.allocate(); // now density.values() can be used
/// ```
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>

#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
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

template <Backend B, Communication C>
class MemoryRegistry;

namespace detail {

// What all copies of a layout share.
template <Backend B, Communication C>
struct LayoutState {
  MemoryRegistry<B, C>* registry;
  Shape shape;
};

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

// What the registry knows about an array, whatever its number type. It is registered as long
// as it exists. Its address never changes, so moving an array leaves the registry alone.
template <Backend B, Communication C>
class ArrayRecord {
public:
  ArrayRecord(std::shared_ptr<const LayoutState<B, C>> layout, Lifetime lifetime)
      : layout_(std::move(layout)), lifetime_(lifetime) {
    layout_->registry->add(*this);
  }
  ArrayRecord(const ArrayRecord&) = delete;
  ArrayRecord& operator=(const ArrayRecord&) = delete;
  virtual ~ArrayRecord() { layout_->registry->remove(*this); }

  [[nodiscard]] const Shape& shape() const noexcept { return layout_->shape; }
  [[nodiscard]] Lifetime lifetime() const noexcept { return lifetime_; }
  [[nodiscard]] virtual std::size_t bytes() const = 0;
  [[nodiscard]] virtual bool is_allocated() const noexcept = 0;
  virtual void allocate(const B& backend) = 0;

private:
  std::shared_ptr<const LayoutState<B, C>> layout_;
  Lifetime lifetime_;
};

// The only place that obtains and holds the memory of an array.
template <RealNumber T, Backend B, Communication C>
class TypedArrayRecord final : public ArrayRecord<B, C> {
public:
  using ArrayRecord<B, C>::ArrayRecord;

  [[nodiscard]] std::size_t bytes() const override {
    std::size_t bytes = 0;
    if (__builtin_mul_overflow(count_values(this->shape()), sizeof(T), &bytes)) {
      fatal("not enough memory: an array needs more bytes than a program can address");
    }
    return bytes;
  }
  [[nodiscard]] bool is_allocated() const noexcept override { return memory_.has_value(); }

  // Writes to all of it, as the operating system places a page near the core that first does.
  void allocate(const B& backend) override {
    const LocalIndex count = count_values(this->shape());
    memory_.emplace(backend.template allocate<T>(static_cast<std::size_t>(count)));
    backend.for_each({.begin = 0, .end = count},
                     [values = memory_->get()] ANSATZ_FUNCTION(LocalIndex i) { values[i] = T(0); });
    backend.wait();
  }

  // Null as long as there is no memory.
  [[nodiscard]] T* data() const {
    assert(is_allocated() && "an array was used before MemoryRegistry::allocate()");
    return memory_ ? memory_->get() : nullptr;
  }

private:
  std::optional<decltype(std::declval<const B&>().template allocate<T>(std::size_t{}))> memory_;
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
    return static_cast<std::size_t>(detail::count_values(record().shape()));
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
  /// @throws FatalError if it is allocated at once and there is not enough memory, or if a
  ///   `LocalIndex` cannot count its values.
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
/// too much memory therefore ends there, and not hours later.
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
  /// @return The layout.
  /// @pre No number in `shape` is negative, and there is at least one component.
  [[nodiscard]] Layout<B, C> create_layout(const Shape& shape) {
    assert(shape.owned >= 0 && shape.ghost >= 0 && shape.components >= 1);
    return Layout<B, C>(std::make_shared<detail::LayoutState<B, C>>(this, shape));
  }

  /// Allocates all arrays created so far, and sets them to 0.
  ///
  /// From then on, a new array gets its memory at once.
  ///
  /// Each rank writes the first values to its own part, which places it near the core that the
  /// rank runs on. All ranks call this together.
  ///
  /// @throws FatalError if there is not enough memory, or if a `LocalIndex` cannot count the
  ///   values of one array. The latter is noticed before anything is allocated.
  void allocate() {
    for (const Record* record : records_) detail::count_values(record->shape());
    for (Record* record : records_) {
      if (!record->is_allocated()) record->allocate(context_->backend());
    }
    is_allocated_ = true;
  }

private:
  /// What it knows about an array.
  using Record = detail::ArrayRecord<B, C>;

  friend Record;
  friend class Layout<B, C>;

  /// Registers an array.
  ///
  /// @param record The array.
  void add(Record& record) { records_.push_back(&record); }

  /// Forgets an array, and keeps the order of the others.
  ///
  /// @param record The array.
  void remove(const Record& record) noexcept { std::erase(records_, &record); }

  /// Gives a new array its memory, unless `allocate()` is still to come.
  void after_creation() {
    if (is_allocated_) allocate();
  }

  const Context<B, C>* context_; ///< Provides the memory.
  std::vector<Record*> records_; ///< All arrays, in the order of their creation.
  bool is_allocated_ = false;    ///< Whether `allocate()` was called.
};

} // namespace ansatz::core
