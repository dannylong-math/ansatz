/// @file
/// Where loops run and where their memory is: the backends.
///
/// A backend is a type with five primitives: `allocate`, `copy`, `for_each`, `reduce` and `wait`.
/// Everything else, such as finding the index at which a loop failed, is written once on top of
/// them. Code outside of this layer uses `ansatz::core::for_each` and the like, which take a
/// `Context`.
#pragma once

#include <ansatz/core/available_memory.hpp>
#include <ansatz/core/enzyme.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace ansatz::core {

/// A type that can run loops and provide the memory they work on.
///
/// All primitives can be called on a `const` backend:
///
/// - `allocate<T>(count)` returns an object that owns uninitialized memory for `count` numbers.
///   Its `get()` is a pointer to the first, at a multiple of 64 bytes. It throws `FatalError` if
///   there is not enough memory.
/// - `copy(from, count, to)` copies numbers between two arrays that do not overlap.
/// - `for_each(range, body)` calls `body(i)` once for each index, in any order.
/// - `reduce(range, identity, combine, transform)` calls `transform(i)` once for each index, in
///   any order, and returns all results combined into one. The arguments are those of
///   `std::transform_reduce`. Like `body`, `transform` may write to memory.
/// - `wait()` returns once everything started before is done.
///
/// `copy` and `for_each` may return before they are done. Whatever the backend, operations take
/// effect in the order in which they were started, so a loop sees what an earlier copy wrote.
/// `reduce` returns a value, so it waits for itself and for everything started before it. Until
/// then, or until `wait()`, the caller keeps the arrays in use valid, and does not touch them
/// outside of the backend.
///
/// A backend may also have `available_memory()`, which returns how many bytes can still be
/// allocated as a `std::optional<std::size_t>`, empty if that is not known.
///
/// Functions given to a backend are called as `const`, and must not throw. A backend that
/// returns early keeps its own copy of them.
///
/// Derivatives are taken inside of these functions. Our backends stop the compiler if a program
/// differentiates a function that calls `for_each`, `reduce` or `copy`.
template <class B>
concept Backend =
    std::move_constructible<B> &&
    requires(const B& backend, const double* from, double* to, std::size_t count, IndexRange range,
             void (*body)(LocalIndex), double (*transform)(LocalIndex)) {
      { backend.template allocate<double>(count).get() } -> std::convertible_to<double*>;
      backend.copy(from, count, to);
      backend.for_each(range, body);
      { backend.reduce(range, 0.0, std::plus<>(), transform) } -> std::same_as<double>;
      backend.wait();
    };

/// The backends. Each satisfies the concept `ansatz::core::Backend`.
namespace backend {

/// Runs loops one index after the other, on the calling thread.
///
/// This is the default, and needs nothing but the standard library. To use many cores, start one
/// rank per core.
class Serial {
public:
  /// Every array starts at a multiple of this many bytes, or of the alignment of its numbers if
  /// that is larger. It is the size of a cache line and of the widest SIMD register.
  static constexpr std::size_t alignment = 64;

  /// Releases what `allocate` returned.
  ///
  /// @tparam T Type of the numbers.
  template <class T>
  struct Free {
    /// Releases an array.
    ///
    /// @param numbers The array, from `allocate`.
    void operator()(T* numbers) const noexcept {
      ::operator delete(numbers, alignment_of<T>());
    }
  };

  /// Obtains memory without writing to it.
  ///
  /// The operating system places a page near the core that first writes to it, so the first to
  /// write should be the rank that uses the memory.
  ///
  /// @tparam T Type of the numbers.
  /// @param count How many numbers there is room for.
  /// @return The owner of the memory, whose contents are undefined.
  /// @throws FatalError if there is not enough memory.
  template <class T>
    requires std::is_trivially_copyable_v<T>
  [[nodiscard]] std::unique_ptr<T[], Free<T>> allocate(std::size_t count) const {
    void* memory = nullptr;
    if (count <= std::numeric_limits<std::ptrdiff_t>::max() / sizeof(T)) {
      memory = ::operator new(count * sizeof(T), alignment_of<T>(), std::nothrow);
    }
    if (memory == nullptr) {
      fatal("not enough memory for " + std::to_string(count) + " numbers of " +
            std::to_string(sizeof(T)) + " bytes");
    }
    return std::unique_ptr<T[], Free<T>>(static_cast<T*>(memory));
  }

  /// How much memory this process can still get without swapping.
  ///
  /// That is what the computer has left, or less if a batch system or a container limits the run.
  /// Other processes under the same limits can take some of it at any time.
  ///
  /// @return The number of bytes, or nothing if the operating system is not Linux.
  [[nodiscard]] static std::optional<std::size_t> available_memory() {
    const std::optional<std::size_t> kibibytes =
        detail::read_entry("/proc/meminfo", "MemAvailable:");
    if (!kibibytes) return std::nullopt;
    const std::size_t available = *kibibytes * 1024;
    const auto limit = detail::available_in_control_groups("/proc/self/cgroup", "/sys/fs/cgroup");
    return std::min(available, limit.value_or(available));
  }

  /// Copies numbers from one array to another.
  ///
  /// @param from The first number to copy.
  /// @param count How many numbers to copy.
  /// @param to Where the first one goes.
  /// @pre The two arrays do not overlap.
  template <class T>
    requires std::is_trivially_copyable_v<T>
  void copy(const T* from, std::size_t count, T* to) const noexcept {
    core::detail::refuse_derivatives();
    std::copy_n(from, count, to);
  }

  /// Calls a function for each index, in increasing order.
  ///
  /// @param range The indices.
  /// @param body Called with each index.
  template <std::invocable<LocalIndex> Body>
  void for_each(IndexRange range, const Body& body) const {
    core::detail::refuse_derivatives();
    for (LocalIndex i = range.begin; i < range.end; ++i) body(i);
  }

  /// Computes a value for each index, and combines them in increasing order of the index.
  ///
  /// @param range The indices.
  /// @param identity The result for an empty range. Combining it with a value gives that value.
  /// @param combine Makes one value out of two, in a way that does not depend on their order.
  /// @param transform Called with each index. Returns the value for it.
  /// @return All values combined.
  template <class T, std::invocable<T, T> Combine, std::invocable<LocalIndex> Transform>
  [[nodiscard]] T reduce(IndexRange range, T identity, const Combine& combine,
                         const Transform& transform) const {
    core::detail::refuse_derivatives();
    T result = std::move(identity);
    for (LocalIndex i = range.begin; i < range.end; ++i) {
      result = combine(std::move(result), transform(i));
    }
    return result;
  }

  /// Does nothing, as everything is done when the other functions return.
  void wait() const noexcept {}

private:
  /// The alignment of an array of `T`.
  ///
  /// @return The alignment, in the type that `operator new` takes.
  template <class T>
  static constexpr std::align_val_t alignment_of() noexcept {
    return std::align_val_t(std::max(alignment, alignof(T)));
  }
};

} // namespace backend
} // namespace ansatz::core
