/// @file
/// Loops that run through alpaka. The only header that needs alpaka 3; link to
/// `ansatz::core_alpaka` to use it.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/enzyme.hpp>
#include <ansatz/core/index.hpp>

#include <alpaka/alpaka.hpp>

#include <concepts>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

// Without this, alpaka lets the calling thread run on all cores again in each loop, which undoes
// the binding of an MPI rank to its core.
#if ALPAKA_HAS_HWLOC
#error "alpaka must not use hwloc here: link to ansatz::core_alpaka, or define ALPAKA_DISABLE_HWLOC"
#endif

namespace ansatz::core {

namespace detail {

// A function that alpaka runs. An exception ends the program, as alpaka loses those of a queue
// that does not block.
template <class Function>
struct AlpakaKernel {
  Function function;

  ANSATZ_FUNCTION void operator()(const auto& /*accelerator*/) const noexcept { function(); }
};

} // namespace detail

namespace backend {

/// Runs loops through alpaka, in its serial mode on the CPU.
///
/// ```cpp
/// const core::Context context{core::backend::Alpaka()};
/// ```
///
/// Loops and reductions visit the indices in increasing order on one thread, so all results are
/// bit-identical to those of `Serial`. The memory is that of `Serial` too, and any other memory of
/// the process can be used as well.
///
/// Functions given to it can be of any type that can be copied. An exception that leaves one ends
/// the program.
///
/// Copies of this object share one queue of alpaka.
///
/// @tparam QueueKind When loops and copies return. With `alpaka::queueKind::Blocking`, they are
///   done by then, and everything runs on the calling thread. With
///   `alpaka::queueKind::NonBlocking`, they return early and run one after the other on a second
///   thread, as they would on a GPU. That is for tests, which find missing calls of `wait` this
///   way.
template <alpaka::concepts::QueueKind QueueKind = alpaka::queueKind::Blocking>
class Alpaka {
public:
  /// Obtains memory without writing to it, see `Serial::allocate`.
  ///
  /// @tparam T Type of the numbers.
  /// @param count How many numbers there is room for.
  /// @return The owner of the memory, whose contents are undefined.
  /// @throws FatalError if there is not enough memory.
  template <class T>
    requires std::is_trivially_copyable_v<T>
  [[nodiscard]] auto allocate(std::size_t count) const {
    return Serial().allocate<T>(count);
  }

  /// How much memory this process can still get without swapping, see `Serial::available_memory`.
  ///
  /// @return The number of bytes, or nothing if it is not known.
  // TODO: for a GPU, this is the free memory of the device.
  [[nodiscard]] static std::optional<std::size_t> available_memory() {
    return Serial::available_memory();
  }

  /// Copies numbers from one array to another.
  ///
  /// @param from The first number to copy.
  /// @param count How many numbers to copy.
  /// @param to Where the first one goes.
  /// @pre The two arrays do not overlap.
  template <class T>
    requires std::is_trivially_copyable_v<T>
  void copy(const T* from, std::size_t count, T* to) const {
    core::detail::refuse_derivatives();
    start_copy(from, count, to);
  }

  /// Calls a function for each index, in increasing order.
  ///
  /// @param range The indices.
  /// @param body Called with each index. It is copied.
  template <std::copy_constructible Body>
    requires std::invocable<const Body&, LocalIndex>
  void for_each(IndexRange range, const Body& body) const {
    core::detail::refuse_derivatives();
    launch([range, body] ANSATZ_FUNCTION { Serial().for_each(range, body); });
  }

  /// Computes a value for each index, and combines them in increasing order of the index.
  ///
  /// @param range The indices.
  /// @param identity The result for an empty range. Combining it with a value gives that value.
  /// @param combine Makes one value out of two, in a way that does not depend on their order.
  /// @param transform Called with each index. Returns the value for it.
  /// @return All values combined.
  template <class T, std::copy_constructible Combine, std::copy_constructible Transform>
    requires std::invocable<const Combine&, T, T> && std::invocable<const Transform&, LocalIndex>
  [[nodiscard]] T reduce(IndexRange range, T identity, const Combine& combine,
                         const Transform& transform) const {
    core::detail::refuse_derivatives();
    T result = std::move(identity);
    launch([range, combine, transform, &result] ANSATZ_FUNCTION {
      result = Serial().reduce(range, std::move(result), combine, transform);
    });
    wait();
    return result;
  }

  /// Returns once all loops and copies are done.
  ANSATZ_HIDDEN_FROM_ENZYME [[gnu::noinline]] void wait() const { alpaka::onHost::wait(queue_); }

private:
  /// Starts to copy numbers from one array to another.
  ///
  /// @param from The first number to copy.
  /// @param count How many numbers to copy.
  /// @param to Where the first one goes.
  template <class T>
  ANSATZ_HIDDEN_FROM_ENZYME [[gnu::noinline]] void start_copy(const T* from, std::size_t count,
                                                              T* to) const {
    const alpaka::Vec extent{count};
    alpaka::onHost::memcpy(queue_, alpaka::makeView(alpaka::api::host, to, extent),
                           alpaka::makeView(alpaka::api::host, from, extent));
  }

  /// Runs a function on one thread of alpaka.
  ///
  /// With one thread, the function can hold the whole loop.
  ///
  /// @param function Called once, without arguments. It is copied.
  template <class Function>
  ANSATZ_HIDDEN_FROM_ENZYME [[gnu::noinline]] void launch(const Function& function) const {
    // TODO: with several threads, as on a GPU, alpaka::onAcc::makeIdxMap has to divide the indices.
    // It overflows for a range of almost all local indices. Reductions then need
    // alpaka::onHost::transformReduce, which combines in another order, so that sums differ in the
    // last digits.
    const alpaka::onHost::ThreadSpec one_thread{1, 1, alpaka::exec::cpuSerial};
    queue_.enqueue(one_thread, detail::AlpakaKernel<Function>{function});
  }

  using Queue = decltype(alpaka::onHost::makeHostDevice().makeQueue(QueueKind()));
  Queue queue_ = alpaka::onHost::makeHostDevice().makeQueue(QueueKind()); ///< Runs the kernels.
};

} // namespace backend
} // namespace ansatz::core

// alpaka only takes functions that can be copied byte by byte, as a GPU needs, unless told that a
// type is safe. On the CPU it uses the copy constructor, so every function that can be copied works.
// TODO: leave this out for GPUs.
template <class Function>
struct alpaka::trait::IsKernelTriviallyCopyable<ansatz::core::detail::AlpakaKernel<Function>>
    : std::true_type {};
// alpaka 3.0.0 looks at this one, although it is meant for the arguments.
template <class Function>
struct alpaka::trait::IsKernelArgumentTriviallyCopyable<
    ansatz::core::detail::AlpakaKernel<Function>> : std::true_type {};
