/// @file
/// Memory in which the kernel of a pass keeps intermediate results.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>

#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace ansatz::core {

/// A kernel that needs memory for intermediate results, and states it as its type `Scratch`.
///
/// `Scratch` is an array or a struct of numbers, whose size is known at compile time:
///
/// ```cpp
/// struct Scratch {
///   std::array<Real, points> values;
///   std::array<Real, 3 * points> gradients;
/// };
/// ```
///
/// It can be copied byte by byte, and is aligned to at most 64 bytes.
template <class Kernel>
concept KernelWithScratch =
    std::default_initializable<typename Kernel::Scratch> &&
    std::is_trivially_copyable_v<typename Kernel::Scratch> &&
    (alignof(typename Kernel::Scratch) <= backend::Serial::alignment);

/// The scratch memory of a kernel, which `run_pass` hands to it for each batch.
///
/// It is allocated once, by the registry, whose report lists it as scratch memory. Create it
/// next to the other arrays of an object, in `create_storage(registry)`.
///
/// ```cpp
/// core::KernelScratch<Laplace> scratch(registry);
/// registry.allocate();
/// return core::run_pass(context, batches, Laplace(), scratch, reads, write);
/// ```
///
/// @tparam Kernel Type of the kernel.
/// @tparam B Type of the backend.
/// @tparam C Type of the communication.
// TODO: a backend that runs several batches at once needs one Scratch for each thread.
template <KernelWithScratch Kernel, Backend B = backend::Serial, Communication C = comm::Single>
class KernelScratch {
public:
  /// What the kernel states that it needs.
  using value_type = typename Kernel::Scratch;

  /// Registers the memory.
  ///
  /// @param registry Allocates it, and has to live longer than this object.
  /// @throws FatalError if it is allocated at once and there is not enough memory.
  // The layout is only for this array, so that it stays private to the rank, and keeps its size,
  // whatever happens to the layouts of fields.
  explicit KernelScratch(MemoryRegistry<B, C>& registry)
      : array_(registry.create_layout({.owned = 1, .components = static_cast<LocalIndex>(numbers)},
                                      {.headroom = 0})
                   .template create_array<double>(Lifetime::scratch)) {}

  /// Frees the memory for the next pass, at the end of the one that uses it.
  struct EndPass {
    bool* in_use; ///< What the owner of the memory remembers.

    /// Says that no pass uses the memory anymore.
    void operator()(value_type* /*memory*/) const noexcept { *in_use = false; }
  };

  /// Reserves the memory for a pass, which `run_pass` does itself.
  ///
  /// @return The memory, with what the pass before left in it. Its end lets the next pass start.
  /// @pre `MemoryRegistry::allocate` was called, and no pass is using the memory.
  // TODO: do this on the device, once there are backends whose memory the host cannot write.
  [[nodiscard]] std::unique_ptr<value_type, EndPass> start_pass() {
    assert(!in_use_ && "two passes use the same scratch memory");
    void* const memory = array_.values().data();
    assert(reinterpret_cast<std::uintptr_t>(memory) % alignof(value_type) == 0);
    // Only once, as creating it sets each Simd in it to 0.
    if (object_ == nullptr) object_ = ::new (memory) value_type;
    in_use_ = true;
    return {object_, EndPass{&in_use_}};
  }

private:
  /// How many `double`s take up at least as much memory.
  static constexpr std::size_t numbers = (sizeof(value_type) + sizeof(double) - 1) / sizeof(double);
  static_assert(std::in_range<LocalIndex>(numbers));

  Array<double, B, C> array_;    ///< Holds the memory. Its size never changes.
  value_type* object_ = nullptr; ///< Lives in the memory, from the first pass on.
  bool in_use_ = false;          ///< Whether a pass is running that uses the memory.
};

} // namespace ansatz::core
