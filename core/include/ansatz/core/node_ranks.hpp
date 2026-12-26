/// @file
/// Which ranks can use the same memory, and what they need for it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace ansatz::core {

/// Which ranks use memory together.
enum class SharingRanks : std::uint8_t {
  node, ///< All ranks on the same computer.
  /// Only those that are bound to the same processor. This needs an MPI library of version 4 or
  /// newer that knows the processors. Otherwise it is an error.
  socket,
};

namespace detail {

// Memory of all ranks of a node. All of them create it together, and end it together.
class SharedMemory {
public:
  SharedMemory() = default;
  SharedMemory(const SharedMemory&) = delete;
  SharedMemory& operator=(const SharedMemory&) = delete;
  virtual ~SharedMemory() = default;

  // The first byte of the part of rank 0, at the start of a page. The parts of the other ranks
  // follow without a gap. The address differs between the ranks.
  [[nodiscard]] virtual void* data() const noexcept = 0;
};

// Something that each rank of a node copies from the memory of others. Its end waits for it.
class SharedCopy {
public:
  SharedCopy() = default;
  SharedCopy(const SharedCopy&) = delete;
  SharedCopy& operator=(const SharedCopy&) = delete;
  virtual ~SharedCopy() = default;

  // Returns once this rank has copied, and no other rank reads the memory of this one anymore.
  // Does nothing when called again.
  virtual void wait() = 0;
};

// The ranks that use memory together. Their numbers on the node start at 0, and have the same order
// as in the run. All of them call `gather`, `allocate` and `start_copy` together, and in the same
// order.
class NodeRanks {
public:
  NodeRanks() = default;
  NodeRanks(const NodeRanks&) = delete;
  NodeRanks& operator=(const NodeRanks&) = delete;
  virtual ~NodeRanks() = default;

  [[nodiscard]] virtual int rank() const noexcept = 0;
  [[nodiscard]] virtual int size() const noexcept = 0;

  // The number on the node of a rank of the run, or -1 if it is on another node.
  [[nodiscard]] virtual int find(int rank_of_run) const noexcept = 0;

  // The numbers of all ranks.
  [[nodiscard]] virtual std::vector<std::uint64_t> gather(std::uint64_t number) const = 0;

  // Obtains memory without writing to it. Each rank says how large its part is. If there is not
  // enough, the run ends, or it ends later without a message, so compare with
  // available_shared_memory() before.
  [[nodiscard]] virtual std::shared_ptr<const SharedMemory> allocate(std::size_t bytes) const = 0;

  // Lets each rank copy from the memory of the others what they have written until now.
  //
  // `copy` runs at the latest in wait(). It may read what the others wrote
  // before they started this copy. Until wait() returns, no rank writes what others read.
  //
  // All ranks start copies, sums, messages and so on in the same order, but each may wait for them
  // in an order of its own. So all functions of this class and of the communication that wait for
  // other ranks call the functions `copy` of all copies that this rank has started.
  [[nodiscard]] virtual std::unique_ptr<SharedCopy>
  start_copy(std::shared_ptr<const SharedMemory> memory, std::function<void()> copy) const = 0;
};

} // namespace detail
} // namespace ansatz::core
