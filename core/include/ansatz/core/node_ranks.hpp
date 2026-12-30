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

// Something that each rank of a node reads in the memory of others, without a copy. The start says
// that this rank has written. Its end calls end(), and waits for the others.
class SharedRead {
public:
  SharedRead() = default;
  SharedRead(const SharedRead&) = delete;
  SharedRead& operator=(const SharedRead&) = delete;
  virtual ~SharedRead() = default;

  // Returns once the others have written, so that this rank can read. Does nothing when called
  // again.
  virtual void wait() = 0;

  // Says that this rank reads no more. Does not wait for the others to say so. Does nothing when
  // called again.
  virtual void end() = 0;

  // Returns once no rank reads anymore, so that this one can write again. Comes after end(), and
  // after that of all reads that this rank has started before. Does nothing when called again.
  virtual void wait_for_readers() = 0;
};

// The ranks of a node that take part in one copy or read, by their numbers on the node. A rank may be
// its own neighbor. If a rank is in one of the lists of another one, that one is in the other list
// of the first.
struct NodeNeighbors {
  std::vector<int> sources; // those whose values this rank reads
  std::vector<int> readers; // those that read values of this rank
};

// The ranks that use memory together. Their numbers on the node start at 0, and have the same order
// as in the run. All of them call `gather`, `allocate`, `prepare_counters`, `start_copy` and
// `start_read` together, and in the same order.
//
// The last two let ranks wait for each other in one of two ways. Without `neighbors`, all wait for
// all. With them, a rank waits only for its neighbors, which has to be said in prepare_counters()
// before the first time. All ranks choose the same way. Those without neighbors take part as well,
// with empty lists. The neighbors can be others each time.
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

  // Creates what copies and reads with neighbors need. Does nothing when called again.
  virtual void prepare_counters() const = 0;

  // Lets each rank copy from the memory of the others what they have written until now.
  //
  // `copy` runs at the latest in wait(). It may read what the others wrote
  // before they started this copy. Until wait() returns, no rank writes what others read.
  //
  // All ranks start copies, sums, messages and so on in the same order, but each may wait for them
  // in an order of its own. So all functions of this class and of the communication that wait for
  // other ranks call the functions `copy` of all copies that this rank has started.
  [[nodiscard]] virtual std::unique_ptr<SharedCopy>
  start_copy(std::shared_ptr<const SharedMemory> memory, std::function<void()> copy,
             std::shared_ptr<const NodeNeighbors> neighbors = nullptr) const = 0;

  // Lets each rank read in the memory of the others what they have written until now.
  //
  // Several reads can go on together: a rank starts them all, along with copies and messages, waits
  // for these, and reads. It ends all reads before it starts anything else, and before it waits for
  // anything else. Otherwise ranks could wait for each other forever.
  [[nodiscard]] virtual std::unique_ptr<SharedRead>
  start_read(std::shared_ptr<const SharedMemory> memory,
             std::shared_ptr<const NodeNeighbors> neighbors = nullptr) const = 0;
};

} // namespace detail
} // namespace ansatz::core
