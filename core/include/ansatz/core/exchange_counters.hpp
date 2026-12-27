/// @file
/// Counters in shared memory, with which ranks wait only for those that they exchange values with.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ansatz::core::detail {

// How far a rank is with an exchange of values in shared memory.
enum class ExchangeStep : std::uint8_t {
  started, // it has written its values
  copied,  // it has copied those of others
  read,    // it reads those of others no more
};

// For each step, the number of the last exchange that a rank is done with. Only this rank writes
// them. They fill whole cache lines, of which processors often fetch two at once, so that no rank
// slows down another one that waits for a third.
struct alignas(128) RankCounters {
  std::array<std::uint64_t, 3> last;
};

// Orders reads and writes of values that ranks share, without MPI.
//
// All ranks number their exchanges from 1, and start all of them in the same order, also those in
// which they have nothing to do. So a number means the same exchange everywhere, whoever the
// neighbors are at that time. A rank waits for a neighbor until the counter of that one has reached
// the number of the exchange. It may be ahead already. 64 bits are enough for a new exchange each
// nanosecond over 500 years, so the numbers never start again.
//
// A write of a value and a read on another rank are ordered as between threads: whoever is done with
// a step stores the number with memory_order_release, after its reads and writes. Whoever waits
// loads it with memory_order_acquire, before its own. If the load sees this number or a later one, all
// that the other rank did before the store happens before all that this rank does after the load.
// This also holds between processes, as atomic operations without a lock depend only on the memory,
// not on its address.
class ExchangeCounters {
public:
  // `ranks` are the counters of all ranks, which are 0 before the first exchange.
  ExchangeCounters(RankCounters* ranks, int here) noexcept : ranks_(ranks), here_(here) {}

  // Starts the next exchange, and says so. Returns its number.
  [[nodiscard]] std::uint64_t start() noexcept {
    tell(ExchangeStep::started, ++exchanges_);
    return exchanges_;
  }

  // Says that this rank is done with a step of an exchange, and of all earlier ones of the same kind.
  void tell(ExchangeStep step, std::uint64_t number) noexcept {
    counter(here_, step).store(number, std::memory_order_release);
  }

  // Returns once each of `ranks` is done with a step of an exchange. Calls `while_waiting` again and
  // again until then.
  template <class F>
  void wait(ExchangeStep step, std::span<const int> ranks, std::uint64_t number,
            const F& while_waiting) const {
    for (const int rank : ranks) {
      while (counter(rank, step).load(std::memory_order_acquire) < number) while_waiting();
    }
  }

private:
  using Counter = std::atomic_ref<std::uint64_t>;
  static_assert(Counter::is_always_lock_free, "a lock would only work within one process");

  [[nodiscard]] Counter counter(int rank, ExchangeStep step) const noexcept {
    return Counter(ranks_[rank].last[static_cast<std::size_t>(step)]);
  }

  RankCounters* ranks_;
  int here_;
  std::uint64_t exchanges_ = 0; // how many this rank has started
};

} // namespace ansatz::core::detail
