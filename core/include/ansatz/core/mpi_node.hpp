/// @file
/// Memory that ranks on the same node share, with the windows of MPI 3.0. Used by
/// `ansatz/core/mpi.hpp`.
#pragma once

#include <ansatz/core/available_memory.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/exchange_counters.hpp>
#include <ansatz/core/node_ranks.hpp>

#include <mpi.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <iterator>
#include <memory>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace ansatz::core::detail {

// Makes all copies that this process has started. Comes before everything else that waits for other
// ranks, as MpiSharedCopy explains. Does nothing during a copy.
inline void make_started_copies();

// A window. It is in one epoch for all of its life, as MPI_Win_sync has to be in one.
class MpiSharedMemory final : public SharedMemory {
public:
  MpiSharedMemory(MPI_Comm ranks, std::size_t bytes) {
    int rank = 0;
    MPI_Comm_rank(ranks, &rank);
    // MPI does not promise that the memory starts with a page, so there is one to spare.
    const std::size_t spare = rank == 0 ? page_size() : 0;
    void* own = nullptr;
    MPI_Win_allocate_shared(static_cast<MPI_Aint>(bytes + spare), 1, MPI_INFO_NULL, ranks,
                            static_cast<void*>(&own), &window_);
    MPI_Aint size = 0;
    int unit = 0;
    // Not from `own`, as that has no defined value on a rank without any bytes.
    MPI_Win_shared_query(window_, 0, &size, &unit, static_cast<void*>(&start_));
    // The same distance on all ranks, as they map whole pages.
    std::size_t space = page_size();
    std::align(page_size(), 1, start_, space);
    MPI_Win_lock_all(MPI_MODE_NOCHECK, window_);
  }
  MpiSharedMemory(const MpiSharedMemory&) = delete;
  MpiSharedMemory& operator=(const MpiSharedMemory&) = delete;

  ~MpiSharedMemory() override {
    // The other ranks may never get here if an exception ends its use on this one, as in
    // MpiSession. The system takes the memory back when all processes have ended.
    if (std::uncaught_exceptions() > 0) return;
    make_started_copies();
    MPI_Win_unlock_all(window_);
    MPI_Win_free(&window_);
  }

  [[nodiscard]] void* data() const noexcept override { return start_; }

  // Orders the reads and writes of this rank before it with those after it.
  void sync() const { MPI_Win_sync(window_); }

private:
  MPI_Win window_ = MPI_WIN_NULL;
  void* start_ = nullptr;
};

// How ranks wait for each other in one copy, or in one read. The start says that this rank has written
// its values.
class SharedTurns {
public:
  SharedTurns() = default;
  SharedTurns(const SharedTurns&) = delete;
  SharedTurns& operator=(const SharedTurns&) = delete;
  virtual ~SharedTurns() = default;

  // Returns once this rank can read the values of others.
  virtual void wait_for_writers() = 0;
  // Says that this rank has read them. Returns at once.
  virtual void tell_writers() = 0;
  // Returns once this rank can write its own values again.
  virtual void wait_for_readers() = 0;
};

// Lets all ranks wait for all with two barriers. The first one completes once all ranks have
// started, so all values are written. The second completes once all have read, so the values may
// change again.
//
// Why no rank reads a value too early, or one that is written too late:
//
// - In MPI, a write to a window and a read of it by another process are ordered if there is a
//   MPI_Win_sync after the write, then something that lets the reader wait for the writer, and
//   then a MPI_Win_sync before the read (MPI 3.0, sections 11.4 and 11.7). This is the order here:
//   write, sync, first barrier, sync, read, sync, second barrier, sync, write. A barrier alone
//   is not enough, as it only promises something about messages. All of it is in an epoch of
//   MPI_Win_lock_all. The windows have the unified memory model, as all shared ones do on machines
//   with coherent caches, so there is no second copy of the values that would need an update.
// - C++ knows threads, but not processes. In its terms, MPI_Win_sync is a fence that acquires and
//   releases, and the barrier is an atomic variable written after the fence of one side and read
//   before that of the other. So the write happens before the read, and there is no data race. The
//   compiler cannot move reads or writes of shared memory across the calls, as it does not see
//   what they do.
// - x86 keeps the order of writes, and that of reads, so there only the compiler matters. ARM
//   does not: without the first sync, others could see the message of the barrier before the
//   values, and without the third one, this rank could still read values after it has told the
//   others that it is done. MPI libraries use an instruction such as `dmb ish` in MPI_Win_sync.
//
// MPI matches barriers by their order. So the second barriers of copies and those of reads have
// communicators of their own, apart from the first ones: a rank can start another copy before or
// after it has made this one.
class MpiBarriers final : public SharedTurns {
public:
  MpiBarriers(MPI_Comm started, MPI_Comm finished, std::shared_ptr<const MpiSharedMemory> memory)
      : memory_(std::move(memory)), finished_(finished) {
    memory_->sync();
    MPI_Ibarrier(started, &request_);
  }

  void wait_for_writers() override {
    MPI_Wait(&request_, MPI_STATUS_IGNORE);
    memory_->sync();
  }

  void tell_writers() override {
    memory_->sync();
    MPI_Ibarrier(finished_, &request_);
  }

  void wait_for_readers() override {
    MPI_Wait(&request_, MPI_STATUS_IGNORE);
    memory_->sync();
  }

private:
  std::shared_ptr<const MpiSharedMemory> memory_;
  MPI_Comm finished_;
  MPI_Request request_ = MPI_REQUEST_NULL; // the first barrier, and then the second
};

// The counters of the ranks of a node. All of them create it together, and end it together.
//
// ExchangeCounters explains why values are read and written in the right order. What this needs of
// MPI is less than for barriers:
//
// - The memory comes from MPI_Win_allocate_shared. The order of accesses to it depends on the
//   processor if the memory model is unified, and is not defined for the separate one (MPI 3.1, section
//   11.2.3). The atomic operations give the right order on every processor, so there is no
//   MPI_Win_sync. A barrier needs that one because it tells the ranks something without an atomic
//   operation that this program can see.
// - Only the first values of the counters need a barrier, as no counter can tell that it is set.
// - A rank that waits has to call MPI again and again. MPI may only move the messages of a rank, and do
//   its part of a sum, while that rank is in some function of MPI. Another rank may wait for this
//   before it starts what this one waits for. In a barrier, it happens by itself. Calling a function
//   such as MPI_Iprobe again and again is enough (MPI 4.1, section 2.9). A rank that tells
//   the others something does not have to call MPI for it to arrive, unlike with a barrier.
class MpiCounters {
public:
  MpiCounters(MPI_Comm ranks, int here)
      : ranks_(ranks), memory_(ranks, sizeof(RankCounters)),
        counters_(static_cast<RankCounters*>(memory_.data()), here) {
    // Nobody looks at a counter before its rank has set it to 0.
    static_cast<RankCounters*>(memory_.data())[here] = {};
    memory_.sync();
    MPI_Barrier(ranks);
    memory_.sync();
  }

  [[nodiscard]] std::uint64_t start() noexcept { return counters_.start(); }
  void tell(ExchangeStep step, std::uint64_t number) noexcept { counters_.tell(step, number); }

  void wait(ExchangeStep step, std::span<const int> ranks, std::uint64_t number) const {
    counters_.wait(step, ranks, number, [this] {
      // It finds nothing, but lets MPI go on with messages and sums, see above.
      int is_there = 0;
      MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, ranks_, &is_there, MPI_STATUS_IGNORE);
      std::this_thread::yield(); // as the other rank may need this core
    });
  }

private:
  MPI_Comm ranks_;
  MpiSharedMemory memory_;
  ExchangeCounters counters_;
};

// Lets a rank wait only for its neighbors, with counters.
class MpiNeighborTurns final : public SharedTurns {
public:
  // `finished` is the step that comes after the reads.
  MpiNeighborTurns(MpiCounters& counters, ExchangeStep finished,
                   std::shared_ptr<const SharedMemory> memory,
                   std::shared_ptr<const NodeNeighbors> neighbors)
      : counters_(counters), finished_(finished), memory_(std::move(memory)),
        neighbors_(std::move(neighbors)), number_(counters.start()) {}

  void wait_for_writers() override {
    counters_.wait(ExchangeStep::started, neighbors_->sources, number_);
  }

  void tell_writers() override {
    counters_.tell(finished_, number_);
    has_told_ = true;
  }

  void wait_for_readers() override {
    // If a copy fails, the others may never make theirs, as this rank has not told them of its own.
    if (has_told_) counters_.wait(finished_, neighbors_->readers, number_);
  }

private:
  MpiCounters& counters_;
  ExchangeStep finished_;
  std::shared_ptr<const SharedMemory> memory_; // so that it stays while others read it
  std::shared_ptr<const NodeNeighbors> neighbors_;
  std::uint64_t number_;
  bool has_told_ = false;
};

// Copies values between ranks. What it waits for is up to its SharedTurns.
//
// This rank only says that it has made a copy after that, so in a function that waits. Others take it
// to be done with all earlier copies as well. So a process makes its copies in the order in which they
// were started, whichever it waits for.
//
// Ranks may wait in different orders, also one of them for a copy and another one in a sum. For
// that, make_started_copies() comes before everything that waits for other ranks. It cannot end
// reads without a copy (MpiSharedRead), as only the loop that reads knows its end. These have a rule
// instead: a rank starts a group of reads, maybe with copies and messages, waits for those, reads,
// and ends all reads of the group before it starts or waits for anything else. Only one thing is
// allowed in between: to wait for the end of reads of earlier groups, before a value changes or is
// read again. Builds with assertions also compare the steps of the ranks at the start of each read,
// which counts as a message of the group. A rank may compute in between, as this waits for nobody:
// run_pass computes batches that read no ghost values before it waits.
// TODO: report a sum that breaks the rule, which now lets ranks wait forever.
//
// Why ranks never wait in a circle: all start copies, reads, sums, messages and so on in one common
// order. Suppose that some are stuck. The others go on until they are stuck as well, or have started
// everything. Let R be a rank that is behind in the order, so that all others have started what R has.
//
// 1. All ranks have made all copies that R has started. Otherwise, take the first copy that some
//    rank Q has not made. Q is not stuck in anything else that waits, as it would have made the copy
//    before. Nor is it stuck while it makes this copy or an earlier one, as all have started those.
//    Nor does it wait for the readers of an earlier copy, as all have made that one.
// 2. So R can only wait for the end of a read, which another rank S has not ended. If R had started
//    something after the group of this read, S would have as well, and by the rule would have ended
//    the read. So R has started just the whole group, and S is still in it. S waits for the writers,
//    messages and copies of this group, which all ranks have started, and by 1 have made the copies. Or
//    it waits for the end of a read of an earlier group. But all ranks have started this group, and
//    so have ended the earlier ones. So S is not stuck.
//
// This holds for barriers and for counters. With counters, a rank waits at the same places for the
// same events, but only for those of its neighbors, so for a part of what a barrier waits for:
//
// - What a rank waits for has a number that all ranks agree on, as all count each start, also without
//   neighbors. A rank that waits for this number finds it or a larger one, however far others are
//   ahead, and whether they are neighbors in later exchanges or not. An exchange keeps the neighbors
//   that it was started with.
// - A counter only grows. It says that a rank is done with all copies, or all reads, up to a number.
//   This is right because copies are made, and reads end for the others, in the order of their start.
// - What two ranks wait for is on the lists of both, as NodeNeighbors requires. A reader that is
//   missing in the list of its source would not wait forever, but could read a value too late.
// - Sums and messages that others wait for go on, as MpiCounters explains.
//
// A rank can still be late because of one that is not its neighbor: its neighbor may wait for that one
// before it reads or writes. This is so for each copy, as it is made once all sources have written.
//
// The groups of ranks that share memory do not matter for this, as each process has one list of
// copies for all of its groups.
class MpiSharedCopy final : public SharedCopy {
public:
  // `turns` has just started.
  MpiSharedCopy(std::unique_ptr<SharedTurns> turns, std::function<void()> copy)
      : turns_(std::move(turns)), copy_(std::move(copy)) {
    waiting().push_back(this);
  }
  MpiSharedCopy(const MpiSharedCopy&) = delete;
  MpiSharedCopy& operator=(const MpiSharedCopy&) = delete;
  ~MpiSharedCopy() override { MpiSharedCopy::wait(); }

  void wait() override {
    if (is_done_) return;
    while (!has_copied_) make_first();
    turns_->wait_for_readers();
    is_done_ = true;
  }

  static void make_all() {
    // A copy may itself wait for messages that were started before it. The next one has to wait.
    while (!Making::is_active && !waiting().empty()) make_first();
  }

private:
  // Those of this process that are not made yet, in the order in which they were started.
  [[nodiscard]] static std::deque<MpiSharedCopy*>& waiting() {
    static std::deque<MpiSharedCopy*> copies;
    return copies;
  }

  // Exists while a copy is made, also if that ends with an exception.
  struct Making {
    static inline bool is_active = false;
    Making() { is_active = true; }
    Making(const Making&) = delete;
    Making& operator=(const Making&) = delete;
    ~Making() { is_active = false; }
  };

  static void make_first() {
    MpiSharedCopy& first = *waiting().front();
    waiting().pop_front();
    const Making making;
    first.make();
  }

  void make() {
    has_copied_ = true; // first, so that an exception does not let the destructor wait forever
    turns_->wait_for_writers();
    copy_();
    turns_->tell_writers();
  }

  std::unique_ptr<SharedTurns> turns_;
  std::function<void()> copy_;
  bool has_copied_ = false;
  bool is_done_ = false;
};

inline void make_started_copies() { MpiSharedCopy::make_all(); }

// Reads values of other ranks where they are. It takes the same turns as MpiSharedCopy, but says in
// end() that this rank has read, and returns at once. Only wait_for_readers() waits for the others,
// which a rank calls before it writes again. So no rank waits because another one reads for longer,
// unless it has to write.
//
// This does not count as the end of a copy, so that the order does not depend on when this rank makes
// its copies. Reads end for the others in the order in which they were started, whichever ends first.
// MpiSharedCopy explains why ranks never wait in a circle.
class MpiSharedRead final : public SharedRead {
public:
  // `turns` has just started.
  explicit MpiSharedRead(std::unique_ptr<SharedTurns> turns) : turns_(std::move(turns)) {
    going_on().push_back(this);
  }
  MpiSharedRead(const MpiSharedRead&) = delete;
  MpiSharedRead& operator=(const MpiSharedRead&) = delete;

  ~MpiSharedRead() override {
    MpiSharedRead::end();
    // If an exception ends its use on this rank, the others may still wait for it in the same group
    // of reads, and never end them.
    if (std::uncaught_exceptions() == 0) MpiSharedRead::wait_for_readers();
  }

  void wait() override {
    if (can_read_) return;
    make_started_copies();
    turns_->wait_for_writers();
    can_read_ = true;
  }

  void end() override {
    if (has_ended_) return;
    wait(); // as a request of MPI has to be completed
    has_ended_ = true;
    std::deque<MpiSharedRead*>& reads = going_on();
    for (; !reads.empty() && reads.front()->has_ended_; reads.pop_front()) {
      reads.front()->tell_others();
    }
  }

  void wait_for_readers() override {
    if (is_done_) return;
    assert(has_told_others_ && "this rank waits for the end of reads that it has not ended itself");
    make_started_copies();
    turns_->wait_for_readers();
    is_done_ = true;
  }

private:
  // Those of this process whose end the others do not know yet, in the order of their start.
  [[nodiscard]] static std::deque<MpiSharedRead*>& going_on() {
    static std::deque<MpiSharedRead*> reads;
    return reads;
  }

  void tell_others() {
    turns_->tell_writers();
    has_told_others_ = true;
  }

  std::unique_ptr<SharedTurns> turns_;
  bool can_read_ = false;
  bool has_ended_ = false;
  bool has_told_others_ = false;
  bool is_done_ = false;
};

class MpiNodeRanks final : public NodeRanks {
public:
  // `ranks` are those that share memory, in the order of `run`. Takes over that communicator.
  // `keep_alive` is what has to exist until the end of this object.
  MpiNodeRanks(MPI_Comm run, MPI_Comm ranks, std::shared_ptr<const void> keep_alive = nullptr)
      : keep_alive_(std::move(keep_alive)), ranks_(ranks) {
    MPI_Comm_dup(ranks_, &copied_);
    MPI_Comm_dup(ranks_, &ended_);
    for (MPI_Comm communicator : {ranks_, copied_, ended_}) {
      MPI_Comm_set_errhandler(communicator, MPI_ERRORS_ARE_FATAL);
    }
    MPI_Comm_rank(ranks_, &rank_);
    int size = 0;
    MPI_Comm_size(ranks_, &size);
    int rank_of_run = 0;
    MPI_Comm_rank(run, &rank_of_run);
    ranks_of_run_.resize(static_cast<std::size_t>(size));
    MPI_Allgather(&rank_of_run, 1, MPI_INT, ranks_of_run_.data(), 1, MPI_INT, ranks_);
  }
  MpiNodeRanks(const MpiNodeRanks&) = delete;
  MpiNodeRanks& operator=(const MpiNodeRanks&) = delete;

  ~MpiNodeRanks() override {
    if (std::uncaught_exceptions() > 0) return; // as in MpiSession
    make_started_copies();
    counters_.reset();
    MPI_Comm_free(&ended_);
    MPI_Comm_free(&copied_);
    MPI_Comm_free(&ranks_);
  }

  [[nodiscard]] int rank() const noexcept override { return rank_; }
  [[nodiscard]] int size() const noexcept override {
    return static_cast<int>(ranks_of_run_.size());
  }

  [[nodiscard]] int find(int rank_of_run) const noexcept override {
    const auto found = std::ranges::lower_bound(ranks_of_run_, rank_of_run);
    if (found == ranks_of_run_.end() || *found != rank_of_run) return -1;
    return static_cast<int>(std::distance(ranks_of_run_.begin(), found));
  }

  [[nodiscard]] std::vector<std::uint64_t> gather(std::uint64_t number) const override {
    make_started_copies();
    std::vector<std::uint64_t> numbers(ranks_of_run_.size());
    MPI_Allgather(&number, 1, MPI_UINT64_T, numbers.data(), 1, MPI_UINT64_T, ranks_);
    return numbers;
  }

  [[nodiscard]] std::shared_ptr<const SharedMemory> allocate(std::size_t bytes) const override {
    make_started_copies();
    return std::make_shared<const MpiSharedMemory>(ranks_, bytes);
  }

  void prepare_counters() const override {
    if (counters_ != nullptr) return;
    make_started_copies();
    counters_ = std::make_unique<MpiCounters>(ranks_, rank_);
  }

  [[nodiscard]] std::unique_ptr<SharedCopy>
  start_copy(std::shared_ptr<const SharedMemory> memory, std::function<void()> copy,
             std::shared_ptr<const NodeNeighbors> neighbors) const override {
    return std::make_unique<MpiSharedCopy>(
        start_turns(copied_, ExchangeStep::copied, std::move(memory), std::move(neighbors)),
        std::move(copy));
  }

  [[nodiscard]] std::unique_ptr<SharedRead>
  start_read(std::shared_ptr<const SharedMemory> memory,
             std::shared_ptr<const NodeNeighbors> neighbors) const override {
    return std::make_unique<MpiSharedRead>(
        start_turns(ended_, ExchangeStep::read, std::move(memory), std::move(neighbors)));
  }

private:
  // `communicator` and `finished` say what comes after the reads, for each of the two ways.
  [[nodiscard]] std::unique_ptr<SharedTurns>
  start_turns(MPI_Comm communicator, ExchangeStep finished,
              std::shared_ptr<const SharedMemory> memory,
              std::shared_ptr<const NodeNeighbors> neighbors) const {
    if (neighbors == nullptr) {
      return std::make_unique<MpiBarriers>(
          ranks_, communicator, std::static_pointer_cast<const MpiSharedMemory>(std::move(memory)));
    }
    assert(counters_ != nullptr && "prepare_counters() was not called");
    return std::make_unique<MpiNeighborTurns>(*counters_, finished, std::move(memory),
                                              std::move(neighbors));
  }

  std::shared_ptr<const void> keep_alive_;
  MPI_Comm ranks_;                   // its barriers mean that a copy or a read was started
  MPI_Comm copied_ = MPI_COMM_NULL;  // these that a copy was made
  MPI_Comm ended_ = MPI_COMM_NULL;   // and these that a read has ended
  int rank_ = 0;
  mutable std::unique_ptr<MpiCounters> counters_; // null until somebody needs them
  std::vector<int> ranks_of_run_; // the number in the run of each rank, in increasing order
};

// The ranks that share memory with this one because their cores are in the same processor. All
// ranks of `run` call it together, and all fail if one does.
[[nodiscard]] inline std::shared_ptr<const NodeRanks>
find_socket_ranks([[maybe_unused]] MPI_Comm run,
                  [[maybe_unused]] std::shared_ptr<const void> keep_alive) {
#if MPI_VERSION >= 4
  make_started_copies();
  // The standard leaves the names to the library.
  for (const char* name : {"hwloc://Package", "Package", "package", "Socket", "socket"}) {
    MPI_Info info = MPI_INFO_NULL;
    MPI_Info_create(&info);
    MPI_Info_set(info, "mpi_hw_resource_type", name);
    MPI_Comm ranks = MPI_COMM_NULL;
    MPI_Comm_split_type(run, MPI_COMM_TYPE_HW_GUIDED, 0, info, &ranks);
    MPI_Info_free(&info);
    int is_known = ranks == MPI_COMM_NULL ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &is_known, 1, MPI_INT, MPI_MIN, run);
    if (is_known != 0) {
      return std::make_shared<const MpiNodeRanks>(run, ranks, std::move(keep_alive));
    }
    if (ranks != MPI_COMM_NULL) MPI_Comm_free(&ranks);
  }
  fatal("the MPI library does not know which ranks are on the same socket. Bind the ranks to "
        "cores, or let all ranks of a node share memory");
#else
  fatal("sharing memory within a socket needs an MPI library of version 4 or newer. Let all ranks "
        "of a node share memory instead");
#endif
}

} // namespace ansatz::core::detail
