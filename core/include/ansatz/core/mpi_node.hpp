/// @file
/// Memory that ranks on the same node share, with the windows of MPI 3.0. Used by
/// `ansatz/core/mpi.hpp`.
#pragma once

#include <ansatz/core/available_memory.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/node_ranks.hpp>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <iterator>
#include <memory>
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

// Copies values between ranks with two barriers. The first one completes once all ranks have
// started, so all values are written. The second completes once all have copied, so the values may
// change again.
//
// Why no rank reads a value too early, or one that is written too late:
//
// - In MPI, a write to a window and a read of it by another process are ordered if there is a
//   MPI_Win_sync after the write, then something that lets the reader wait for the writer, and
//   then a MPI_Win_sync before the read (MPI 3.0, sections 11.4 and 11.7). This is the order here:
//   write, sync, first barrier, sync, copy, sync, second barrier, sync, write. A barrier alone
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
// The second barrier is started after the copy, so in a function that waits. MPI matches barriers
// by their order, so a process makes its copies in the order in which they were started, whichever
// it waits for. Both kinds of barriers need a communicator of their own, as a rank can start another
// copy before or after it has made this one.
//
// Ranks may wait in different orders, also one of them for a copy and another one in a sum. For
// that, make_started_copies() comes before everything that waits for other ranks. Why they never
// wait in a circle: all ranks start copies, sums, messages and so on in one common order. Suppose
// that all are stuck, and look at the rank that is behind in that order. All others have started
// what it has, so it can only wait for the second barrier of a copy that another rank has not made.
// That rank is not stuck in anything else that waits, as it would have made the copy before. Nor is
// it stuck while it makes this copy or an earlier one, as all ranks have started those. So it waits
// for the second barrier of an earlier copy. The same holds for that one, and so on, but there is a
// first copy. The groups of ranks that share memory do not matter for this, as each process has one
// list of copies for all of its groups.
class MpiSharedCopy final : public SharedCopy {
public:
  MpiSharedCopy(MPI_Comm started, MPI_Comm copied, std::shared_ptr<const MpiSharedMemory> memory,
                std::function<void()> copy)
      : memory_(std::move(memory)), copy_(std::move(copy)), copied_(copied) {
    waiting().push_back(this);
    memory_->sync();
    MPI_Ibarrier(started, &request_);
  }
  MpiSharedCopy(const MpiSharedCopy&) = delete;
  MpiSharedCopy& operator=(const MpiSharedCopy&) = delete;
  ~MpiSharedCopy() override { MpiSharedCopy::wait(); }

  void wait() override {
    if (is_done_) return;
    while (!has_copied_) make_first();
    MPI_Wait(&request_, MPI_STATUS_IGNORE);
    memory_->sync();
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
    std::array started{std::exchange(request_, MPI_REQUEST_NULL)};
    MPI_Waitall(1, started.data(), MPI_STATUSES_IGNORE);
    memory_->sync();
    copy_();
    memory_->sync();
    MPI_Ibarrier(copied_, &request_);
  }

  std::shared_ptr<const MpiSharedMemory> memory_;
  std::function<void()> copy_;
  MPI_Comm copied_;
  MPI_Request request_ = MPI_REQUEST_NULL; // the first barrier, and then the second
  bool has_copied_ = false;
  bool is_done_ = false;
};

inline void make_started_copies() { MpiSharedCopy::make_all(); }

class MpiNodeRanks final : public NodeRanks {
public:
  // `ranks` are those that share memory, in the order of `run`. Takes over that communicator.
  // `keep_alive` is what has to exist until the end of this object.
  MpiNodeRanks(MPI_Comm run, MPI_Comm ranks, std::shared_ptr<const void> keep_alive = nullptr)
      : keep_alive_(std::move(keep_alive)), ranks_(ranks) {
    MPI_Comm_dup(ranks_, &copied_);
    for (MPI_Comm communicator : {ranks_, copied_}) {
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

  [[nodiscard]] std::unique_ptr<SharedCopy>
  start_copy(std::shared_ptr<const SharedMemory> memory,
             std::function<void()> copy) const override {
    return std::make_unique<MpiSharedCopy>(
        ranks_, copied_, std::static_pointer_cast<const MpiSharedMemory>(std::move(memory)),
        std::move(copy));
  }

private:
  std::shared_ptr<const void> keep_alive_;
  MPI_Comm ranks_;                   // its barriers mean that a copy was started
  MPI_Comm copied_ = MPI_COMM_NULL;  // and these that it was made
  int rank_ = 0;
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
