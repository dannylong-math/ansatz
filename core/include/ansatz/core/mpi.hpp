/// @file
/// Communication between processes with MPI. No other header needs MPI.
///
/// Set the CMake option `ANSATZ_MPI` and link to `ansatz::core_mpi` to use it.
#pragma once

#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/mpi_node.hpp>
#include <ansatz/core/mpi_placement.hpp>
#include <ansatz/core/node_ranks.hpp>

#include <mpi.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

namespace ansatz::core {

static_assert(MPI_VERSION >= 3, "ansatz needs MPI 3.0 or newer");

namespace detail {

// MPI counts with int, as long as only version 3.0 is required.
[[nodiscard]] inline int mpi_count(std::size_t count) {
  if (std::cmp_greater(count, std::numeric_limits<int>::max())) {
    fatal("a message of " + std::to_string(count) + " numbers or bytes is too long for MPI");
  }
  return static_cast<int>(count);
}

template <comm::Reducible T>
[[nodiscard]] MPI_Datatype mpi_type() noexcept {
  if constexpr (std::same_as<T, float>) return MPI_FLOAT;
  if constexpr (std::same_as<T, double>) return MPI_DOUBLE;
  if constexpr (std::same_as<T, std::int32_t>) return MPI_INT32_T;
  if constexpr (std::same_as<T, std::int64_t>) return MPI_INT64_T;
}

// What all objects of comm::Mpi share: the time in which MPI is usable, a communicator of our own,
// whose messages cannot be mixed up with those of the application or another library, and the ranks
// on the same node.
class MpiSession {
public:
  // The session of this process, which starts with the first owner and ends with the last.
  [[nodiscard]] static std::shared_ptr<const MpiSession> shared() {
    static std::weak_ptr<const MpiSession> current;
    std::shared_ptr<const MpiSession> session = current.lock();
    if (session == nullptr) {
      session = std::make_shared<const MpiSession>();
      current = session;
    }
    return session;
  }

  MpiSession() {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (finalized != 0) {
      fatal("MPI has ended and cannot start again; keep one comm::Mpi until the end of main");
    }
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized == 0) {
      int provided = 0; // any level will do, as only the thread that starts MPI calls it
      MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
      started_here_ = true;
    }
    MPI_Comm_dup(MPI_COMM_WORLD, &communicator_);
    // An application may have chosen otherwise for MPI_COMM_WORLD, but we check no codes.
    MPI_Comm_set_errhandler(communicator_, MPI_ERRORS_ARE_FATAL);
    MPI_Comm_rank(communicator_, &rank_);
    MPI_Comm_size(communicator_, &size_);
    MPI_Comm node = MPI_COMM_NULL;
    MPI_Comm_split_type(communicator_, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    warn_if_not_pinned(communicator_, node);
    node_ = std::make_unique<const MpiNodeRanks>(communicator_, node);
  }

  MpiSession(const MpiSession&) = delete;
  MpiSession& operator=(const MpiSession&) = delete;

  ~MpiSession() {
    // The other ranks may never get here if an exception ends the use of MPI on this one. Waiting
    // for them would hang. mpirun ends them when this process exits without having ended MPI.
    if (std::uncaught_exceptions() > 0) return;
    node_.reset();
    MPI_Comm_free(&communicator_);
    if (started_here_) MPI_Finalize();
  }

  [[nodiscard]] MPI_Comm communicator() const noexcept { return communicator_; }
  [[nodiscard]] int rank() const noexcept { return rank_; }
  [[nodiscard]] int size() const noexcept { return size_; }
  [[nodiscard]] const MpiNodeRanks& node() const noexcept { return *node_; }

private:
  MPI_Comm communicator_ = MPI_COMM_NULL;
  int rank_ = 0;
  int size_ = 1;
  std::unique_ptr<const MpiNodeRanks> node_; // exists as long as this object
  bool started_here_ = false;
};

} // namespace detail

namespace comm {

/// A run with many processes, connected by MPI 3.0 or newer.
///
/// ```cpp
/// const core::Context context{core::backend::Serial(), core::comm::Mpi()};
/// ```
///
/// The first object starts MPI, unless the application did, and MPI then ends with the last one.
/// It cannot start again after that, so keep one until the end of `main`. All ranks create and
/// destroy their first and last object together. Copies are cheap and mean the same run. An
/// application that starts MPI itself destroys the last object before it calls `MPI_Finalize`.
///
/// @warning Destroying the last object waits for all ranks. Whoever catches an error before that
/// has to call `end_run()`, or this rank waits forever for those that wait for it.
///
/// The first object prints a warning if ranks on the same computer may run on the same cores.
/// Memory is placed near the core that first writes to it, which only helps if the rank stays there.
///
/// An error of MPI ends all ranks, with a message of the MPI library. Only the thread that created
/// the first object may use any of them.
class Mpi {
public:
  /// Something that was started, and may not be done yet. MPI cannot end before that.
  class [[nodiscard]] Pending {
  public:
    /// Takes over what the other object waits for.
    Pending(Pending&&) noexcept = default;
    Pending& operator=(Pending&&) = delete;

    /// Waits until it is done, as MPI still uses the numbers of the caller.
    ~Pending() { wait(); }

    /// Returns once it is done. Does nothing when called again.
    ///
    /// @throws FatalError if another rank sent fewer bytes than this one expects. If it sent more,
    /// MPI itself ends the run.
    void wait() {
      if (requests_.empty()) return;
      detail::make_started_copies();
      std::vector<MPI_Status> statuses(requests_.size());
      MPI_Waitall(static_cast<int>(requests_.size()), requests_.data(), statuses.data());
      requests_.clear();
      for (std::size_t i = 0; i < expected_bytes_.size(); ++i) {
        int bytes = 0;
        MPI_Get_count(&statuses[i], MPI_BYTE, &bytes);
        detail::check_length(statuses[i].MPI_SOURCE, static_cast<std::size_t>(bytes),
                             expected_bytes_[i]);
      }
    }

  private:
    friend class Mpi;
    /// Creates an object with nothing to wait for yet.
    ///
    /// @param session What it keeps alive.
    explicit Pending(std::shared_ptr<const detail::MpiSession> session)
        : session_(std::move(session)) {}

    std::shared_ptr<const detail::MpiSession> session_; ///< Keeps MPI usable.
    std::vector<MPI_Request> requests_; ///< What MPI still works on. Messages to receive come first.
    std::vector<std::size_t> expected_bytes_; ///< Length of each message to receive.
  };

  /// Joins the run, and starts MPI if that has not happened yet.
  ///
  /// @throws FatalError if MPI has ended already.
  Mpi() : session_(detail::MpiSession::shared()) {}

  /// The number of this rank.
  ///
  /// @return The number, from 0.
  [[nodiscard]] int rank() const noexcept { return session_->rank(); }

  /// The number of ranks.
  ///
  /// @return The number of processes that were started together.
  [[nodiscard]] int size() const noexcept { return session_->size(); }

  /// Replaces each number by its sum over all ranks.
  ///
  /// @param numbers As many on each rank.
  template <Numbers R>
  void sum(R&& numbers) const {
    reduce(std::ranges::data(numbers), std::ranges::size(numbers), MPI_SUM);
  }

  /// Replaces each number by its largest value on any rank.
  ///
  /// @param numbers As many on each rank. MPI does not say what becomes of a NaN.
  template <Numbers R>
  void max(R&& numbers) const {
    reduce(std::ranges::data(numbers), std::ranges::size(numbers), MPI_MAX);
  }

  /// Starts what `sum` does, and returns without waiting.
  ///
  /// @param numbers As many on each rank. Not to be used until the result is there.
  /// @return Waits for the result.
  template <Numbers R>
  [[nodiscard]] Pending start_sum(R&& numbers) const {
    return start_reduce(std::ranges::data(numbers), std::ranges::size(numbers), MPI_SUM);
  }

  /// Starts what `max` does, and returns without waiting.
  ///
  /// @param numbers As many on each rank. Not to be used until the result is there.
  /// @return Waits for the result.
  template <Numbers R>
  [[nodiscard]] Pending start_max(R&& numbers) const {
    return start_reduce(std::ranges::data(numbers), std::ranges::size(numbers), MPI_MAX);
  }

  /// Starts to send and receive messages, and returns without waiting.
  ///
  /// @param neighbors The messages. The memory they name is not to be used until they arrived.
  /// @return Waits for the messages.
  /// @throws FatalError if a rank does not exist or a message has 2 GiB or more.
  template <Neighbors R>
  [[nodiscard]] Pending start_exchange(const R& neighbors) const {
    // MPI keeps the order of messages between two ranks, so all of them can have the same tag.
    constexpr int tag = 0;
    Pending pending(session_);
    const auto count = static_cast<std::size_t>(std::ranges::distance(neighbors));
    pending.requests_.reserve(2 * count);
    pending.expected_bytes_.reserve(count);
    for (const auto& neighbor : neighbors) {
      detail::check_rank(neighbor.rank, size());
      (void)detail::mpi_count(neighbor.receive.size_bytes());
      (void)detail::mpi_count(neighbor.send.size_bytes());
    }
    // Nothing may throw from here on: pending would wait for messages that nobody sends.
    for (const auto& neighbor : neighbors) {
      const int bytes = detail::mpi_count(neighbor.receive.size_bytes());
      pending.expected_bytes_.push_back(neighbor.receive.size_bytes());
      MPI_Irecv(neighbor.receive.data(), bytes, MPI_BYTE, neighbor.rank, tag,
                session_->communicator(), &pending.requests_.emplace_back(MPI_REQUEST_NULL));
    }
    for (const auto& neighbor : neighbors) {
      MPI_Isend(neighbor.send.data(), detail::mpi_count(neighbor.send.size_bytes()), MPI_BYTE,
                neighbor.rank, tag, session_->communicator(),
                &pending.requests_.emplace_back(MPI_REQUEST_NULL));
    }
    return pending;
  }

  /// The ranks that can use the same memory as this one.
  ///
  /// This is for the memory of vectors, and not needed in programs.
  ///
  /// @param which The whole node, or only a socket. All ranks call it together for the second.
  /// @return The ranks, including this one.
  /// @throws FatalError on all ranks if the MPI library cannot tell which ones are on a socket.
  [[nodiscard]] std::shared_ptr<const detail::NodeRanks>
  node_ranks(SharingRanks which = SharingRanks::node) const {
    if (which == SharingRanks::socket) {
      return detail::find_socket_ranks(session_->communicator(), session_);
    }
    return {session_, &session_->node()}; // keeps the session alive
  }

  /// Ends all ranks with `MPI_Abort`. Returns if MPI has not started, or has ended.
  static void end_run() noexcept {
    int initialized = 0;
    int finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized != 0 && finalized == 0) MPI_Abort(MPI_COMM_WORLD, 1);
  }

private:
  /// Combines numbers over all ranks, and waits for the result.
  ///
  /// @param numbers The first number to replace.
  /// @param count How many numbers there are.
  /// @param operation Makes one number out of two.
  template <Reducible T>
  void reduce(T* numbers, std::size_t count, MPI_Op operation) const {
    detail::make_started_copies();
    MPI_Allreduce(MPI_IN_PLACE, numbers, detail::mpi_count(count), detail::mpi_type<T>(), operation,
                  session_->communicator());
  }

  /// Starts to combine numbers over all ranks.
  ///
  /// @param numbers The first number to replace.
  /// @param count How many numbers there are.
  /// @param operation Makes one number out of two.
  /// @return Waits for the result.
  template <Reducible T>
  [[nodiscard]] Pending start_reduce(T* numbers, std::size_t count, MPI_Op operation) const {
    Pending pending(session_);
    MPI_Iallreduce(MPI_IN_PLACE, numbers, detail::mpi_count(count), detail::mpi_type<T>(),
                   operation, session_->communicator(),
                   &pending.requests_.emplace_back(MPI_REQUEST_NULL));
    return pending;
  }

  std::shared_ptr<const detail::MpiSession> session_; ///< Keeps MPI usable.
};

} // namespace comm
} // namespace ansatz::core
