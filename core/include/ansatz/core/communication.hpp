/// @file
/// How the ranks of a run reach each other.
#pragma once

#include <ansatz/core/error.hpp>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ranges>
#include <span>
#include <string>
#include <type_traits>

namespace ansatz::core {

/// The ways to communicate. Each satisfies the concept `ansatz::core::Communication`.
namespace comm {

/// A number that can be combined over all ranks.
template <class T>
concept Reducible = std::same_as<T, float> || std::same_as<T, double> ||
                    std::same_as<T, std::int32_t> || std::same_as<T, std::int64_t>;

/// The numbers that a reduction combines and replaces, such as a `std::array`, a `std::vector` or
/// a `std::span`. A container has to be a variable, as its numbers may be needed after the call.
template <class R>
concept Numbers = std::ranges::contiguous_range<R> && std::ranges::sized_range<R> &&
                  std::ranges::borrowed_range<R> && Reducible<std::ranges::range_value_t<R>> &&
                  std::same_as<std::ranges::range_reference_t<R>, std::ranges::range_value_t<R>&>;

/// The messages between this rank and another one: one in each direction.
///
/// Either may be empty. The other rank has to expect as many numbers as this one sends.
///
/// List each rank once, with all numbers for it in one message. Several messages between the same
/// two ranks are matched by their order in the lists, which is easy to get wrong: at a periodic
/// border with two ranks, the left and the right neighbor are the same rank. If both ranks list
/// left before right, the ghost values of the two sides arrive swapped, and no check fails.
///
/// @tparam T Type of the numbers, or of any other object that can be copied byte by byte.
template <class T>
  requires std::is_trivially_copyable_v<T>
struct Neighbor {
  int rank;                ///< The other rank. It may be this one.
  std::span<const T> send; ///< What the other rank gets.
  std::span<T> receive;    ///< Where the message from the other rank goes.
};

/// A list of messages: a range of `ansatz::core::comm::Neighbor`.
template <class R>
concept Neighbors = std::ranges::forward_range<R> &&
                    requires(const std::ranges::range_value_t<R>& neighbor) {
                      []<class T>(const Neighbor<T>&) {}(neighbor);
                    };

} // namespace comm

/// A type that connects the ranks of a run.
///
/// - `rank()` is the number of this rank, from 0.
/// - `size()` is the number of ranks.
/// - `sum(numbers)` replaces each number by its sum over all ranks. All results travel in one
///   message, so put everything that is needed at the same time into one array. See
///   `comm::Numbers` for what it accepts.
/// - `max(numbers)` does the same with the largest value. A NaN of one rank may get lost, unlike
///   in a sum.
/// - `start_sum(numbers)` and `start_max(numbers)` do the same without waiting for the result.
/// - `start_exchange(neighbors)` sends and receives a list of messages, see `comm::Neighbor`, also
///   without waiting. List each rank once. A rank that does not exist is a fatal error.
/// - `end_run()` ends all ranks at once, as a failure. If it returns, this rank is aborted. It is
///   `static`, because the handler of uncaught errors calls it, which knows no object.
///
/// A communication may also have `node_ranks(which)`, through which ranks on the same computer use
/// memory together, as `comm::Mpi` does. Without it, `Sharing::shared_copy` means the same as
/// `Sharing::messages`.
///
/// Each function that starts something returns an object whose `wait()` returns once it is done.
/// Its destructor waits as well. Until then, the caller neither changes nor reads the numbers and
/// keeps them valid, but not the list of neighbors.
///
/// All ranks take part in every reduction, and all ranks start their reductions in the same
/// order. The same holds for the exchanges between two ranks. If one rank waits for a reduction at
/// once, as in `sum`, all do: it does not match `start_sum` on another rank.
///
/// To agree on whether a function failed on any rank, add a number to a sum that is needed
/// anyway: 1 on a rank where it failed, and 0 elsewhere.
///
/// ```cpp
/// std::array numbers{local_dot, failed ? 1.0 : 0.0};
/// communication.sum(numbers);
/// if (numbers[1] > 0) return core::recoverable(error, "failed on some ranks");
/// ```
template <class C>
concept Communication =
    std::move_constructible<C> && requires(const C& communication, std::span<double> numbers,
                                           std::span<const comm::Neighbor<double>> neighbors) {
      { communication.rank() } -> std::same_as<int>;
      { communication.size() } -> std::same_as<int>;
      communication.sum(numbers);
      communication.max(numbers);
      communication.start_sum(numbers).wait();
      communication.start_max(numbers).wait();
      communication.start_exchange(neighbors).wait();
      { C::end_run() } noexcept -> std::same_as<void>;
    };

namespace detail {

inline void check_rank(int rank, int size) {
  if (rank < 0 || rank >= size) {
    fatal("there is no rank " + std::to_string(rank) + " in a run of size " + std::to_string(size));
  }
}

// Both sides list the length of a message, so a difference is a mistake in the program.
inline void check_length(int from, std::size_t bytes, std::size_t expected) {
  if (bytes != expected) {
    fatal("rank " + std::to_string(from) + " sent " + std::to_string(bytes) +
          " bytes instead of " + std::to_string(expected));
  }
}

} // namespace detail

namespace comm {

/// A run with a single process. This is the default, and needs nothing but the standard library.
///
/// Everything is done at once, so there is never anything to wait for.
class Single {
public:
  /// Stands for something that is done already.
  struct Done {
    /// Does nothing.
    void wait() const noexcept {}
  };

  /// The number of this rank.
  ///
  /// @return Always 0.
  [[nodiscard]] static constexpr int rank() noexcept { return 0; }

  /// The number of ranks.
  ///
  /// @return Always 1.
  [[nodiscard]] static constexpr int size() noexcept { return 1; }

  /// Leaves the numbers as they are, which is their sum over one rank.
  template <Numbers R>
  static void sum(R&& /*numbers*/) noexcept {}

  /// Leaves the numbers as they are, which is their maximum over one rank.
  template <Numbers R>
  static void max(R&& /*numbers*/) noexcept {}

  /// Leaves the numbers as they are, like `sum`.
  ///
  /// @return Nothing to wait for.
  template <Numbers R>
  [[nodiscard]] static Done start_sum(R&& /*numbers*/) noexcept {
    return {};
  }

  /// Leaves the numbers as they are, like `max`.
  ///
  /// @return Nothing to wait for.
  template <Numbers R>
  [[nodiscard]] static Done start_max(R&& /*numbers*/) noexcept {
    return {};
  }

  /// Copies the messages of this rank to itself.
  ///
  /// @param neighbors The messages. Those that are sent and received must not overlap.
  /// @return Nothing to wait for.
  /// @throws FatalError if a neighbor is not rank 0, or expects another length than it gets.
  template <Neighbors R>
  [[nodiscard]] static Done start_exchange(const R& neighbors) {
    for (const auto& [rank, send, receive] : neighbors) {
      detail::check_rank(rank, size());
      detail::check_length(rank, send.size_bytes(), receive.size_bytes());
      std::ranges::copy(send, receive.begin());
    }
    return {};
  }

  /// Ends the program with `std::abort`, which stops a debugger at this place.
  [[noreturn]] static void end_run() noexcept { std::abort(); }
};

} // namespace comm
} // namespace ansatz::core
