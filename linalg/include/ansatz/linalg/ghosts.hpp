/// @file
/// Where the ghost values of vectors come from, and how they are exchanged.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/ranks_in_step.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ansatz::linalg {

template <core::RealNumber T, core::Backend B, core::Communication C>
class Vector;

/// The entries of a vector that this rank shares with another one.
///
/// `receive` lists the entries of `send` on the other rank here, in the same order, and the other
/// way round. An entry that the other rank has several ghosts of is in `send` several times.
///
/// The rank may be this one, at a periodic border.
struct GhostNeighbor {
  int rank;                           ///< The other rank.
  std::vector<core::LocalIndex> send; ///< Owned entries that are ghost entries of the other rank.
  core::IndexRange receive;           ///< Ghost entries that the other rank owns.
};

namespace detail {

// The neighbors of a layout, checked and in order of their rank.
struct GhostPattern {
  core::LocalIndex owned = 0; // sizes of the layout that it was made for
  core::LocalIndex ghost = 0;
  std::vector<GhostNeighbor> neighbors;
};

inline void check_sent_entries(const GhostNeighbor& neighbor, core::LocalIndex owned) {
  for (const core::LocalIndex entry : neighbor.send) {
    if (entry < 0 || entry >= owned) {
      core::fatal("entry " + std::to_string(entry) + " is sent to rank " +
                  std::to_string(neighbor.rank) + ", but this rank owns only " +
                  std::to_string(owned) + " entries");
    }
  }
}

// Without a gap, no ghost value can stay out of date unnoticed.
inline void check_received_entries(const GhostPattern& pattern) {
  std::vector<core::IndexRange> ranges;
  for (const GhostNeighbor& neighbor : pattern.neighbors) {
    if (neighbor.receive.begin != neighbor.receive.end) ranges.push_back(neighbor.receive);
  }
  std::ranges::sort(ranges, {}, &core::IndexRange::begin);
  core::LocalIndex next = pattern.owned;
  const core::LocalIndex end = pattern.owned + pattern.ghost;
  bool fits = true;
  for (const core::IndexRange& range : ranges) {
    fits = fits && range.begin == next && range.end > range.begin;
    next = range.end;
  }
  if (!fits || next != end) {
    core::fatal("the neighbors do not provide each of the ghost entries " +
                std::to_string(pattern.owned) + " to " + std::to_string(end - 1) +
                " exactly once");
  }
}

// Compares what the ranks send to each other with what they expect. Otherwise a rank that is
// listed on one side only would make an exchange wait forever. All ranks call it together.
template <core::Communication C>
void check_both_sides(const C& communication, const std::vector<GhostNeighbor>& neighbors) {
  // Two differences for each rank between what it is sent and what it expects: how many entries,
  // and how many with each counted as often as the number of the sender, from 1. The second
  // notices most cases in which the entries come from another rank than expected.
  const auto ranks = static_cast<std::size_t>(communication.size());
  std::vector<std::int64_t> differences(2 * ranks);
  const auto count = [&](int to, int from, std::int64_t entries) {
    differences[static_cast<std::size_t>(to)] += entries;
    differences[ranks + static_cast<std::size_t>(to)] += entries * (from + 1);
  };
  const int here = communication.rank();
  for (const auto& [other, send, receive] : neighbors) {
    count(other, here, std::ssize(send));
    count(here, other, std::int64_t{receive.begin} - receive.end);
  }
  core::detail::check_in_step(communication, core::detail::Step::layout);
  communication.sum(differences);
  for (std::size_t rank = 0; rank < ranks; ++rank) {
    if (differences[rank] != 0 || differences[ranks + rank] != 0) {
      core::fatal("the neighbors of rank " + std::to_string(rank) +
                  " do not fit: it expects other ghost entries than the ranks send to it");
    }
  }
}

template <core::Communication C>
[[nodiscard]] std::shared_ptr<const GhostPattern>
make_ghost_pattern(const core::Shape& shape, const C& communication,
                   std::vector<GhostNeighbor> neighbors) {
  // A rank without anything to exchange may be listed on one side only, and is not waited for.
  std::erase_if(neighbors, [](const GhostNeighbor& neighbor) {
    return neighbor.send.empty() && neighbor.receive.begin == neighbor.receive.end;
  });
  std::ranges::sort(neighbors, {}, &GhostNeighbor::rank);
  for (const GhostNeighbor& neighbor : neighbors) {
    core::detail::check_rank(neighbor.rank, communication.size());
    check_sent_entries(neighbor, shape.owned);
  }
  const auto twice = std::ranges::adjacent_find(neighbors, {}, &GhostNeighbor::rank);
  if (twice != neighbors.end()) {
    core::fatal("rank " + std::to_string(twice->rank) + " is listed twice as a neighbor");
  }
  auto pattern = std::make_shared<GhostPattern>(shape.owned, shape.ghost, std::move(neighbors));
  check_received_entries(*pattern);
#ifndef NDEBUG
  check_both_sides(communication, pattern->neighbors);
#endif
  return pattern;
}

} // namespace detail

/// An exchange of ghost values that was started, and may not be done yet.
///
/// `Vector::start_refresh_ghosts` and `Vector::start_combine_ghosts` return one. The vector has to
/// exist, and keep its size, until the exchange is done. It may be moved.
///
/// @tparam T Type of the numbers.
/// @tparam C Type of the communication.
template <core::RealNumber T, core::Communication C>
class [[nodiscard]] GhostExchange {
public:
  /// Takes over what the other object waits for.
  ///
  /// @param other The exchange, which then has nothing to wait for.
  GhostExchange(GhostExchange&& other) noexcept
      : pattern_(std::move(other.pattern_)), values_(other.values_), components_(other.components_),
        combine_(other.combine_), buffer_(std::move(other.buffer_)),
        pending_(std::move(other.pending_)), is_exchanging_(std::move(other.is_exchanging_)) {
    other.pending_.reset();
  }
  GhostExchange& operator=(GhostExchange&&) = delete;

  /// Finishes the exchange if nobody did, as other ranks count on it.
  ~GhostExchange() { wait(); }

  /// Returns once the ghost values, or the values combined with them, are there. Does nothing
  /// when called again.
  void wait() {
    if (!pending_) return;
    pending_->wait();
    pending_.reset();
    *is_exchanging_ = false;
    if (combine_) combine_received(*combine_);
  }

private:
  template <core::RealNumber, core::Backend, core::Communication>
  friend class Vector;

  /// A list of messages.
  using Messages = std::vector<core::comm::Neighbor<T>>;
  /// What the communication returns.
  using Pending = decltype(std::declval<const C&>().start_exchange(std::declval<Messages&>()));

  /// Starts to exchange the values of one vector.
  ///
  /// Ghost values are sent and received in place. The others are copied to or from a buffer.
  ///
  /// @param communication Connects the ranks.
  /// @param pattern What to exchange with whom.
  /// @param values The values of the vector.
  /// @param components How many values each entry has.
  /// @param is_exchanging Whether an exchange of the vector is on its way. Set to true until this
  ///   one is done.
  /// @param combine How ghost values change those of the owner, or nothing if the owner's values
  ///   replace them.
  // TODO: pack and unpack on the backend. An entry can be in a list twice, so adding needs care.
  // TODO(benchmarks): keep the buffer for the next exchange instead of allocating it each time.
  GhostExchange(const C& communication, std::shared_ptr<const detail::GhostPattern> pattern,
                T* values, core::LocalIndex components, std::shared_ptr<bool> is_exchanging,
                std::optional<core::Combine> combine)
      : pattern_(std::move(pattern)), values_(values),
        components_(static_cast<std::size_t>(components)), combine_(combine),
        is_exchanging_(std::move(is_exchanging)) {
    assert(!*is_exchanging_ && "a vector can only be in one exchange of ghost values at a time");
    core::detail::check_in_step(communication, combine_ ? core::detail::Step::combine
                                                        : core::detail::Step::refresh);
    std::size_t entries = 0;
    for (const GhostNeighbor& neighbor : pattern_->neighbors) entries += neighbor.send.size();
    buffer_.resize(entries * components_);

    Messages messages;
    messages.reserve(pattern_->neighbors.size());
    T* next = buffer_.data();
    for (const auto& [rank, send, receive] : pattern_->neighbors) {
      const std::span<T> packed(next, send.size() * components_);
      if (!combine_) {
        for (const core::LocalIndex entry : send) next = std::copy_n(at(entry), components_, next);
      }
      next = packed.data() + packed.size();
      const std::span<T> ghosts(at(receive.begin),
                                static_cast<std::size_t>(receive.end - receive.begin) * components_);
      messages.push_back(combine_ ? core::comm::Neighbor<T>{rank, ghosts, packed}
                                  : core::comm::Neighbor<T>{rank, packed, ghosts});
    }
    pending_.emplace(communication.start_exchange(messages));
    *is_exchanging_ = true;
  }

  /// The place of an entry.
  ///
  /// @param entry Its local index.
  /// @return Its first value.
  [[nodiscard]] T* at(core::LocalIndex entry) const {
    return values_ + (static_cast<std::size_t>(entry) * components_);
  }

  /// Combines what arrived with the owned values, one rank after the other, and leaves ghost
  /// values that change nothing when they are combined again.
  ///
  /// @param combine How they are combined.
  void combine_received(core::Combine combine) {
    const bool add = combine == core::Combine::add;
    const T* next = buffer_.data();
    for (const GhostNeighbor& neighbor : pattern_->neighbors) {
      for (const core::LocalIndex entry : neighbor.send) {
        for (std::size_t c = 0; c < components_; ++c) {
          T& value = at(entry)[c];
          const T other = *next++;
          if (add) {
            value += other;
          } else if (other > value || std::isnan(other)) { // std::max could lose a NaN
            value = other;
          }
        }
      }
    }
    std::fill(at(pattern_->owned), at(pattern_->owned + pattern_->ghost),
              core::neutral_value<T>(combine));
  }

  std::shared_ptr<const detail::GhostPattern> pattern_; ///< What is exchanged with whom.
  T* values_;                                           ///< The values of the vector.
  std::size_t components_;                              ///< How many values each entry has.
  std::optional<core::Combine> combine_;                ///< Nothing if ghost values are replaced.
  std::vector<T> buffer_;                               ///< Owned values, sent or received.
  std::optional<Pending> pending_;                      ///< Empty once the exchange is done.
  std::shared_ptr<bool> is_exchanging_;                 ///< Shared with the vector.
};

} // namespace ansatz::linalg
