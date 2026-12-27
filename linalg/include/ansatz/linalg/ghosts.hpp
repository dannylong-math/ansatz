/// @file
/// Where the ghost values of vectors come from, and how they are exchanged.
#pragma once

#include <ansatz/core/backend.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/node_ranks.hpp>
#include <ansatz/core/ranks_in_step.hpp>

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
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

// What this rank reads from the memory of a neighbor, if both share it.
struct NeighborOnNode {
  int place = -1;                        // its number on the node, or -1 if it sends messages
  std::vector<core::LocalIndex> sources; // its owned entries that are ghost entries here
  core::LocalIndex first_ghost = 0;      // its first ghost entry that this rank owns
};

// The neighbors of a layout, checked and in order of their rank. Only for one size of the layout.
struct GhostPattern {
  core::LocalIndex owned = 0; // sizes of the layout that it was made for
  core::LocalIndex ghost = 0;
  std::vector<GhostNeighbor> neighbors;
  std::vector<NeighborOnNode> on_node; // for each of the neighbors
  std::size_t resizes = 0; // how often the size of the layout had changed before
  // Those on this node, by who reads values of whom when ghost values are refreshed, and when they are
  // combined.
  core::detail::NodeNeighbors when_refreshing{};
  core::detail::NodeNeighbors when_combining{};
  // Where a rank reads its ghost values if it does not copy them: for each, how many values behind
  // the first one of this rank it is. This is the same in all vectors over a layout, whatever their
  // type, and in all those of a basis. Found when it is first needed.
  mutable std::optional<std::vector<core::LocalIndex>> places{};
};

// What all copies of a layout share, so that vectors notice new neighbors.
struct LayoutGhosts {
  std::shared_ptr<const GhostPattern> pattern{}; // null as long as there are no neighbors
};

// Finds the places of the ghost values, once for each pattern.
[[nodiscard]] inline std::span<const core::LocalIndex>
find_ghost_places(const GhostPattern& pattern, const core::detail::NodeParts& parts,
                  core::LocalIndex components) {
  if (pattern.places) return *pattern.places;
  std::vector<core::LocalIndex>& places = pattern.places.emplace(
      static_cast<std::size_t>(pattern.ghost) * static_cast<std::size_t>(components));
  const core::LocalIndex here = parts.begins[static_cast<std::size_t>(parts.node->rank())];
  for (std::size_t i = 0; i < pattern.neighbors.size(); ++i) {
    const auto& [place, sources, first_ghost] = pattern.on_node[i];
    const core::IndexRange ghosts = pattern.neighbors[i].receive;
    if (ghosts.begin == ghosts.end) continue; // it only receives, and there may be no ghosts at all
    // Messages from other nodes go to the ghost entries of this rank.
    const bool is_on_node = place >= 0;
    const core::LocalIndex begin =
        is_on_node ? parts.begins[static_cast<std::size_t>(place)] - here : 0;
    auto next = places.begin() + std::ptrdiff_t{ghosts.begin - pattern.owned} * components;
    for (core::LocalIndex ghost = ghosts.begin; ghost < ghosts.end; ++ghost) {
      const core::LocalIndex entry =
          is_on_node ? sources[static_cast<std::size_t>(ghost - ghosts.begin)] : ghost;
      for (core::LocalIndex c = 0; c < components; ++c) *next++ = begin + entry * components + c;
    }
  }
  return places;
}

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

// Learns from the neighbors on this node where the values are that this rank reads. All ranks call
// it together. `node` is null if they share no memory.
template <core::Communication C>
[[nodiscard]] std::vector<NeighborOnNode>
find_neighbors_on_node(const C& communication, const core::detail::NodeRanks* node,
                       const std::vector<GhostNeighbor>& neighbors) {
  std::vector<NeighborOnNode> result(neighbors.size());
  if (node == nullptr) return result;
  // Each tells the other one its first ghost entry, and then the entries that it would send.
  std::vector<std::vector<core::LocalIndex>> told(neighbors.size());
  std::vector<std::vector<core::LocalIndex>> heard(neighbors.size());
  std::vector<core::comm::Neighbor<core::LocalIndex>> messages;
  for (std::size_t i = 0; i < neighbors.size(); ++i) {
    const auto& [rank, send, receive] = neighbors[i];
    result[i].place = node->find(rank);
    if (result[i].place < 0) continue;
    told[i].push_back(receive.begin);
    told[i].append_range(send);
    heard[i].resize(1 + static_cast<std::size_t>(receive.end - receive.begin));
    messages.push_back({rank, told[i], heard[i]});
  }
  communication.start_exchange(messages).wait();
  for (std::size_t i = 0; i < neighbors.size(); ++i) {
    if (heard[i].empty()) continue;
    result[i].first_ghost = heard[i].front();
    result[i].sources.assign(heard[i].begin() + 1, heard[i].end());
  }
  return result;
}

template <core::Communication C>
[[nodiscard]] std::shared_ptr<const GhostPattern>
make_ghost_pattern(const core::Shape& shape, std::size_t resizes, const C& communication,
                   const core::detail::NodeRanks* node, std::vector<GhostNeighbor> neighbors) {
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
  auto pattern = std::make_shared<GhostPattern>(shape.owned, shape.ghost, std::move(neighbors),
                                                std::vector<NeighborOnNode>(), resizes);
  check_received_entries(*pattern);
#ifndef NDEBUG
  check_both_sides(communication, pattern->neighbors);
#endif
  pattern->on_node = find_neighbors_on_node(communication, node, pattern->neighbors);
  for (std::size_t i = 0; i < pattern->neighbors.size(); ++i) {
    const auto& [rank, send, receive] = pattern->neighbors[i];
    const int place = pattern->on_node[i].place;
    if (place < 0) continue;
    if (receive.begin != receive.end) pattern->when_refreshing.sources.push_back(place);
    if (!send.empty()) pattern->when_refreshing.readers.push_back(place);
  }
  pattern->when_combining = {.sources = pattern->when_refreshing.readers,
                             .readers = pattern->when_refreshing.sources};
  return pattern;
}

[[noreturn]] inline void fail_change_in_exchange() {
  core::fatal("a vector was changed when other ranks may still read it: during an exchange of its "
              "ghost values, or through values() from before the exchange. Get them anew after it. To "
              "only read a vector that is not const, use std::as_const");
}

// A number that almost certainly differs once one of the values has other bits.
template <core::RealNumber T>
[[nodiscard]] std::uint64_t checksum(std::uint64_t start, std::span<const T> values) {
  using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
  constexpr std::uint64_t prime = 1099511628211U; // of the hash function FNV-1a
  for (const T value : values) {
    start = (start ^ std::bit_cast<Bits>(value)) * prime;
    start ^= start >> 32; // or two changes of a sign, which is the top bit, would cancel
  }
  return start;
}

// The same for the values of the entries that are sent to other ranks, or read by them.
template <core::RealNumber T>
[[nodiscard]] std::uint64_t checksum_of_sent(const GhostPattern& pattern, const T* values,
                                             std::size_t components) {
  std::uint64_t sum = 0;
  for (const GhostNeighbor& neighbor : pattern.neighbors) {
    for (const core::LocalIndex entry : neighbor.send) {
      const T* const first = values + (static_cast<std::size_t>(entry) * components);
      sum = checksum(sum, std::span<const T>(first, components));
    }
  }
  return sum;
}

} // namespace detail

/// An exchange of ghost values that was started, and may not be done yet.
///
/// `Vector::start_refresh_ghosts` and `Vector::start_combine_ghosts` return one. The vector has to
/// exist, and keep its size, until the exchange is done. It may be moved.
///
/// The one from `Vector::start_reading` is only done at its end. Until then, this rank may read
/// values of others.
///
/// @tparam T Type of the numbers.
/// @tparam C Type of the communication.
template <core::RealNumber T, core::Communication C>
class [[nodiscard]] GhostExchange {
public:
  /// Takes over what the other object waits for, which then has nothing to wait for.
  GhostExchange(GhostExchange&&) noexcept = default;
  GhostExchange& operator=(GhostExchange&&) = delete;

  /// Finishes the exchange if nobody did, as other ranks count on it.
  ~GhostExchange() {
    wait();
    if (fixed_ != nullptr && fixed_->reading != nullptr) fixed_->end_reading();
  }

  /// Returns once the ghost values, or the values combined with them, are there. Does nothing
  /// when called again.
  ///
  /// If ranks copy from shared memory, it also waits until the others have copied from this one.
  /// They do so at the latest when they next wait for other ranks, for this exchange or anything
  /// else, such as a sum. So each rank can wait in an order of its own. Only a program that calls MPI
  /// itself has to finish its exchanges before it waits there.
  ///
  /// @throws core::FatalError in builds with assertions, if the vector was changed in between
  ///   through values that somebody got before. Without this check, others may get the new values.
  void wait() {
    Work& work = fixed_ != nullptr ? *fixed_ : work_;
    if (work.is_exchanging == nullptr) return;
    if (work.reading != nullptr) {
      work.reading->wait();
      work.wait_for_messages();
      return; // the end of this object ends the exchange
    }
    work.finish();
    fixed_.reset();
  }

private:
  template <core::RealNumber, core::Backend, core::Communication>
  friend class Vector;

  /// A list of messages.
  using Messages = std::vector<core::comm::Neighbor<T>>;
  /// What the communication returns.
  using Pending = decltype(std::declval<const C&>().start_exchange(std::declval<Messages&>()));

  /// What is left to do.
  ///
  /// Ghost values are sent and received in place. The others are copied to or from a buffer. Ranks
  /// on the same node that share memory send nothing. They read the owned values, or the ghost
  /// values to combine, where they are.
  struct Work {
    std::shared_ptr<const detail::GhostPattern> pattern; ///< What is exchanged with whom.
    core::detail::NodeValues<T> values;                  ///< The values of the vector.
    std::size_t components;                              ///< How many values each entry has.
    std::optional<core::Combine> combine;                ///< Nothing if ghost values are replaced.
    std::shared_ptr<bool> is_exchanging; ///< Shared with the vector. Null once all is done.
    std::vector<T> buffer{};                             ///< Owned values, sent or received.
    std::optional<Pending> messages{};                   ///< Those between nodes, once started.
    /// Orders the copies between ranks that share memory. Empty if they do not.
    std::unique_ptr<core::detail::SharedCopy> copy{};
    /// Who may read the vector where it is. Null if ghost values are copied.
    core::detail::ArrayReaders* readers = nullptr;
    /// Orders reads and writes without copies. Null if ghost values are copied.
    std::unique_ptr<core::detail::SharedRead> reading{};
    std::uint64_t checksum_at_start = 0; ///< Of what others read. Unused without assertions.

    /// Starts to exchange the values.
    ///
    /// @param communication Connects the ranks.
    void start(const C& communication);

    /// Waits for the messages from other nodes.
    void wait_for_messages() {
      if (messages) messages->wait();
    }

    /// Waits for the other ranks, and takes their values.
    void finish();

    /// Takes the values of the other ranks. All of them have started.
    void take_values();

    /// Copies ghost values from their owners on this node.
    void copy_from_node();

    /// Says that this rank reads no more, and leaves the end of the others to the next change.
    void end_reading();

    /// The ranks to wait for.
    ///
    /// @return The neighbors on this node, which stay as they are if the layout gets others. Null if
    ///   all ranks wait for all.
    [[nodiscard]] std::shared_ptr<const core::detail::NodeNeighbors> neighbors_on_node() const {
      if (!values.uses_counters) return nullptr;
      return {pattern, combine ? &pattern->when_combining : &pattern->when_refreshing};
    }

    /// Computes a checksum of the values that other ranks read during the exchange.
    ///
    /// @return The checksum.
    [[nodiscard]] std::uint64_t checksum_of_read_values() const;

    /// Combines the ghost values of other ranks with the owned values, one rank after the other.
    ///
    /// @param how How they are combined.
    void combine_received(core::Combine how);

    /// The place of an entry on this rank.
    ///
    /// @param entry Its local index.
    /// @return Its first value.
    [[nodiscard]] T* at(core::LocalIndex entry) const {
      return values.own + (static_cast<std::size_t>(entry) * components);
    }

    /// The place of an entry on another rank of this node.
    ///
    /// @param place The number of the rank on the node.
    /// @param entry The local index there.
    /// @return Its first value.
    [[nodiscard]] const T* at(int place, core::LocalIndex entry) const {
      return values.of_rank(place) + (static_cast<std::size_t>(entry) * components);
    }
  };

  /// Starts to exchange the values of one vector.
  ///
  /// @param communication Connects the ranks.
  /// @param work What to exchange.
  GhostExchange(const C& communication, Work work) : work_(std::move(work)) {
    if (work_.values.node == nullptr) {
      work_.start(communication);
    } else {
      fixed_ = std::make_unique<Work>(std::move(work_));
      fixed_->start(communication);
    }
  }

  Work work_;
  /// Used instead if ranks share memory. A copy refers to it, and this object may move.
  std::unique_ptr<Work> fixed_;
};

// TODO: pack and unpack on the backend. An entry can be in a list twice, so adding needs care.
// TODO(benchmarks): keep the buffer for the next exchange instead of allocating it each time.
template <core::RealNumber T, core::Communication C>
void GhostExchange<T, C>::Work::start(const C& communication) {
  assert(!*is_exchanging && "a vector can only be in one exchange of ghost values at a time");
  core::detail::check_in_step(communication, combine ? core::detail::Step::combine
                                                     : core::detail::Step::refresh);
  const std::vector<GhostNeighbor>& neighbors = pattern->neighbors;
  std::size_t entries = 0;
  for (std::size_t i = 0; i < neighbors.size(); ++i) {
    if (pattern->on_node[i].place < 0) entries += neighbors[i].send.size();
  }
  buffer.resize(entries * components);

  Messages list;
  list.reserve(neighbors.size());
  T* next = buffer.data();
  for (std::size_t i = 0; i < neighbors.size(); ++i) {
    if (pattern->on_node[i].place >= 0) continue;
    const auto& [rank, send, receive] = neighbors[i];
    const std::span<T> packed(next, send.size() * components);
    if (!combine) {
      for (const core::LocalIndex entry : send) next = std::copy_n(at(entry), components, next);
    }
    next = packed.data() + packed.size();
    const std::span<T> ghosts(at(receive.begin),
                              static_cast<std::size_t>(receive.end - receive.begin) * components);
    list.push_back(combine ? core::comm::Neighbor<T>{rank, ghosts, packed}
                           : core::comm::Neighbor<T>{rank, packed, ghosts});
  }
  messages.emplace(communication.start_exchange(list));
  if (readers != nullptr) {
    reading = values.node->start_read(values.memory, neighbors_on_node());
  } else if (values.node != nullptr) {
    copy = values.node->start_copy(values.memory, [this] { take_values(); },
                                    neighbors_on_node());
  }
  *is_exchanging = true;
#ifndef NDEBUG
  checksum_at_start = checksum_of_read_values();
#endif
}

template <core::RealNumber T, core::Communication C> void GhostExchange<T, C>::Work::finish() {
  if (copy != nullptr) {
    copy->wait(); // calls take_values
  } else {
    take_values();
  }
  wait_for_messages();
#ifndef NDEBUG
  const bool is_unchanged = checksum_of_read_values() == checksum_at_start;
#endif
  if (combine) {
    // Only now, as other ranks on this node have read them until here. The new values change
    // nothing when they are combined again.
    std::fill(at(pattern->owned), at(pattern->owned + pattern->ghost),
              core::neutral_value<T>(*combine));
  }
  *is_exchanging = false;
  is_exchanging.reset();
#ifndef NDEBUG
  if (!is_unchanged) detail::fail_change_in_exchange();
#endif
}

template <core::RealNumber T, core::Communication C>
std::uint64_t GhostExchange<T, C>::Work::checksum_of_read_values() const {
  if (combine) {
    return detail::checksum(0, std::span<const T>(at(pattern->owned),
                                                  static_cast<std::size_t>(pattern->ghost) *
                                                      components));
  }
  return detail::checksum_of_sent<T>(*pattern, values.own, components);
}

template <core::RealNumber T, core::Communication C> void GhostExchange<T, C>::Work::end_reading() {
  reading->end();
  *is_exchanging = false;
  is_exchanging.reset();
  std::function<void()> check;
#ifndef NDEBUG
  check = [pattern = pattern, own = values.own, count = components, at_start = checksum_at_start] {
    if (detail::checksum_of_sent<T>(*pattern, own, count) != at_start) {
      detail::fail_change_in_exchange();
    }
  };
#endif
  readers->add(std::move(reading), std::move(check));
}

template <core::RealNumber T, core::Communication C>
void GhostExchange<T, C>::Work::take_values() {
  if (combine) {
    const core::Combine how = *combine;
    wait_for_messages(); // as all ranks are combined in order, those on other nodes among them
    combine_received(how);
  } else {
    copy_from_node(); // the messages go directly to the ghost entries
  }
}

template <core::RealNumber T, core::Communication C>
void GhostExchange<T, C>::Work::copy_from_node() {
  for (std::size_t i = 0; i < pattern->neighbors.size(); ++i) {
    const detail::NeighborOnNode& other = pattern->on_node[i];
    T* next = at(pattern->neighbors[i].receive.begin);
    for (const core::LocalIndex entry : other.sources) {
      next = std::copy_n(at(other.place, entry), components, next);
    }
  }
}

template <core::RealNumber T, core::Communication C>
void GhostExchange<T, C>::Work::combine_received(core::Combine how) {
  const bool add = how == core::Combine::add;
  const T* in_buffer = buffer.data();
  for (std::size_t i = 0; i < pattern->neighbors.size(); ++i) {
    const detail::NeighborOnNode& neighbor = pattern->on_node[i];
    const bool is_on_node = neighbor.place >= 0;
    const T* next = is_on_node ? at(neighbor.place, neighbor.first_ghost) : in_buffer;
    for (const core::LocalIndex entry : pattern->neighbors[i].send) {
      for (std::size_t c = 0; c < components; ++c) {
        T& value = at(entry)[c];
        const T other = *next++;
        if (add) {
          value += other;
        } else if (other > value || std::isnan(other)) { // std::max could lose a NaN
          value = other;
        }
      }
    }
    if (!is_on_node) in_buffer = next;
  }
}

} // namespace ansatz::linalg
