/// @file
/// Where the ghost values of vectors come from.
#pragma once

#include <ansatz/core/communication.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ansatz::linalg {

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
} // namespace ansatz::linalg
