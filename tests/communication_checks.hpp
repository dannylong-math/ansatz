// What every communication has to do, for any number of ranks.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <tuple>
#include <vector>

// The messages between this rank and every rank, itself included. Rank a sends a + 2 * b numbers
// to rank b, so the lengths differ in the two directions, and the message from 0 to 0 is empty.
struct AllToAll {
  AllToAll(int rank, int size, int offset) {
    for (int other = 0; other < size; ++other) {
      sent.emplace_back(count(rank, other), value(rank, other) + offset);
      received.emplace_back(count(other, rank), -1);
      expected.emplace_back(count(other, rank), value(other, rank) + offset);
    }
    for (int other = 0; other < size; ++other) {
      const auto i = static_cast<std::size_t>(other);
      neighbors.push_back({.rank = other, .send = sent[i], .receive = received[i]});
    }
  }

  static std::size_t count(int from, int to) {
    return static_cast<std::size_t>(from) + (2 * static_cast<std::size_t>(to));
  }
  static int value(int from, int to) { return (100 * from) + to; }

  std::vector<std::vector<int>> sent;
  std::vector<std::vector<int>> received;
  std::vector<std::vector<int>> expected;
  std::vector<ansatz::core::comm::Neighbor<int>> neighbors;
};

template <ansatz::core::Communication C>
void check_communication(const C& communication) {
  using namespace boost::ut;
  using namespace std::string_view_literals;
  using ansatz::core::comm::Neighbor;
  const int rank = communication.rank();
  const int size = communication.size();
  const int sum_of_numbers = size * (size + 1) / 2;  // 1 + 2 + ... + size

  tag("fn:ansatz::core::Communication") / "adds each number over all ranks"_test =
      [&]<class T>() {
        std::array numbers{static_cast<T>(rank + 1), static_cast<T>(-10 * (rank + 1)), T{1}};
        communication.sum(numbers);
        expect(that % numbers[0] == static_cast<T>(sum_of_numbers));
        expect(that % numbers[1] == static_cast<T>(-10 * sum_of_numbers));
        expect(that % numbers[2] == static_cast<T>(size));
      } | std::tuple<float, double, std::int32_t, std::int64_t>{};

  tag("fn:ansatz::core::Communication") / "finds the largest of each number over all ranks"_test =
      [&]<class T>() {
        std::array numbers{static_cast<T>(rank), static_cast<T>(-rank - 1)};
        communication.max(numbers);
        expect(that % numbers[0] == static_cast<T>(size - 1));
        expect(that % numbers[1] == T{-1});
      } | std::tuple<float, double, std::int32_t, std::int64_t>{};

  tag("fn:ansatz::core::Communication") / "a count of failures travels with a sum"_test = [&] {
    const bool failed = rank == size - 1;
    std::array numbers{0.5, failed ? 1.0 : 0.0};
    communication.sum(numbers);
    expect(that % numbers[0] == 0.5 * size);
    expect(that % numbers[1] == 1.0);
  };

  tag("fn:ansatz::core::Communication") / "reductions can be waited for later"_test = [&] {
    std::array sums{rank + 1};
    std::array largest{rank};
    auto pending_sums = communication.start_sum(sums);
    auto pending_largest = communication.start_max(largest);
    pending_largest.wait();
    pending_sums.wait();
    pending_sums.wait();  // does nothing
    expect(that % sums[0] == sum_of_numbers);
    expect(that % largest[0] == size - 1);
  };

  tag("fn:ansatz::core::Communication") / "exchanges messages with every rank"_test = [&] {
    AllToAll messages(rank, size, 0);
    communication.start_exchange(messages.neighbors).wait();
    expect(that % messages.received == messages.expected);
  };

  tag("fn:ansatz::core::Communication") / "keeps apart what is exchanged at the same time"_test =
      [&] {
        AllToAll first(rank, size, 0);
        AllToAll second(rank, size, 5000);
        auto pending_first = communication.start_exchange(first.neighbors);
        auto pending_second = communication.start_exchange(second.neighbors);
        pending_second.wait();
        pending_first.wait();
        expect(that % first.received == first.expected);
        expect(that % second.received == second.expected);
      };

  tag("fn:ansatz::core::Communication") / "messages to one rank arrive in their order"_test = [&] {
    struct Entry {
      double value;
      int position;
    };
    const int other = size - 1 - rank;
    const std::array sent{Entry{.value = 0.5, .position = 0}, Entry{.value = 1.5, .position = 1}};
    std::array<Entry, 2> received{};
    const std::array neighbors{
        Neighbor<Entry>{.rank = other,
                        .send = std::span(sent).first(1),
                        .receive = std::span(received).first(1)},
        Neighbor<Entry>{.rank = other,
                        .send = std::span(sent).last(1),
                        .receive = std::span(received).last(1)},
    };
    communication.start_exchange(neighbors).wait();
    expect(that % received[0].value == 0.5);
    expect(that % received[0].position == 0);
    expect(that % received[1].value == 1.5);
    expect(that % received[1].position == 1);
  };
}
