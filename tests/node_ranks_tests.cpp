#include <boost/ut.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/node_ranks.hpp>

#include "late_ranks.hpp"
#include "pretended_nodes.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::detail::NodeNeighbors;
using core::detail::NodeRanks;

// How ranks wait for each other: all for all with a barrier, or each for its neighbors with
// counters.
struct Way {
  int nodes;
  bool with_counters;
};
constexpr std::array ways{Way{1, false}, Way{2, false}, Way{1, true}, Way{2, true}};

// All ranks are neighbors. Null for a barrier.
std::shared_ptr<const NodeNeighbors> everybody(const NodeRanks& node, bool with_counters) {
  if (not with_counters) { return nullptr; }
  node.prepare_counters();
  std::vector<int> all(static_cast<std::size_t>(node.size()));
  std::ranges::iota(all, 0);
  return std::make_shared<const NodeNeighbors>(all, all);
}

void pause(std::minstd_rand& random) {
  std::this_thread::sleep_for(std::chrono::microseconds(random() % 200));
}

// One number of each rank, in memory that all of them share.
struct SharedNumbers {
  const NodeRanks& node;
  std::shared_ptr<const NodeNeighbors> neighbors = nullptr;
  std::shared_ptr<const core::detail::SharedMemory> memory = node.allocate(sizeof(int));
  int* numbers = static_cast<int*>(memory->data());

  int& own() { return numbers[node.rank()]; }
  // Copies the numbers of all ranks.
  auto start_copy(std::vector<int>& to) {
    return node.start_copy(memory, [this, &to] {
      to.assign(numbers, numbers + node.size());
    }, neighbors);
  }
  // Lets all ranks look at the numbers.
  auto start_read() { return node.start_read(memory, neighbors); }
  [[nodiscard]] std::vector<int> now() const { return {numbers, numbers + node.size()}; }
  // One number for each rank, from a number that all of them know.
  [[nodiscard]] std::vector<int> expected(int number) const {
    std::vector<int> all(static_cast<std::size_t>(node.size()));
    std::ranges::iota(all, 100 * number);
    return all;
  }
};

const suite<"ranks of a node"> node_ranks_suite = [] {
  tag("fn:ansatz::core::comm::Mpi::node_ranks") / "all ranks of a computer are on one node"_test = [] {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    expect(that % node->size() == run.size());
    expect(that % node->rank() == run.rank());
  };

  tag("fn:ansatz::core::detail::NodeRanks::find") / "tells which ranks are on this node"_test = [] {
    constexpr int nodes = 2;
    const PretendedNodes run(nodes);
    const auto node = run.node_ranks();
    for (int other = 0; other != run.size(); ++other) {
      const bool is_here = other % nodes == run.rank() % nodes;
      const int place = is_here ? other / nodes : -1;
      expect(that % node->find(other) == place) << "other=" << other;
    }
    expect(that % node->find(run.rank()) == node->rank());
  };

  tag("fn:ansatz::core::detail::NodeRanks::gather") / "gives every rank the numbers of all"_test = [] {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    std::vector<std::uint64_t> want(static_cast<std::size_t>(run.size()));
    std::ranges::iota(want, std::uint64_t{1} << 40);
    expect(that % node->gather(want[static_cast<std::size_t>(run.rank())]) == want);
  };

  tag("fn:ansatz::core::detail::NodeRanks::allocate") / "the memory starts with a page"_test = [] {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    const auto page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
    for (const std::size_t bytes : {std::size_t{0}, std::size_t{8}, std::size_t{100'000}}) {
      const auto memory = node->allocate(run.rank() == 0 ? 0 : bytes);
      expect(that % (reinterpret_cast<std::uintptr_t>(memory->data()) % page) == 0U);
    }
  };

  // The ranks wait for two copies in different orders, and change their numbers right after it.
  tag("fn:ansatz::core::detail::NodeRanks::start_copy") / tag("slow") /
      "copies what the ranks had at the start"_test = [](const Way& way) {
    const PretendedNodes run(way.nodes);
    const auto node = run.node_ranks();
    const auto all_ranks = everybody(*node, way.with_counters);
    std::minstd_rand random(static_cast<unsigned>(run.rank() + 1));
    SharedNumbers a{*node, all_ranks};
    SharedNumbers b{*node, all_ranks};
    for (int step = 0; step < 200; ++step) {
      std::vector<int> from_a;
      std::vector<int> from_b;
      pause(random);
      a.own() = (100 * step) + node->rank();
      auto copy_a = a.start_copy(from_a);
      pause(random);
      b.own() = (100 * (step + 7)) + node->rank();
      auto copy_b = b.start_copy(from_b);
      pause(random);
      const bool a_first = random() % 2 == 0;
      (a_first ? copy_a : copy_b)->wait();
      (a_first ? a : b).own() = -1;
      pause(random);
      (a_first ? copy_b : copy_a)->wait();
      (a_first ? b : a).own() = -1;
      expect(that % from_a == a.expected(step)) << "step=" << step;
      expect(that % from_b == b.expected(step + 7)) << "step=" << step;
    }
  } | ways;

  // Some ranks wait for a copy first, and the others start something else first.
  tag("fn:ansatz::core::detail::NodeRanks::start_copy") / tag("slow") /
      "ranks may wait for a copy before or after anything else"_test = [](const Way& way) {
    const PretendedNodes run(way.nodes);
    const auto node = run.node_ranks();
    const auto all_ranks = everybody(*node, way.with_counters);
    std::minstd_rand random(static_cast<unsigned>(run.rank() + 1));
    std::array numbers{1.0};
    double received = 0;
    const std::array neighbors{core::comm::Neighbor<double>{
        .rank = run.size() - 1 - run.rank(), .send = numbers, .receive = {&received, 1}}};
    SharedNumbers a{*node, all_ranks};
    SharedNumbers b{*node, all_ranks};
    std::vector<int> from_b;
    std::unique_ptr<core::detail::SharedCopy> copy_b;
    const std::vector<std::function<void()>> something_else{
        [&] { run.sum(numbers); },
        [&] { run.start_max(numbers).wait(); },
        [&] { run.start_exchange(neighbors).wait(); },
        [&] { (void)node->gather(1); },
        [&] { (void)node->allocate(1); },
        [&] { copy_b = b.start_copy(from_b); },
    };
    for (int step = 0; step < 20; ++step) {
      b.own() = (100 * step) + node->rank();
      for (std::size_t i = 0; i < something_else.size(); ++i) {
        std::vector<int> from_a;
        a.own() = (100 * step) + node->rank();
        const auto copy_a = a.start_copy(from_a);
        const auto finish = [&] {
          pause(random);
          copy_a->wait();
          a.own() = -1;
        };
        const bool waits_first = random() % 2 == 0;
        if (waits_first) { finish(); }
        something_else[i]();
        if (not waits_first) { finish(); }
        expect(that % from_a == a.expected(step)) << "step=" << step << "i=" << i;
      }
      copy_b->wait();
      expect(that % from_b == b.expected(step)) << "step=" << step;
    }
  } | ways;

  tag("fn:ansatz::core::detail::NodeRanks::start_copy") /
      "a rank in a sum makes all copies that have started"_test = [](bool with_counters) {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    const auto all_ranks = everybody(*node, with_counters);
    SharedNumbers a{*node, all_ranks};
    SharedNumbers b{*node, all_ranks};
    a.own() = 100 + node->rank();
    b.own() = 200 + node->rank();
    std::vector<int> from_a;
    std::vector<int> from_b;
    const auto copy_a = a.start_copy(from_a);
    const auto copy_b = b.start_copy(from_b);
    std::array numbers{1.0};
    // The copy that rank 0 waits for is the second one, and the others are already in the sum.
    if (run.rank() == 0) { copy_b->wait(); }
    run.sum(numbers);
    copy_b->wait();
    copy_a->wait();
    expect(that % numbers[0] == run.size());
    expect(that % from_a == a.expected(1));
    expect(that % from_b == b.expected(2));
  } | std::array{false, true};

  // If rank 0 made the second copy while it waits for its message, the others would believe that it
  // has made the first one, and change their numbers.
  tag("fn:ansatz::core::detail::NodeRanks::start_copy") /
      "a copy that waits for messages does not let the next one start"_test = [](bool with_counters) {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    const auto all_ranks = everybody(*node, with_counters);
    SharedNumbers a{*node, all_ranks};
    SharedNumbers b{*node, all_ranks};
    a.own() = 100 + node->rank();
    b.own() = 200 + node->rank();
    const std::array sent{1.0};
    std::array received{0.0};
    std::vector<core::comm::Neighbor<double>> neighbors;
    if (run.rank() == 0) { neighbors.push_back({.rank = 0, .send = sent, .receive = received}); }
    auto messages = run.start_exchange(neighbors);
    std::vector<int> from_a;
    std::vector<int> from_b;
    const auto copy_a = node->start_copy(a.memory, [&] {
      messages.wait();
      std::this_thread::sleep_for(std::chrono::milliseconds(run.rank() == 0 ? 20 : 0));
      from_a.assign(a.numbers, a.numbers + node->size());
    }, all_ranks);
    const auto copy_b = b.start_copy(from_b);
    copy_a->wait();
    a.own() = -1;
    copy_b->wait();
    expect(that % from_a == a.expected(1));
    expect(that % from_b == b.expected(2));
  } | std::array{false, true};

  // The memory ends together too, but before the copy on some ranks and after it on others.
  tag("fn:ansatz::core::detail::NodeRanks::start_copy") /
      "ranks may wait for a copy before or after other memory ends"_test = [](bool with_counters) {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    const auto all_ranks = everybody(*node, with_counters);
    SharedNumbers a{*node, all_ranks};
    auto other = node->allocate(1);
    a.own() = 500 + node->rank();
    std::vector<int> copied;
    const auto copy = a.start_copy(copied);
    if (run.rank() == 0) { copy->wait(); }
    other.reset();
    copy->wait();
    expect(that % copied == a.expected(5));
  } | std::array{false, true};

  // The ranks end two reads in different orders, and then change their numbers at different times.
  tag("fn:ansatz::core::detail::NodeRanks::start_read") / tag("slow") /
      "nobody writes before all ranks have read"_test = [](const Way& way) {
    const PretendedNodes run(way.nodes);
    const auto node = run.node_ranks();
    const auto all_ranks = everybody(*node, way.with_counters);
    std::minstd_rand random(static_cast<unsigned>(run.rank() + 1));
    SharedNumbers a{*node, all_ranks};
    SharedNumbers b{*node, all_ranks};
    for (int step = 0; step < 200; ++step) {
      a.own() = (100 * step) + node->rank();
      auto read_a = a.start_read();
      pause(random);
      b.own() = (100 * (step + 7)) + node->rank();
      auto read_b = b.start_read();
      const bool a_first = random() % 2 == 0;
      (a_first ? read_a : read_b)->wait();
      (a_first ? read_b : read_a)->wait();
      pause(random);
      expect(that % a.now() == a.expected(step)) << "step=" << step;
      expect(that % b.now() == b.expected(step + 7)) << "step=" << step;
      const bool a_ends_first = random() % 2 == 0;
      (a_ends_first ? read_a : read_b)->end();
      pause(random);
      expect(that % (a_ends_first ? b : a).now() ==
             (a_ends_first ? b.expected(step + 7) : a.expected(step))) << "step=" << step;
      (a_ends_first ? read_b : read_a)->end();
      const bool writes_a_first = random() % 2 == 0;
      (writes_a_first ? read_a : read_b)->wait_for_readers();
      (writes_a_first ? a : b).own() = -1;
      pause(random);
      (writes_a_first ? read_b : read_a)->wait_for_readers();
      (writes_a_first ? b : a).own() = -1;
    }
  } | ways;

  // The copy is started later and made earlier than the read ends.
  tag("fn:ansatz::core::detail::NodeRanks::start_read") / tag("fn:ansatz::core::detail::NodeRanks::start_copy") /
      "a read goes on after a copy that was started with it"_test = [](const Way& way) {
    const PretendedNodes run(way.nodes);
    const auto node = run.node_ranks();
    const auto all_ranks = everybody(*node, way.with_counters);
    SharedNumbers a{*node, all_ranks};
    SharedNumbers b{*node, all_ranks};
    for (int step = 0; step < 3; ++step) {
      a.own() = (100 * step) + node->rank();
      b.own() = a.own();
      std::vector<int> from_b;
      const auto read_a = a.start_read();
      const auto copy_b = b.start_copy(from_b);
      copy_b->wait();
      read_a->wait();
      if (node->rank() == 0) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); }
      expect(that % a.now() == a.expected(step));
      expect(that % from_b == b.expected(step));
      read_a->end();
      read_a->wait_for_readers();
      a.own() = -1;
    }
  } | ways;

  // Some ranks write again at once, and the others start something else first. A copy that was
  // started before is made before, during or after the read.
  tag("fn:ansatz::core::detail::NodeRanks::start_read") / tag("slow") /
      "ranks may write again before or after anything else"_test = [](const Way& way) {
    const PretendedNodes run(way.nodes);
    const auto node = run.node_ranks();
    const auto all_ranks = everybody(*node, way.with_counters);
    std::minstd_rand random(static_cast<unsigned>(run.rank() + 1));
    std::array numbers{1.0};
    SharedNumbers a{*node, all_ranks};
    SharedNumbers b{*node, all_ranks};
    SharedNumbers c{*node, all_ranks};
    const std::vector<std::function<void()>> something_else{
        [&] { run.sum(numbers); },
        [&] { run.start_max(numbers).wait(); },
        [&] { (void)node->gather(1); },
        [&] { (void)node->allocate(1); },
        [&] {
          c.own() = node->rank();
          const auto read_c = c.start_read();
          read_c->wait();
          pause(random);
          expect(that % c.now() == c.expected(0));
        },
    };
    for (int step = 0; step < 20; ++step) {
      for (std::size_t i = 0; i < something_else.size(); ++i) {
        std::vector<int> from_b;
        b.own() = (100 * step) + node->rank();
        const auto copy_b = b.start_copy(from_b);
        a.own() = (100 * step) + node->rank();
        const auto read_a = a.start_read();
        const unsigned when = random() % 3;
        if (when == 0) { copy_b->wait(); }
        read_a->wait();
        pause(random);
        expect(that % a.now() == a.expected(step)) << "step=" << step << "i=" << i;
        read_a->end();
        const auto write = [&] {
          pause(random);
          read_a->wait_for_readers();
          a.own() = -1;
        };
        const bool writes_first = random() % 2 == 0;
        if (writes_first) { write(); }
        if (when == 1) { copy_b->wait(); }
        something_else[i]();
        if (not writes_first) { write(); }
        copy_b->wait();
        expect(that % from_b == b.expected(step)) << "step=" << step << "i=" << i;
      }
    }
  } | ways;

  tag("fn:ansatz::core::detail::NodeRanks::start_read") / "waits for the others when it is dropped"_test = [](bool with_counters) {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    const auto all_ranks = everybody(*node, with_counters);
    SharedNumbers a{*node, all_ranks};
    a.own() = 300 + node->rank();
    {
      const auto read = a.start_read();
      if (run.rank() != 0) {
        read->wait();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        expect(that % a.now() == a.expected(3));
      }
    }
    expect(that % a.own() == 300 + node->rank());
    a.own() = -1;
  } | std::array{false, true};

  tag("fn:ansatz::core::detail::NodeRanks::start_copy") / "is finished when it is dropped"_test = [](bool with_counters) {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    const auto all_ranks = everybody(*node, with_counters);
    SharedNumbers a{*node, all_ranks};
    a.own() = 300 + node->rank();
    std::vector<int> copied;
    { const auto copy = a.start_copy(copied); }
    a.own() = -1;
    expect(that % copied == a.expected(3));
  } | std::array{false, true};

  // All ranks create them together, but some of them wait for the copy first.
  tag("fn:ansatz::core::detail::NodeRanks::prepare_counters") /
      "ranks may wait for a copy before or after they create counters"_test = [](bool with_counters) {
    const PretendedNodes run(1);
    const auto node = run.node_ranks();
    // With counters, this copy uses those that exist already. The second call must not replace them.
    SharedNumbers a{*node, everybody(*node, with_counters)};
    a.own() = 600 + node->rank();
    std::vector<int> copied;
    const auto copy = a.start_copy(copied);
    if (run.rank() == 0) { copy->wait(); }
    node->prepare_counters();
    copy->wait();
    expect(that % copied == a.expected(6));
  } | std::array{false, true};

  // The last two ranks start only once all others are done, which are neighbors of nobody else.
  tag("fn:ansatz::core::detail::NodeRanks::start_copy") / tag("fn:ansatz::core::detail::NodeRanks::start_read") /
      "with counters, nobody waits for a rank that is not a neighbor"_test = [] {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    node->prepare_counters();
    const int other = run.rank() % 2 == 0 ? std::min(run.rank() + 1, run.size() - 1) : run.rank() - 1;
    const std::vector pair{other};
    SharedNumbers a{*node, std::make_shared<const NodeNeighbors>(pair, pair)};
    LateRanks late(run, 2);
    if (late.is_late()) { late.wait_for_others(); }
    for (int step = 0; step < 3; ++step) {
      a.own() = (100 * step) + node->rank();
      std::vector<int> copied;
      a.start_copy(copied)->wait();
      expect(that % copied[static_cast<std::size_t>(other)] == (100 * step) + other);
      a.own() = (100 * step) + 50 + node->rank();
      const auto read = a.start_read();
      read->wait();
      expect(that % a.numbers[other] == (100 * step) + 50 + other);
      read->end();
      read->wait_for_readers();
    }
    if (not late.is_late()) { late.tell_done(); }
  };

  // Ranks can read from others that do not read from them, or from themselves, or do nothing.
  tag("fn:ansatz::core::detail::NodeRanks::start_copy") / tag("fn:ansatz::core::detail::NodeRanks::start_read") /
      tag("slow") / "the neighbors may be others each time"_test = [](int nodes) {
    const PretendedNodes run(nodes);
    const auto node = run.node_ranks();
    node->prepare_counters();
    std::minstd_rand all(static_cast<unsigned>(nodes));  // the same on all ranks
    std::minstd_rand own(static_cast<unsigned>(run.rank() + 1));
    std::array vectors{SharedNumbers{*node}, SharedNumbers{*node}};
    std::array<std::unique_ptr<core::detail::SharedRead>, 2> reads;
    for (int step = 0; step < 500; ++step) {
      NodeNeighbors neighbors;
      for (int to = 0; to < node->size(); ++to) {
        for (int from = 0; from < node->size(); ++from) {
          if (all() % 3 != 0) { continue; }
          if (to == node->rank()) { neighbors.sources.push_back(from); }
          if (from == node->rank()) { neighbors.readers.push_back(to); }
        }
      }
      const std::size_t k = all() % 2;
      SharedNumbers& a = vectors[k];
      a.neighbors = std::make_shared<const NodeNeighbors>(neighbors);
      if (reads[k] != nullptr) { reads[k]->wait_for_readers(); }
      a.own() = (100 * step) + node->rank();
      const auto check = [&] {
        for (const int from : neighbors.sources) {
          expect(that % a.numbers[from] == (100 * step) + from) << "step=" << step;
        }
      };
      if (all() % 2 == 0) {
        const auto copy = node->start_copy(a.memory, check, a.neighbors);
        pause(own);
        copy->wait();
        reads[k].reset();
      } else {
        reads[k] = a.start_read();
        reads[k]->wait();
        pause(own);
        check();
        reads[k]->end();
        if (own() % 2 == 0) { continue; }  // changes it at the next step
        reads[k]->wait_for_readers();
      }
      a.own() = -1;
    }
    expect(true);  // for ranks that never read
  } | std::array{1, 2};

  // The other ranks can only finish what was started first if this one takes part in it, although it
  // waits for something else already.
  tag("fn:ansatz::core::detail::NodeRanks::start_copy") / tag("fn:ansatz::core::detail::NodeRanks::start_read") /
      "messages and sums go on while a rank waits"_test = [](const Way& way) {
    const PretendedNodes run(way.nodes);
    const auto node = run.node_ranks();
    SharedNumbers a{*node, everybody(*node, way.with_counters)};
    const std::vector<double> sent(1'000'000, run.rank());  // too much to be sent in advance
    std::vector<double> received(sent.size());
    const int other = (run.rank() + 1) % run.size();
    const int before = (run.rank() + run.size() - 1) % run.size();
    std::vector<core::comm::Neighbor<double>> neighbors{{.rank = other, .send = sent, .receive = {}}};
    if (other == before) {
      neighbors.front().receive = received;
    } else {
      neighbors.push_back({.rank = before, .send = {}, .receive = received});
    }
    const bool waits_first = run.rank() == 0;
    const auto check = [&](const auto& start_something, int step) {
      auto something = start_something();
      if (waits_first) { something.wait(); }
      a.own() = (100 * step) + node->rank();
      std::vector<int> copied;
      a.start_copy(copied)->wait();
      expect(that % copied == a.expected(step));
      const auto read = a.start_read();
      read->wait();
      read->end();
      read->wait_for_readers();
      something.wait();
    };
    std::array numbers{1.0};
    check([&] { return run.start_sum(numbers); }, 1);
    check([&] { return run.start_exchange(neighbors); }, 2);
    expect(that % numbers[0] == run.size());
    expect(that % received.back() == before);
  } | ways;
};
}  // namespace
