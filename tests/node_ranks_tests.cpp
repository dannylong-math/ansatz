#include <boost/ut.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/node_ranks.hpp>

#include "pretended_nodes.hpp"

#include <unistd.h>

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
using core::detail::NodeRanks;

void pause(std::minstd_rand& random) {
  std::this_thread::sleep_for(std::chrono::microseconds(random() % 200));
}

// One number of each rank, in memory that all of them share.
struct SharedNumbers {
  const NodeRanks& node;
  std::shared_ptr<const core::detail::SharedMemory> memory = node.allocate(sizeof(int));
  int* numbers = static_cast<int*>(memory->data());

  int& own() { return numbers[node.rank()]; }
  // Copies the numbers of all ranks.
  auto start_copy(std::vector<int>& to) {
    return node.start_copy(memory, [this, &to] {
      to.assign(numbers, numbers + node.size());
    });
  }
  // Lets all ranks look at the numbers.
  auto start_read() { return node.start_read(memory); }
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
      "copies what the ranks had at the start"_test = [](int nodes) {
    const PretendedNodes run(nodes);
    const auto node = run.node_ranks();
    std::minstd_rand random(static_cast<unsigned>(run.rank() + 1));
    SharedNumbers a{*node};
    SharedNumbers b{*node};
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
  } | std::array{1, 2};

  // Some ranks wait for a copy first, and the others start something else first.
  tag("fn:ansatz::core::detail::NodeRanks::start_copy") / tag("slow") /
      "ranks may wait for a copy before or after anything else"_test = [](int nodes) {
    const PretendedNodes run(nodes);
    const auto node = run.node_ranks();
    std::minstd_rand random(static_cast<unsigned>(run.rank() + 1));
    std::array numbers{1.0};
    double received = 0;
    const std::array neighbors{core::comm::Neighbor<double>{
        .rank = run.size() - 1 - run.rank(), .send = numbers, .receive = {&received, 1}}};
    SharedNumbers a{*node};
    SharedNumbers b{*node};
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
  } | std::array{1, 2};

  tag("fn:ansatz::core::detail::NodeRanks::start_copy") /
      "a rank in a sum makes all copies that have started"_test = [] {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    SharedNumbers a{*node};
    SharedNumbers b{*node};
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
  };

  // If rank 0 made the second copy while it waits for its message, the others would believe that it
  // has made the first one, and change their numbers.
  tag("fn:ansatz::core::detail::NodeRanks::start_copy") /
      "a copy that waits for messages does not let the next one start"_test = [] {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    SharedNumbers a{*node};
    SharedNumbers b{*node};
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
    });
    const auto copy_b = b.start_copy(from_b);
    copy_a->wait();
    a.own() = -1;
    copy_b->wait();
    expect(that % from_a == a.expected(1));
    expect(that % from_b == b.expected(2));
  };

  // The memory ends together too, but before the copy on some ranks and after it on others.
  tag("fn:ansatz::core::detail::NodeRanks::start_copy") /
      "ranks may wait for a copy before or after other memory ends"_test = [] {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    SharedNumbers a{*node};
    auto other = node->allocate(1);
    a.own() = 500 + node->rank();
    std::vector<int> copied;
    const auto copy = a.start_copy(copied);
    if (run.rank() == 0) { copy->wait(); }
    other.reset();
    copy->wait();
    expect(that % copied == a.expected(5));
  };

  // The ranks end two reads in different orders, and then change their numbers at different times.
  tag("fn:ansatz::core::detail::NodeRanks::start_read") / tag("slow") /
      "nobody writes before all ranks have read"_test = [](int nodes) {
    const PretendedNodes run(nodes);
    const auto node = run.node_ranks();
    std::minstd_rand random(static_cast<unsigned>(run.rank() + 1));
    SharedNumbers a{*node};
    SharedNumbers b{*node};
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
  } | std::array{1, 2};

  // The copy is started later and made earlier than the read ends.
  tag("fn:ansatz::core::detail::NodeRanks::start_read") / tag("fn:ansatz::core::detail::NodeRanks::start_copy") /
      "a read goes on after a copy that was started with it"_test = [](int nodes) {
    const PretendedNodes run(nodes);
    const auto node = run.node_ranks();
    SharedNumbers a{*node};
    SharedNumbers b{*node};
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
  } | std::array{1, 2};

  // Some ranks write again at once, and the others start something else first. A copy that was
  // started before is made before, during or after the read.
  tag("fn:ansatz::core::detail::NodeRanks::start_read") / tag("slow") /
      "ranks may write again before or after anything else"_test = [](int nodes) {
    const PretendedNodes run(nodes);
    const auto node = run.node_ranks();
    std::minstd_rand random(static_cast<unsigned>(run.rank() + 1));
    std::array numbers{1.0};
    SharedNumbers a{*node};
    SharedNumbers b{*node};
    SharedNumbers c{*node};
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
  } | std::array{1, 2};

  tag("fn:ansatz::core::detail::NodeRanks::start_read") / "waits for the others when it is dropped"_test = [] {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    SharedNumbers a{*node};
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
  };

  tag("fn:ansatz::core::detail::NodeRanks::start_copy") / "is finished when it is dropped"_test = [] {
    const core::comm::Mpi run;
    const auto node = run.node_ranks();
    SharedNumbers a{*node};
    a.own() = 300 + node->rank();
    std::vector<int> copied;
    { const auto copy = a.start_copy(copied); }
    a.own() = -1;
    expect(that % copied == a.expected(3));
  };
};
}  // namespace
