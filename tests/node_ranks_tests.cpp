#include <boost/ut.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/node_ranks.hpp>

#include "pretended_nodes.hpp"

#include <unistd.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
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
