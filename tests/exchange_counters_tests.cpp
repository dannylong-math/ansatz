// The counters with which ranks tell each other how far they are. Threads stand for the ranks here,
// so ThreadSanitizer can check the order of memory accesses, which it cannot do between processes.
#include <boost/ut.hpp>
#include <ansatz/core/exchange_counters.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <thread>
#include <vector>

namespace {
using namespace boost::ut;
using ansatz::core::detail::ExchangeCounters;
using ansatz::core::detail::ExchangeStep;
using ansatz::core::detail::RankCounters;

const suite<"exchange counters"> exchange_counters_suite = [] {
  // Each rank reads the number of the one before it, and changes its own once that was read.
  tag("fn:ansatz::core::detail::ExchangeCounters::wait") / tag("slow") /
      "order the reads and writes of values that are not atomic"_test = [](ExchangeStep end) {
    constexpr int ranks = 3;
    constexpr std::uint64_t steps = 2000;
    std::array<RankCounters, ranks> memory{};
    std::array<std::uint64_t, ranks> values{};
    std::array<std::uint64_t, ranks> wrong{};
    {
      std::vector<std::jthread> threads;
      threads.reserve(ranks);
      for (int rank = 0; rank < ranks; ++rank) {
        threads.emplace_back([&, rank] {
          ExchangeCounters counters(memory.data(), rank);
          const std::array before{(rank + ranks - 1) % ranks};
          const std::array behind{(rank + 1) % ranks};
          const auto here = static_cast<std::size_t>(rank);
          const auto there = static_cast<std::size_t>(before[0]);
          for (std::uint64_t step = 1; step <= steps; ++step) {
            values[here] = step + here;
            const std::uint64_t number = counters.start();
            counters.wait(ExchangeStep::started, before, number, std::this_thread::yield);
            wrong[here] += values[there] == step + there ? 0 : 1;
            counters.tell(end, number);
            counters.wait(end, behind, number, std::this_thread::yield);
          }
        });
      }
    }
    expect(that % wrong == std::array<std::uint64_t, ranks>{});
  } | std::array{ExchangeStep::copied, ExchangeStep::read};

  tag("fn:ansatz::core::detail::ExchangeCounters::wait") / "asks only the ranks in the list"_test = [] {
    std::array<RankCounters, 3> memory{};
    ExchangeCounters here(memory.data(), 0);
    ExchangeCounters there(memory.data(), 1);
    int calls = 0;
    const auto let_the_other_start = [&] {
      ++calls;
      (void)there.start();
    };
    const std::uint64_t first = here.start();
    const std::uint64_t second = here.start();
    here.wait(ExchangeStep::started, std::span<const int>(), second, let_the_other_start);
    expect(that % calls == 0) << "nobody to wait for";
    here.wait(ExchangeStep::started, std::array{1}, second, let_the_other_start);
    expect(that % calls == 2) << "rank 2 has started nothing";
    here.wait(ExchangeStep::started, std::array{1}, first, let_the_other_start);
    expect(that % calls == 2) << "the other rank may be ahead";
  };

  tag("fn:ansatz::core::detail::RankCounters") / "no two ranks share a cache line"_test = [] {
    expect(that % alignof(RankCounters) >= 64U);
    expect(that % (sizeof(RankCounters) % 64) == 0U);
  };
};
}  // namespace
