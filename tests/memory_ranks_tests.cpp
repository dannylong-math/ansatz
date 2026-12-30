// Arrays in memory that the ranks of a node share.
#include <boost/ut.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>

#include "pretended_nodes.hpp"
#include "recording_backend.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::Lifetime;
using core::LocalIndex;
using core::Sharing;
using core::backend::Serial;
using core::comm::Mpi;

constexpr core::LayoutOptions shared{.headroom = 0, .sharing = Sharing::shared_copy};

const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));

// Does not know how much memory there is, so that only the shared memory is checked.
struct UnknownMemory : Serial {
  static std::optional<std::size_t> available_memory() = delete;
};

// Calls a function that has to fail on all ranks. A rank on which it does not would wait for the
// others in the sum, or they for it. Returns the message.
template <class F>
std::string expect_all_fail(const auto& ranks, const F& f,
                            std::source_location where = std::source_location::current()) {
  std::string message;
  try {
    f();
  } catch (const core::FatalError& error) {
    message = error.message();
  }
  std::array failures{message.empty() ? 0.0 : 1.0};
  ranks.sum(failures);
  expect(failures[0] == ranks.size(), where) << "on" << failures[0] << "ranks";
  return message;
}

const suite<"memory of several ranks"> memory_ranks_suite = [] {
  // Rank 1 has nothing, and the others different amounts.
  tag("fn:ansatz::core::MemoryRegistry::allocate") /
      "the part of each rank starts with a page and is its own"_test = [](int nodes) {
    const core::Context context{Serial(), PretendedNodes(nodes)};
    const PretendedNodes& ranks = context.communication();
    const int rank = ranks.rank();
    core::MemoryRegistry registry(context);
    const LocalIndex owned = rank == 1 ? 0 : (700 * rank) + 1;
    const core::Layout layout = registry.create_layout({.owned = owned, .ghost = rank == 1 ? 0 : 2}, shared);
    auto doubles = layout.create_array<double>(Lifetime::persistent);
    auto floats = layout.create_array<float>(Lifetime::scratch);
    registry.allocate();
    const auto check = [&](auto values) {
      expect(that % values.size() == static_cast<std::size_t>(rank == 1 ? 0 : owned + 2));
      expect(that % (reinterpret_cast<std::uintptr_t>(values.data()) % page) == 0U);
      expect(std::ranges::all_of(values, [](auto value) { return value == 0; }));
      std::ranges::fill(values, static_cast<float>(rank + 1));
      std::array numbers{1.0};
      ranks.sum(numbers);  // now all ranks have written
      expect(std::ranges::all_of(values, [&](auto value) { return value == rank + 1; }));
    };
    check(doubles.values());
    check(floats.values());
  } | std::array{1, 2};

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "too little shared memory is an error on all ranks"_test =
      [] {
        const core::Context context{UnknownMemory(), Mpi()};
        const Mpi& ranks = context.communication();
        core::MemoryRegistry registry(context);
        const bool needs_much = ranks.rank() == ranks.size() - 1;
        {
          const core::Layout large = registry.create_layout({.owned = needs_much ? 1 << 30 : 1}, shared);
          std::vector<core::Array<double, UnknownMemory, Mpi>> arrays;  // 64 TiB
          arrays.reserve(8192);
          for (int i = 0; i < 8192; ++i) { arrays.push_back(large.create_array<double>(Lifetime::scratch)); }
          const std::string message = expect_all_fail(ranks, [&] { registry.allocate(); });
          expect(message.starts_with("not enough shared memory: ")) << message;
        }
        const core::Layout small = registry.create_layout({.owned = 1}, shared);
        const auto array = small.create_array<double>(Lifetime::scratch);
        registry.allocate();
        expect(that % array.values()[0] == 0.0) << "the registry can still be used";
      };

  // The MPI library needs some memory for itself.
  tag("fn:ansatz::core::MemoryRegistry::allocate") / "counts two more pages for each rank and array"_test = [] {
    const core::Context context{UnknownMemory(), Mpi()};
    const Mpi& ranks = context.communication();
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 1 << 27}, shared);
    constexpr std::size_t count = 4096;  // of 1 GiB each
    std::vector<core::Array<double, UnknownMemory, Mpi>> arrays;
    arrays.reserve(count);
    while (arrays.size() < count) { arrays.push_back(layout.create_array<double>(Lifetime::scratch)); }
    const std::string message = expect_all_fail(ranks, [&] { registry.allocate(); });
    const std::size_t needed = static_cast<std::size_t>(ranks.size()) * count * ((1U << 30) + (2 * page));
    expect(message.contains(": " + std::to_string(needed) + " bytes needed on this node, ")) << message;
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") /
      "a rank that shrinks keeps its memory if another one outgrows its room"_test = [] {
    const core::Context context{Serial(), Mpi()};
    const Mpi& ranks = context.communication();
    core::MemoryRegistry registry(context);
    const auto in_page = static_cast<LocalIndex>(page / sizeof(float));
    const core::Layout layout = registry.create_layout({.owned = 2 * in_page}, shared);
    const auto array = layout.create_array<float>(Lifetime::scratch);
    registry.allocate();
    const bool grows = ranks.rank() == ranks.size() - 1;
    registry.resize(layout, {.owned = grows ? 3 * in_page : 1},
                    []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {});
    expect(that % registry.report().clients[0].scratch == (grows ? 3 : 2) * page);
  };

  // One rank is late, and the others go on at once. On some of them, nothing waits for the readers
  // before the size changes or the array ends.
  tag("fn:ansatz::core::Array::values") / tag("fn:ansatz::core::MemoryRegistry::resize") /
      "waits until other ranks have read the values"_test = [] {
    const core::Context context{Serial(), Mpi()};
    const int rank = context.communication().rank();
    const int size = context.communication().size();
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 1}, shared);
    auto array = std::optional(layout.create_array<double>(Lifetime::persistent));
    registry.allocate();
    for (int late = 0; late < size; ++late) {
      array->values()[0] = rank + 1;
      int checks = 0;
      {
        const auto all = core::detail::NodeAccess::values(*array);
        auto read = all.node->start_read(all.memory);
        read->wait();
        if (rank == late) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); }
        for (int other = 0; other < size; ++other) {
          expect(that % *all.of_rank(other) == other + 1.0);
        }
        read->end();
        core::detail::NodeAccess::readers(*array).add(std::move(read), [&checks] { ++checks; });
      }
      expect(that % std::as_const(*array).values()[0] == rank + 1.0);
      expect(that % checks == 0) << "reading does not wait";
      if (rank % 2 == 0) {
        array->values()[0] = -1;
        expect(that % checks == 1);
      }
      if (late % 2 == 0) {
        registry.resize(layout, {.owned = static_cast<LocalIndex>(page) * (late + 2)},
                        []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {});
      } else {
        array.reset();
        array = layout.create_array<double>(Lifetime::persistent);
      }
      expect(that % checks == 1);
    }
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") /
      "counts what all ranks of the node need"_test = [] {
    const core::Context context{RecordingBackend(), Mpi()};
    const Mpi& ranks = context.communication();
    auto& available = context.backend().log->available;
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 1}, shared);
    const auto array = layout.create_array<float>(Lifetime::scratch);
    const std::size_t needed = page * static_cast<std::size_t>(ranks.size());
    available = needed - 1;
    const std::string message = expect_all_fail(ranks, [&] { registry.allocate(); });
    expect(message.starts_with("not enough memory: " + std::to_string(needed) +
                               " bytes needed on this node, " + std::to_string(needed - 1) +
                               " available."))
        << message;
    available = needed;
    registry.allocate();
    expect(that % array.values()[0] == 0.0F);
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / tag("fn:ansatz::core::MemoryRegistry::resize") /
      "all ranks fail if one has too little"_test = [](int nodes) {
    const core::Context context{RecordingBackend(), PretendedNodes(nodes)};
    const PretendedNodes& ranks = context.communication();
    auto& available = context.backend().log->available;
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 1}, shared);
    auto array = layout.create_array<double>(Lifetime::persistent);
    registry.allocate();
    array.values()[0] = 5.0;
    const bool is_last = ranks.rank() == ranks.size() - 1;
    if (is_last) { available = 0; }
    expect_all_fail(ranks, [&] { (void)layout.create_array<double>(Lifetime::scratch); });
    const auto grown = static_cast<LocalIndex>(is_last ? page : 1);
    const auto transfer = []<class T>(std::span<const T> from, std::span<T> to) {
      std::ranges::copy(from, to.begin());
    };
    expect_all_fail(ranks, [&] { registry.resize(layout, {.owned = grown}, transfer); });
    available.reset();
    registry.resize(layout, {.owned = grown}, transfer);
    expect(that % array.values()[0] == 5.0);
    expect(that % array.values().size() == static_cast<std::size_t>(grown));
  } | std::array{1, 2};

  // On 32 bits. With 64 there is no such size.
  tag("fn:ansatz::core::MemoryRegistry::create_layout") /
      "a local index has to reach the values of all ranks on the node"_test = [] {
    const core::Context context{Serial(), Mpi()};
    const Mpi& ranks = context.communication();
    core::MemoryRegistry registry(context);
    constexpr LocalIndex half = (std::numeric_limits<LocalIndex>::max() / 2) + 1;
    const bool is_large = ranks.rank() == 0 or ranks.rank() == ranks.size() - 1;
    const auto create = [&] { (void)registry.create_layout({.owned = is_large ? half : 1}, shared); };
    if (ranks.size() == 1) {
      expect(nothrow(create));
    } else {
      const std::string message = expect_all_fail(ranks, create);
      expect(message.contains("ANSATZ_LOCAL_INDEX_BITS")) << message;
    }
  };

  tag("fn:ansatz::core::MemoryRegistry::create_layout") /
      tag("fn:ansatz::core::MemoryRegistry::resize") /
      "all ranks fail if the size of one is too large"_test = [] {
    const core::Context context{Serial(), Mpi()};
    const Mpi& ranks = context.communication();
    core::MemoryRegistry registry(context);
    constexpr LocalIndex max = std::numeric_limits<LocalIndex>::max();
    const auto keep_nothing = []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {};
    const core::Layout layout = registry.create_layout({.owned = 1}, shared);
    // The first has more values than an index can count, the second only with whole pages.
    for (const LocalIndex ghost : {LocalIndex{1}, LocalIndex{0}}) {
      const core::Shape shape = ranks.rank() == ranks.size() - 1
                                    ? core::Shape{.owned = max, .ghost = ghost}
                                    : core::Shape{.owned = 1};
      expect_all_fail(ranks, [&] { (void)registry.create_layout(shape, shared); });
      expect_all_fail(ranks, [&] { registry.resize(layout, shape, keep_nothing); });
      expect(that % layout.shape().owned == 1) << "nothing has changed, ghost=" << ghost;
    }
  };
};
}  // namespace
