#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>

#include "child_process.hpp"
#include "recording_backend.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::Lifetime;
using core::LocalIndex;

static_assert(not std::is_copy_constructible_v<core::Array<double>>);
static_assert(not std::is_copy_assignable_v<core::Array<double>>);
static_assert(std::is_nothrow_move_constructible_v<core::Array<double>>);
static_assert(std::is_nothrow_move_assignable_v<core::Array<double>>);
static_assert(not std::is_constructible_v<core::MemoryRegistry<>, core::Context<>>);

constexpr core::LayoutOptions no_headroom{.headroom = 0};

template <class T>
std::vector<T> copy_of(std::span<const T> values) {
  return {values.begin(), values.end()};
}

template <class T>
T take(T& object) {
  return std::move(object);
}

// Needs `count` scratch arrays and one persistent array.
struct Solver {
  core::Layout<RecordingBackend> layout;
  int count;
  std::vector<core::Array<double, RecordingBackend>> arrays{};

  void create_storage(core::MemoryRegistry<RecordingBackend>& /*registry*/) {
    arrays.push_back(layout.create_array<double>(Lifetime::persistent));
    for (int i = 0; i < count; ++i) {
      arrays.push_back(layout.create_array<double>(Lifetime::scratch));
    }
  }
};

// Contains another client, and needs an array of its own after that.
struct Outer {
  Solver inner;
  std::vector<core::Array<double, RecordingBackend>> arrays{};

  void create_storage(core::MemoryRegistry<RecordingBackend>& registry) {
    registry.connect(inner, "inner");
    arrays.push_back(inner.layout.create_array<double>(Lifetime::scratch));
  }
};

static_assert(core::MemoryClient<Solver, core::MemoryRegistry<RecordingBackend>>);
static_assert(not core::MemoryClient<int, core::MemoryRegistry<RecordingBackend>>);

void expect_not_enough_memory(core::MemoryRegistry<RecordingBackend>& registry) {
  try {
    registry.allocate();
    expect(false) << "nothing was thrown";
  } catch (const core::FatalError& error) {
    expect(error.message().starts_with("not enough memory: ")) << error.what();
  }
}

const suite<"memory"> memory_suite = [] {
  tag("fn:ansatz::core::Layout::options") / "a layout tells its settings"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout(
        {.owned = 4},
        {.headroom = 0.5, .sharing = core::Sharing::in_place, .sharing_ranks = core::SharingRanks::socket,
         .synchronization = core::Synchronization::counters});
    expect(that % layout.options().headroom == 0.5);
    expect(layout.options().sharing == core::Sharing::in_place);
    expect(layout.options().sharing_ranks == core::SharingRanks::socket);
    expect(layout.options().synchronization == core::Synchronization::counters);
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "allocates all arrays, and nothing does before"_test = [] {
    const core::Context context{RecordingBackend()};
    const auto& allocated = context.backend().log->allocated;
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 3, .ghost = 1, .components = 2}, no_headroom);
    const auto a = layout.create_array<double>(Lifetime::persistent);
    const auto b = layout.create_array<float>(Lifetime::scratch);
    expect(that % allocated.size() == 0U);
    registry.allocate();
    expect(that % allocated == std::vector<std::size_t>{64, 32, 64}) << "the last is a spare";
    registry.allocate();
    expect(that % allocated.size() == 3U) << "a second call has nothing to do";
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "sets owned and ghost values to zero"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 2, .ghost = 1, .components = 2});
    const auto array = layout.create_array<double>(Lifetime::scratch);
    registry.allocate();
    expect(that % copy_of(array.values()) == std::vector<double>(6, 0.0));
  };

  tag("fn:ansatz::core::Layout::create_array") / "allocates at once after allocate"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 2});
    auto first = layout.create_array<double>(Lifetime::persistent);
    registry.allocate();
    first.values()[0] = 5.0;
    const auto late = layout.create_array<double>(Lifetime::persistent);
    expect(that % copy_of(late.values()) == std::vector{0.0, 0.0});
    expect(that % first.values()[0] == 5.0) << "the others are left alone";
    expect(that % context.backend().log->allocated.size() == 3U) << "two arrays and a spare";
  };

  tag("fn:ansatz::core::Array") / "a move hands over memory and registration"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 2});
    auto early = layout.create_array<double>(Lifetime::persistent);
    auto moved = std::move(early);
    registry.allocate();
    moved.values()[1] = 3.0;
    const double* const memory = moved.values().data();
    auto target = layout.create_array<double>(Lifetime::persistent);
    target = std::move(moved);
    expect(target.values().data() == memory);
    expect(that % copy_of(std::as_const(target).values()) == std::vector{0.0, 3.0});
    expect(that % context.backend().log->allocated.size() == 3U) << "two arrays and a spare";
  };

  tag("fn:ansatz::core::Array") / "is forgotten by the registry at its end"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 2});
    { const auto array = layout.create_array<double>(Lifetime::scratch); }
    registry.allocate();
    expect(that % context.backend().log->allocated.size() == 0U);
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "fails if memory runs out, not earlier"_test = [] {
    const core::Context context{RecordingBackend()};
    context.backend().log->limit = 100;
    core::MemoryRegistry registry(context);
    const core::Layout small = registry.create_layout({.owned = 12}, no_headroom);
    const core::Layout large = registry.create_layout({.owned = 13}, no_headroom);
    const auto fits = small.create_array<double>(Lifetime::scratch);
    const auto too_large = large.create_array<double>(Lifetime::scratch);
    expect(throws<core::FatalError>([&] { registry.allocate(); }));
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "can be called again after a failure"_test = [] {
    const core::Context context{RecordingBackend()};
    auto& log = *context.backend().log;
    log.limit = 100;
    core::MemoryRegistry registry(context);
    const core::Layout small = registry.create_layout({.owned = 1}, no_headroom);
    const core::Layout large = registry.create_layout({.owned = 13}, no_headroom);
    auto first = small.create_array<double>(Lifetime::persistent);
    const auto second = large.create_array<double>(Lifetime::scratch);
    expect(throws<core::FatalError>([&] { registry.allocate(); }));
    first.values()[0] = 5.0;
    const auto between = small.create_array<double>(Lifetime::scratch);
    expect(that % log.allocated == std::vector<std::size_t>{8});
    log.limit = 104;
    registry.allocate();
    expect(that % log.allocated == std::vector<std::size_t>{8, 104, 8, 8});
    expect(that % first.values()[0] == 5.0);
    expect(that % copy_of(second.values()) == std::vector<double>(13, 0.0));
    expect(that % between.values()[0] == 0.0);
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "waits until the values are zero"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 1});
    const auto array = layout.create_array<double>(Lifetime::scratch);
    registry.allocate();
    expect(that % context.backend().log->loops == 1);
    expect(that % context.backend().log->finished_loops == 1);
  };

  tag("fn:ansatz::core::MemoryRegistry::create_layout") / "checks that a vector fits the local index"_test = [] {
    constexpr LocalIndex max = std::numeric_limits<LocalIndex>::max();
    for (const core::Shape shape : {core::Shape{.owned = max, .ghost = 1},
                                    core::Shape{.owned = max / 2 + 1, .components = 2}}) {
      const core::Context context;
      core::MemoryRegistry registry(context);
      try {
        const core::Layout layout = registry.create_layout(shape);
        expect(false) << "nothing was thrown";
      } catch (const core::FatalError& error) {
        expect(error.message().contains("does not fit a local index")) << error.what();
      }
    }
  };

  tag("fn:ansatz::core::Array::values") / "use before the allocation is caught"_test = [] {
    expect_asserts("before MemoryRegistry::allocate()", [] {
      const core::Context context;
      core::MemoryRegistry registry(context);
      const core::Layout layout = registry.create_layout({.owned = 2});
      auto array = layout.create_array<double>(Lifetime::scratch);
      array.values()[0] = 1.0;
    });
  };

  tag("fn:ansatz::core::Array::values") / "use after a move is caught"_test = [] {
    expect_asserts("after it was moved from", [] {
      const core::Context context;
      core::MemoryRegistry registry(context);
      const core::Layout layout = registry.create_layout({.owned = 2});
      auto array = layout.create_array<double>(Lifetime::scratch);
      registry.allocate();
      const auto taken = take(array);
      array.values()[0] = 1.0;
    });
  };

  tag("fn:ansatz::core::Layout::shape") / "use after a move is caught"_test = [] {
    expect_asserts("a layout was used after it was moved from", [] {
      const core::Context context;
      core::MemoryRegistry registry(context);
      core::Layout layout = registry.create_layout({.owned = 2});
      const auto taken = take(layout);
      expect(that % layout.shape().owned == 2);
    });
  };

  tag("fn:ansatz::core::MemoryRegistry::create_layout") / "an impossible shape is caught"_test = [] {
    for (const core::Shape shape : {core::Shape{.owned = -1}, core::Shape{.owned = 1, .ghost = -1},
                                    core::Shape{.owned = 1, .components = 0}}) {
      expect_asserts("shape.components >= 1", [shape] {
        const core::Context context;
        core::MemoryRegistry registry(context);
        const core::Layout layout = registry.create_layout(shape);
      });
    }
  };

  tag("fn:ansatz::core::MemoryRegistry") / "ending before its arrays is caught"_test = [] {
    expect_asserts("ended before an array", [] {
      const core::Context context;
      std::optional<core::MemoryRegistry<>> registry(std::in_place, context);
      const core::Layout layout = registry->create_layout({.owned = 2});
      const auto array = layout.create_array<double>(Lifetime::scratch);
      registry.reset();
    });
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "reports the memory of each client"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 7, .ghost = 1}, no_headroom);  // 64 bytes
    Outer outer{.inner = {.layout = layout, .count = 2}};
    registry.connect(outer, "outer");
    const auto solution = layout.create_array<float>(Lifetime::persistent);

    const core::MemoryReport report = registry.allocate();
    std::vector<std::string> clients;
    clients.reserve(report.clients.size());
    for (const auto& [client, arrays, persistent, scratch] : report.clients) {
      clients.push_back(std::format("{}: {} arrays, {} + {}", client, arrays, persistent, scratch));
    }
    expect(that % clients == std::vector<std::string>{"(no client): 1 arrays, 32 + 0",
                                                      "outer: 1 arrays, 0 + 64",
                                                      "inner: 3 arrays, 64 + 128"});
    expect(that % report.bytes() == 288U + (64U + 32U)) << "with a spare for each number type";
    expect(that % report.spare == 96U);
  };

  tag("fn:ansatz::core::MemoryRegistry::connect") / "names a client after its type"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    Solver solver{.layout = registry.create_layout({.owned = 1}), .count = 0};
    registry.connect(solver);
    const auto clients = registry.report().clients;
    expect(that % clients.size() == 1U) << fatal;
    expect(clients[0].client.ends_with("Solver")) << clients[0].client;
  };

  tag("fn:ansatz::core::MemoryRegistry::connect") / "allocates at once after allocate"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    registry.allocate();
    Solver solver{.layout = registry.create_layout({.owned = 1}, no_headroom), .count = 1};
    registry.connect(solver, "late");
    expect(that % solver.arrays.back().values()[0] == 0.0);
    expect(that % registry.report().bytes() == 24U) << "with a spare";
  };

  tag("fn:ansatz::core::to_string") / "describes the memory with a line per client"_test = [] {
    constexpr std::size_t mebibyte = 1024UL * 1024UL;
    const core::MemoryReport report{{{"solver", 3, mebibyte, 2 * mebibyte}, {"stepper", 1, mebibyte / 2, 0}}};
    expect(that % to_string(report) == std::string{"3.5 MiB in total\n"
                                                   "  solver: 1.0 MiB persistent, 2.0 MiB scratch, arrays: 3\n"
                                                   "  stepper: 0.5 MiB persistent, 0.0 MiB scratch, arrays: 1"});
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "needs no more than what is available"_test = [] {
    const core::Context context{RecordingBackend()};
    auto& log = *context.backend().log;
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 1}, no_headroom);
    const auto a = layout.create_array<double>(Lifetime::scratch);
    const auto b = layout.create_array<double>(Lifetime::scratch);
    log.available = 15;
    try {
      registry.allocate();
      expect(false) << "nothing was thrown";
    } catch (const core::FatalError& error) {
      expect(error.message().starts_with("not enough memory: 16 bytes needed, 15 available."))
          << error.what();
    }
    expect(that % log.allocated.size() == 0U);
    log.available = 16;
    registry.allocate();
    log.available = 8;  // what is allocated already does not count again
    const auto late = layout.create_array<double>(Lifetime::scratch);
    expect(that % log.allocated.size() == 3U);
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "more than this computer has is an error"_test = [] {
    const core::Context context{RecordingBackend()};
    auto& log = *context.backend().log;
    log.available = core::backend::Serial::available_memory();
    if (not log.available.has_value()) {
      expect(true) << "not known on this system";
      return;
    }
    log.limit = 0;  // so that nothing is allocated, even if the check fails to notice
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 1 << 30});
    std::vector<core::Array<double, RecordingBackend>> arrays;  // 64 TiB
    arrays.reserve(8192);
    for (int i = 0; i < 8192; ++i) {
      arrays.push_back(layout.create_array<double>(Lifetime::scratch));
    }
    expect_not_enough_memory(registry);
  };

  tag("fn:ansatz::core::Layout::create_block") / "arrays share one piece of memory"_test = []<class T>() {
    const core::Context context{RecordingBackend()};
    const auto& log = *context.backend().log;
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 3, .ghost = 1}, {.headroom = 0.25});
    {
      std::vector block = layout.create_block<T>(3);
      const core::MemoryReport report = registry.allocate();
      expect(that % report.clients[0].arrays == 1U);
      expect(that % report.clients[0].scratch == 15 * sizeof(T)) << "3 arrays of 4 values and room for 1";
      expect(that % log.allocated == std::vector{15 * sizeof(T)});
      expect(that % block.size() == 3U) << fatal;
      for (std::size_t k = 0; k < 3; ++k) {
        expect(that % copy_of(std::as_const(block[k]).values()) == std::vector<T>(4, T(0))) << "k=" << k;
        expect(block[k].values().data() == block[0].values().data() + 5 * k) << "k=" << k;
        std::ranges::fill(block[k].values(), static_cast<T>(k));
      }
      expect(that % block[1].values()[3] == T(1)) << "they do not overlap";
      const auto last = take(block[2]);
      block.clear();
      expect(that % last.values()[0] == T(2)) << "the memory lasts as long as one of them";
      expect(that % log.live == 15 * sizeof(T));
    }
    expect(that % log.live == 0U);
    expect(that % registry.report().bytes() == 0U);
  } | std::tuple<float, double>{};

  tag("fn:ansatz::core::Layout::create_block") / "is allocated at once after allocate"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 4}, no_headroom);
    registry.allocate();
    context.backend().log->available = 95;
    try {
      const auto block = layout.create_block<double>(3);
      expect(false) << "nothing was thrown";
    } catch (const core::FatalError& error) {
      expect(error.message().starts_with("not enough memory: 96 bytes needed")) << error.what();
    }
    context.backend().log->available = 96;
    const auto block = layout.create_block<double>(3);
    expect(that % copy_of(block.at(2).values()) == std::vector<double>(4, 0.0));
  };

  tag("fn:ansatz::core::Layout::create_block") / "a block without arrays is caught"_test = [] {
    expect_asserts("count >= 1", [] {
      const core::Context context;
      core::MemoryRegistry registry(context);
      const core::Layout layout = registry.create_layout({.owned = 4});
      const auto block = layout.create_block<double>(0);
    });
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "notices sizes that no integer can hold"_test = [] {
    // With 64-bit local indices, the bytes of one array in the first case and those of
    // both in the second do not fit. With 32 bits it is merely more than what is available.
    constexpr LocalIndex max = std::numeric_limits<LocalIndex>::max();
    for (const LocalIndex owned : {max / 4 + 1, max / 8 + 1}) {
      const core::Context context{RecordingBackend()};
      context.backend().log->available = 1000;
      context.backend().log->limit = 0;
      core::MemoryRegistry registry(context);
      const core::Layout layout = registry.create_layout({.owned = owned});
      const auto a = layout.create_array<double>(Lifetime::scratch);
      const auto b = layout.create_array<double>(Lifetime::scratch);
      expect_not_enough_memory(registry);
    }
  };

  tag("fn:ansatz::core::Layout") / "only a copy is the same layout"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 2, .ghost = 1, .components = 3});
    const core::Layout same_size = registry.create_layout(layout.shape());
    core::Layout copy = same_size;
    copy = layout;
    expect(layout == copy);
    expect(layout != same_size);
    expect(that % same_size.shape().owned == 2);
    expect(that % same_size.shape().ghost == 1);
    expect(that % same_size.shape().components == 3);
    expect(&layout.context() == &context);
  };
};
}  // namespace
