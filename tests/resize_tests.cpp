#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>

#include "child_process.hpp"
#include "recording_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::Lifetime;
using core::LocalIndex;
using Array = core::Array<double, RecordingBackend>;
using Sizes = std::vector<std::size_t>;

using Registry = core::MemoryRegistry<RecordingBackend>;

// Keeps the first values, and sets those that are new to -1.
constexpr auto keep_first = []<class T>(std::span<const T> from, std::span<T> to) {
  for (std::size_t i = 0; i < to.size(); ++i) { to[i] = i < from.size() ? from[i] : T(-1); }
};

template <class A>
auto copy_of(const A& array) {
  const auto values = array.values();
  return std::vector(values.begin(), values.end());
}

// Sets the values to first, first + 1, ...
void number(auto& array, int first) {
  for (auto& value : array.values()) { value = static_cast<std::remove_reference_t<decltype(value)>>(first++); }
}

// Writes down when it is told about a new size.
struct Client {
  std::string name;
  core::Layout<RecordingBackend> layout;
  std::vector<std::string>* calls;
  std::vector<Array> arrays{};

  void create_storage(Registry& /*registry*/) {
    arrays.push_back(layout.create_array<double>(Lifetime::persistent));
  }
  void after_resize() const {
    calls->push_back(name + " " + std::to_string(layout.shape().owned) + " " +
                     std::to_string(arrays.at(0).values().back()));
  }
};

// Its first member is at the same address. It has a layout of its own that follows the other.
struct Hierarchy {
  Client fine;
  core::Layout<RecordingBackend> coarse;
  Client smoother;
  Registry* registry = nullptr;

  void create_storage(Registry& connected_to) {
    registry = &connected_to;
    registry->connect(fine);
    registry->connect(smoother);
  }
  void after_resize() const {
    fine.calls->push_back("hierarchy");
    registry->resize(coarse, {.owned = fine.layout.shape().owned / 2}, keep_first);
  }
};

// Replaces its array and a client of its own whenever it is told about a new size.
struct Rebuilding {
  core::Layout<RecordingBackend> layout;
  std::vector<std::string>* calls;
  Registry* registry = nullptr;
  std::optional<Client> part{};
  std::optional<Array> work{};

  void create_storage(Registry& connected_to) {
    registry = &connected_to;
    rebuild();
  }
  void after_resize() { rebuild(); }
  void rebuild() {
    if (part.has_value()) { registry->disconnect(*part); }
    part.reset();
    part.emplace(Client{.name = "part", .layout = layout, .calls = calls});
    registry->connect(*part, "part");
    work = layout.create_array<double>(Lifetime::scratch);
  }
};

const suite<"resize"> resize_suite = [] {
  tag("fn:ansatz::core::MemoryRegistry::create_layout") / "leaves 20% of room to grow by default"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 40, .ghost = 10, .components = 2});
    const auto work = layout.create_array<double>(Lifetime::scratch);
    registry.allocate();
    expect(that % context.backend().log->allocated == Sizes{960}) << "120 numbers instead of 100";
    expect(that % work.values().size() == 100U);
    expect(that % registry.report().clients.at(0).scratch == 960U);
  };

  tag("fn:ansatz::core::MemoryRegistry::create_layout") / "the room to grow is a setting"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const core::Layout exact = registry.create_layout({.owned = 10}, {.headroom = 0});
    const core::Layout half = registry.create_layout({.owned = 5}, {.headroom = 0.5});
    const auto a = exact.create_array<double>(Lifetime::scratch);
    const auto b = half.create_array<double>(Lifetime::scratch);
    registry.allocate();
    expect(that % context.backend().log->allocated == Sizes{80, 64}) << "part of a number is rounded up";
  };

  tag("fn:ansatz::core::MemoryRegistry::create_layout") / "impossible room to grow is caught"_test = [] {
    for (const double headroom : {-0.1, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
      expect_asserts("options.headroom", [headroom] {
        const core::Context context;
        core::MemoryRegistry registry(context);
        const core::Layout layout = registry.create_layout({.owned = 1}, {.headroom = headroom});
      });
    }
  };

  tag("fn:ansatz::core::MemoryRegistry::report") / "room to grow ends where the local index does"_test = [] {
    constexpr LocalIndex max = std::numeric_limits<LocalIndex>::max();
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = max - 1});
    const auto array = layout.create_array<float>(Lifetime::scratch);
    if (sizeof(LocalIndex) == 4) {
      expect(that % registry.report().bytes() == 4 * static_cast<std::size_t>(max));
    } else {
      expect(throws<core::FatalError>([&] { (void)registry.report(); })) << "too many bytes";
    }
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "adds a spare for each layout and number type"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const core::Layout a = registry.create_layout({.owned = 10});
    const core::Layout b = registry.create_layout({.owned = 100});
    const auto a1 = a.create_array<double>(Lifetime::persistent);
    const auto a2 = a.create_array<double>(Lifetime::persistent);
    const auto a3 = a.create_array<float>(Lifetime::persistent);
    const auto b1 = b.create_array<double>(Lifetime::persistent);
    const auto b2 = b.create_array<float>(Lifetime::scratch);
    const core::MemoryReport report = registry.allocate();
    const auto& log = *context.backend().log;
    expect(that % log.live == 96U + 96U + 48U + 960U + 480U + (96U + 48U + 960U));
    expect(that % report.spare == 96U + 48U + 960U);
    expect(that % report.bytes() == log.live);
    expect(that % registry.allocate().bytes() == log.live) << "a second call has nothing to do";
    expect(that % log.allocated.size() == 8U);
  };

  tag("fn:ansatz::core::Layout::create_array") / "the spare comes and goes with persistent arrays"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 10});
    registry.allocate();
    const auto& log = *context.backend().log;
    std::optional<Array> first = layout.create_array<double>(Lifetime::persistent);
    expect(that % log.allocated.size() == 2U) << "the array and a spare";
    std::optional<Array> second = layout.create_array<double>(Lifetime::persistent);
    expect(that % log.allocated.size() == 3U) << "both share the spare";
    first.reset();
    expect(that % log.live == 192U);
    expect(that % registry.report().bytes() == 192U);
    second.reset();
    expect(that % log.live == 0U);
    expect(that % registry.report().bytes() == 0U);
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "checks the memory for room to grow and spares"_test = [] {
    const core::Context context{RecordingBackend()};
    auto& log = *context.backend().log;
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 10});
    const auto array = layout.create_array<double>(Lifetime::persistent);
    log.available = 191;
    expect(throws<core::FatalError>([&] { registry.allocate(); }));
    expect(that % log.allocated.size() == 0U);
    log.available = 192;
    registry.allocate();
    expect(that % log.live == 192U);
  };

  tag("fn:ansatz::core::to_string") / "lists the memory of the spares"_test = [] {
    constexpr std::size_t mebibyte = 1024UL * 1024UL;
    const core::MemoryReport report{.clients = {{"solver", 1, mebibyte, 0}}, .spare = mebibyte / 2};
    expect(that % to_string(report) == std::string{"1.5 MiB in total\n"
                                                   "  solver: 1.0 MiB persistent, 0.0 MiB scratch, arrays: 1\n"
                                                   "  spare arrays for changes of size: 0.5 MiB"});
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "within the room to grow nothing is allocated"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 10});
    auto u = layout.create_array<double>(Lifetime::persistent);
    auto old = layout.create_array<double>(Lifetime::persistent);
    auto single = layout.create_array<float>(Lifetime::persistent);
    const auto work = layout.create_array<double>(Lifetime::scratch);
    registry.allocate();
    number(u, 0);
    number(old, 100);
    number(single, 200);
    const double* const work_memory = work.values().data();
    const auto& log = *context.backend().log;
    const std::size_t allocations = log.allocated.size();

    registry.resize(layout, {.owned = 12}, keep_first);
    expect(that % layout.shape().owned == 12);
    expect(that % copy_of(u) == std::vector<double>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1, -1});
    expect(that % copy_of(old) == std::vector<double>{100, 101, 102, 103, 104, 105, 106, 107, 108, 109, -1, -1});
    expect(that % copy_of(single) == std::vector<float>{200, 201, 202, 203, 204, 205, 206, 207, 208, 209, -1, -1});
    expect(that % work.values().size() == 12U);
    expect(work.values().data() == work_memory) << "scratch arrays are left alone";

    registry.resize(layout, {.owned = 2}, keep_first);
    expect(that % copy_of(u) == std::vector<double>{0, 1});
    expect(that % copy_of(single) == std::vector<float>{200, 201});
    registry.resize(layout, {.owned = 0}, keep_first);
    expect(that % u.values().size() == 0U);
    registry.resize(layout, {.owned = 3, .ghost = 1, .components = 3}, keep_first);
    expect(that % u.values().size() == 12U) << "only the number of values matters";
    expect(that % log.allocated.size() == allocations);
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "beyond it, arrays get memory with new room to grow"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 10});
    auto u = layout.create_array<double>(Lifetime::persistent);
    auto old = layout.create_array<float>(Lifetime::persistent);
    auto work = layout.create_array<double>(Lifetime::scratch);
    registry.allocate();
    number(u, 0);
    number(old, 100);
    number(work, 5);

    registry.resize(layout, {.owned = 13}, keep_first);
    expect(that % copy_of(u) == std::vector<double>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1, -1, -1});
    expect(that % copy_of(old) == std::vector<float>{100, 101, 102, 103, 104, 105, 106, 107, 108, 109, -1, -1, -1});
    expect(that % work.values().size() == 13U);
    const auto& log = *context.backend().log;
    expect(that % log.live == 16U * (8 + 4 + 8 + 8 + 4)) << "13 numbers and room for 3 more, with spares";
    expect(that % registry.report().bytes() == log.live);

    const std::size_t allocations = log.allocated.size();
    registry.resize(layout, {.owned = 16}, keep_first);
    expect(that % log.allocated.size() == allocations) << "the new room is used";
  };

#ifndef NDEBUG
  tag("fn:ansatz::core::MemoryRegistry::resize") / "sets scratch arrays to NaN in builds with assertions"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 4, .ghost = 1}, {.headroom = 0.5});
    const core::Layout other = registry.create_layout({.owned = 2});
    const std::vector block = layout.create_block<double>(2);
    const auto work = layout.create_array<float>(Lifetime::scratch);
    const auto kept = layout.create_array<double>(Lifetime::persistent);
    const auto unrelated = other.create_array<double>(Lifetime::scratch);
    registry.allocate();
    const auto is_nan = [](auto value) { return std::isnan(value); };
    for (const LocalIndex owned : {4, 5, 9, 2}) {  // the same size, more, beyond the room to grow, and less
      registry.resize(layout, {.owned = owned, .ghost = 1}, keep_first);
      const auto size = static_cast<std::size_t>(owned) + 1;
      for (const auto& array : block) {
        expect(that % array.values().size() == size) << "owned=" << owned;
        expect(std::ranges::all_of(array.values(), is_nan)) << "owned=" << owned;
      }
      expect(std::ranges::all_of(work.values(), is_nan)) << "owned=" << owned;
      expect(std::ranges::none_of(kept.values(), is_nan)) << "owned=" << owned;
      expect(std::ranges::none_of(unrelated.values(), is_nan)) << "owned=" << owned;
    }
  };
#endif

  tag("fn:ansatz::core::MemoryRegistry::resize") / "the arrays of a block stay apart"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 4}, {.headroom = 0.5});
    std::vector block = layout.create_block<double>(3);
    registry.allocate();
    for (const LocalIndex owned : {6, 7, 2}) {  // within the room to grow, beyond it, and smaller
      registry.resize(layout, {.owned = owned}, keep_first);
      for (std::size_t k = 0; k < 3; ++k) { number(block[k], static_cast<int>(10 * k)); }
      for (std::size_t k = 0; k < 3; ++k) {
        const auto values = copy_of(block[k]);
        expect(that % values.size() == static_cast<std::size_t>(owned)) << fatal;
        expect(that % values.front() == static_cast<double>(10 * k)) << "owned=" << owned;
        expect(that % values.back() == static_cast<double>(10 * k) + owned - 1) << "owned=" << owned;
      }
    }
    expect(that % context.backend().log->allocated == Sizes{144, 264}) << "3 times 6 and 11 numbers";
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "never needs more memory at once than afterwards"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 100}, {.headroom = 0});
    std::vector<Array> arrays;
    arrays.reserve(8);
    for (int i = 0; i < 8; ++i) {
      arrays.push_back(layout.create_array<double>(i < 5 ? Lifetime::persistent : Lifetime::scratch));
    }
    registry.allocate();
    const auto& log = *context.backend().log;
    expect(that % log.peak == 7200U) << "8 arrays and a spare";
    registry.resize(layout, {.owned = 101}, keep_first);
    expect(that % log.live == 7272U);
    expect(that % log.peak == 7272U) << "a second set of arrays would need twice as much";
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "too little memory is noticed before anything changes"_test = [] {
    const core::Context context{RecordingBackend()};
    auto& log = *context.backend().log;
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 2}, {.headroom = 0});
    auto u = layout.create_array<double>(Lifetime::persistent);
    auto work = layout.create_array<double>(Lifetime::scratch);
    registry.allocate();
    number(u, 1);
    number(work, 5);
    log.available = 23;
    try {
      registry.resize(layout, {.owned = 3}, keep_first);
      expect(false) << "nothing was thrown";
    } catch (const core::FatalError& error) {
      expect(error.message().starts_with("not enough memory: 24 bytes needed, 23 available.")) << error.what();
    }
    expect(that % layout.shape().owned == 2);
    expect(that % copy_of(u) == std::vector<double>{1, 2});
    expect(that % copy_of(work) == std::vector<double>{5, 6});
    log.available = 24;
    registry.resize(layout, {.owned = 3}, keep_first);
    expect(that % copy_of(u) == std::vector<double>{1, 2, -1});
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "a size without a local index changes nothing"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 2});
    auto u = layout.create_array<double>(Lifetime::persistent);
    registry.allocate();
    number(u, 1);
    const core::Shape too_large{.owned = std::numeric_limits<LocalIndex>::max(), .ghost = 1};
    expect(throws<core::FatalError>([&] { registry.resize(layout, too_large, keep_first); }));
    expect(that % copy_of(u) == std::vector<double>{1, 2});
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "a transfer sees owned values, and zeros to write to"_test = [] {
    // The first size is within the room to grow, the second is not.
    for (const LocalIndex owned : {4, 50}) {
      const core::Context context{RecordingBackend()};
      Registry registry(context);
      const core::Layout layout = registry.create_layout({.owned = 3, .ghost = 2, .components = 2}, {.headroom = 0.5});
      auto u = layout.create_array<double>(Lifetime::persistent);
      registry.allocate();
      number(u, 1);
      registry.resize(layout, layout.shape(), keep_first);  // so that the spare has old numbers
      const auto from_size = 6U;
      const auto to_size = 2 * static_cast<std::size_t>(owned);
      int calls = 0;
      registry.resize(layout, {.owned = owned, .ghost = 3, .components = 2}, [&](auto from, auto to) {
        ++calls;
        expect(that % from.size() == from_size);
        expect(that % from.back() == 6);
        expect(that % std::vector<double>(to.begin(), to.end()) == std::vector<double>(to_size, 0.0));
        to[0] = 9;
      });
      std::vector<double> expected(to_size + 6, 0.0);
      expected[0] = 9;
      expect(that % copy_of(u) == expected) << "ghost values are 0";
      expect(that % calls == 1);
    }
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "values that a transfer leaves out are zero"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 5, .ghost = 3});
    auto u = layout.create_array<double>(Lifetime::persistent);
    registry.allocate();
    std::ranges::fill(u.values(), 9.0);
    const auto nothing = [](auto, auto) {};
    registry.resize(layout, {.owned = 1}, nothing);  // the spare now holds the old numbers
    registry.resize(layout, {.owned = 5, .ghost = 3}, nothing);
    expect(that % copy_of(u) == std::vector<double>(8, 0.0));
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "changes only the arrays of that layout"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout a = registry.create_layout({.owned = 2});
    const core::Layout b = registry.create_layout({.owned = 2});
    auto u = a.create_array<double>(Lifetime::persistent);
    auto v = b.create_array<double>(Lifetime::persistent);
    auto work = b.create_array<double>(Lifetime::scratch);
    registry.allocate();
    number(u, 1);
    number(v, 3);
    number(work, 5);
    const double* const memory = v.values().data();
    for (const LocalIndex owned : {1, 20}) {
      registry.resize(a, {.owned = owned}, keep_first);
      expect(that % u.values().size() == static_cast<std::size_t>(owned));
      expect(that % copy_of(v) == std::vector<double>{3, 4});
      expect(v.values().data() == memory);
      expect(that % copy_of(work) == std::vector<double>{5, 6});
    }
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "before the allocation only the size changes"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 1000});
    const auto u = layout.create_array<double>(Lifetime::persistent);
    int calls = 0;
    registry.resize(layout, {.owned = 10}, [&](auto, auto) { ++calls; });
    expect(that % calls == 0);
    expect(that % context.backend().log->allocated.size() == 0U);
    registry.allocate();
    expect(that % context.backend().log->allocated == Sizes{96, 96}) << "no memory for the first size";
    expect(that % copy_of(u) == std::vector<double>(10, 0.0));
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "follows arrays that come and go, over random sizes"_test = [] {
    const core::Context context{RecordingBackend()};
    const auto& log = *context.backend().log;
    auto random = [state = std::uint32_t{10}]() mutable {  // the same numbers in each run
      state = state * 1664525 + 1013904223;
      return state >> 16;
    };
    Registry registry(context);
    LocalIndex owned = 20;
    const core::Layout layout = registry.create_layout({.owned = owned, .ghost = 2});
    registry.allocate();
    std::vector<Array> arrays;
    std::vector<std::vector<double>> expected;  // the owned values of each
    std::size_t capacity = 27;                  // 22 values and 20% more
    for (int step = 0; step < 300; ++step) {
      const auto choice = random() % 6;
      if (choice == 0) {
        auto& array = arrays.emplace_back(layout.create_array<double>(Lifetime::persistent));
        auto& values = expected.emplace_back(static_cast<std::size_t>(owned));
        for (std::size_t i = 0; i < values.size(); ++i) { values[i] = array.values()[i] = random() % 1000; }
      } else if (choice == 1 and not arrays.empty()) {
        const auto index = static_cast<std::ptrdiff_t>(random() % arrays.size());
        arrays.erase(arrays.begin() + index);
        expected.erase(expected.begin() + index);
      } else {
        owned = std::max(0, static_cast<int>(owned) + static_cast<int>(random() % 11) - 5);
        const auto count = static_cast<std::size_t>(owned) + 2;
        const std::size_t allocations = log.allocated.size();
        registry.resize(layout, {.owned = owned, .ghost = 2}, keep_first);
        if (count <= capacity) { expect(that % log.allocated.size() == allocations); }
        if (count > capacity or arrays.empty()) { capacity = count + (count + 4) / 5; }
        for (auto& values : expected) { values.resize(static_cast<std::size_t>(owned), -1.0); }
      }
      for (std::size_t i = 0; i < arrays.size(); ++i) {
        const auto values = std::as_const(arrays[i]).values().first(static_cast<std::size_t>(owned));
        expect(that % std::vector(values.begin(), values.end()) == expected[i]) << "step=" << step;
      }
      const std::size_t bytes = arrays.empty() ? 0 : (arrays.size() + 1) * capacity * 8;
      expect(that % log.live == bytes) << "step=" << step;
      expect(that % registry.report().bytes() == bytes) << "step=" << step;
    }
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "waits for loops before memory is released"_test = [] {
    const core::Context context{RecordingBackend()};
    const auto& log = *context.backend().log;
    const auto start_loop = [&](auto values) {
      context.backend().for_each({0, static_cast<LocalIndex>(values.size())},
                                 [values](LocalIndex i) { values[static_cast<std::size_t>(i)] = 1; });
    };
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 2});
    auto u = layout.create_array<double>(Lifetime::persistent);
    registry.allocate();
    start_loop(u.values());
    registry.resize(layout, {.owned = 10}, [&](auto, auto to) { start_loop(to); });
    expect(not log.released_in_use);
    expect(that % log.finished_loops == log.loops);
    const auto fail = [&](auto, auto to) {
      start_loop(to);
      throw std::runtime_error("no transfer");
    };
    expect(throws<std::runtime_error>([&] { registry.resize(layout, {.owned = 100}, fail); }));
    expect(not log.released_in_use);
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "after a failed transfer the old size remains"_test = [] {
    for (const LocalIndex owned : {1, 100}) {
      const core::Context context{RecordingBackend()};
      Registry registry(context);
      const core::Layout layout = registry.create_layout({.owned = 3});
      std::vector<Array> arrays;
      arrays.reserve(3);
      for (int i = 0; i < 3; ++i) { arrays.push_back(layout.create_array<double>(Lifetime::persistent)); }
      auto work = layout.create_array<double>(Lifetime::scratch);
      registry.allocate();
      int calls = 0;
      const auto fail = [&](auto from, auto to) {
        if (++calls == 2) { core::fatal("no transfer"); }
        keep_first(from, to);
      };
      expect(throws<core::FatalError>([&] { registry.resize(layout, {.owned = owned}, fail); }));
      expect(that % layout.shape().owned == 3);
      registry.allocate();  // gives memory to those that lost it
      for (auto& array : arrays) { number(array, 1); }
      number(work, 1);
      registry.resize(layout, {.owned = 4}, keep_first);
      for (const auto& array : arrays) { expect(that % copy_of(array) == std::vector<double>{1, 2, 3, -1}); }
      arrays.clear();
      expect(that % context.backend().log->live == registry.report().bytes()) << "nothing is lost";
    }
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "old values survive if memory runs out"_test = [] {
    const core::Context context{RecordingBackend()};
    auto& log = *context.backend().log;
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 2});
    auto u = layout.create_array<double>(Lifetime::persistent);
    const auto work = layout.create_array<double>(Lifetime::scratch);
    registry.allocate();
    number(u, 1);
    log.limit = 50;
    expect(throws<core::FatalError>([&] { registry.resize(layout, {.owned = 10}, keep_first); }));
    expect(that % copy_of(u) == std::vector<double>{1, 2});
    log.limit = 96;
    registry.resize(layout, {.owned = 10}, keep_first);
    expect(that % copy_of(u) == std::vector<double>{1, 2, -1, -1, -1, -1, -1, -1, -1, -1});
    expect(that % work.values().size() == 10U);
    expect(that % log.live == 288U);
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "works after an allocation that failed half way"_test = [] {
    const core::Context context{RecordingBackend()};
    auto& log = *context.backend().log;
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 2}, {.headroom = 0.5});
    auto single = layout.create_array<float>(Lifetime::persistent);
    const auto u = layout.create_array<double>(Lifetime::persistent);
    log.limit = 12;  // enough for three floats
    expect(throws<core::FatalError>([&] { registry.allocate(); }));
    number(single, 1);
    registry.resize(layout, {.owned = 3}, keep_first);
    expect(that % copy_of(single) == std::vector<float>{1, 2, -1});
    log.limit = 24;
    registry.allocate();
    expect(that % copy_of(single) == std::vector<float>{1, 2, -1});
    expect(that % copy_of(u) == std::vector<double>(3, 0.0)) << "there was nothing to convert";
    expect(that % log.live == registry.report().bytes());
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "memory lost in a failed transfer is counted again"_test = [] {
    const core::Context context{RecordingBackend()};
    auto& log = *context.backend().log;
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 2}, {.headroom = 0});
    const auto u = layout.create_array<double>(Lifetime::persistent);
    const auto work = layout.create_array<double>(Lifetime::scratch);
    registry.allocate();
    const auto fail = [](auto, auto) { core::fatal("no transfer"); };
    expect(throws<core::FatalError>([&] { registry.resize(layout, {.owned = 3}, fail); }));
    expect(that % log.live == 16U) << "only u is left";
    const auto expect_needed = [&](const core::Shape& shape, const std::string& bytes) {
      try {
        registry.resize(layout, shape, keep_first);
        expect(false) << "nothing was thrown";
      } catch (const core::FatalError& error) {
        expect(error.message().starts_with("not enough memory: " + bytes + " bytes needed")) << error.what();
      }
    };
    log.available = 0;
    expect_needed({.owned = 10}, "224");  // 64 more for u, 80 for work and 80 for the spare
    expect_needed({.owned = 1}, "32");    // 16 for work and 16 for the spare
    log.available = 224;
    registry.resize(layout, {.owned = 10}, keep_first);
    expect(that % log.live == 240U);
    log.available = 0;
    registry.resize(layout, {.owned = 9}, keep_first);
    expect(that % u.values().size() == 9U) << "nothing more is needed";
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "misuse is caught"_test = [] {
    const auto resize = [](const core::Shape& shape, auto transfer) {
      const core::Context context{RecordingBackend()};
      Registry registry(context);
      const core::Layout layout = registry.create_layout({.owned = 2});
      std::optional<Array> u = layout.create_array<double>(Lifetime::persistent);
      registry.allocate();
      registry.resize(layout, shape, [&](auto, auto) { transfer(registry, layout, u); });
    };
    const auto nothing = [](auto&...) {};
    expect_asserts("shape.components >= 1", [&] { resize({.owned = -1}, nothing); });
    expect_asserts("shape.components >= 1", [&] { resize({.owned = 1, .components = 0}, nothing); });
    expect_asserts("during a transfer", [&] {
      resize({.owned = 1}, [](auto&, auto& layout, auto&) { (void)layout.template create_array<float>(Lifetime::scratch); });
    });
    expect_asserts("during a transfer", [&] { resize({.owned = 1}, [](auto&, auto&, auto& u) { u.reset(); }); });
    expect_asserts("during a transfer", [&] {
      resize({.owned = 1}, [](auto& registry, auto& layout, auto&) { registry.resize(layout, {.owned = 2}, keep_first); });
    });
    expect_asserts("during a transfer", [&] { resize({.owned = 1}, [](auto& registry, auto&, auto&) { registry.allocate(); }); });
    // The arguments of the transfer are the only values over the layout.
    for (const LocalIndex owned : {1, 20}) {  // within the room to grow, and beyond it
      expect_asserts("used during a transfer", [&] {
        resize({.owned = owned}, [](auto&, auto&, auto& u) { u->values()[0] = 1; });
      });
    }
    expect_asserts("another registry", [] {
      const core::Context context;
      core::MemoryRegistry registry(context);
      core::MemoryRegistry other(context);
      registry.resize(other.create_layout({.owned = 1}), {.owned = 2}, keep_first);
    });
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "clients are told after all arrays have changed"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 10});
    std::vector<std::string> calls;
    Client a{.name = "a", .layout = layout, .calls = &calls};
    Client b{.name = "b", .layout = layout, .calls = &calls};
    registry.connect(a);
    registry.connect(b);
    registry.allocate();
    expect(that % calls.size() == 0U);
    registry.resize(layout, {.owned = 12}, keep_first);
    expect(that % calls == std::vector<std::string>{"a 12 -1.000000", "b 12 -1.000000"}) << "without new memory";
    calls.clear();
    registry.resize(layout, {.owned = 13}, keep_first);
    expect(that % calls == std::vector<std::string>{"a 13 -1.000000", "b 13 -1.000000"}) << "with new memory";
    calls.clear();
    const auto fail = [](auto, auto) { throw std::runtime_error("no transfer"); };
    expect(throws<std::runtime_error>([&] { registry.resize(layout, {.owned = 1}, fail); }));
    expect(that % calls.size() == 0U) << "a failed transfer";
  };

  tag("fn:ansatz::core::MemoryRegistry::disconnect") / "a client that ends early is not told"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 1});
    std::vector<std::string> calls;
    std::optional<Client> a = Client{.name = "a", .layout = layout, .calls = &calls};
    Client b{.name = "b", .layout = layout, .calls = &calls};
    registry.connect(*a, "a");
    registry.connect(b, "b");
    registry.allocate();
    registry.disconnect(*a);
    expect(that % registry.report().clients.at(0).arrays == 1U) << "its arrays still count";
    a.reset();
    registry.resize(layout, {.owned = 3}, keep_first);
    expect(that % calls == std::vector<std::string>{"b 3 -1.000000"});
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "a client can resize a layout of its own"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 4});
    const core::Layout coarse = registry.create_layout({.owned = 2});
    std::vector<std::string> calls;
    Hierarchy hierarchy{.fine = {.name = "fine", .layout = layout, .calls = &calls},
                        .coarse = coarse,
                        .smoother = {.name = "smoother", .layout = coarse, .calls = &calls}};
    registry.connect(hierarchy);
    registry.allocate();
    registry.resize(layout, {.owned = 20}, keep_first);
    expect(that % calls == std::vector<std::string>{"hierarchy", "fine 20 -1.000000", "smoother 10 -1.000000"})
        << "each is told once";
    calls.clear();
    registry.disconnect(hierarchy);
    registry.resize(layout, {.owned = 21}, keep_first);
    expect(that % calls == std::vector<std::string>{"fine 21 -1.000000", "smoother 10 -1.000000"})
        << "a member at the same address stays connected";
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "a client can rebuild its parts when it is told"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 10}, {.headroom = 0});
    std::vector<std::string> calls;
    Rebuilding client{.layout = layout, .calls = &calls};
    registry.connect(client, "client");
    registry.allocate();
    for (const LocalIndex owned : {11, 12, 13}) {
      registry.resize(layout, {.owned = owned}, keep_first);
      std::vector<std::string> clients;
      for (const auto& [name, arrays, persistent, scratch] : registry.report().clients) {
        clients.push_back(name + ": " + std::to_string(persistent) + " + " + std::to_string(scratch));
      }
      const std::string bytes = std::to_string(8 * owned);
      expect(that % clients == std::vector<std::string>{"client: 0 + " + bytes, "part: " + bytes + " + 0"});
    }
    expect(that % calls.size() == 0U) << "the parts have the new size from the start";
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "an error in one client does not silence later resizes"_test = [] {
    struct Failing {
      bool fails = true;
      int calls = 0;
      void create_storage(Registry& /*registry*/) {}
      void after_resize() {
        ++calls;
        if (fails) { core::fatal("no preconditioner"); }
      }
    };
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 1});
    Failing client;
    registry.connect(client);
    expect(throws<core::FatalError>([&] { registry.resize(layout, {.owned = 2}, keep_first); }));
    expect(that % layout.shape().owned == 2);
    client.fails = false;
    registry.resize(layout, {.owned = 3}, keep_first);
    expect(that % client.calls == 2);
  };
};
}  // namespace
