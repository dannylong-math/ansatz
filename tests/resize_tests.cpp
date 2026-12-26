#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>

#include "child_process.hpp"
#include "recording_backend.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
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

  tag("fn:ansatz::core::MemoryRegistry::resize") / "more than the room to grow is an error"_test = [] {
    const core::Context context{RecordingBackend()};
    Registry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 10});
    const auto u = layout.create_array<double>(Lifetime::persistent);
    registry.allocate();
    expect(throws<core::FatalError>([&] { registry.resize(layout, {.owned = 13}, keep_first); }));
    expect(that % u.values().size() == 10U);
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
    for (const LocalIndex owned : {2, 4}) {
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
    registry.allocate();
    number(u, 1);
    number(v, 3);
    const double* const memory = v.values().data();
    for (const LocalIndex owned : {1, 2}) {
      registry.resize(a, {.owned = owned}, keep_first);
      expect(that % u.values().size() == static_cast<std::size_t>(owned));
      expect(that % copy_of(v) == std::vector<double>{3, 4});
      expect(v.values().data() == memory);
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
    // Within the room to grow. The arguments of the transfer are the only values over the layout.
    expect_asserts("used during a transfer", [&] {
      resize({.owned = 1}, [](auto&, auto&, auto& u) { u->values()[0] = 1; });
    });
    expect_asserts("another registry", [] {
      const core::Context context;
      core::MemoryRegistry registry(context);
      core::MemoryRegistry other(context);
      registry.resize(other.create_layout({.owned = 1}), {.owned = 2}, keep_first);
    });
  };
};
}  // namespace
