#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>

#include "child_process.hpp"
#include "recording_backend.hpp"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::Lifetime;
using core::LocalIndex;
using Array = core::Array<double, RecordingBackend>;
using Sizes = std::vector<std::size_t>;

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
};
}  // namespace
