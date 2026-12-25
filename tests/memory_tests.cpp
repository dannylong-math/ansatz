#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>

#include "child_process.hpp"
#include "recording_backend.hpp"

#include <cstddef>
#include <limits>
#include <optional>
#include <span>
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

template <class T>
std::vector<T> copy_of(std::span<const T> values) {
  return {values.begin(), values.end()};
}

template <class T>
T take(T& object) {
  return std::move(object);
}

const suite<"memory"> memory_suite = [] {
  tag("fn:ansatz::core::MemoryRegistry::allocate") / "allocates all arrays, and nothing does before"_test = [] {
    const core::Context context{RecordingBackend()};
    const auto& allocated = context.backend().log->allocated;
    core::MemoryRegistry registry(context);
    const core::Layout layout = registry.create_layout({.owned = 3, .ghost = 1, .components = 2});
    const auto a = layout.create_array<double>(Lifetime::persistent);
    const auto b = layout.create_array<float>(Lifetime::scratch);
    expect(that % allocated.size() == 0U);
    registry.allocate();
    expect(that % allocated == std::vector<std::size_t>{64, 32});
    registry.allocate();
    expect(that % allocated.size() == 2U) << "a second call has nothing to do";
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
    expect(that % context.backend().log->allocated.size() == 2U);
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
    expect(that % context.backend().log->allocated.size() == 2U);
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
    const core::Layout small = registry.create_layout({.owned = 12});
    const core::Layout large = registry.create_layout({.owned = 13});
    const auto fits = small.create_array<double>(Lifetime::scratch);
    const auto too_large = large.create_array<double>(Lifetime::scratch);
    expect(throws<core::FatalError>([&] { registry.allocate(); }));
  };

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "can be called again after a failure"_test = [] {
    const core::Context context{RecordingBackend()};
    auto& log = *context.backend().log;
    log.limit = 100;
    core::MemoryRegistry registry(context);
    const core::Layout small = registry.create_layout({.owned = 1});
    const core::Layout large = registry.create_layout({.owned = 13});
    auto first = small.create_array<double>(Lifetime::persistent);
    const auto second = large.create_array<double>(Lifetime::scratch);
    expect(throws<core::FatalError>([&] { registry.allocate(); }));
    first.values()[0] = 5.0;
    const auto between = small.create_array<double>(Lifetime::scratch);
    expect(that % log.allocated == std::vector<std::size_t>{8});
    log.limit = 104;
    registry.allocate();
    expect(that % log.allocated == std::vector<std::size_t>{8, 104, 8});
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

  tag("fn:ansatz::core::MemoryRegistry::allocate") / "checks that a vector fits the local index"_test = [] {
    constexpr LocalIndex max = std::numeric_limits<LocalIndex>::max();
    for (const core::Shape shape : {core::Shape{.owned = max, .ghost = 1},
                                    core::Shape{.owned = max / 2 + 1, .components = 2}}) {
      const core::Context context{RecordingBackend()};
      core::MemoryRegistry registry(context);
      const core::Layout good = registry.create_layout({.owned = 1});
      const core::Layout bad = registry.create_layout(shape);
      const auto first = good.create_array<double>(Lifetime::scratch);
      const auto second = bad.create_array<double>(Lifetime::scratch);
      try {
        registry.allocate();
        expect(false) << "nothing was thrown";
      } catch (const core::FatalError& error) {
        expect(error.message().contains("does not fit a local index")) << error.what();
      }
      expect(that % context.backend().log->allocated.size() == 0U);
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
