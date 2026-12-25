#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>

#include "recording_backend.hpp"

#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
using core::Lifetime;

static_assert(not std::is_copy_constructible_v<core::Array<double>>);
static_assert(not std::is_copy_assignable_v<core::Array<double>>);
static_assert(std::is_nothrow_move_constructible_v<core::Array<double>>);
static_assert(std::is_nothrow_move_assignable_v<core::Array<double>>);
static_assert(not std::is_constructible_v<core::MemoryRegistry<>, core::Context<>>);

template <class T>
std::vector<T> copy_of(std::span<const T> values) {
  return {values.begin(), values.end()};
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
