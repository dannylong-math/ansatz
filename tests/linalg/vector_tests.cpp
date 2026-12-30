#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../child_process.hpp"
#include "../recording_backend.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::Lifetime;
using Vector = linalg::Vector<double>;

static_assert(not std::is_copy_constructible_v<Vector>);
static_assert(std::is_copy_assignable_v<Vector>);
static_assert(std::is_nothrow_move_constructible_v<Vector>);
static_assert(std::is_nothrow_move_assignable_v<Vector>);
static_assert(std::same_as<Vector::value_type, double>);
static_assert(std::same_as<Vector::layout_type, linalg::Layout<>>);

template <class T>
std::vector<T> copy_of(std::span<const T> values) {
  return {values.begin(), values.end()};
}

Vector take(Vector& vector) { return std::move(vector); }

template <class T>
void expect_zeros() {
  const core::Context context{RecordingBackend()};
  core::MemoryRegistry registry(context);
  const linalg::Layout layout(registry.create_layout({.owned = 2, .ghost = 1, .components = 2}));
  auto u = layout.create_vector<T>(Lifetime::persistent);
  expect(that % context.backend().log->allocated.size() == 0U);
  registry.allocate();
  expect(that % copy_of(std::as_const(u).values()) == std::vector<T>(6, T(0)));
  expect(that % u.owned_values().size() == 4U);
  expect(u.owned_values().data() == u.values().data());
  expect(u.layout() == layout);
}

const suite<"vector"> vector_suite = [] {
  tag("fn:ansatz::linalg::Layout::create_vector") / "gives zeros of either precision"_test = [] {
    expect_zeros<float>();
    expect_zeros<double>();
  };

  tag("fn:ansatz::linalg::Layout::create_vector") / "registers the vector with its lifetime"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 4}, {.headroom = 0}));
    const auto u = layout.create_vector<double>(Lifetime::persistent);
    {
      const auto work = layout.create_vector<float>(Lifetime::scratch);
      const auto clients = registry.allocate().clients;
      expect(that % clients.size() == 1U) << fatal;
      expect(that % clients[0].persistent == 32U);
      expect(that % clients[0].scratch == 16U);
    }
    expect(that % registry.report().bytes() == 64U) << "work is gone, u and its spare are left";
  };

  tag("fn:ansatz::linalg::Vector") / "a move hands over the memory without allocating"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 2}, {.headroom = 0}));
    auto u = layout.create_vector<double>(Lifetime::persistent);
    auto target = layout.create_vector<double>(Lifetime::persistent);
    registry.allocate();
    u.values()[1] = 3.0;
    const double* const memory = u.values().data();
    auto moved = std::move(u);
    expect(moved.values().data() == memory);
    target = std::move(moved);
    expect(target.values().data() == memory);
    expect(target.layout() == layout);
    expect(that % copy_of(std::as_const(target).values()) == std::vector{0.0, 3.0});
    expect(that % context.backend().log->allocated.size() == 3U) << "two vectors and a spare";
    expect(that % registry.report().bytes() == 32U) << "the old memory of target is released";
  };

  tag("fn:ansatz::linalg::Vector::operator=") / "copies the owned values only"_test = [] {
    const core::Context context{RecordingBackend()};
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 2, .ghost = 1}));
    auto u = layout.create_vector<double>(Lifetime::persistent);
    auto v = layout.create_vector<double>(Lifetime::scratch);
    registry.allocate();
    std::ranges::copy(std::vector{1.0, 2.0, 3.0}, u.values().begin());
    v = u;
    expect(that % copy_of(std::as_const(v).values()) == std::vector{1.0, 2.0, 0.0});
    u.values()[0] = 9.0;
    expect(that % v.values()[0] == 1.0) << "v has memory of its own";
    const auto& same = v;
    v = same;
    expect(that % copy_of(std::as_const(v).values()) == std::vector{1.0, 2.0, 0.0});
    expect(that % context.backend().log->allocated.size() == 3U) << "two vectors and a spare";
  };

  tag("fn:ansatz::core::MemoryRegistry::resize") / "vectors follow the size of their layout"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout({.owned = 2, .ghost = 1}));
    auto u = layout.create_vector<double>(Lifetime::persistent);
    auto v = layout.create_vector<double>(Lifetime::scratch);
    registry.allocate();
    std::ranges::copy(std::vector{1.0, 2.0, 3.0}, u.values().begin());
    registry.resize(layout, {.owned = 7, .ghost = 2}, []<class T>(std::span<const T> from, std::span<T> to) {
      std::ranges::copy(from, to.begin());
    });
    expect(that % copy_of(std::as_const(u).values()) == std::vector{1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    expect(that % u.owned_values().size() == 7U);
    v = u;
    expect(that % copy_of(std::as_const(v).owned_values()) == copy_of(std::as_const(u).owned_values()));
  };

  tag("fn:ansatz::linalg::Vector::operator=") / "another layout is caught"_test = [] {
    expect_asserts("different layouts", [] {
      const core::Context context;
      core::MemoryRegistry registry(context);
      const linalg::Layout layout(registry.create_layout({.owned = 2}));
      const linalg::Layout other(registry.create_layout({.owned = 2}));
      auto u = layout.create_vector<double>(Lifetime::scratch);
      const auto v = other.create_vector<double>(Lifetime::scratch);
      registry.allocate();
      u = v;
    });
  };

  tag("fn:ansatz::linalg::Vector::operator=") / "a vector that was moved from is caught"_test = [] {
    expect_asserts("after it was moved from", [] {
      const core::Context context;
      core::MemoryRegistry registry(context);
      const linalg::Layout layout(registry.create_layout({.owned = 2}));
      auto u = layout.create_vector<double>(Lifetime::scratch);
      const auto v = layout.create_vector<double>(Lifetime::scratch);
      registry.allocate();
      const auto taken = take(u);
      u = v;
    });
  };

  tag("fn:ansatz::linalg::Vector::values") / "use before the allocation is caught"_test = [] {
    expect_asserts("before MemoryRegistry::allocate()", [] {
      const core::Context context;
      core::MemoryRegistry registry(context);
      const linalg::Layout layout(registry.create_layout({.owned = 2}));
      auto u = layout.create_vector<double>(Lifetime::scratch);
      u.values()[0] = 1.0;
    });
  };
};
}  // namespace
