#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../child_process.hpp"
#include "../vector_archetypes.hpp"
#include "../vector_checks.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::Lifetime;
using Vector = linalg::Vector<double>;
using BlockVector = linalg::BlockVector<Vector>;

static_assert(not std::is_copy_constructible_v<BlockVector>);
static_assert(std::is_copy_assignable_v<BlockVector>);
static_assert(std::is_nothrow_move_constructible_v<BlockVector>);
static_assert(std::is_nothrow_move_assignable_v<BlockVector>);
static_assert(core::Vector<linalg::BlockVector<archetype::DistributedVector>>,
              "a block needs nothing beyond the concept");

// Three block vectors with a block of one value and one of three, and a ghost behind each block.
template <class T>
struct Vectors {
  core::Context<> context;
  core::MemoryRegistry<> registry{context};
  linalg::Layout<> short_layout{registry.create_layout({.owned = 1, .ghost = 1}, {.headroom = 0})};
  linalg::Layout<> long_layout{registry.create_layout({.owned = 3, .ghost = 1}, {.headroom = 0})};
  linalg::BlockLayout<linalg::Layout<>> layout{std::vector{short_layout, long_layout}};
  linalg::BlockVector<linalg::Vector<T>> y = layout.template create_vector<T>(Lifetime::persistent);
  linalg::BlockVector<linalg::Vector<T>> x = layout.template create_vector<T>(Lifetime::persistent);
  linalg::BlockVector<linalg::Vector<T>> z = layout.template create_vector<T>(Lifetime::persistent);

  Vectors() { registry.allocate(); }
};

constexpr double ghost = 1000;  // would show up in every result

// Sets the four owned values, and the ghosts.
void write(auto& vector, const std::array<double, 4>& numbers) {
  using T = std::remove_cvref_t<decltype(vector)>::value_type;
  std::size_t next = 0;
  for (auto& block : vector.blocks()) {
    std::ranges::fill(block.values(), T(ghost));
    for (T& value : block.owned_values()) { value = static_cast<T>(numbers.at(next++)); }
  }
}

std::vector<double> read(const auto& vector) {
  std::vector<double> numbers;
  for (const auto& block : vector.blocks()) {
    for (const auto value : block.owned_values()) { numbers.push_back(value); }
    expect(that % double{block.values().back()} == ghost) << "ghost values are not changed";
  }
  return numbers;
}

const suite<"block vector"> block_vector_suite = [] {
  tag("fn:ansatz::linalg::BlockVector") / "has the algebra of one long vector"_test = []<class T>() {
    Vectors<T> v;
    check_vector(v.y, v.x, v.z, [](auto& vector, const auto& numbers) { write(vector, numbers); },
                 [](const auto& vector) { return read(vector); }, [](T result) { return double{result}; });
  } | std::tuple<float, double>{};

  tag("fn:ansatz::linalg::BlockLayout") / "creates any number of equal blocks"_test = [](int count) {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::Layout one(registry.create_layout({.owned = 2}, {.headroom = 0}));
    const linalg::BlockLayout layout(one, count);
    auto u = layout.create_vector<double>(Lifetime::persistent);
    const auto work = layout.create_vector<float>(Lifetime::scratch);
    const core::MemoryReport report = registry.allocate();
    const auto blocks = static_cast<std::size_t>(count);
    expect(that % layout.blocks().size() == blocks);
    expect(that % u.blocks().size() == blocks);
    expect(that % u.layout().blocks().size() == blocks);
    expect(that % report.clients.front().persistent == blocks * 16) << "all blocks are in the report";
    expect(that % report.clients.front().scratch == blocks * 8);
    expect(that % report.spare == 16U) << "one spare for all blocks";
    for (const Vector& block : u.blocks()) { expect(block.layout() == one); }
  } | std::vector{1, 2, 5};

  tag("fn:ansatz::linalg::BlockLayout") / "needs blocks of one registry"_test = [] {
    const core::Context context;
    const core::Context another;
    core::MemoryRegistry registry(context);
    core::MemoryRegistry other(another);
    const linalg::Layout a(registry.create_layout({.owned = 2}));
    const linalg::Layout b(other.create_layout({.owned = 2}));
    expect(throws<core::FatalError>([&] { const linalg::BlockLayout layout(std::vector{a, b}); }));
    expect(throws<core::FatalError>([&] { const linalg::BlockLayout layout(a, 0); }));
    expect(throws<core::FatalError>([&] { const linalg::BlockLayout layout(a, -1); }));
  };

  tag("fn:ansatz::linalg::BlockVector") / "both sides need the same number of blocks"_test = [] {
    expect_asserts("numbers of blocks", [] {
      Vectors<double> v;
      const linalg::BlockLayout three(v.long_layout, 3);
      auto x = three.create_vector<double>(Lifetime::scratch);
      x = v.x;
    });
  };
};
}  // namespace
