#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/sum_over_ranks.hpp>
#include <ansatz/core/vector.hpp>
#include <ansatz/linalg/block_vector.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../allocation_counter.hpp"
#include "../child_process.hpp"
#include "../recording_communication.hpp"
#include "../vector_archetypes.hpp"
#include "../vector_checks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <string_view>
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
static_assert(core::DistributedVector<linalg::BlockVector<archetype::DistributedVector>>,
              "a block needs nothing beyond the concept");

// Three block vectors with a block of one value and one of three, and a ghost behind each block.
template <class T, core::Communication C = core::comm::Single>
struct Vectors {
  using Layout = linalg::Layout<core::backend::Serial, C>;

  core::Context<core::backend::Serial, C> context{core::backend::Serial(), C()};
  core::MemoryRegistry<core::backend::Serial, C> registry{context};
  Layout short_layout{registry.create_layout({.owned = 1, .ghost = 1}, {.headroom = 0}),
                      {{.rank = 0, .send = {0}, .receive = {.begin = 1, .end = 2}}}};
  Layout long_layout{registry.create_layout({.owned = 3, .ghost = 1}, {.headroom = 0}),
                     {{.rank = 0, .send = {2}, .receive = {.begin = 3, .end = 4}}}};
  linalg::BlockLayout<Layout> layout{std::vector{short_layout, long_layout}};
  linalg::BlockVector<linalg::Vector<T, core::backend::Serial, C>> y =
      layout.template create_vector<T>(Lifetime::persistent);
  linalg::BlockVector<linalg::Vector<T, core::backend::Serial, C>> x =
      layout.template create_vector<T>(Lifetime::persistent);
  linalg::BlockVector<linalg::Vector<T, core::backend::Serial, C>> z =
      layout.template create_vector<T>(Lifetime::persistent);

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

  tag("fn:ansatz::linalg::BlockVector::max_norm") / tag("fn:ansatz::linalg::BlockVector::set_product") /
      tag("fn:ansatz::linalg::BlockVector::set_quotient") /
      tag("fn:ansatz::linalg::BlockVector::set_error_weights") / "works entry by entry in all blocks"_test = [] {
    Vectors<double> v;
    write(v.x, {3, 0, -4, 1});
    write(v.z, {2, 5, 4, 0.5});
    write(v.y, {0, 0, 0, 0});
    expect(that % v.x.max_norm() == 4.0);
    v.y.set_product(v.x, v.z);
    expect(that % read(v.y) == std::vector{6.0, 0.0, -16.0, 0.5});
    v.y.set_quotient(v.x, v.z);
    expect(that % read(v.y) == std::vector{1.5, 0.0, -1.0, 2.0});
    v.y.set_error_weights(v.x, 0.5, 0.25);
    expect(that % read(v.y) == std::vector{1 / 1.75, 4.0, 1 / 2.25, 1 / 0.75});
    v.x.set_product(v.x, v.x);
    expect(that % read(v.x) == std::vector{9.0, 0.0, 16.0, 1.0}) << "in place";
  };

  tag("fn:ansatz::linalg::BlockVector::set_random") / "gives each block other numbers"_test = [] {
    const core::Context context;
    core::MemoryRegistry registry(context);
    const linalg::BlockLayout layout(linalg::Layout(registry.create_layout({.owned = 1000})), 3);
    auto x = layout.create_vector<double>(Lifetime::persistent);
    auto y = layout.create_vector<double>(Lifetime::persistent);
    registry.allocate();
    x.set_random(0);
    y.set_random(1);
    const double deviation = 5 * std::sqrt(1000) / 3;
    for (std::size_t k = 0; k < 3; ++k) {
      expect(approx(x[k].dot(x[k]), 1000.0 / 3, 50)) << "k=" << k;
      expect(approx(x[k].dot(x[(k + 1) % 3]), 0.0, deviation)) << "k=" << k;
      for (std::size_t j = 0; j < 3; ++j) { expect(approx(x[k].dot(y[j]), 0.0, deviation)) << k << j; }
    }
    y.set_random(0);
    x -= y;
    expect(that % x.norm() == 0.0) << "the same seed gives the same numbers";
  };

  tag("fn:ansatz::linalg::BlockVector::max_norm") / tag("fn:ansatz::linalg::BlockVector::weighted_max_norm") /
      "is NaN if a value in any block is"_test = [](std::size_t place) {
    Vectors<double> v;
    std::array numbers{3.0, 0.0, 7.0, 1.0};
    write(v.z, {1, 1, 1, 1});
    numbers.at(place) = std::numeric_limits<double>::quiet_NaN();
    write(v.x, numbers);
    expect(std::isnan(v.x.max_norm()));
    expect(std::isnan(v.x.weighted_max_norm(v.z)));
  } | std::vector<std::size_t>{0, 1, 3};

  tag("fn:ansatz::linalg::BlockVector::copy") / "rounds to the other precision"_test = [] {
    Vectors<double> v;
    auto single = v.layout.create_vector<float>(Lifetime::scratch);
    write(single, {0, 0, 0, 0});
    write(v.x, {0.1, 1, 2, 3});
    single.copy(v.x);
    expect(that % read(single) == std::vector{double{0.1F}, 1.0, 2.0, 3.0});
    write(v.y, {0, 0, 0, 0});
    v.y = single;
    expect(that % read(v.y) == std::vector{double{0.1F}, 1.0, 2.0, 3.0});
  };

  tag("fn:ansatz::linalg::BlockVector::refresh_ghosts") / tag("fn:ansatz::linalg::BlockVector::combine_ghosts") /
      "exchanges the ghosts of every block"_test = [] {
    Vectors<double> v;
    write(v.x, {1, 2, 3, 4});
    std::as_const(v.x).refresh_ghosts();
    expect(that % v.x[0].values().back() == 1.0);
    expect(that % v.x[1].values().back() == 4.0);
    v.x.reset_ghosts(core::Combine::max);
    expect(that % v.x[0].values().back() == -std::numeric_limits<double>::infinity());
    expect(that % v.x[1].values().back() == -std::numeric_limits<double>::infinity());
    v.x[1].values().back() = 10;
    v.x.combine_ghosts(core::Combine::max);
    expect(that % v.x[0].values()[0] == 1.0);
    expect(that % v.x[1].values()[2] == 10.0);

    v.x.reset_ghosts(core::Combine::add);
    v.x[0].values().back() = 0.5;
    v.x.start_combine_ghosts(core::Combine::add).wait();
    expect(that % v.x[0].values()[0] == 1.5);
  };

  tag("fn:ansatz::linalg::BlockVector::start_refresh_ghosts") / "all blocks are on their way at once"_test = [] {
    const Vectors<double> v;
    auto exchange = v.x.start_refresh_ghosts();
    auto moved = std::move(exchange);
    moved.wait();
    expect(nothrow([&] { v.x.refresh_ghosts(); })) << "the first one is over";
    expect_asserts("one exchange", [] {
      const Vectors<double> w;
      auto first = w.x.start_refresh_ghosts();
      w.x[1].refresh_ghosts();
    });
  };

  tag("fn:ansatz::linalg::BlockVector::dot") / "each result needs one message for all blocks"_test = [] {
    Vectors<double, RecordingCommunication<>> v;
    auto& reductions = v.context.communication().log->reductions;
    reductions.clear();  // those of the layouts, which check their neighbors
    const auto expect_one = [&](double /*result*/, std::string_view name) {
      expect(that % reductions.size() == 1U) << name;
      reductions.clear();
    };
    expect_one(v.x.dot(v.y), "dot");
    expect_one(v.x.norm(), "norm");
    expect_one(v.x.wrms_norm(v.y), "wrms_norm");
    expect_one(v.x.max_norm(), "max_norm");
    expect_one(v.x.weighted_max_norm(v.y), "weighted_max_norm");
    std::ignore = core::sum_over_ranks(v.layout.context(), v.x.local_dot(v.y), v.x.local_norm(),
                                       v.x.local_wrms_norm(v.y));
    expect(that % reductions == std::vector<std::size_t>{4}) << "as many numbers as for one vector";
  };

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

  tag("fn:ansatz::linalg::BlockVector") / "follows a change of the size"_test = [](core::LocalIndex size) {
    Vectors<double> v;
    write(v.x, {1, 2, 3, 4});
    v.registry.resize(v.short_layout, {.owned = size}, []<class T>(std::span<const T> from, std::span<T> to) {
      std::ranges::fill(to, from.front());
    });
    expect(that % v.x[0].values().size() == static_cast<std::size_t>(size));
    expect(that % v.x[1].values().size() == 4U) << "the other block has another layout";
    expect(that % v.x.dot(v.x) == size + 29.0);
    v.y = 2 * v.x;
    expect(that % v.y.dot(v.x) == 2 * (size + 29.0));
  } | std::vector<core::LocalIndex>{1, 50};

  tag("fn:ansatz::linalg::BlockVector") / "moving hands over the blocks"_test = [] {
    Vectors<double> v;
    write(v.x, {1, 2, 3, 4});
    const double* const values = v.x[1].values().data();
    BlockVector moved = std::move(v.x);
    expect(moved[1].values().data() == values);
    v.y = std::move(moved);
    expect(v.y[1].values().data() == values);
    expect(that % read(v.y) == std::vector{1.0, 2.0, 3.0, 4.0});
  };

  tag("fn:ansatz::linalg::BlockVector") / "cannot be used after a move"_test = [] {
    const auto expect_noticed = [](auto use) {
      expect_asserts("moved from", [use] {
        Vectors<double> v;
        const BlockVector other = std::move(v.x);
        use(v.x);
      });
    };
    expect_noticed([](BlockVector& x) { x.zero(); });
    expect_noticed([](BlockVector& x) { x.refresh_ghosts(); });
    expect_noticed([](BlockVector& x) { x.reset_ghosts(core::Combine::add); });
    expect_noticed([](BlockVector& x) { x.combine_ghosts(core::Combine::add); });
    expect_noticed([](const BlockVector& x) { static_cast<void>(x.norm()); });
    expect_noticed([](const BlockVector& x) { static_cast<void>(x.max_norm()); });
  };

  tag("fn:ansatz::linalg::BlockVector::set_linear_combination") / "needs vectors with as many blocks"_test = [] {
    expect_asserts("different numbers of blocks", [] {
      Vectors<double> v;
      const linalg::BlockLayout three(std::vector{v.short_layout, v.long_layout, v.long_layout});
      const auto longer = three.create_vector<double>(Lifetime::scratch);
      v.y = 2 * v.x + longer;
    });
  };

  tag("fn:ansatz::linalg::BlockVector") / "algebra allocates nothing"_test = [] {
    Vectors<double> v;
    expect(that % count_allocations([&] {
             v.y = 2 * v.x + v.z - v.y;
             v.y += v.x;
             v.y *= v.y.dot(v.x) + v.y.norm();
             v.y = v.x;
           }) == 0);
  };

  tag("fn:ansatz::linalg::BlockVector::blocks") / "the number of blocks can be part of the type"_test = [] {
    Vectors<double> v;
    write(v.x, {1, 2, 3, 4});
    const std::span<const Vector, 2> blocks = std::as_const(v.x).blocks().first<2>();
    expect(that % blocks[1].values()[0] == 2.0);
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
