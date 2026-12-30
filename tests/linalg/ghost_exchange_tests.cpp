#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/linalg/basis.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../child_process.hpp"
#include "../ways_to_share.hpp"
#include "ring.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <random>
#include <source_location>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::Combine;
using Values = std::vector<double>;

struct Setup {
  bool some_ranks_empty;
  core::LayoutOptions options{};
  int nodes = 1;
};
constexpr std::array setups{
    Setup{false},
    Setup{true},
    Setup{false, copies_with_barrier},
    Setup{true, copies_with_barrier},
    Setup{false, copies_with_counters},
    Setup{true, copies_with_counters},
    // Ranks 0 and 2 are on one of two nodes, and 1 and 3 on the other.
    Setup{false, copies_with_barrier, 2},
    Setup{true, copies_with_barrier, 2},
    Setup{false, copies_with_counters, 2},
    Setup{true, copies_with_counters, 2},
    // Passes read these ghost values in place, but anybody else gets copies.
    Setup{false, in_place_with_barrier},
    Setup{true, in_place_with_barrier, 2},
    Setup{false, in_place_with_counters},
    Setup{true, in_place_with_counters, 2},
};
constexpr std::array setups_without_empty_ranks{setups[0], setups[2], setups[4],  setups[6],
                                                 setups[8], setups[10], setups[12]};
Ring create_ring(const Setup& setup) {
  return Ring(setup.some_ranks_empty, setup.options, setup.nodes);
}

// Sets the values of the entries, and those of the ghosts, from their global numbers.
template <class T, class Owned, class Ghost>
void fill(const Ring& ring, std::span<T> values, const Owned& owned, const Ghost& ghost) {
  std::size_t i = 0;
  for (const int entry : ring.owned(ring.rank())) {
    for (int c = 0; c < Ring::components; ++c) { values[i++] = static_cast<T>(owned(entry, c)); }
  }
  for (const int entry : ring.ghosts(ring.rank())) {
    for (int c = 0; c < Ring::components; ++c) { values[i++] = static_cast<T>(ghost(entry, c)); }
  }
}

template <class T, class Owned, class Ghost>
void expect_values(const Ring& ring, const Ring::Vector<T>& v, const Owned& owned,
                   const Ghost& ghost,
                   std::source_location where = std::source_location::current()) {
  std::vector<T> expected(v.values().size());
  fill(ring, std::span(expected), owned, ghost);
  expect(std::ranges::equal(v.values(), expected), where)
      << "rank=" << ring.rank();
}

template <class T, class Owned, class Ghost>
void fill(const Ring& ring, Ring::Vector<T>& v, const Owned& owned, const Ghost& ghost) {
  fill(ring, v.values(), owned, ghost);
}

double number(int entry, int component) { return (10.0 * entry) + component + 0.5; }
double other_number(int entry, int component) { return number(entry, component) + 1000; }
double unset(int /*entry*/, int /*component*/) { return -1; }
double zero(int /*entry*/, int /*component*/) { return 0; }

// What each rank adds to its ghosts. All ranks together give an entry these amounts.
double contribution(int rank, int component) { return (100.0 * (rank + 1)) + component; }
double contributions(const Ring& ring, int entry, int component) {
  double sum = 0;
  for (int rank = 0; rank < ring.size(); ++rank) {
    for (const int ghost : ring.ghosts(rank)) {
      if (ghost == entry) { sum += contribution(rank, component); }
    }
  }
  return sum;
}

// What an action reports, if it ends with a fatal error.
template <class Action>
std::string error_of(const Action& action) {
  try {
    action();
  } catch (const core::FatalError& error) {
    return std::string(error.message());
  }
  return "no error";
}

const suite<"ghost exchange"> ghost_exchange_suite = [] {
  tag("fn:ansatz::linalg::Vector::refresh_ghosts") /
      "gives ghosts the values of their owners, also through const"_test = [](const Setup& setup) {
    const Ring ring = create_ring(setup);
    const auto check = [&]<class T>(T /*type*/) {
      auto v = ring.create_vector<T>();
      fill(ring, v, number, unset);
      std::as_const(v).refresh_ghosts();
      expect_values(ring, v, number, number);
      v *= T(2);
      v.refresh_ghosts();
      const auto twice = [](int entry, int c) { return 2 * number(entry, c); };
      expect_values(ring, v, twice, twice);
    };
    check(double{});
    check(float{});
  } | setups;

  tag("fn:ansatz::linalg::Vector::combine_ghosts") /
      "adds what the ranks have in ghosts to the owners"_test = [](const Setup& setup) {
    const Ring ring = create_ring(setup);
    auto v = ring.create_vector<double>();
    fill(ring, v, number, [&](int, int c) { return contribution(ring.rank(), c); });
    v.combine_ghosts(Combine::add);
    const auto sum = [&](int entry, int c) {
      return number(entry, c) + contributions(ring, entry, c);
    };
    expect_values(ring, v, sum, zero);
    v.combine_ghosts(Combine::add);
    expect_values(ring, v, sum, zero);  // nothing is added twice
  } | setups;

  tag("fn:ansatz::linalg::Vector::combine_ghosts") /
      "finds the largest of the values in ghosts and owners"_test = [](const Setup& setup) {
    const Ring ring = create_ring(setup);
    auto v = ring.create_vector<double>();
    // The ghost is larger for even entries only. All values are negative.
    const auto owned = [](int entry, int c) { return -10.0 - entry - c; };
    const auto ghost = [](int entry, int c) { return entry % 2 == 0 ? -5.0 - c : -100.0; };
    fill(ring, v, owned, ghost);
    v.combine_ghosts(Combine::max);
    const auto lowest = [](int, int) { return -std::numeric_limits<double>::infinity(); };
    const auto largest = [&](int entry, int c) {
      return contributions(ring, entry, c) > 0 ? std::max(owned(entry, c), ghost(entry, c))
                                               : owned(entry, c);
    };
    expect_values(ring, v, largest, lowest);
  } | setups;

  tag("fn:ansatz::linalg::Vector::combine_ghosts") / "a NaN is the largest value"_test = [](const Setup& setup) {
    const Ring ring = create_ring(setup);
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    auto v = ring.create_vector<double>();
    fill(ring, v, number, [](int, int c) { return c == 0 ? nan : 1e6; });
    v.values()[1] = nan;  // component 1 of the first entry, which is a ghost of another rank
    v.combine_ghosts(Combine::max);
    expect(std::isnan(v.values()[0])) << "from the ghost";
    expect(std::isnan(v.values()[1])) << "from the owner";
  } | setups_without_empty_ranks;

  tag("fn:ansatz::linalg::Vector::start_refresh_ghosts") /
      "several exchanges can be on their way"_test = [](const Setup& setup) {
    const Ring ring = create_ring(setup);
    auto u = ring.create_vector<double>();
    auto v = ring.create_vector<float>();
    auto w = ring.create_vector<double>();
    fill(ring, u, number, unset);
    fill(ring, v, other_number, unset);
    fill(ring, w, zero, [&](int, int c) { return contribution(ring.rank(), c); });
    auto first = u.start_refresh_ghosts();
    auto second = v.start_refresh_ghosts();
    auto third = w.start_combine_ghosts(Combine::add);
    std::optional kept(std::move(first));  // solvers may keep them in members
    std::optional kept_sum(std::move(third));
    kept_sum->wait();
    second.wait();
    kept->wait();
    kept_sum->wait();  // does nothing
    expect_values(ring, u, number, number);
    expect_values(ring, v, other_number, other_number);
    expect_values(ring, w, [&](int entry, int c) { return contributions(ring, entry, c); }, zero);
  } | setups;

  tag("fn:ansatz::linalg::GhostExchange") / "is finished when it is dropped"_test = [](const Setup& setup) {
    const Ring ring = create_ring(setup);
    auto u = ring.create_vector<double>();
    auto v = ring.create_vector<double>();
    fill(ring, u, number, unset);
    fill(ring, v, zero, [&](int, int c) { return contribution(ring.rank(), c); });
    {
      const auto refresh = u.start_refresh_ghosts();
      const auto combine = v.start_combine_ghosts(Combine::add);
      std::this_thread::sleep_for(std::chrono::milliseconds(ring.rank()));
    }
    expect_values(ring, u, number, number);
    expect_values(ring, v, [&](int entry, int c) { return contributions(ring, entry, c); }, zero);
  } | setups;

  // Each rank waits in an order of its own, with pauses, and changes its values right after that.
  tag("fn:ansatz::linalg::Vector::start_refresh_ghosts") / tag("slow") /
      "gives the values at the start, whoever waits first"_test = [](const Setup& setup) {
    const Ring ring = create_ring(setup);
    std::minstd_rand random(static_cast<unsigned>(ring.rank() + 1));
    const auto pause = [&] {
      std::this_thread::sleep_for(std::chrono::microseconds(random() % 100));
    };
    auto u = ring.create_vector<double>();
    auto sum = ring.create_vector<float>();
    for (int step = 0; step < 50; ++step) {
      const auto now = [&](int entry, int c) { return number(entry, c) + (1000 * step); };
      fill(ring, u, now, unset);
      fill(ring, sum, zero, [&](int, int c) { return contribution(ring.rank(), c); });
      pause();
      auto refresh = u.start_refresh_ghosts();
      pause();
      auto combine = sum.start_combine_ghosts(Combine::add);
      pause();
      const auto finish_refresh = [&] {
        refresh.wait();
        expect_values(ring, u, now, now);
        std::ranges::fill(u.values(), -1.0);
        pause();
      };
      const bool refresh_first = random() % 2 == 0;
      if (refresh_first) { finish_refresh(); }
      combine.wait();
      expect_values(ring, sum, [&](int entry, int c) { return contributions(ring, entry, c); }, zero);
      std::ranges::fill(sum.values(), -1.0F);
      if (not refresh_first) { finish_refresh(); }
    }
  } | setups;

  tag("fn:ansatz::linalg::GhostExchange::wait") / "ranks may wait before or after a norm"_test = [](const Setup& setup) {
    const Ring ring = create_ring(setup);
    auto u = ring.create_vector<double>();
    auto sum = ring.create_vector<double>();
    auto ones = ring.create_vector<double>();
    std::ranges::fill(ones.values(), 1.0);
    for (int step = 0; step < 10; ++step) {
      fill(ring, u, number, other_number);
      fill(ring, sum, zero, [&](int, int c) { return contribution(ring.rank(), c); });
      auto refresh = u.start_refresh_ghosts();
      auto combine = sum.start_combine_ghosts(Combine::add);
      const bool waits_first = (step + ring.rank()) % 2 == 0;
      if (waits_first) { refresh.wait(); }
      expect(that % ones.dot(ones) == Ring::entries * Ring::components);
      combine.wait();
      refresh.wait();
      expect_values(ring, u, number, number);
      expect_values(ring, sum, [&](int entry, int c) { return contributions(ring, entry, c); }, zero);
    }
  } | setups;

  tag("fn:ansatz::linalg::Vector::start_refresh_ghosts") / tag("fn:ansatz::linalg::Vector::values") /
      "a vector cannot be changed during an exchange"_test = [](const Setup& setup) {
    if (not has_assertions) {
      expect(true);
      return;
    }
    const Ring ring = create_ring(setup);
    auto u = ring.create_vector<double>();
    auto x = ring.create_vector<double>();
    const auto rounded = ring.create_vector<float>();
    const auto basis = ring.layout().create_basis<double>(1);
    const std::array one{1.0};
    fill(ring, u, number, unset);
    const auto check = [&](const auto& change, int line) {
      const auto expect_error = [&] {
        const std::string error = error_of(change);
        expect(error.starts_with("a vector was changed when other ranks")) << "line" << line << error;
      };
      {
        const auto refresh = u.start_refresh_ghosts();
        expect_error();
      }
      expect_values(ring, u, number, number);
      {
        const auto combine = u.start_combine_ghosts(Combine::max);
        expect_error();
      }
      expect_values(ring, std::as_const(u), number, [](int, int) {
        return -std::numeric_limits<double>::infinity();
      });
    };
    check([&] { u.zero(); }, __LINE__);
    check([&] { u = x; }, __LINE__);
    check([&] { u = rounded; }, __LINE__);
    check([&] { u *= 2.0; }, __LINE__);
    check([&] { u += 2.0 * x; }, __LINE__);
    check([&] { u = x + 2.0 * x; }, __LINE__);
    check([&] { u.set_product(x, x); }, __LINE__);
    check([&] { u.set_quotient(x, x); }, __LINE__);
    check([&] { u.add_scaled_basis(one, basis); }, __LINE__);
    check([&] { u.reset_ghosts(Combine::add); }, __LINE__);
    check([&] { (void)u.values(); }, __LINE__);
    check([&] { (void)u.owned_values(); }, __LINE__);

    // Others may read it at the same time.
    const auto refresh = u.start_refresh_ghosts();
    x = u;
    expect(that % error_of([&] { (void)std::as_const(u).values(); }) == std::string("no error"));
  } | setups;

  tag("fn:ansatz::linalg::GhostExchange::wait") / tag("fn:ansatz::linalg::Vector::start_refresh_ghosts") /
      "a change through old values is found at the end"_test = [](const Setup& setup) {
    if (not has_assertions) {
      expect(true);
      return;
    }
    const Ring ring = create_ring(setup);
    auto u = ring.create_vector<double>();
    fill(ring, u, number, unset);
    const std::span<double> kept = u.values();
    const std::string changed = "a vector was changed when other ranks";
    {
      auto refresh = u.start_refresh_ghosts();
      if (not kept.empty()) { kept[0] += 1; }  // others have a ghost of the first entry
      expect(error_of([&] { refresh.wait(); }).starts_with(kept.empty() ? "no error" : changed));
    }
    {
      auto refresh = u.start_refresh_ghosts();
      for (double& value : kept) { value = -value; }  // an even number in each entry
      expect(error_of([&] { refresh.wait(); }).starts_with(kept.empty() ? "no error" : changed));
    }
    u.reset_ghosts(Combine::add);
    {
      auto combine = u.start_combine_ghosts(Combine::add);
      if (not kept.empty()) { kept.back() += 1; }
      expect(error_of([&] { combine.wait(); }).starts_with(kept.empty() ? "no error" : changed));
    }
    expect(that % error_of([&] { u.refresh_ghosts(); }) == std::string("no error"));
  } | setups;

  // Rank 0 owns one entry, and the others have a ghost of it. If the 1 of rank 3 is not added
  // last, it is lost, as 1e16 + 1 = 1e16 in double.
  tag("fn:ansatz::linalg::Vector::combine_ghosts") / "adds in the order of the ranks"_test = [](const Setup& setup) {
    const core::Context context{core::backend::Serial(), PretendedNodes(setup.nodes)};
    const int rank = context.communication().rank();
    const int size = context.communication().size();
    core::MemoryRegistry registry(context);
    std::vector<linalg::GhostNeighbor> neighbors;
    if (rank == 0) {
      for (int other = size - 1; other > 0; --other) {
        neighbors.push_back({.rank = other, .send = {0}, .receive = {}});
      }
    } else {
      neighbors.push_back({.rank = 0, .send = {}, .receive = {.begin = 0, .end = 1}});
    }
    const linalg::Layout layout(
        registry.create_layout({.owned = rank == 0 ? 1 : 0, .ghost = rank == 0 ? 0 : 1},
                               setup.options),
        neighbors);
    auto v = layout.create_vector<double>(core::Lifetime::scratch);
    registry.allocate();
    for (int repetition = 0; repetition < 10; ++repetition) {
      v.values()[0] = Values{0.0, 1e16, -1e16, 1.0}[static_cast<std::size_t>(rank)];
      std::this_thread::sleep_for(std::chrono::microseconds((size - rank) * 100));
      v.combine_ghosts(Combine::add);
      const Values sums{0.0, 1e16, 0.0, 1.0};
      expect(that % v.values()[0] == (rank == 0 ? sums[static_cast<std::size_t>(size - 1)] : 0.0));
    }
  } | setups;

  // Otherwise rank 0 would wait for a message that nobody sends.
  tag("fn:ansatz::linalg::Vector::refresh_ghosts") /
      "a neighbor without shared entries may be listed on one side only"_test = [] {
    const ansatz::core::Context context{Ring::Backend(), ansatz::core::comm::Mpi()};
    const auto& communication = context.communication();
    ansatz::core::MemoryRegistry registry(context);
    std::vector<ansatz::linalg::GhostNeighbor> neighbors;
    if (communication.rank() == 0) {
      neighbors.push_back({.rank = communication.size() - 1, .send = {}, .receive = {}});
    }
    const ansatz::linalg::Layout layout(registry.create_layout({.owned = 1}), neighbors);
    auto v = layout.create_vector<double>(ansatz::core::Lifetime::scratch);
    registry.allocate();
    v.values()[0] = 3.0;
    v.refresh_ghosts();
    expect(that % v.values()[0] == 3.0);
  };

  tag("fn:ansatz::linalg::Vector::reset_ghosts") / "old ghost values count no more"_test = [] {
    const Ring ring(false);
    auto v = ring.create_vector<double>();
    fill(ring, v, number, other_number);
    v.reset_ghosts(Combine::add);
    expect_values(ring, v, number, zero);
    v.combine_ghosts(Combine::add);
    expect_values(ring, v, number, zero);

    fill(ring, v, number, other_number);
    v.reset_ghosts(Combine::max);
    v.combine_ghosts(Combine::max);
    const auto lowest = [](int, int) { return -std::numeric_limits<double>::infinity(); };
    expect_values(ring, v, number, lowest);
  };
};
}  // namespace
