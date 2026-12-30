#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>

#include "ring.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <source_location>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::Combine;
using Values = std::vector<double>;

constexpr std::array some_ranks_empty{false, true};

// Sets the values of the entries, and those of the ghosts, from their global numbers.
template <class T, class Owned, class Ghost>
void fill(const Ring& ring, Ring::Vector<T>& v, const Owned& owned, const Ghost& ghost) {
  std::size_t i = 0;
  for (const int entry : ring.owned(ring.rank())) {
    for (int c = 0; c < Ring::components; ++c) { v.values()[i++] = static_cast<T>(owned(entry, c)); }
  }
  for (const int entry : ring.ghosts(ring.rank())) {
    for (int c = 0; c < Ring::components; ++c) { v.values()[i++] = static_cast<T>(ghost(entry, c)); }
  }
}

template <class T, class Owned, class Ghost>
void expect_values(const Ring& ring, const Ring::Vector<T>& v, const Owned& owned,
                   const Ghost& ghost,
                   std::source_location where = std::source_location::current()) {
  auto expected = ring.create_vector<T>();
  fill(ring, expected, owned, ghost);
  expect(std::ranges::equal(v.values(), std::as_const(expected).values()), where)
      << "rank=" << ring.rank();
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

const suite<"ghost exchange"> ghost_exchange_suite = [] {
  tag("fn:ansatz::linalg::Vector::refresh_ghosts") /
      "gives ghosts the values of their owners, also through const"_test = [](bool empty) {
    const Ring ring(empty);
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
  } | some_ranks_empty;

  tag("fn:ansatz::linalg::Vector::combine_ghosts") /
      "adds what the ranks have in ghosts to the owners"_test = [](bool empty) {
    const Ring ring(empty);
    auto v = ring.create_vector<double>();
    fill(ring, v, number, [&](int, int c) { return contribution(ring.rank(), c); });
    v.combine_ghosts(Combine::add);
    const auto sum = [&](int entry, int c) {
      return number(entry, c) + contributions(ring, entry, c);
    };
    expect_values(ring, v, sum, zero);
    v.combine_ghosts(Combine::add);
    expect_values(ring, v, sum, zero);  // nothing is added twice
  } | some_ranks_empty;

  tag("fn:ansatz::linalg::Vector::combine_ghosts") /
      "finds the largest of the values in ghosts and owners"_test = [](bool empty) {
    const Ring ring(empty);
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
  } | some_ranks_empty;

  tag("fn:ansatz::linalg::Vector::combine_ghosts") / "a NaN is the largest value"_test = [] {
    const Ring ring(false);
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    auto v = ring.create_vector<double>();
    fill(ring, v, number, [](int, int c) { return c == 0 ? nan : 1e6; });
    v.values()[1] = nan;  // component 1 of the first entry, which is a ghost of another rank
    v.combine_ghosts(Combine::max);
    expect(std::isnan(v.values()[0])) << "from the ghost";
    expect(std::isnan(v.values()[1])) << "from the owner";
  };

  tag("fn:ansatz::linalg::Vector::start_refresh_ghosts") /
      "several exchanges can be on their way"_test = [](bool empty) {
    const Ring ring(empty);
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
  } | some_ranks_empty;

  tag("fn:ansatz::linalg::GhostExchange") / "is finished when it is dropped"_test = [] {
    const Ring ring(false);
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
  };

  // Rank 0 owns one entry, and the others have a ghost of it. If the 1 of rank 3 is not added
  // last, it is lost, as 1e16 + 1 = 1e16 in double.
  tag("fn:ansatz::linalg::Vector::combine_ghosts") / "adds in the order of the ranks"_test = [] {
    const core::Context context{core::backend::Serial(), core::comm::Mpi()};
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
        registry.create_layout({.owned = rank == 0 ? 1 : 0, .ghost = rank == 0 ? 0 : 1}),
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
  };

  // Otherwise rank 0 would wait for a message that nobody sends.
  tag("fn:ansatz::linalg::Vector::refresh_ghosts") /
      "a neighbor without shared entries may be listed on one side only"_test = [] {
    const ansatz::core::Context context{Ring::Serial(), Ring::Mpi()};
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
