#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>

#include "ring.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <optional>
#include <source_location>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;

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

  tag("fn:ansatz::linalg::Vector::start_refresh_ghosts") /
      "several exchanges can be on their way"_test = [](bool empty) {
    const Ring ring(empty);
    auto u = ring.create_vector<double>();
    auto v = ring.create_vector<float>();
    fill(ring, u, number, unset);
    fill(ring, v, other_number, unset);
    auto first = u.start_refresh_ghosts();
    auto second = v.start_refresh_ghosts();
    std::optional kept(std::move(first));  // solvers may keep it in a member
    second.wait();
    kept->wait();
    kept->wait();  // does nothing
    expect_values(ring, u, number, number);
    expect_values(ring, v, other_number, other_number);
  } | some_ranks_empty;

  tag("fn:ansatz::linalg::GhostExchange") / "is finished when it is dropped"_test = [] {
    const Ring ring(false);
    auto u = ring.create_vector<double>();
    fill(ring, u, number, unset);
    {
      const auto refresh = u.start_refresh_ghosts();
      std::this_thread::sleep_for(std::chrono::milliseconds(ring.rank()));
    }
    expect_values(ring, u, number, number);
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
};
}  // namespace
