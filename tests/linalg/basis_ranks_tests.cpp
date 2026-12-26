#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/linalg/basis.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../recording_communication.hpp"
#include "ring.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <span>
#include <thread>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using Serial = core::backend::Serial;

using Recording = RecordingCommunication<core::comm::Mpi>;

// A basis over 1000 entries on each rank but the second, which has none. Vector j holds j + 1
// everywhere, and x the number of the rank, starting at 1.
struct Numbers {
  static constexpr int count = 35;

  Numbers() {
    registry.allocate();
    std::ranges::fill(x.owned_values(), 1.0);
    for (int j = 0; j < count; ++j) { basis.set(j, j + 1, x); }
    std::ranges::fill(x.owned_values(), rank + 1);
  }

  // The sum of a number over all entries, which is that of the rank to some power.
  [[nodiscard]] double sum_over_entries(int power) const {
    double sum = 0;
    for (int other = 0; other < context.communication().size(); ++other) {
      if (other != 1) { sum += 1000 * std::pow(other + 1, power); }
    }
    return sum;
  }

  core::Context<Serial, Recording> context{Serial(), Recording()};
  core::MemoryRegistry<Serial, Recording> registry{context};
  int rank = context.communication().rank();
  linalg::Layout<Serial, Recording> layout{
      registry.create_layout({.owned = rank == 1 ? 0 : 1000, .ghost = 1})};
  linalg::Basis<float, Serial, Recording> basis = layout.create_basis<float>(count);
  linalg::Vector<double, Serial, Recording> x =
      layout.create_vector<double>(core::Lifetime::scratch);
};

const suite<"basis on several ranks"> basis_ranks_suite = [] {
  tag("fn:ansatz::linalg::Basis::operator[]") / "a basis vector gets ghost values of its own"_test = [](core::Sharing sharing) {
    const Ring ring(false, sharing);
    linalg::Basis basis = ring.layout().create_basis<float>(3);
    auto x = ring.create_vector<double>();
    const std::vector<int> own = ring.owned(ring.rank());
    std::size_t next = 0;
    for (double& value : x.owned_values()) { value = own[next++ / 2]; }
    for (int j = 0; j < 3; ++j) { basis.set(j, j + 1, x); }
    basis[1].refresh_ghosts();
    const std::vector<int> ghosts = ring.ghosts(ring.rank());
    for (std::size_t i = 0; i != 2 * ghosts.size(); ++i) {
      const std::size_t place = x.owned_values().size() + i;
      expect(that % basis[1].values()[place] == static_cast<float>(2 * ghosts[i / 2])) << "i=" << i;
      expect(that % basis[0].values()[place] == 0.0F) << "the others are left alone, i=" << i;
      expect(that % basis[2].values()[place] == 0.0F) << "the others are left alone, i=" << i;
    }
  } | std::array{core::Sharing::messages, core::Sharing::shared_copy, core::Sharing::in_place};

  tag("fn:ansatz::linalg::Basis::multi_dot") / "sends one message for any number of vectors"_test =
      [](std::size_t count) {
        const Numbers n;
        std::vector<double> products(count);
        n.basis.multi_dot(n.x, products);
        for (std::size_t j = 0; j < count; ++j) {
          expect(that % products[j] == static_cast<double>(j + 1) * n.sum_over_entries(1)) << "j=" << j;
        }
        expect(that % n.context.communication().log->reductions == std::vector{count});
      } | std::vector<std::size_t>{1, 4, 35};

  tag("fn:ansatz::linalg::Basis::local_multi_dot") / "a norm can share the message"_test = [] {
    const Numbers n;
    std::array<double, 4> sums{};
    n.basis.local_multi_dot(n.x, std::span(sums).first(3));
    sums[3] = n.x.local_norm().numbers[0];
    n.context.communication().sum(sums);
    expect(that % sums[2] == 3 * n.sum_over_entries(1));
    expect(that % sums[3] == n.sum_over_entries(2));
    expect(that % n.context.communication().log->reductions.size() == 1U);
  };

  // As in the test of Vector::dot, the sum depends on the order of the ranks if there are 4.
  tag("fn:ansatz::linalg::Basis::multi_dot") / "is the same each time and on all ranks"_test = [] {
    Numbers n;
    constexpr std::array parts{1e16, 0.0, 1.0, -1e16};
    std::ranges::fill(n.x.owned_values(), 0.0);
    if (n.rank != 1) { n.x.values()[0] = parts.at(static_cast<std::size_t>(n.rank)); }
    std::array<double, Numbers::count> first{};
    n.basis.multi_dot(n.x, first);
    for (int repetition = 0; repetition < 20; ++repetition) {
      std::this_thread::sleep_for(std::chrono::microseconds(200 * ((n.rank + repetition) % 4)));
      std::array<double, Numbers::count> products{};
      n.basis.multi_dot(n.x, products);
      expect(products == first) << "repetition=" << repetition;
    }
    std::array<double, Numbers::count> largest = first;
    n.context.communication().max(largest);
    expect(largest == first) << "no other rank has a larger one";
  };
};
}  // namespace
