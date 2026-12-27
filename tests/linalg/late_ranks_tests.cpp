// Two groups of ranks that exchange nothing with each other, one of which is late. Only built without
// assertions, which make all ranks wait for each other to compare what they do.
#include <boost/ut.hpp>
#include <ansatz/core/cell_batches.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/run_pass.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../late_ranks.hpp"
#include "../ways_to_share.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::Combine;

// The value of a rank in its owned entry, and that of its neighbor in the ghost entry.
struct Entry {
  static constexpr int size = 1;
  core::LocalIndex place;
  core::LocalIndex operator()(core::LocalIndex /*cell*/, int /*i*/) const { return place; }
};

const suite<"late ranks"> late_ranks_suite = [] {
  tag("fn:ansatz::core::Synchronization") / tag("fn:ansatz::linalg::Vector::refresh_ghosts") /
      tag("fn:ansatz::linalg::Vector::combine_ghosts") / tag("fn:ansatz::core::run_pass") /
      "with counters, nobody waits for a rank that is not a neighbor"_test = [](core::Sharing sharing) {
    const core::Context context{core::backend::Serial(), core::comm::Mpi()};
    const core::comm::Mpi& run = context.communication();
    const int here = run.rank();
    const int other = here % 2 == 0 ? std::min(here + 1, run.size() - 1) : here - 1;
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(
        registry.create_layout({.owned = 1, .ghost = 1},
                               {.sharing = sharing, .synchronization = core::Synchronization::counters}),
        {{.rank = other, .send = {0}, .receive = {.begin = 1, .end = 2}}});
    auto u = layout.create_vector<double>(core::Lifetime::scratch);
    auto v = layout.create_vector<double>(core::Lifetime::scratch);
    registry.allocate();

    const LateRanks late(run, 2);
    if (late.is_late()) { late.wait_for_others(); }
    for (int step = 0; step < 3; ++step) {
      u.values()[0] = here + step;
      u.refresh_ghosts();
      expect(that % u.values()[1] == other + step);
      u.values()[1] = 10;
      u.combine_ghosts(Combine::add);
      expect(that % u.values()[0] == here + step + 10);
      // Adds twice the ghost value of `u` to the ghost value of `v`, so to the neighbor's own.
      v.zero();
      expect(static_cast<bool>(core::run_pass(
          context, core::CellBatches<1>({.begin = 0, .end = 1}),
          [](const auto& /*batch*/, const auto& in, auto& out) {
            out[0] = 2.0 * std::get<0>(in)[0];
            return core::EvaluationError::none;
          },
          std::tuple{core::gather_from(u, Entry{1})}, core::scatter_into<Combine::add>(v, Entry{1}))));
      u.zero();  // waits for those that read it
      expect(that % v.values()[0] == 2 * (here + step + 10));
    }
    if (not late.is_late()) { late.tell_done(); }
  } | std::array{core::Sharing::shared_copy, core::Sharing::in_place};

  // The last rank reads the values of all others, and nobody reads its own.
  tag("fn:ansatz::core::Synchronization") / tag("fn:ansatz::linalg::Vector::start_reading") /
      "with counters, a rank that is only read waits when it changes its values"_test = [] {
    const core::Context context{core::backend::Serial(), core::comm::Mpi()};
    const core::comm::Mpi& run = context.communication();
    const int here = run.rank();
    const core::LocalIndex others = run.size() - 1;
    const LateRanks late(run, 1);
    std::vector<linalg::GhostNeighbor> neighbors;
    if (not late.is_late()) {
      neighbors.push_back({.rank = others, .send = {0}, .receive = {}});
    } else {
      for (int other = 0; other < others; ++other) {
        neighbors.push_back({.rank = other, .send = {}, .receive = {.begin = 1 + other, .end = 2 + other}});
      }
    }
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(
        registry.create_layout({.owned = 1, .ghost = late.is_late() ? others : 0}, in_place_with_counters),
        neighbors);
    auto u = layout.create_vector<double>(core::Lifetime::scratch);
    registry.allocate();

    u.values()[0] = here + 1;
    if (late.is_late()) { late.wait_for_others(); }
    {
      auto reading = u.start_reading();
      reading.wait();
      if (late.is_late()) {
        for (int other = 0; other < others; ++other) {
          const auto place = u.ghost_places()[static_cast<std::size_t>(other)];
          expect(that % std::as_const(u).values().data()[place] == other + 1);
        }
      }
    }
    if (not late.is_late()) { late.tell_done(); }
    u.zero();
    expect(that % u.values()[0] == 0);
  };

  // At first, ranks 0 and 1 are neighbors, and so are 2 and 3. Then it is 0 and 2, and 1 and 3. The last
  // rank is late. Only its new neighbor waits for it, and the old one does not.
  tag("fn:ansatz::core::Synchronization") / tag("fn:ansatz::linalg::Layout::replace_neighbors") /
      "with counters, ranks wait for their new neighbors"_test = [] {
    const core::Context context{core::backend::Serial(), core::comm::Mpi()};
    const core::comm::Mpi& run = context.communication();
    const int here = run.rank();
    const auto neighbor = [&](int distance) {
      const int other = here ^ distance;
      return other < run.size() ? other : here;
    };
    const auto exchange_with = [](int other) {
      return std::vector{linalg::GhostNeighbor{.rank = other, .send = {0}, .receive = {.begin = 1, .end = 2}}};
    };
    constexpr core::Shape shape{.owned = 1, .ghost = 1};
    core::MemoryRegistry registry(context);
    const linalg::Layout layout(registry.create_layout(shape, copies_with_counters),
                                exchange_with(neighbor(1)));
    auto u = layout.create_vector<double>(core::Lifetime::persistent);
    registry.allocate();
    u.values()[0] = here;
    u.refresh_ghosts();
    expect(that % u.values()[1] == neighbor(1));
    registry.resize(layout, shape, []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {});
    layout.replace_neighbors(exchange_with(neighbor(2)));

    const LateRanks late(run, 1);
    const bool waits = not late.is_late() and neighbor(2) == run.size() - 1;
    if (waits) { late.tell_done(); }  // as the last rank does not wait for this one
    if (late.is_late()) { late.wait_for_others(); }
    u.values()[0] = here + 100;
    u.refresh_ghosts();
    expect(that % u.values()[1] == neighbor(2) + 100);
    if (not late.is_late() and not waits) { late.tell_done(); }
  };
};
}  // namespace
