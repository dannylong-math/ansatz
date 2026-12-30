// Whether the neighbors that the ranks list for a layout fit each other.

#include <boost/ut.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../child_process.hpp"

#include <string>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using linalg::GhostNeighbor;

const suite<"ghost neighbors"> ghost_neighbors_suite = [] {
  const core::Context context{core::backend::Serial(), core::comm::Mpi()};
  const int rank = context.communication().rank();
  const int last = context.communication().size() - 1;

  // What this rank gets to know if it owns one entry and has `ghost` ghosts.
  const auto complaint = [&](core::LocalIndex ghost, const std::vector<GhostNeighbor>& neighbors) {
    core::MemoryRegistry registry(context);
    try {
      const linalg::Layout layout(registry.create_layout({.owned = 1, .ghost = ghost}), neighbors);
    } catch (const core::FatalError& error) {
      return std::string(error.what());
    }
    return std::string();
  };
  const auto expect_names_rank = [](const std::string& message, int named) {
    if (has_assertions) {
      expect(message.contains("neighbors of rank " + std::to_string(named) + " ")) << message;
    } else {
      expect(message.empty()) << message;
    }
  };

  tag("fn:ansatz::linalg::Layout") / "ghosts can be in another order than their ranks"_test = [&] {
    std::vector<GhostNeighbor> neighbors;
    for (int other = 0; other <= last; ++other) {
      const core::LocalIndex place = 1 + last - other;
      neighbors.push_back(
          {.rank = other, .send = {0}, .receive = {.begin = place, .end = place + 1}});
    }
    expect(that % complaint(last + 1, neighbors) == std::string());
  };

  tag("fn:ansatz::linalg::Layout") / "a rank that is sent to has to expect it"_test = [&] {
    std::vector<GhostNeighbor> neighbors;
    if (rank == 0) { neighbors.push_back({.rank = last, .send = {0}, .receive = {}}); }
    expect_names_rank(complaint(0, neighbors), last);
  };

  tag("fn:ansatz::linalg::Layout") / "a rank that expects something has to be sent to"_test = [&] {
    std::vector<GhostNeighbor> neighbors;
    if (rank == last) {
      neighbors.push_back({.rank = 0, .send = {}, .receive = {.begin = 1, .end = 2}});
    }
    expect_names_rank(complaint(rank == last ? 1 : 0, neighbors), last);
  };

  tag("fn:ansatz::linalg::Layout") / "it matters which rank sends"_test = [&] {
    if (last < 2) {
      expect(true) << "needs three ranks";
      return;
    }
    std::vector<GhostNeighbor> neighbors;
    if (rank == 0) { neighbors.push_back({.rank = last, .send = {0}, .receive = {}}); }
    if (rank == last) {
      neighbors.push_back({.rank = 1, .send = {}, .receive = {.begin = 1, .end = 2}});
    }
    expect_names_rank(complaint(rank == last ? 1 : 0, neighbors), last);
  };
};
}  // namespace
