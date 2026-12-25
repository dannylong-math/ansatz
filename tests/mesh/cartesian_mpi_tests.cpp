#include <boost/ut.hpp>
#include <ansatz/core/communication.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/mesh/cartesian.hpp>

#include "cartesian_checks.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace mesh = ansatz::mesh;
using core::GlobalIndex;

// Sends the global numbers of the cells that other ranks see to them.
template <int D>
void check_exchange(const mesh::CartesianMesh<D>& part, const core::comm::Mpi& communication) {
  const auto ghost = part.ghost_cells();
  std::vector<GlobalIndex> received(static_cast<std::size_t>(ghost.end - ghost.begin), -1);
  std::vector<std::vector<GlobalIndex>> sent;
  std::vector<core::comm::Neighbor<GlobalIndex>> messages;
  sent.reserve(part.neighbor_ranks().size());
  for (const auto& [rank, send, receive] : part.neighbor_ranks()) {
    auto& numbers = sent.emplace_back();
    for (const auto cell : send) { numbers.push_back(part.global_index(cell)); }
    messages.push_back({.rank = rank,
                        .send = numbers,
                        .receive = std::span(received).subspan(
                            static_cast<std::size_t>(receive.begin - ghost.begin),
                            static_cast<std::size_t>(receive.end - receive.begin))});
  }
  communication.start_exchange(messages).wait();

  std::vector<GlobalIndex> expected;
  for (auto cell = ghost.begin; cell < ghost.end; ++cell) {
    expected.push_back(part.global_index(cell));
  }
  expect(that % received == expected) << describe(part.box());
}

template <int D>
void check(const Position<D>& cells) {
  const core::comm::Mpi communication;
  const mesh::CartesianMesh<D> part(communication, {.cells = cells});
  std::vector<std::int32_t> owners(all_positions<D>(cells).size());
  std::vector<std::int32_t> ranks(owners.size());
  add_owned_cells(part, communication.rank(), owners, ranks);
  communication.sum(owners);
  communication.sum(ranks);
  expect(that % owners == std::vector<std::int32_t>(owners.size(), 1)) << describe(part.box());
  check_neighbors(part, communication.rank(), ranks);
  check_exchange(part, communication);
}

const suite<"Cartesian mesh on several ranks"> cartesian_mpi_suite = [] {
  tag("fn:ansatz::mesh::CartesianMesh") / "ranks agree on owners and ghost cells"_test = [] {
    for (const GlobalIndex x : {1, 2, 3, 4, 5, 9}) {
      check<1>({x});
      for (const GlobalIndex y : {1, 2, 5}) {
        check<2>({x, y});
        check<3>({x, y, 1});
        check<3>({2, y, x});
      }
    }
  };
};
}  // namespace
