// A communication that treats the ranks of one computer as if they were on several, to test how
// ranks on the same node and on different ones work together.
#pragma once

#include <ansatz/core/mpi.hpp>
#include <ansatz/core/node_ranks.hpp>

#include <mpi.h>

#include <cstddef>
#include <memory>
#include <ranges>

class PretendedNodes {
 public:
  // Gives the ranks to the nodes in turn, so that a node has no two ranks behind each other.
  explicit PretendedNodes(int nodes) : node_(split(run_.rank() % nodes)) {}

  // The number of ranks that this one exchanged messages with, summed over the exchanges.
  std::shared_ptr<std::size_t> messages = std::make_shared<std::size_t>(0);

  [[nodiscard]] int rank() const { return run_.rank(); }
  [[nodiscard]] int size() const { return run_.size(); }
  void sum(auto&& numbers) const { run_.sum(numbers); }
  void max(auto&& numbers) const { run_.max(numbers); }
  [[nodiscard]] auto start_sum(auto&& numbers) const { return run_.start_sum(numbers); }
  [[nodiscard]] auto start_max(auto&& numbers) const { return run_.start_max(numbers); }
  [[nodiscard]] auto start_exchange(const auto& neighbors) const {
    *messages += std::ranges::size(neighbors);
    return run_.start_exchange(neighbors);
  }
  static void end_run() noexcept { ansatz::core::comm::Mpi::end_run(); }

  [[nodiscard]] std::shared_ptr<const ansatz::core::detail::NodeRanks> node_ranks(
      ansatz::core::SharingRanks which = ansatz::core::SharingRanks::node) const {
    return which == ansatz::core::SharingRanks::socket ? run_.node_ranks(which) : node_;
  }

 private:
  static std::shared_ptr<const ansatz::core::detail::NodeRanks> split(int node) {
    MPI_Comm ranks = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, node, 0, &ranks);
    return std::make_shared<const ansatz::core::detail::MpiNodeRanks>(MPI_COMM_WORLD, ranks);
  }

  ansatz::core::comm::Mpi run_;
  std::shared_ptr<const ansatz::core::detail::NodeRanks> node_;
};
