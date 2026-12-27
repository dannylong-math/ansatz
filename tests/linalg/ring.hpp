// Vectors on a periodic row of entries, divided among the ranks in different ways.
//
// Each rank with entries has a ghost of the one before its first and of the one behind its last.
// With two such ranks, both ghosts come from the same one, and with a single one from itself.
#pragma once

#include <ansatz/core/context.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../pretended_nodes.hpp"
#include "../tested_backend.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

class Ring {
 public:
  using Backend = TestedBackend;
  using Mpi = PretendedNodes;
  using Layout = ansatz::linalg::Layout<Backend, Mpi>;
  template <class T>
  using Vector = ansatz::linalg::Vector<T, Backend, Mpi>;

  static constexpr int entries = 12;
  static constexpr int components = 2;

  // `some_ranks_empty` leaves every rank with an odd number without entries. `nodes` is on how many
  // computers the ranks seem to be.
  explicit Ring(bool some_ranks_empty,
                const ansatz::core::LayoutOptions& options = {}, int nodes = 1)
      : context_(Backend(), Mpi(nodes)), options_(options), step_(some_ranks_empty ? 2 : 1),
        parts_((size() + step_ - 1) / step_) {
    registry_.allocate();
  }

  [[nodiscard]] int rank() const { return context_.communication().rank(); }
  [[nodiscard]] int size() const { return context_.communication().size(); }
  [[nodiscard]] const Layout& layout() const { return layout_; }

  template <class T>
  [[nodiscard]] Vector<T> create_vector() const {
    return layout_.create_vector<T>(ansatz::core::Lifetime::persistent);
  }

  // Changes the size on each rank to one of its own, and back. All values are 0 then.
  void resize_and_back(ansatz::core::LocalIndex owned) {
    const ansatz::core::Shape shape = layout_.shape();
    const auto drop = []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {};
    registry_.resize(layout_, {.owned = owned, .ghost = shape.ghost, .components = components}, drop);
    registry_.resize(layout_, shape, drop);
    layout_.replace_neighbors(neighbors());
  }

  // Changes how many numbers an entry has. All values are 0 then.
  void set_components(int number) {
    const ansatz::core::Shape shape = layout_.shape();
    registry_.resize(layout_, {.owned = shape.owned, .ghost = shape.ghost, .components = number},
                     []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {});
    layout_.replace_neighbors(neighbors());
  }

  // Where the passes over its vectors run.
  [[nodiscard]] const Backend& backend() const { return context_.backend(); }

  // Lets a solver create its vectors.
  template <class Client>
  void connect(Client& client) {
    registry_.connect(client);
  }

  // The global numbers of the entries that a rank owns, and of its ghosts, in their local order.
  [[nodiscard]] std::vector<int> owned(int rank) const {
    std::vector<int> result;
    for (int entry = 0; entry < entries; ++entry) {
      if (owner(entry) == rank) { result.push_back(entry); }
    }
    return result;
  }
  [[nodiscard]] std::vector<int> ghosts(int rank) const {
    const std::vector<int> own = owned(rank);
    if (own.empty()) { return {}; }
    std::vector<int> result{(own.front() + entries - 1) % entries, (own.back() + 1) % entries};
    std::ranges::sort(result);  // also sorts them by their owner
    return result;
  }

 private:
  [[nodiscard]] int owner(int entry) const { return entry * parts_ / entries * step_; }

  [[nodiscard]] std::vector<ansatz::linalg::GhostNeighbor> neighbors() const {
    using ansatz::core::LocalIndex;
    std::vector<ansatz::linalg::GhostNeighbor> result;
    const std::vector<int> own = owned(rank());
    auto next = static_cast<LocalIndex>(own.size());
    for (int other = 0; other < size(); ++other) {
      ansatz::linalg::GhostNeighbor neighbor{.rank = other, .send = {}, .receive = {}};
      for (const int ghost : ghosts(other)) {
        if (owner(ghost) == rank()) {
          neighbor.send.push_back(static_cast<LocalIndex>(ghost - own.front()));
        }
      }
      neighbor.receive.begin = next;
      for (const int ghost : ghosts(rank())) { next += owner(ghost) == other ? 1 : 0; }
      neighbor.receive.end = next;
      result.push_back(neighbor);
    }
    std::ranges::reverse(result);  // the order must not matter
    return result;
  }

  ansatz::core::Context<Backend, Mpi> context_;
  ansatz::core::LayoutOptions options_;
  int step_;   // from one rank with entries to the next one
  int parts_;  // how many ranks have entries
  ansatz::core::MemoryRegistry<Backend, Mpi> registry_{context_};
  Layout layout_{registry_.create_layout(
                     {.owned = static_cast<ansatz::core::LocalIndex>(owned(rank()).size()),
                      .ghost = static_cast<ansatz::core::LocalIndex>(ghosts(rank()).size()),
                      .components = components},
                     options_),
                 neighbors()};
};
