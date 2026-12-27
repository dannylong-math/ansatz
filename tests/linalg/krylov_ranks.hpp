// A system on several ranks for tests of Krylov methods, with an operator that exchanges ghost values.
#pragma once

#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/ghosts.hpp>
#include <ansatz/linalg/vector.hpp>

#include "../recording_communication.hpp"
#include "krylov_problems.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace krylov_ranks {
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
using core::LocalIndex;
using Serial = core::backend::Serial;
using Recording = RecordingCommunication<core::comm::Mpi>;
using Vector = linalg::Vector<double, Serial, Recording>;

// The matrix transport(n), or another one with three diagonals, where n is the number of cells on
// all ranks. Rank r has 10 + 5 r.
struct Row {
  [[nodiscard]] static int cells(int rank) { return 10 + 5 * rank; }
  [[nodiscard]] int all_cells() const {
    int sum = 0;
    for (int other = 0; other < size; ++other) { sum += cells(other); }
    return sum;
  }
  [[nodiscard]] int cells_before() const {
    int sum = 0;
    for (int other = 0; other < rank; ++other) { sum += cells(other); }
    return sum;
  }
  // The ghost of the lower neighbor comes first, if there is one.
  [[nodiscard]] std::vector<ansatz::linalg::GhostNeighbor> neighbors() const {
    const LocalIndex own = cells(rank);
    std::vector<ansatz::linalg::GhostNeighbor> result;
    LocalIndex next = own;
    if (rank > 0) {
      result.push_back({.rank = rank - 1, .send = {0}, .receive = {.begin = next, .end = next + 1}});
      ++next;
    }
    if (rank + 1 < size) {
      result.push_back({.rank = rank + 1, .send = {own - 1}, .receive = {.begin = next, .end = next + 1}});
    }
    return result;
  }

  // The failure happens on one rank, after the messages were sent.
  Evaluation apply(const Vector& x, Vector& y) {
    x.refresh_ghosts();
    const auto from = x.values();
    const auto own = static_cast<std::size_t>(cells(rank));
    for (std::size_t i = 0; i < own; ++i) {
      double sum = middle * from[i];
      if (i > 0) { sum -= lower * from[i - 1]; }
      if (i == 0 && rank > 0) { sum -= lower * from[own]; }
      if (i + 1 < own) { sum -= upper * from[i + 1]; }
      if (i + 1 == own && rank + 1 < size) { sum -= upper * from.back(); }
      y.values()[i] = sum;
    }
    if (++applications == failing && rank == size - 1) {
      return core::recoverable(core::EvaluationError::invalid_state, "no density");
    }
    return core::ok();
  }

  int rank;
  int size;
  int failing = 0;
  int applications = 0;
  double lower = 1.3;
  double middle = 2.1;
  double upper = 0.7;
};

// A preconditioner without messages. It fails on the last rank only.
struct Halves {
  Evaluation apply(const Vector& x, Vector& y) {
    y = 0.5 * x;
    if (++applications == failing && is_last_rank) {
      return core::recoverable(core::EvaluationError::invalid_state, "no density");
    }
    return core::ok();
  }

  bool is_last_rank;
  int failing;
  int applications = 0;
};

struct Problem {
  Problem() {
    registry.allocate();
    std::ranges::fill(b.owned_values(), 1.0);
  }

  [[nodiscard]] const Recording& communication() const { return context.communication(); }

  // Whether all ranks have the same number, to the last bit.
  [[nodiscard]] bool is_same(double number) const {
    std::vector<double> range{number, -number};
    core::comm::Mpi().max(range);
    return range[0] == -range[1];
  }

  core::Context<Serial, Recording> context{Serial(), Recording()};
  core::MemoryRegistry<Serial, Recording> registry{context};
  Row row{.rank = context.communication().rank(), .size = context.communication().size()};
  linalg::Layout<Serial, Recording> layout{
      registry.create_layout({.owned = Row::cells(row.rank),
                              .ghost = (row.rank > 0 ? 1 : 0) + (row.rank + 1 < row.size ? 1 : 0)}),
      row.neighbors()};
  Vector b = layout.create_vector<double>(core::Lifetime::persistent);
  Vector x = layout.create_vector<double>(core::Lifetime::persistent);
};

}  // namespace krylov_ranks
