/// @file
/// Which entries of a field a rank exchanges with another one.
#pragma once

#include <ansatz/core/index.hpp>

#include <vector>

namespace ansatz::core {

/// The entries of a field that this rank shares with another one.
///
/// `receive` lists the entries of `send` on the other rank here, in the same order, and the other
/// way round. An entry that the other rank has several ghosts of is in `send` several times.
///
/// The rank may be this one, at a periodic border.
///
/// Whoever numbers the entries, such as `ansatz::mesh::FunctionSpace`, lists the neighbors.
/// `ansatz::linalg::Layout` takes them, and decides how the values get from one rank to another.
struct GhostNeighbor {
  int rank;                     ///< The other rank.
  std::vector<LocalIndex> send; ///< Owned entries that are ghost entries of the other rank.
  IndexRange receive;           ///< Ghost entries that the other rank owns.
};

} // namespace ansatz::core
