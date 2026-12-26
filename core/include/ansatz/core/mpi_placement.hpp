/// @file
/// A warning about ranks that can move between cores. Used by `ansatz/core/mpi.hpp`.
#pragma once

#include <mpi.h>

#ifdef __linux__
#include <sched.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <vector>

namespace ansatz::core::detail {

// Whether two of the ranks on a node may run on the same core. They then move between cores, or
// have to take turns. False if the operating system does not tell.
//
// A rank that has several cores for itself, for example for threads, is fine.
[[nodiscard]] inline bool may_share_cores([[maybe_unused]] MPI_Comm node) {
#ifdef __linux__
  std::vector<int> ranks_on_core(CPU_SETSIZE);
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
    for (std::size_t core = 0; core < ranks_on_core.size(); ++core) {
      ranks_on_core[core] = CPU_ISSET(core, &allowed) ? 1 : 0;
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, ranks_on_core.data(), CPU_SETSIZE, MPI_INT, MPI_SUM, node);
  return std::ranges::any_of(ranks_on_core, [](int ranks) { return ranks > 1; });
#else
  return false;
#endif
}

// Rank 0 of `run` prints a warning if this is the case on any node. All ranks call it together.
inline void warn_if_not_pinned(MPI_Comm run, MPI_Comm node) {
  int is_problem = may_share_cores(node) ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &is_problem, 1, MPI_INT, MPI_MAX, run);
  int rank = 0;
  MPI_Comm_rank(run, &rank);
  if (is_problem == 0 || rank != 0) return;
  std::fputs("ansatz: warning: the ranks are not bound to cores of their own. Memory is placed "
             "near the core that writes to it first, and becomes slow for a rank that moves away. Start "
             "the run with, for example, mpirun --bind-to core\n",
             stderr);
}

} // namespace ansatz::core::detail
