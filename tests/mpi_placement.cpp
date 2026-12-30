// Starts a run whose ranks may use the cores that the first argument says: "all" of them, or one
// "each". tests/CMakeLists.txt checks whether there is a warning.
#include <ansatz/core/mpi.hpp>

#include <mpi.h>
#include <sched.h>

#include <cstdio>
#include <string_view>

int main(int argc, char** argv) {
  constexpr int skipped = 77;
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  if (argc > 1 and std::string_view(argv[1]) == "each") {
    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0 or CPU_COUNT(&allowed) < size) {
      MPI_Finalize();
      return skipped;
    }
    int core = -1;
    for (int before = 0; before <= rank; ++before) {
      do { ++core; } while (not CPU_ISSET(core, &allowed));
    }
    cpu_set_t own;
    CPU_ZERO(&own);
    CPU_SET(core, &own);
    if (sched_setaffinity(0, sizeof own, &own) != 0) { std::perror("sched_setaffinity"); }
  }
  {
    const ansatz::core::comm::Mpi communication;
    const ansatz::core::comm::Mpi copy;
    std::printf("rank %d started\n", communication.rank());
  }
  MPI_Finalize();
  return 0;
}
