/// @file
/// What benchmarks on several ranks have in common.
#pragma once

#include "results.hpp"
#include "timing.hpp"

#include <ansatz/core/mpi.hpp>
#include <ansatz/core/mpi_placement.hpp>

#include <mpi.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <fstream>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ansatz::benchmarks {

/// Lets all ranks measure the same work at the same time.
/// @param ranks The ranks.
/// @return What `time_in_turns` needs.
inline Together together(const core::comm::Mpi& ranks) {
  return {.start =
              [ranks] {
                std::array<std::int32_t, 1> nothing{};
                ranks.max(nothing); // waits for all ranks
              },
          .slowest =
              [ranks](std::chrono::nanoseconds own) {
                std::array<std::int64_t, 1> longest{own.count()};
                ranks.max(longest);
                return std::chrono::nanoseconds(longest[0]);
              }};
}

/// Arranges ranks in a block that is as close to a cube as possible.
/// @param ranks Number of ranks.
/// @return How many there are in each direction, in increasing order.
inline std::array<int, 3> arrange(int ranks) {
  std::array<int, 3> best{1, 1, ranks};
  for (int x = 1; x * x * x <= ranks; ++x) {
    for (int y = x; x * y * y <= ranks; ++y) {
      const int z = ranks / (x * y);
      if (x * y * z == ranks && x + y + z < best[0] + best[1] + best[2]) best = {x, y, z};
    }
  }
  return best;
}

/// The ranks on the same computer as this one.
class NodeCommunicator {
public:
  /// All ranks call this together.
  NodeCommunicator() {
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &ranks_);
    MPI_Comm_rank(ranks_, &rank);
    MPI_Comm_size(ranks_, &size);
  }
  NodeCommunicator(const NodeCommunicator&) = delete;
  NodeCommunicator& operator=(const NodeCommunicator&) = delete;
  ~NodeCommunicator() { MPI_Comm_free(&ranks_); }

  /// The communicator of MPI.
  /// @return It is valid as long as this object.
  [[nodiscard]] MPI_Comm get() const { return ranks_; }

  int rank = 0; ///< Number of this rank on the computer.
  int size = 0; ///< How many ranks there are on it.

private:
  MPI_Comm ranks_ = MPI_COMM_NULL;
};

/// How many cores the ranks on this computer may use together. All ranks call this together.
/// @return The number of cores. Two threads of the processor on the same core count once.
inline int cores_on_node() {
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  sched_getaffinity(0, sizeof(allowed), &allowed);
  std::vector<int> is_used(CPU_SETSIZE);
  for (std::size_t i = 0; i < is_used.size(); ++i) is_used[i] = CPU_ISSET(i, &allowed) ? 1 : 0;
  const NodeCommunicator node;
  MPI_Allreduce(MPI_IN_PLACE, is_used.data(), CPU_SETSIZE, MPI_INT, MPI_MAX, node.get());

  std::set<std::string> cores; // each by the list of its threads
  for (std::size_t i = 0; i < is_used.size(); ++i) {
    if (is_used[i] == 0) continue;
    const std::string cpu = "cpu" + std::to_string(i);
    std::ifstream file("/sys/devices/system/cpu/" + cpu + "/topology/thread_siblings_list");
    std::string threads;
    cores.insert(std::getline(file, threads) ? threads : cpu);
  }
  return static_cast<int>(cores.size());
}

/// Finds the model of the processor.
/// @return Its name, or "unknown" if the system does not tell.
inline std::string processor_model() {
  std::ifstream file("/proc/cpuinfo");
  for (std::string line; std::getline(file, line);) {
    if (line.starts_with("model name")) return line.substr(std::min(line.find(": ") + 2, line.size()));
  }
  return "unknown";
}

/// Describes how the program runs. All ranks call this together.
/// @param ranks The ranks.
/// @param commit Version of the source code.
/// @param options Options of the compiler.
/// @param for_defaults Whether the user says that this computer is like those of real runs.
/// @return The same on all ranks, except for the time and the processor.
inline Run describe_run(const core::comm::Mpi& ranks, std::string commit, std::string options,
                        bool for_defaults) {
  const NodeCommunicator node;
  std::array<int, 1> nodes{node.rank == 0 ? 1 : 0};
  ranks.sum(nodes);
  // Computers can differ, so the one with the most ranks for each core counts.
  std::array<int, 3> counts{node.size, -cores_on_node(),
                            core::detail::may_share_cores(node.get()) ? 1 : 0};
  ranks.max(counts);
#ifdef NDEBUG
  constexpr bool has_assertions = false;
#else
  constexpr bool has_assertions = true;
#endif

  std::array<char, MPI_MAX_LIBRARY_VERSION_STRING> library{};
  int length = 0;
  MPI_Get_library_version(library.data(), &length);
  std::string mpi(library.data(), static_cast<std::size_t>(length));
  mpi.resize(std::min(mpi.find_first_of(",\n"), mpi.size())); // the rest can name who built it
  std::ranges::replace(mpi, '\t', ' ');

  return {.suitable = suitable_for_defaults({.for_defaults = for_defaults,
                                             .has_assertions = has_assertions,
                                             .ranks_on_node = counts[0],
                                             .cores_on_node = -counts[1],
                                             .ranks_share_cores = counts[2] == 1}),
          .started = std::format("{:%FT%TZ}", std::chrono::floor<std::chrono::seconds>(
                                                  std::chrono::system_clock::now())),
          .commit = std::move(commit),
          .compiler = "Clang " + std::to_string(__clang_major__) + "." +
                      std::to_string(__clang_minor__) + "." + std::to_string(__clang_patchlevel__),
          .options = std::move(options),
          .mpi = std::move(mpi),
          .processor = processor_model(),
          .nodes = nodes[0],
          .ranks = ranks.size()};
}

} // namespace ansatz::benchmarks
