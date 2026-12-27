/// @file
/// Writes times as comma-separated values, one line for each, so that files of several runs can be
/// put together.
#pragma once

#include "timing.hpp"

#include <algorithm>
#include <iomanip>
#include <ostream>
#include <string>
#include <utility>

namespace ansatz::benchmarks {

/// What decides whether the times of a run mean something for other computers.
struct Conditions {
  bool for_defaults = false;      ///< Whether the user says that the computer is like those of real runs.
  bool has_assertions = false;    ///< Whether the program checks itself, which takes time.
  int ranks_on_node = 1;          ///< The largest number of ranks on a computer.
  int cores_on_node = 1;          ///< How many cores they have.
  bool ranks_share_cores = false; ///< Whether two ranks may run on the same core.
};

/// Tells whether defaults of the library can be chosen from the times of a run.
/// @param conditions How the program runs.
/// @return "yes", or "no" and the reason.
inline std::string suitable_for_defaults(const Conditions& conditions) {
  if (conditions.has_assertions) return "no: assertions are on";
  if (conditions.ranks_on_node > conditions.cores_on_node) return "no: more ranks than cores";
  if (conditions.ranks_share_cores) return "no: ranks share cores";
  return conditions.for_defaults ? "yes" : "no: a trial";
}

/// What all times of a run have in common. It names neither the computer nor the user.
struct Run {
  std::string suitable;  ///< Result of `suitable_for_defaults`.
  std::string started;   ///< Date and time in UTC, which tells several runs in a file apart.
  std::string commit;    ///< Version of the source code.
  std::string compiler;  ///< Name and version.
  std::string options;   ///< Options of the compiler.
  std::string mpi;       ///< Name and version of the MPI library.
  std::string processor; ///< Its model, on the computer of rank 0.
  int nodes = 1;         ///< Number of computers.
  int ranks = 1;         ///< Number of processes, on all of them.
};

/// What was measured.
struct Measurement {
  std::string benchmark; ///< The kind of work.
  std::string situation; ///< What else matters, such as how the work is divided.
  int order = 0;         ///< Order of the polynomials, or 0 without any.
  long size = 0;         ///< Amount of work on each rank. The benchmark says in which unit.
  std::string variant;   ///< The way to do the work.
};

/// Writes the times of a run.
class Results {
public:
  /// Writes the names of the columns.
  /// @param out Where to write. Without good reason to do otherwise, only one rank writes to a file.
  /// @param run What is the same in all lines.
  Results(std::ostream& out, Run run) : out_(&out), run_(std::move(run)) {
    *out_ << "suitable_for_defaults,started,commit,compiler,options,mpi,processor,nodes,ranks,"
             "benchmark,situation,order,size,variant,best_us,median_us,upper_quartile_us\n";
  }

  /// Writes a line.
  /// @param what What was measured.
  /// @param timing How long it took.
  void add(const Measurement& what, const Timing& timing) {
    *out_ << cell(run_.suitable) << cell(run_.started) << cell(run_.commit) << cell(run_.compiler)
          << cell(run_.options) << cell(run_.mpi) << cell(run_.processor) << run_.nodes << ','
          << run_.ranks << ',' << cell(what.benchmark) << cell(what.situation) << what.order << ',' << what.size << ',' << cell(what.variant)
          << std::fixed << std::setprecision(3) << timing.best.count() / 1000 << ','
          << timing.median.count() / 1000 << ',' << timing.upper_quartile.count() / 1000 << '\n'
          << std::flush;
  }

private:
  // A text and the comma behind it. The text itself must have none.
  static std::string cell(std::string text) {
    std::ranges::replace(text, ',', ';');
    return text + ',';
  }

  std::ostream* out_;
  Run run_;
};

} // namespace ansatz::benchmarks
