// Ways to exchange ghost values in passes over a box in 3D, and how ranks wait for each other.
#include "../tests/ways_to_share.hpp"
#include "cell_pass.hpp"
#include "commit.hpp"
#include "program.hpp"

#include <ansatz/core/backend.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace benchmarks = ansatz::benchmarks;
namespace core = ansatz::core;
using benchmarks::Amount;
using benchmarks::First;
using Context = core::Context<core::backend::Serial, core::comm::Mpi>;
using Nanoseconds = std::chrono::duration<double, std::nano>;

// Passes in one run of a variant. With several, a rank that is late once can catch up.
constexpr int passes = 4;

struct Way {
  std::string name;
  core::LayoutOptions options;
};

std::vector<Way> ways(bool sockets) {
  std::vector<Way> all{{"messages", sends_messages},
                       {"shared_copy barrier", copies_with_barrier},
                       {"shared_copy counters", copies_with_counters},
                       {"in_place barrier", in_place_with_barrier},
                       {"in_place counters", in_place_with_counters}};
  const std::size_t count = sockets ? all.size() : 0;
  for (std::size_t i = 1; i < count; ++i) { // messages are the same either way
    Way way = all[i];
    way.name += " socket";
    way.options.sharing_ranks = core::SharingRanks::socket;
    all.push_back(way);
  }
  return all;
}

void wait_for(Nanoseconds time) {
  const auto end = std::chrono::steady_clock::now() + time;
  while (std::chrono::steady_clock::now() < end) {}
}

template <int Order>
class Sharing {
public:
  using Pass = benchmarks::CellPass<Order, core::backend::Serial, core::comm::Mpi>;

  Sharing(benchmarks::Program& program, const Context& context, int nodes)
      : program_(&program), what_{.benchmark = "pass", .order = Order, .size = nodes * nodes * nodes} {
    for (const Way& way : ways(program.arguments.sockets)) {
      passes_.push_back({way.name, std::make_unique<Pass>(context, nodes, way.options)});
    }
  }

  // Which cells come first, if all ranks have as many of them, or most have none.
  void measure_cells_first() {
    const auto measure = [&](const std::string& situation) {
      std::vector<benchmarks::Variant> variants;
      for (const auto& [name, pass] : passes_) {
        for (const auto& [first, text] : {std::pair{First::none, " / wait first"},
                                          std::pair{First::no_neighbors, " / no neighbors first"},
                                          std::pair{First::no_ghosts, " / no ghosts first"}}) {
          variants.push_back({name + text, [&pass, first] {
                                for (int i = 0; i < passes; ++i) pass->step(first);
                              }});
        }
      }
      what_.situation = situation;
      return program_->measure(what_, variants, passes);
    };
    time_of_pass_ = measure("equal shares")[0].best;
    check_results();
    if (program_->ranks.size() == 1) return;
    // Every fourth rank keeps its cells, so that there is one on each computer.
    if (program_->ranks.rank() % 4 != 0) {
      for (const auto& [name, pass] : passes_) pass->leave_no_cells_to_compute_first();
    }
    measure("cells to compute first on every 4th rank only");
    check_results();
  }

  // How long ranks wait for one that needs half as long again.
  void measure_late_ranks() {
    const int rank = program_->ranks.rank();
    const int size = program_->ranks.size();
    if (size == 1) return;
    const auto measure = [&](const std::string& situation, const auto& is_late) {
      std::vector<benchmarks::Variant> variants;
      for (const auto& [name, pass] : passes_) {
        variants.push_back({name + " / wait first", [this, &pass, is_late] {
                              for (int i = 0; i < passes; ++i) {
                                if (is_late(i)) wait_for(time_of_pass_ / 2);
                                pass->step(First::none);
                              }
                            }});
      }
      what_.situation = situation;
      program_->measure(what_, variants, passes);
    };
    measure("rank 0 is always late", [rank](int /*pass*/) { return rank == 0; });
    const int step = std::max(size / passes, 1); // so that late ranks are on all computers
    measure("another rank is late in each pass",
            [=](int pass) { return pass * step % size == rank; });
    check_results();
  }

private:
  struct NamedPass {
    std::string name;
    std::unique_ptr<Pass> pass;
  };

  // All ways did the same steps if each variant ran equally often, as in a check.
  void check_results() {
    if (program_->arguments.amount != Amount::check) return;
    const auto want = passes_[0].pass->values();
    for (const auto& [name, pass] : passes_) {
      const bool is_equal = std::ranges::equal(pass->values(), want, [](double x, double y) {
        return std::abs(x - y) <= 1e-12;
      });
      program_->expect(is_equal, name + " differs from messages");
    }
  }

  benchmarks::Program* program_;
  benchmarks::Measurement what_;
  std::vector<NamedPass> passes_;
  Nanoseconds time_of_pass_{};
};

template <int Order>
void measure_order(benchmarks::Program& program, const Context& context) {
  std::vector sizes{8, 16, 32};
  if (program.arguments.amount == Amount::check) sizes = {4};
  if (program.arguments.amount == Amount::little) sizes = {8, 16};
  if (program.arguments.amount == Amount::large) sizes.push_back(64);
  for (const int nodes : sizes) {
    Sharing<Order> sharing(program, context, nodes);
    sharing.measure_cells_first();
    sharing.measure_late_ranks();
  }
}

} // namespace

int main(int argc, char** argv) {
  return benchmarks::run_program(argc, argv, benchmark_commit, [](benchmarks::Program& program) {
    const Context context(core::backend::Serial(), program.ranks);
    measure_order<1>(program, context);
    measure_order<2>(program, context);
    measure_order<4>(program, context);
  });
}
