// Programs in which rank 1 has a problem while the others wait for it. mpi_run_end.cmake checks
// that all of them end. The first argument chooses the problem.
#include <ansatz/core/agree_on_failure.hpp>
#include <ansatz/core/backend.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/core/node_ranks.hpp>
#include <ansatz/core/result.hpp>

#include <array>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace {
namespace core = ansatz::core;
using core::comm::Neighbor;
using MpiContext = core::Context<core::backend::Serial, core::comm::Mpi>;

void after_the_end() {
  { const MpiContext context{core::backend::Serial(), core::comm::Mpi()}; }
  core::fatal("disk full");
}

void out_of_memory_on_rank_1(const core::comm::Mpi& communication) {
  if (communication.rank() == 1) core::fatal("out of memory");
  std::array numbers{1.0};
  communication.sum(numbers);
}

// An error in a destructor ends the run at once, so other tests cannot see it.
void end_arrays_out_of_step(const MpiContext& context, bool alone) {
#ifdef NDEBUG
  core::fatal("the ranks went separate ways, but nothing notices without assertions");
#endif
  core::MemoryRegistry registry(context);
  const core::Layout layout = registry.create_layout({.owned = 1}, {.sharing = core::Sharing::shared_copy});
  std::array<std::optional<core::Array<double, core::backend::Serial, core::comm::Mpi>>, 2> arrays;
  for (auto& array : arrays) { array = layout.create_array<double>(core::Lifetime::scratch); }
  registry.allocate();
  const bool is_different = context.communication().rank() == 1;
  if (not alone) {
    arrays[is_different ? 1 : 0].reset();
  } else if (is_different) {
    arrays[0].reset();
  }
  core::agree_on_failure(context, core::Result<void, core::EvaluationError>(core::ok())).ignore();
}

// All ranks, if they wait for each other with counters. Null for a barrier.
std::shared_ptr<const core::detail::NodeNeighbors> neighbors(const core::detail::NodeRanks& node,
                                                             bool with_counters) {
  if (not with_counters) return nullptr;
  node.prepare_counters();
  const std::vector all{0, 1, 2, 3};
  return std::make_shared<const core::detail::NodeNeighbors>(all, all);
}

// The end of the copy waits for the other ranks, which wait for rank 1 in the sum.
void out_of_memory_during_a_copy(const core::comm::Mpi& communication, bool with_counters) {
  const auto node = communication.node_ranks();
  const auto all = neighbors(*node, with_counters);
  const auto copy = node->start_copy(node->allocate(1), [] {}, all);
  out_of_memory_on_rank_1(communication);
}

// The others wait for the second read, which rank 1 does not start, and never end the first one.
void out_of_memory_during_a_read(const core::comm::Mpi& communication, bool with_counters) {
  const auto node = communication.node_ranks();
  const auto all = neighbors(*node, with_counters);
  const auto memory = node->allocate(1);
  const auto first = node->start_read(memory, all);
  first->wait();
  if (communication.rank() == 1) core::fatal("out of memory");
  const auto second = node->start_read(memory, all);
  second->wait();
}

// The sum makes the copies. The one in the middle fails, and the others end after it. With counters,
// it is the last one, as a later copy would tell the others that this one is made. Two ranks fail,
// which must not wait for each other then.
void out_of_memory_in_a_copy(const core::comm::Mpi& communication, bool with_counters) {
  const auto node = communication.node_ranks();
  const auto all = neighbors(*node, with_counters);
  const auto memory = node->allocate(1);
  const auto first = node->start_copy(memory, [] {}, all);
  const auto fails = node->start_copy(memory, [&communication] {
    if (communication.rank() == 1 or communication.rank() == 2) core::fatal("out of memory");
  }, all);
  const auto last = with_counters ? nullptr : node->start_copy(memory, [] {}, all);
  std::array numbers{1.0};
  communication.sum(numbers);
}

// Every rank expects two numbers from rank 1, which sends "count" to rank 0 and none to the others.
void exchange_with_rank_0(const core::comm::Mpi& communication, std::size_t count) {
  std::array<double, 3> sent{};
  std::array<double, 2> received{};
  const bool sends = communication.rank() == 1;
  const std::array neighbors{
      Neighbor<double>{.rank = sends ? 0 : 1,
                       .send = std::span(sent).first(sends ? count : 0),
                       .receive = std::span(received).first(sends ? 0 : 2)},
  };
  communication.start_exchange(neighbors).wait();
  std::array numbers{1.0};
  communication.sum(numbers);
}
}  // namespace

int main(int argc, char** argv) {
  const std::string_view problem = argc > 1 ? argv[1] : "";
  if (problem == "after_the_end") after_the_end();
  if (problem == "second_start") {
    { const core::comm::Mpi first; }
    const MpiContext context{core::backend::Serial(), core::comm::Mpi()};
  }
  if (problem == "caught") {
    try {
      const core::comm::Mpi communication;
      out_of_memory_on_rank_1(communication);
    } catch (const core::FatalError& error) {
      std::fprintf(stderr, "caught: %s\n", error.what());
      return 1;
    }
    return 0;
  }

  // An application that starts MPI, and wants to handle its errors itself.
  if (problem == "errors_return") {
    MPI_Init(nullptr, nullptr);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
  }

  std::optional<core::Context<>> own;
  if (problem == "single_first") own.emplace();
  const MpiContext context{core::backend::Serial(), core::comm::Mpi()};
  if (problem == "single_last") own.emplace();
  const auto& communication = context.communication();
  if (problem.starts_with("caught_")) {
    // Without end_run(), the end of the context would wait for the other ranks.
    try {
      const bool counters = problem.ends_with("_with_counters");
      if (problem.starts_with("caught_during_a_copy")) { out_of_memory_during_a_copy(communication, counters); }
      if (problem.starts_with("caught_during_a_read")) { out_of_memory_during_a_read(communication, counters); }
      if (problem.starts_with("caught_in_a_copy")) { out_of_memory_in_a_copy(communication, counters); }
      out_of_memory_on_rank_1(communication);
    } catch (const core::FatalError& error) {
      std::fprintf(stderr, "caught: %s\n", error.what());
      core::comm::Mpi::end_run();
    }
  } else if (problem == "arrays_end_in_another_order") {
    end_arrays_out_of_step(context, false);
  } else if (problem == "array_ends_alone") {
    end_arrays_out_of_step(context, true);
  } else if (problem == "shorter_message") {
    exchange_with_rank_0(communication, 1);
  } else if (problem == "longer_message" or problem == "errors_return") {
    exchange_with_rank_0(communication, 3);
  } else {
    out_of_memory_on_rank_1(communication);
  }
  return 0;
}
