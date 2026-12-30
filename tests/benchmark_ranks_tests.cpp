#define BENCHMARK_OPTIONS "-O2" // which the build gives to the programs
#include "../benchmarks/program.hpp"
#include "../benchmarks/ranks.hpp"

#include <boost/ut.hpp>
#include <ansatz/core/mpi.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::chrono_literals;
namespace benchmarks = ansatz::benchmarks;

const suite<"benchmarks on several ranks"> ranks_suite = [] {
  tag("fn:ansatz::benchmarks::together") / "all ranks repeat and report the same"_test = [] {
    const ansatz::core::comm::Mpi ranks;
    int run_count = 0;
    // Only the last rank is slow. On their own, the others would repeat a run far more often.
    const std::vector<benchmarks::Variant> variants{
        {.name = "variant", .run = [&] {
           ++run_count;
           if (ranks.rank() == ranks.size() - 1) { std::this_thread::sleep_for(1ms); }
         }}};

    const auto timings = benchmarks::time_in_turns(
        variants, {.rounds = 2, .shortest_sample = 2ms}, benchmarks::together(ranks));

    std::vector numbers{static_cast<double>(run_count), timings[0].best.count(),
                        timings[0].median.count()};
    const std::vector<double> own = numbers;
    ranks.max(numbers);
    expect(that % own == numbers);
    expect(that % timings[0].best.count() >= 1e6);
  };

  tag("fn:ansatz::benchmarks::arrange") / "ranks form a block that is close to a cube"_test = [] {
    using Block = std::array<int, 3>;
    expect(that % benchmarks::arrange(1) == Block{1, 1, 1});
    expect(that % benchmarks::arrange(2) == Block{1, 1, 2});
    expect(that % benchmarks::arrange(8) == Block{2, 2, 2});
    expect(that % benchmarks::arrange(7) == Block{1, 1, 7});
    expect(that % benchmarks::arrange(112) == Block{4, 4, 7});
  };

  tag("fn:ansatz::benchmarks::describe_run") / "tells where the ranks run, but no names"_test = [] {
    const ansatz::core::comm::Mpi ranks;
    const benchmarks::Run run = benchmarks::describe_run(ranks, "abc", "-O3", false);
    expect(that % run.ranks == ranks.size());
    expect(that % run.nodes == 1);
    expect(that % run.commit == std::string("abc"));
    expect(run.suitable.starts_with("no: ")) << run.suitable;
    expect(that % run.started.size() == std::string("2030-01-02T03:04:05Z").size()) << run.started;
    expect(not run.processor.empty());
    expect(not run.mpi.empty());
    expect(not run.mpi.contains('@')) << "the user who built the library:" << run.mpi;
  };

  tag("fn:ansatz::benchmarks::read_arguments") / "understands its arguments and no others"_test = [] {
    using Words = std::vector<std::string_view>;
    const auto nothing = benchmarks::read_arguments({});
    expect(nothing.has_value()) << fatal;
    expect(nothing->amount == benchmarks::Amount::normal);
    expect(not nothing->for_defaults);

    const auto all = benchmarks::read_arguments(Words{"--large", "--for-defaults", "--ranks=12"});
    expect(all.has_value()) << fatal;
    expect(all->amount == benchmarks::Amount::large);
    expect(all->for_defaults);
    expect(that % all->ranks == 12);

    // Too few times to choose anything from.
    for (const std::string_view few : {"--short", "--check"}) {
      const auto arguments = benchmarks::read_arguments(Words{few, "--for-defaults"});
      expect(arguments.has_value()) << fatal;
      expect(not arguments->for_defaults) << few;
    }

    for (const std::string_view wrong : {"--shorter", "4", "--ranks=", "--ranks=4x", "--ranks=0"}) {
      expect(not benchmarks::read_arguments(Words{wrong}).has_value()) << wrong;
    }
  };

  tag("fn:ansatz::benchmarks::Program::expect") / "a wrong result on one rank fails on all"_test = [] {
    const ansatz::core::comm::Mpi ranks;
    std::ostringstream out;
    benchmarks::Results results(out, {});
    benchmarks::Program program{.ranks = ranks, .arguments = {}, .results = results};
    program.expect(true, "nothing");
    expect(program.is_correct);
    program.expect(ranks.rank() != ranks.size() - 1, "the last rank, as it should be in this test");
    expect(not program.is_correct);
  };

  tag("fn:ansatz::benchmarks::cores_on_node") / "counts the cores that ranks may use"_test = [] {
    const ansatz::core::comm::Mpi ranks;
    const int cores = benchmarks::cores_on_node();
    expect(that % cores >= 1);
    expect(that % cores <= static_cast<int>(std::thread::hardware_concurrency()));
  };
};

} // namespace
