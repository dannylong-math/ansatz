#include "../benchmarks/results.hpp"

#include <boost/ut.hpp>

#include <chrono>
#include <sstream>
#include <string_view>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace benchmarks = ansatz::benchmarks;

const suite<"benchmark results"> results_suite = [] {
  tag("fn:ansatz::benchmarks::suitable_for_defaults") /
      "only runs that ask for it, on enough cores and without assertions, choose defaults"_test = [] {
    const benchmarks::Conditions good{
        .for_defaults = true, .has_assertions = false, .ranks_on_node = 8, .cores_on_node = 8,
        .ranks_share_cores = false};
    expect(that % benchmarks::suitable_for_defaults(good) == "yes"sv);

    auto trial = good;
    trial.for_defaults = false;
    expect(that % benchmarks::suitable_for_defaults(trial) == "no: a trial"sv);
    auto crowded = good;
    crowded.ranks_on_node = 9;
    expect(that % benchmarks::suitable_for_defaults(crowded) == "no: more ranks than cores"sv);
    auto unbound = good;
    unbound.ranks_share_cores = true;
    expect(that % benchmarks::suitable_for_defaults(unbound) == "no: ranks share cores"sv);
    auto checked = good;
    checked.has_assertions = true;
    expect(that % benchmarks::suitable_for_defaults(checked) == "no: assertions are on"sv);
  };

  tag("fn:ansatz::benchmarks::Results::add") / "writes a line for each time"_test = [] {
    std::ostringstream out;
    benchmarks::Results results(out, {.suitable = "no: a trial",
                                      .started = "2030-01-02T03:04:05Z",
                                      .commit = "abc",
                                      .compiler = "Clang 22.1.2",
                                      .options = "-O3",
                                      .mpi = "Open MPI v5, with a comma",
                                      .processor = "Some CPU",
                                      .nodes = 2,
                                      .ranks = 8});

    results.add({.benchmark = "pass", .situation = "even", .order = 4, .size = 32, .variant = "messages"},
                {.best = std::chrono::nanoseconds(1500),
                 .median = std::chrono::nanoseconds(2250),
                 .upper_quartile = std::chrono::nanoseconds(3000)});

    expect(that % out.str() ==
           "suitable_for_defaults,started,commit,compiler,options,mpi,processor,nodes,ranks,"
           "benchmark,situation,order,size,variant,best_us,median_us,upper_quartile_us\n"
           "no: a trial,2030-01-02T03:04:05Z,abc,Clang 22.1.2,-O3,Open MPI v5; with a comma,Some CPU,2,8,"
           "pass,even,4,32,messages,1.500,2.250,3.000\n"sv);
  };
};

} // namespace
