#include "../benchmarks/timing.hpp"

#include <boost/ut.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace boost::ut;
using namespace std::chrono_literals;
using namespace std::string_view_literals;
namespace benchmarks = ansatz::benchmarks;

// A clock that only moves when a variant says how long it took.
struct FakeClock {
  using duration = std::chrono::nanoseconds;
  using rep = duration::rep;
  using period = duration::period;
  using time_point = std::chrono::time_point<FakeClock>;

  static time_point now() { return time_point(elapsed); }

  static inline duration elapsed{};
};

const suite<"benchmark timing"> timing_suite = [] {
  tag("fn:ansatz::benchmarks::time_in_turns") /
      "gives the best and the median time of one run"_test = [] {
    // One run to find the number of repeats, then two in each round, of which the second counts.
    constexpr std::array durations{0ns, 300ns, 100ns, 200ns, 400ns, 500ns};
    std::size_t run_count = 0;
    const std::vector<benchmarks::Variant> variants{
        {.name = "variant", .run = [&] { FakeClock::elapsed += durations.at(run_count++ / 2); }}};

    const auto timings =
        benchmarks::time_in_turns<FakeClock>(variants, {.rounds = 5, .shortest_sample = 0ns});

    expect(that % timings.size() == 1_ul) << fatal;
    expect(that % timings[0].best.count() == 100.0);
    expect(that % timings[0].median.count() == 300.0);
  };

  tag("fn:ansatz::benchmarks::time_in_turns") / "alternates the variants"_test = [] {
    std::string order;
    const std::vector<benchmarks::Variant> variants{
        {.name = "a", .run = [&] { order += 'a'; }}, {.name = "b", .run = [&] { order += 'b'; }}};

    benchmarks::time_in_turns<FakeClock>(variants, {.rounds = 3, .shortest_sample = 0ns});

    expect(order.ends_with("aabbaabbaabb")) << order; // each runs once before its time is taken
  };

  tag("fn:ansatz::benchmarks::time_in_turns") /
      "repeats a short run until the clock can measure it"_test = [] {
    int run_count = 0;
    const std::vector<benchmarks::Variant> variants{
        {.name = "short", .run = [&] {
           ++run_count;
           FakeClock::elapsed += 10ns;
         }}};

    const auto timings =
        benchmarks::time_in_turns<FakeClock>(variants, {.rounds = 1, .shortest_sample = 1000ns});

    expect(that % run_count >= 100);
    expect(that % timings[0].best.count() == 10.0);
  };

  tag("fn:ansatz::benchmarks::print_row") / "shows times per value in one row"_test = [] {
    const std::vector<benchmarks::Timing> timings{
        {.best = std::chrono::duration<double, std::nano>(50),
         .median = std::chrono::duration<double, std::nano>(75)},
        {.best = std::chrono::duration<double, std::nano>(1000),
         .median = std::chrono::duration<double, std::nano>(1010)}};
    std::ostringstream out;

    benchmarks::print_row(out, "exp", timings, 100);

    expect(that % out.str() == "| exp | 0.500 (0.750) | 10.000 (10.100) |\n"sv);
  };
};

} // namespace
